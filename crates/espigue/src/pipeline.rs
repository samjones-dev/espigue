//! The synthesis pipeline, lifted out of the daemon handler.
//!
//! Port of `alzina-daemon/src/api/synthesize.rs` with every `state.X` rebind to
//! `ctx.X` ([`LitContext`]). Daemon-only concerns (sessions, auth, the event
//! bus, SSE, the `chat_service` guard) are dropped; `run_id` becomes a generated
//! UUID. The retrieval/fusion/gate/engine logic is otherwise unchanged so the
//! eval-validated behaviour carries over verbatim.
//!
//! The two `run_three_lane_fusion` call sites (initial panel + per-gap closures)
//! are preserved, as is the loud-degrade contract on every lane.

use std::sync::Arc;

use base::EmbeddingTask;
use orchestration::{
    ttd::{
        artifact::{ArgumentationGraph, SynthesisArtifact},
        citations::{apply_author_year_citations, count_quoted, PaperMeta},
        emit::{emit_review, Models, ReviewHeader, RunInfo, RunSettings},
        prose_check::ProseCheck,
        review::render_review,
        engine::{decode_checkpoint_payload, run_engine_with_bib, EngineConfig, ResumeState},
        retrieval::{CallbackLitSearch, LitRetriever, RetrievalPolicy},
        term_sheet::PromptProfile,
    },
    AgentExecutor,
};
use search::{
    BibliographyStore, CheckpointStore, FusedHit, RunRecord, SqliteBibliographyStore,
    SqliteCheckpointStore, StageCheckpoint,
};

use crate::context::LitContext;

#[cfg(test)]
#[path = "search_lanes_tests.rs"]
mod search_lanes_tests;

// ── Constants ─────────────────────────────────────────────────────────────────

/// Hard server-side cap on `top_k`.
const TOP_K_HARD_CAP: usize = 50;
/// Default `top_k`.
pub const DEFAULT_TOP_K: usize = 10;
/// Default generation model for the TTD stages (OpenRouter-shaped slug).
pub const DEFAULT_MODEL: &str = "anthropic/claude-haiku-5.5";
/// Default v2/v3 Stage-2 merger model (provider-shaped Opus slug). Mirrors the
/// daemon's `claude-opus-5-6` pin, but in OpenRouter form (the bare daemon slug
/// 400s on OpenRouter).
pub const DEFAULT_MERGER_MODEL: &str = "anthropic/claude-opus-5.6";
/// Agent-id stamped on TTD executor spawns.
const TTD_AGENT_ID: &str = "alzina-ttd";
/// Ceiling (seconds) on waiting for initial-panel full-text promotion.
const FULLTEXT_WAIT_SECS: u64 = 180;

/// Resolve the full-text promotion wait: `ALZINA_TTD_FULLTEXT_WAIT_SECS`, else
/// [`FULLTEXT_WAIT_SECS`]; `0` restores fire-and-forget.
fn fulltext_wait_secs() -> u64 {
    std::env::var("ALZINA_TTD_FULLTEXT_WAIT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(FULLTEXT_WAIT_SECS)
}

/// Await background full-text promotion handles, bounded by [`fulltext_wait_secs`].
/// A timeout leaves the still-running promotions to finish in the background; the
/// panel grounds on whatever reached `indexed` in time (loud `timed_out` log).
async fn await_promotions(handles: Vec<tokio::task::JoinHandle<()>>, run_id: &str) {
    if handles.is_empty() {
        return;
    }
    let wait_secs = fulltext_wait_secs();
    let n_promotions = handles.len();
    let start = std::time::Instant::now();
    let waited = tokio::time::timeout(std::time::Duration::from_secs(wait_secs), async {
        for handle in handles {
            let _ = handle.await;
        }
    })
    .await;
    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        n_promotions,
        timed_out = waited.is_err(),
        duration_ms = start.elapsed().as_millis() as u64,
        "ttd_perf: full-text promotion wait"
    );
}

/// Plan tournament (long-form bookends). Unset → enabled; `0`/`false`/`no`/`off`
/// disables and restores the plan-less narrative path.
fn plan_tournament_enabled() -> bool {
    std::env::var("ALZINA_TTD_PLAN_TOURNAMENT")
        .ok()
        .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(true)
}

/// Lever B: cross-encoder reranker toggle. Unset → enabled (when a reranker is
/// configured); `0`/`false`/`no`/`off` keeps pure RRF order.
fn rerank_enabled() -> bool {
    std::env::var("ALZINA_RERANK")
        .ok()
        .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(true)
}

/// Warm-internal-lane toggle. Unset → enabled: the lit-corpus kNN runs under the
/// Live policy too, surfacing the local back-catalogue the recent-biased
/// arxiv/S2 lanes miss. `0`/`false`/`no`/`off` restores the cold behaviour.
fn warm_internal_lane_enabled() -> bool {
    std::env::var("ALZINA_WARM_INTERNAL_LANE")
        .ok()
        .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(true)
}

/// Lever A: topicality gate toggle. Unset → enabled; `0`/`false`/`no`/`off`
/// keeps every retrieved source.
fn topicality_enabled() -> bool {
    std::env::var("ALZINA_TOPICALITY")
        .ok()
        .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(true)
}

// ── Public surface ──────────────────────────────────────────────────────────

/// Retrieval scope for a review run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Local corpus only — skip the live arxiv/S2 lanes and Stage-0 exploration.
    /// Reviews cite only ingested local docs.
    CorpusOnly,
    /// Local corpus plus the live web lanes (arxiv + S2). The default.
    CorpusPlusWeb,
}

/// Knobs for one review run.
pub struct ReviewOptions {
    /// Sources retrieved per lane (clamped to 50).
    pub top_k: usize,
    /// Prompt/schema dialect.
    pub profile: PromptProfile,
    /// Generation model slug for the TTD stages.
    pub model: String,
    /// v2/v3 Stage-2 merger model slug (the hard quote-authoring step). `None`
    /// keeps the engine default (the bare daemon slug, which 400s on OpenRouter)
    /// — set this to a provider-shaped Opus slug for the standalone CLI.
    pub merger_model: Option<String>,
    /// Retrieval scope (local-only vs local+web).
    pub scope: Scope,
    /// Seed papers (arXiv id / DOI / S2 id). Empty = normal three-lane fusion.
    /// Non-empty builds the panel directly from these papers, skipping Stage-0,
    /// the initial fusion, and the topicality gate; Stage-1/2 gap-fill still
    /// runs and honours [`scope`](Self::scope).
    pub seed_papers: Vec<String>,
    /// Embedding model slug (recorded in `synthesis_runs` so a resumed run can
    /// refuse a mismatched embedding space).
    pub embedding_model: String,
    /// Embedding vector width (recorded alongside [`embedding_model`](Self::embedding_model)).
    pub embedding_dim: usize,
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TOP_K,
            profile: PromptProfile::V3LitReviewLong,
            model: DEFAULT_MODEL.to_string(),
            merger_model: Some(DEFAULT_MERGER_MODEL.to_string()),
            scope: Scope::CorpusPlusWeb,
            seed_papers: Vec::new(),
            embedding_model: crate::openrouter::embeddings::DEFAULT_MODEL.to_string(),
            embedding_dim: crate::openrouter::embeddings::DEFAULT_DIMENSIONS,
        }
    }
}

/// Outcome of a review run.
pub struct ReviewResult {
    /// YAML-serialised `SynthesisArtifact` with full provenance.
    pub synthesis_yaml: String,
    /// The review as markdown: `review.md`, the file a person reads.
    pub review_markdown: String,
    /// Markdown rendering of the Stage-1 argumentation graph.
    pub graph_markdown: String,
    /// Generated run identifier (UUID).
    pub run_id: String,
    /// Papers found in all of this run's searches. `None` when they could not be counted.
    pub papers_collected: Option<usize>,
    /// Claim and paper pairs with a checked quote, out of all such pairs.
    pub quoted_citations: (usize, usize),
    /// Final narrative text (empty on degraded paths that never synthesised).
    pub narrative: String,
    /// When true, the result is a partial/degraded synthesis.
    pub degraded: bool,
    /// Human-readable notice: a degradation (`⚠ Synthesis degraded: ...`,
    /// `degraded == true`) or an informational note
    /// (`⚠ Synthesis note: ...`, which can appear with `degraded == false`).
    /// Empty when there is nothing to report.
    pub notice: String,
}

/// Parse the optional prompt-profile string (strict allow-list).
///
/// `None` → `V3LitReviewLong` (the default sectioned long-form lit review).
pub fn parse_prompt_profile(raw: Option<&str>) -> Result<PromptProfile, String> {
    match raw {
        None => Ok(PromptProfile::V3LitReviewLong),
        Some(s) => match s.trim().to_ascii_lowercase().as_str() {
            "v1/delphi" => Ok(PromptProfile::V1Delphi),
            "v2/lit-review" => Ok(PromptProfile::V2LitReview),
            "v3/lit-review-long" => Ok(PromptProfile::V3LitReviewLong),
            other => Err(format!(
                "unknown prompt_profile '{other}'; accepted: v1/delphi, v2/lit-review, \
                 v3/lit-review-long"
            )),
        },
    }
}

/// Canonical string for a [`PromptProfile`] — exactly the strings
/// [`parse_prompt_profile`] accepts, so a stored profile parses back.
pub fn prompt_profile_str(profile: PromptProfile) -> &'static str {
    match profile {
        PromptProfile::V1Delphi => "v1/delphi",
        PromptProfile::V2LitReview => "v2/lit-review",
        PromptProfile::V3LitReviewLong => "v3/lit-review-long",
    }
}

/// Canonical string for a [`Scope`] — the clap value names the CLI accepts
/// ("corpus-only", "corpus+web"), so a stored scope parses back.
pub fn scope_str(scope: Scope) -> &'static str {
    match scope {
        Scope::CorpusOnly => "corpus-only",
        Scope::CorpusPlusWeb => "corpus+web",
    }
}

/// Assemble the `synthesis_runs` row for a fresh run (pure — unit-testable).
///
/// `top_k` is the already-clamped effective value. `code_version` and `now`
/// (RFC 3339 UTC, used for both timestamps) are injected so tests need no git
/// or clock.
fn build_run_record(
    run_id: &str,
    question: &str,
    question_id: &str,
    opts: &ReviewOptions,
    top_k: usize,
    panel_source_ids: &[String],
    code_version: String,
    now: String,
) -> RunRecord {
    RunRecord {
        run_id: run_id.to_string(),
        question: question.to_string(),
        question_id: question_id.to_string(),
        profile: prompt_profile_str(opts.profile).to_string(),
        model: opts.model.clone(),
        merger_model: opts.merger_model.clone(),
        top_k: top_k as i64,
        scope: scope_str(opts.scope).to_string(),
        seed_papers: serde_json::to_string(&opts.seed_papers).unwrap_or_else(|_| "[]".into()),
        embedding_model: opts.embedding_model.clone(),
        embedding_dim: opts.embedding_dim as i64,
        panel_source_ids: serde_json::to_string(panel_source_ids)
            .unwrap_or_else(|_| "[]".into()),
        code_version,
        status: "running".to_string(),
        started_at: now.clone(),
        updated_at: now,
    }
}

// ── Seed-query decomposition ───────────────────────────────────────────────

/// Decompose the research question into 3-6 short literature search queries via
/// one executor spawn. Falls back to the raw question on any failure (loudly),
/// except a refused account (#11): no later call can succeed, so the run must
/// end before it records a panel that was found with the raw question alone.
async fn decompose_seed_queries(
    executor: &Arc<dyn AgentExecutor>,
    question: &str,
    model: &str,
) -> base::AlzinaResult<Vec<String>> {
    use base::identity::AgentId;

    // Example-bleed guard (live probe 2026-07-02): the illustration below is
    // deliberately from a field far from this tool's typical questions. A
    // same-domain example (the old 'Byzantine fault tolerance' one) leaked
    // into the generated queries and steered retrieval toward the example's
    // topic instead of the question's.
    let prompt = format!(
        "Decompose this research question into short literature search queries for \
         Semantic Scholar / arXiv. Produce TWO kinds:\n\
         1. FACET queries (4 to 6): 2-6 word phrases covering the question's distinct \
         facets, in the question's own terminology.\n\
         2. FOUNDATIONAL queries (1 to 2): the classical or foundational work the \
         subject is built on. Use the general, field-standard terminology of the \
         question's own field and DROP the modern framing words. Illustration from an \
         unrelated field: for a question about mRNA vaccine thermostability, \
         foundational queries would be 'lipid nanoparticle formulation' and 'RNA \
         degradation kinetics'. Derive the actual terms from THIS question's field — \
         never reuse the illustration's vocabulary. These surface the foundational \
         literature that the modern-framed queries miss.\n\
         Output ONLY the queries, one per line — no numbering, no group labels, no \
         bullets, no commentary.\n\n\
         Research question: {question}"
    );

    let started = std::time::Instant::now();
    match executor
        .execute(&AgentId::new(TTD_AGENT_ID), &prompt, model, "seed_query_decompose")
        .await
    {
        Ok(raw) => {
            let mut seen = std::collections::HashSet::new();
            let queries: Vec<String> = raw
                .lines()
                .map(|l| {
                    l.trim()
                        .trim_start_matches(['-', '*', '•'])
                        .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ')')
                        .trim()
                        .trim_matches('"')
                        .to_string()
                })
                .filter(|l| !l.is_empty() && l.len() <= 80 && l.split_whitespace().count() <= 8)
                .filter(|l| seen.insert(l.to_lowercase()))
                .take(8)
                .collect();
            if queries.is_empty() {
                tracing::warn!(
                    "seed query decomposition returned nothing usable — \
                     falling back to the raw question"
                );
                Ok(vec![question.to_string()])
            } else {
                tracing::info!(
                    target: "ttd_perf",
                    n_queries = queries.len(),
                    queries = ?queries,
                    duration_ms = started.elapsed().as_millis() as u64,
                    "ttd_perf: seed query decomposition"
                );
                Ok(queries)
            }
        }
        Err(e @ base::error::AlzinaError::AccountRejected(_)) => Err(e),
        Err(e) => {
            tracing::warn!(
                error = %e,
                "seed query decomposition spawn failed — falling back to the raw question"
            );
            Ok(vec![question.to_string()])
        }
    }
}

/// The result of a run whose account was refused before its panel was recorded.
fn refused_before_review(run_id: String, error: &base::error::AlzinaError) -> ReviewResult {
    tracing::warn!(run_id = %run_id, error = %error, "synthesize: account refused before the review");
    ReviewResult {
        synthesis_yaml: String::new(),
        review_markdown: String::new(),
        graph_markdown: String::new(),
        run_id,
        papers_collected: Some(0),
        quoted_citations: (0, 0),
        narrative: String::new(),
        degraded: true,
        notice: format!(
            "⚠ Synthesis degraded: {error}. The run stopped before the review began, so there \
             is nothing to resume."
        ),
    }
}

// ── Relevance judges: what they read ───────────────────────────────────────

/// What the reranker and the topicality gate read about each hit: "title
/// (year)" and the abstract, from `papers`.
///
/// A hit carries only what its lane knew. For the local lane that is a chunk
/// preview, perhaps from the middle of a results table, with no title. The
/// matched text stands in when the corpus holds no abstract.
async fn judge_texts(pool: &sqlx::SqlitePool, hits: &[FusedHit]) -> Vec<String> {
    let placeholders = vec!["?"; hits.len()].join(",");
    let sql = format!(
        "SELECT paper_id, title, year, abstract FROM papers WHERE paper_id IN ({placeholders})"
    );
    let mut q = sqlx::query_as::<_, (String, String, Option<i64>, Option<String>)>(&sql);
    for h in hits {
        q = q.bind(&h.source_id);
    }
    let rows = q.fetch_all(pool).await.unwrap_or_else(|e| {
        tracing::warn!(error = %e, "judge_texts: papers query failed — judging on lane previews");
        Vec::new()
    });
    let papers: std::collections::HashMap<_, _> =
        rows.into_iter().map(|(id, title, year, text)| (id, (title, year, text))).collect();

    hits.iter()
        .map(|h| {
            let (title, year, text) = match papers.get(&h.source_id) {
                Some((title, year, text)) => (title.as_str(), *year, text.as_deref()),
                None => (h.title.as_str(), None, None),
            };
            let heading = match year {
                Some(y) => format!("{title} ({y})"),
                None => title.to_string(),
            };
            let text = text.filter(|t| !t.trim().is_empty()).unwrap_or(&h.content_preview);
            format!("{heading}\n{text}")
        })
        .collect()
}

// ── Topicality gate (Lever A) ──────────────────────────────────────────────

/// The topicality gate never cuts a panel below this many papers. The value is
/// a judgement, not a measurement.
const MIN_PANEL: usize = 3;

/// Parse the on-topic indices a gate reply names: every in-range integer.
fn parse_keep_indices(raw: &str, n: usize) -> std::collections::BTreeSet<usize> {
    raw.split(|c: char| !c.is_ascii_digit())
        .filter_map(|t| t.parse::<usize>().ok())
        .filter(|i| *i < n)
        .collect()
}

/// What the topicality gate has to say about its work.
#[derive(Debug, PartialEq)]
enum GateNotice {
    /// It gave no usable verdict, so off-topic papers may have come through.
    Failed(String),
    /// It judged the papers. Says what it did with the off-topic ones.
    Screened(String),
}

/// LLM topicality gate over the fused candidates (binary drop).
///
/// Loud-degrade: a spawn failure, an unparseable reply, or a verdict that would
/// empty the panel keeps EVERY candidate and returns [`GateNotice::Failed`]. A
/// verdict that names fewer than [`MIN_PANEL`] papers is topped up with the
/// best-ranked of the rest, and the notice says so. The gate then worked, even
/// when that brings every paper back. Returns `(survivors, Option<notice>)`.
///
/// A refused account is the only error (#11). No later call can succeed, so the
/// run must end before it records a panel that this gate never screened.
async fn topicality_gate(
    executor: &Arc<dyn AgentExecutor>,
    question: &str,
    hits: Vec<FusedHit>,
    model: &str,
    pool: &sqlx::SqlitePool,
) -> base::AlzinaResult<(Vec<FusedHit>, Option<GateNotice>)> {
    use base::identity::AgentId;

    if hits.len() < 2 {
        return Ok((hits, None));
    }
    let n = hits.len();

    let listing = judge_texts(pool, &hits)
        .await
        .iter()
        .enumerate()
        .map(|(i, text)| format!("[{i}] {text}"))
        .collect::<Vec<_>>()
        .join("\n\n");

    // Example-bleed guard (live probe 2026-07-02): illustration kept far from
    // this tool's typical questions, with an explicit do-not-match-on-it
    // instruction — a same-domain example biased the gate's keep decisions
    // toward the example's topic.
    let prompt = format!(
        "You are screening retrieved papers for topical relevance to a research \
         question.\n\
         A paper is ON-TOPIC if it studies the question's actual subject. It is \
         ALSO on-topic if it supplies the FOUNDATIONAL theory the subject is built \
         on — even when it predates the question's modern framing or comes from the \
         classical/adjacent field the subject inherits from.\n\
         A paper is OFF-TOPIC only when it shares surface vocabulary with the \
         question but belongs to an unrelated APPLICATION domain.\n\
         Illustration from an unrelated field: for a question about mRNA vaccine \
         thermostability, a classical lipid-chemistry paper on nanoparticle \
         formulation IS on-topic foundational grounding (keep it), while a paper \
         using the same stability vocabulary for canned-food shelf life is OFF-TOPIC \
         (drop it). Judge THIS question's candidates by its own field — the \
         illustration's vocabulary is irrelevant to your decision.\n\
         When unsure between foundational grounding and wrong-domain, keep the paper.\n\n\
         Research question:\n{question}\n\n\
         Candidates:\n{listing}\n\n\
         List the indices of the ON-TOPIC papers only, comma-separated (for example \
         `0, 2, 5`). If every candidate is on-topic, list them all. Output ONLY the \
         indices — no prose."
    );

    let started = std::time::Instant::now();
    let raw = match executor
        .execute(&AgentId::new(TTD_AGENT_ID), &prompt, model, "topicality_gate")
        .await
    {
        Ok(r) => r,
        Err(e @ base::error::AlzinaError::AccountRejected(_)) => return Err(e),
        Err(e) => {
            tracing::warn!(error = %e, "topicality gate spawn failed — keeping all candidates");
            return Ok((
                hits,
                Some(GateNotice::Failed(format!(
                    "topicality gate unavailable: {e} — all sources kept"
                ))),
            ));
        }
    };

    let mut keep = parse_keep_indices(&raw, n);

    if keep.is_empty() {
        tracing::warn!(
            target: "ttd_perf",
            n,
            duration_ms = started.elapsed().as_millis() as u64,
            "topicality gate named no on-topic candidates — keeping all (loud-degrade)"
        );
        return Ok((
            hits,
            Some(GateNotice::Failed(format!(
                "topicality gate flagged all {n} candidates off-topic or did not parse \
                 — kept all (retrieval may be off-target)"
            ))),
        ));
    }
    if keep.len() == n {
        tracing::info!(
            target: "ttd_perf",
            n,
            duration_ms = started.elapsed().as_millis() as u64,
            "ttd_perf: topicality gate — all candidates on-topic, no drops"
        );
        return Ok((hits, None));
    }

    let judged_on_topic = keep.len();
    for i in 0..n {
        if keep.len() >= MIN_PANEL {
            break;
        }
        keep.insert(i);
    }
    let added_back = keep.len() - judged_on_topic;

    let dropped = n - keep.len();
    let kept_hits: Vec<FusedHit> = hits
        .into_iter()
        .enumerate()
        .filter(|(i, _)| keep.contains(i))
        .map(|(_, h)| h)
        .collect();
    tracing::warn!(
        target: "ttd_perf",
        dropped,
        kept = kept_hits.len(),
        added_back,
        duration_ms = started.elapsed().as_millis() as u64,
        "ttd_perf: topicality gate dropped {dropped} off-topic candidate(s)"
    );
    let notice = if added_back > 0 {
        format!(
            "topicality gate found only {judged_on_topic} of {n} sources on topic — kept the \
             {added_back} best-ranked of the rest to make a panel"
        )
    } else {
        format!("topicality gate dropped {dropped} off-topic source(s)")
    };
    Ok((kept_hits, Some(GateNotice::Screened(notice))))
}

// ── Stage-2 panel refresher ────────────────────────────────────────────────

/// Synthetic [`FusedHit`]s for bare source ids: `build_panel` fills the prose
/// from the lit DB, so only `source_type`/`source_id` matter here. Shared by
/// the stage-2 panel refresher and the resume panel rebuild.
fn synthetic_hits_for_ids(ids: &[String]) -> Vec<FusedHit> {
    ids.iter()
        .map(|id| FusedHit {
            source_type: if id.starts_with("s2:") {
                "s2".into()
            } else if id.starts_with("arxiv:") {
                "arxiv".into()
            } else {
                "internal".into()
            },
            source_id: id.clone(),
            title: String::new(),
            section: None,
            content: String::new(),
            content_preview: String::new(),
            relevance: 0.0,
        })
        .collect()
}

/// Rebuild a panel from recorded source ids — the resume path's panel
/// restore. Same mechanism as the stage-2 refresher (synthetic hits →
/// `build_panel`, a pure SQL read), so the full original panel survives.
/// Ids that resolve to no local text are dropped with a warning; the caller
/// decides whether an empty result is fatal.
async fn panel_from_source_ids(
    pool: &sqlx::SqlitePool,
    ids: &[String],
) -> anyhow::Result<Vec<orchestration::adapter::ExpertResponse>> {
    let ids: Vec<String> = ids.iter().filter(|id| !id.trim().is_empty()).cloned().collect();
    let panel = orchestration::adapter::build_panel(synthetic_hits_for_ids(&ids), pool)
        .await
        .map_err(|e| anyhow::anyhow!("build_panel failed: {e}"))?;
    let n_before = panel.len();
    let panel: Vec<_> = panel
        .into_iter()
        .filter(|e| !e.prose.trim().is_empty())
        .collect();
    if panel.len() < n_before {
        tracing::warn!(
            dropped = n_before - panel.len(),
            kept = panel.len(),
            "resume panel rebuild: dropped recorded ids with no local text"
        );
    }
    Ok(panel)
}

/// Rebuilds the stage-2 panel via `build_panel` with synthetic hits (a pure SQL
/// read of locally-indexed gap-fill papers). Ids unknown to the lit DB produce
/// empty prose and are dropped. Uncapped: the quote checks load source text
/// through it too. The engine caps the ids it asks for when it builds a prompt.
struct LitPanelRefresher {
    pool: sqlx::SqlitePool,
}

#[async_trait::async_trait]
impl orchestration::ttd::engine::PanelRefresher for LitPanelRefresher {
    async fn refresh(
        &self,
        source_ids: &[String],
    ) -> Result<Vec<orchestration::adapter::ExpertResponse>, String> {
        let source_ids: Vec<String> = source_ids
            .iter()
            .filter(|id| !id.trim().is_empty())
            .cloned()
            .collect();
        let panel = orchestration::adapter::build_panel(synthetic_hits_for_ids(&source_ids), &self.pool)
            .await
            .map_err(|e| e.to_string())?;

        let n_before = panel.len();
        let panel: Vec<_> = panel
            .into_iter()
            .filter(|e| !e.prose.trim().is_empty())
            .collect();
        if panel.len() < n_before {
            tracing::warn!(
                dropped = n_before - panel.len(),
                kept = panel.len(),
                "stage-2 panel refresh: dropped ids with no local text"
            );
        }
        Ok(panel)
    }

    async fn log_text_held(
        &self,
        run_id: &str,
        step: &str,
        papers: &[String],
        quotes: &[(String, bool)],
    ) {
        log_text_held(&self.pool, run_id, step, papers, Some(quotes)).await;
    }
}

/// Log how many of a step's papers the store holds in full, as an abstract only,
/// or not at all, and with `quotes`, how many quotes of each kind verified.
/// Each paper counts once. A quote is its source and whether it verified.
async fn log_text_held(
    pool: &sqlx::SqlitePool,
    run_id: &str,
    step: &str,
    papers: &[String],
    quotes: Option<&[(String, bool)]>,
) {
    let mut held = std::collections::HashMap::new();
    let quoted = quotes.unwrap_or_default().iter().map(|(id, _)| id);
    for id in papers.iter().chain(quoted).filter(|id| !id.trim().is_empty()) {
        if held.contains_key(id) {
            continue;
        }
        match search::text_held(pool, id).await {
            Ok(kind) => held.insert(id.clone(), kind),
            Err(e) => {
                tracing::warn!(run_id = %run_id, step, error = %e, "text held: store read failed");
                return;
            }
        };
    }
    let kinds: Vec<_> = held.values().copied().collect();
    let quotes = quotes.map(|quotes| {
        quotes
            .iter()
            .map(|(id, verified)| (held.get(id).copied().unwrap_or(search::TextHeld::None), *verified))
            .collect::<Vec<_>>()
    });
    emit_text_held(run_id, step, &kinds, quotes.as_deref());
}

/// One "text held" line: its step, then papers and, for a step that checked
/// quotes, quotes verified and rejected, each as abstract only, full text, none.
#[cfg(test)]
type TextHeldLine = (String, [usize; 3], Option<[(usize, usize); 3]>);

#[cfg(test)]
thread_local! {
    /// The "text held" lines logged on this thread. A test cannot read them from
    /// a tracing subscriber: with parallel tests, tracing may cache a log call
    /// as unused.
    static TEXT_HELD_LINES: std::cell::RefCell<Vec<TextHeldLine>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The one place that writes the "text held" line, so its fields stay the same.
/// The quote fields are left out for a step that has no quotes to check.
fn emit_text_held(
    run_id: &str,
    step: &str,
    papers: &[search::TextHeld],
    quotes: Option<&[(search::TextHeld, bool)]>,
) {
    use search::TextHeld::{AbstractOnly, FullText, None as NoText};
    let n_papers = |kind| papers.iter().filter(|k| **k == kind).count();
    let n_quotes = |kind, ok| quotes.map(|q| q.iter().filter(|x| **x == (kind, ok)).count());
    #[cfg(test)]
    TEXT_HELD_LINES.with_borrow_mut(|lines| {
        let kinds = [AbstractOnly, FullText, NoText];
        let checked = |kind| (n_quotes(kind, true).unwrap(), n_quotes(kind, false).unwrap());
        let checked = quotes.map(|_| kinds.map(checked));
        lines.push((step.to_string(), kinds.map(n_papers), checked));
    });
    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        step,
        papers = papers.len(),
        abstract_only = n_papers(AbstractOnly),
        full_text = n_papers(FullText),
        no_text = n_papers(NoText),
        abstract_only_quotes_verified = n_quotes(AbstractOnly, true),
        abstract_only_quotes_rejected = n_quotes(AbstractOnly, false),
        full_text_quotes_verified = n_quotes(FullText, true),
        full_text_quotes_rejected = n_quotes(FullText, false),
        no_text_quotes_verified = n_quotes(NoText, true),
        no_text_quotes_rejected = n_quotes(NoText, false),
        "ttd_perf: text held"
    );
}

// ── Three-lane fusion ──────────────────────────────────────────────────────

/// Run the three-lane RRF fusion (internal + arxiv + S2) against `ctx`.
///
/// Returns `(hits, degradation_notice, promotion_handles)`. The handles hold the
/// background full-text promotion spawns (empty under LocalOnly). The initial
/// call site awaits them (bounded) so `build_panel` sees full text; per-gap
/// closures drop them (fire-and-forget).
async fn run_three_lane_fusion(
    ctx: &LitContext,
    query: &str,
    top_k: usize,
    policy: RetrievalPolicy,
) -> (Vec<FusedHit>, Vec<String>, Vec<tokio::task::JoinHandle<()>>) {
    run_fusion_with_live_queries(ctx, query, &[query.to_string()], top_k, policy).await
}

/// [`run_three_lane_fusion`] with separate wording for the live services.
///
/// arXiv and Semantic Scholar match keywords, so they get `live_queries`, one
/// search each. The local embedding search and the reranker read `query` whole,
/// where long text helps.
async fn run_fusion_with_live_queries(
    ctx: &LitContext,
    query: &str,
    live_queries: &[String],
    top_k: usize,
    policy: RetrievalPolicy,
) -> (Vec<FusedHit>, Vec<String>, Vec<tokio::task::JoinHandle<()>>) {
    let lit_store = &ctx.lit_store;
    let s2_client = &ctx.s2_client;
    let embedder = &ctx.embedder;
    let gateway = &ctx.gateway;

    let top_k = top_k.clamp(1, TOP_K_HARD_CAP);
    let fusion_start = std::time::Instant::now();

    // Embed query once, for the local lane.
    let embed_start = std::time::Instant::now();
    let query_vec = match embedder.embed(query, EmbeddingTask::Query).await {
        Ok(v) => v,
        Err(e) => {
            let reason = format!("query embedding failed: {e}");
            tracing::warn!(query = %query, error = %e, "synthesize: query embed failed");
            let loss = lost("the first search could not start", &reason, "so it found no papers");
            return (vec![], vec![loss], vec![]);
        }
    };
    tracing::info!(
        target: "ttd_perf",
        duration_ms = embed_start.elapsed().as_millis() as u64,
        "ttd_perf: fusion query embed"
    );

    if policy == RetrievalPolicy::LocalOnly {
        tracing::info!(
            target: "ttd_perf",
            policy = "local_only",
            "ttd_perf: live arxiv/S2 lanes scoped out by retrieval policy — internal lane only"
        );
    }

    let deadline = tokio::time::Instant::now() + ctx.live_limit;
    let arxiv_start = std::time::Instant::now();
    let s2_start = std::time::Instant::now();

    let ((arxiv_hits, arxiv_papers, arxiv_degraded), (s2_hits, s2_papers, s2_degraded)) = tokio::join!(
        // ── arxiv lane ──────────────────────────────────────────────────────
        async {
            if policy == RetrievalPolicy::LocalOnly {
                (vec![], vec![], None)
            } else {
                run_arxiv_lane_for_synthesize(
                    live_queries,
                    top_k,
                    deadline,
                    &ctx.arxiv_client,
                    gateway,
                )
                .await
            }
        },
        // ── S2 lane ─────────────────────────────────────────────────────────
        async {
            if policy == RetrievalPolicy::LocalOnly {
                (vec![], vec![], None)
            } else {
                // Pacing, budget and backoff live inside the lane.
                run_s2_lane_for_synthesize(live_queries, top_k, deadline, s2_client, gateway).await
            }
        },
    );
    save_fetched(ctx, arxiv_papers, s2_papers, top_k, SAVE_LIMIT).await;

    // ── Lit-corpus kNN lane ─────────────────────────────────────────────────
    // Runs after the live lanes have saved their papers, so papers new today
    // and papers from earlier runs compete for the same local votes.
    let internal_start = std::time::Instant::now();
    let search_local = policy == RetrievalPolicy::LocalOnly || warm_internal_lane_enabled();
    let (internal_hits, internal_degraded) = if search_local {
        match search::nearest_papers(lit_store.as_ref(), &query_vec, top_k).await {
            Ok(vec_hits) => {
                let hits: Vec<base::SearchResultHit> = vec_hits
                    .into_iter()
                    .map(|h| base::SearchResultHit {
                        source_type: h.metadata.source_type.clone(),
                        source_id: h.metadata.source_id.clone(),
                        source_agent: h.metadata.source_agent.clone(),
                        source_date: h.metadata.source_date.clone(),
                        domain: h.metadata.domain.clone(),
                        // Empty when the store holds only a preview.
                        content: h.content.unwrap_or_default(),
                        content_preview: h.metadata.content_preview,
                        relevance: h.similarity,
                    })
                    .collect();
                (hits, None)
            }
            Err(e) => {
                let reason = format!("lit kNN lane failed: {e}");
                tracing::warn!(query = %query, error = %e, "synthesize: lit kNN lane error");
                (vec![], Some(reason))
            }
        }
    } else {
        (vec![], None)
    };

    tracing::info!(
        target: "ttd_perf",
        n_hits = arxiv_hits.len(),
        degraded = arxiv_degraded.is_some(),
        duration_ms = arxiv_start.elapsed().as_millis() as u64,
        "ttd_perf: fusion arxiv lane (search + fetch + embed + persist)"
    );
    tracing::info!(
        target: "ttd_perf",
        n_hits = s2_hits.len(),
        degraded = s2_degraded.is_some(),
        duration_ms = s2_start.elapsed().as_millis() as u64,
        "ttd_perf: fusion S2 lane"
    );
    tracing::info!(
        target: "ttd_perf",
        n_hits = internal_hits.len(),
        degraded = internal_degraded.is_some(),
        duration_ms = internal_start.elapsed().as_millis() as u64,
        "ttd_perf: fusion internal hybrid lane"
    );

    // One entry for each loss, in our own words.
    let mut losses = lane_losses(arxiv_degraded, s2_degraded, internal_degraded);

    // Three-lane RRF fusion.
    let fused = search::fuse_rrf_three_lane(
        &internal_hits,
        &arxiv_hits,
        &s2_hits,
        search::RRF_K_DEFAULT,
    );
    let (mut fused, gate_reason) = search::gate_fused(fused, None);
    losses.extend(gate_reason);

    // ── Lever B: cross-encoder rerank (reorder + drop floor) ──────────────────
    let mut reranked = false;
    if rerank_enabled() {
        if let Some(reranker) = ctx.reranker.as_ref() {
            if !fused.is_empty() {
                let rerank_start = std::time::Instant::now();
                let docs = judge_texts(ctx.lit_pool.as_ref(), &fused).await;
                match reranker.svc.rerank(query, &docs).await {
                    Ok(scores) => {
                        let (reordered, rerank_reason) =
                            search::apply_rerank(fused, &scores, reranker.min_score);
                        fused = reordered;
                        reranked = true;
                        losses.extend(rerank_reason);
                        tracing::info!(
                            target: "ttd_perf",
                            n_after = fused.len(),
                            duration_ms = rerank_start.elapsed().as_millis() as u64,
                            "ttd_perf: cross-encoder rerank"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            query = %query,
                            error = %e,
                            "rerank failed — ordering by similarity (loud-degrade)"
                        );
                        losses.push(lost(
                            "the reranker failed",
                            &e.to_string(),
                            "so the search alone set the order of the first papers",
                        ));
                    }
                }
            }
        }
    }

    // Lane votes say who found a paper, not whether it is about the query. When
    // no reranker read the texts, similarity to the query decides, and votes
    // order only the papers the local lane did not reach.
    if !reranked {
        let nearest: std::collections::HashMap<&str, usize> =
            internal_hits.iter().enumerate().map(|(i, h)| (h.source_id.as_str(), i)).collect();
        fused.sort_by_key(|h| nearest.get(h.source_id.as_str()).copied().unwrap_or(usize::MAX));
    }

    // Trim to top_k after gate + rerank.
    let fused: Vec<_> = fused.into_iter().take(top_k).collect();

    tracing::info!(
        target: "ttd_perf",
        n_fused = fused.len(),
        degraded = !losses.is_empty(),
        duration_ms = fusion_start.elapsed().as_millis() as u64,
        "ttd_perf: three-lane fusion complete"
    );

    // A3 contract: LocalOnly means no search, no gateway acquire, no ingest.
    if policy == RetrievalPolicy::LocalOnly {
        return (fused, losses, vec![]);
    }

    // ── Background full-text promotion (top-k hits) ───────────────────────────
    let promotion_handles = spawn_fulltext_promotion(ctx, &fused);

    (fused, losses, promotion_handles)
}

/// Note a try at a full text that did not end in one. The promotion itself only
/// logs a failure and sets the status of the paper.
async fn note_fulltext_try(pool: &sqlx::SqlitePool, gateway: &search::LitGateway, paper_id: &str) {
    if search::has_fulltext(pool, paper_id).await.unwrap_or(false) {
        return;
    }
    match fulltext_status(pool, paper_id).await.as_deref() {
        Some("unavailable") => gateway.record_no_fulltext(paper_id),
        _ => gateway.record_fulltext_failure(paper_id),
    }
}

/// Set the status of a paper whose full text is still wanted. One known to have
/// none keeps "unavailable": the review would else say that a download failed.
async fn set_wanted_status(pool: &sqlx::SqlitePool, paper_id: &str, status: &str) {
    if fulltext_status(pool, paper_id).await.as_deref() == Some("unavailable") {
        return;
    }
    if let Err(e) = search::set_fulltext_status(pool, paper_id, status).await {
        tracing::warn!(%paper_id, status, error = %e, "full-text status not set — it may drift from the chunks");
    }
}

/// How the last try at the full text of a paper ended, as the store has it.
async fn fulltext_status(pool: &sqlx::SqlitePool, paper_id: &str) -> Option<String> {
    sqlx::query_scalar::<_, Option<String>>("SELECT fulltext_status FROM papers WHERE paper_id = ?")
        .bind(paper_id)
        .fetch_optional(pool)
        .await
        .inspect_err(|e| tracing::warn!(%paper_id, error = %e, "full-text status not read"))
        .ok()
        .flatten()
        .flatten()
}

/// Spawn background full-text promotion for each hit: ar5iv HTML for `arxiv:*`,
/// open-access PDF for `s2:*`. Each handle promotes one paper from abstract-only
/// to full text and flips its `fulltext_status` to `indexed`; the caller awaits
/// the handles (bounded) before `build_panel`. Shared by the three-lane fusion
/// path and the seed-papers path so both ground on full text identically.
///
/// Gateway budget + single-flight gate every fetch, so re-running over papers
/// already `indexed` (or in flight) is a cheap no-op. So is a paper that this
/// run has given up on.
fn spawn_fulltext_promotion(
    ctx: &LitContext,
    hits: &[FusedHit],
) -> Vec<tokio::task::JoinHandle<()>> {
    let mut promotion_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    let pool_arc = &ctx.lit_pool;
    let store_arc = &ctx.lit_store;
    let embedder_arc = &ctx.embedder;
    let gateway = &ctx.gateway;
    for hit in hits.iter() {
        // ── PDF promotion branch (s2:* hits) ────────────────────────────
        if hit.source_id.starts_with("s2:") {
            let s2_paper_id = hit.source_id.clone();
            let pool_clone_pdf = Arc::clone(pool_arc);
            let store_clone_pdf = Arc::clone(store_arc);
            let embedder_clone_pdf: Arc<dyn base::EmbeddingService> =
                Arc::clone(embedder_arc);
            let gateway_clone_pdf = Arc::clone(gateway);

            tracing::info!(
                target: "ttd_perf",
                paper_id = %s2_paper_id,
                "ttd_perf: enqueueing background PDF full-text promotion"
            );

            promotion_handles.push(tokio::spawn(async move {
                use search::pdf_fetch::PdfFetchConfig;
                use search::{
                    promote_pdf_fulltext, set_fulltext_status, Acquire, Endpoint, LitChunkConfig,
                };

                let flight_key = format!("pdf:{s2_paper_id}");

                if !gateway_clone_pdf.begin_flight(&flight_key) {
                    return;
                }

                let already_indexed = search::has_fulltext(pool_clone_pdf.as_ref(), &s2_paper_id).await.unwrap_or(false);
                if already_indexed {
                    gateway_clone_pdf.end_flight(&flight_key);
                    return;
                }

                let row: Option<(Option<String>, String)> = sqlx::query_as(
                    "SELECT open_access_pdf_url, title FROM papers WHERE paper_id = ? LIMIT 1",
                )
                .bind(&s2_paper_id)
                .fetch_optional(pool_clone_pdf.as_ref())
                .await
                .ok()
                .flatten();

                let (pdf_url, title) = match row {
                    Some((Some(url), t)) if !url.is_empty() => (url, t),
                    _ => {
                        gateway_clone_pdf.end_flight(&flight_key);
                        return;
                    }
                };

                if gateway_clone_pdf.fulltext_given_up(&s2_paper_id) {
                    gateway_clone_pdf.end_flight(&flight_key);
                    return;
                }

                if gateway_clone_pdf.acquire(Endpoint::PdfFetch).await == Acquire::BudgetExhausted {
                    gateway_clone_pdf.end_flight(&flight_key);
                    tracing::warn!(
                        paper_id = %s2_paper_id,
                        "ttd_perf: PDF budget exhausted in background promotion"
                    );
                    set_wanted_status(&pool_clone_pdf, &s2_paper_id, "failed").await;
                    return;
                }

                if let Err(e) =
                    set_fulltext_status(pool_clone_pdf.as_ref(), &s2_paper_id, "pending").await
                {
                    tracing::warn!(
                        paper_id = %s2_paper_id,
                        error = %e,
                        "ttd_perf: set_fulltext_status(pending) failed — status may drift from chunk state"
                    );
                }

                let pdf_cfg = PdfFetchConfig::from_env();
                let chunk_cfg = LitChunkConfig::default();
                if let Err(e) = promote_pdf_fulltext(
                    pool_clone_pdf.as_ref(),
                    store_clone_pdf.as_ref(),
                    embedder_clone_pdf.as_ref(),
                    &pdf_cfg,
                    &s2_paper_id,
                    &pdf_url,
                    &title,
                    &chunk_cfg,
                )
                .await
                {
                    tracing::warn!(
                        paper_id = %s2_paper_id,
                        error = %e,
                        "ttd_perf: background PDF promotion failed"
                    );
                }
                note_fulltext_try(&pool_clone_pdf, &gateway_clone_pdf, &s2_paper_id).await;

                gateway_clone_pdf.end_flight(&flight_key);

                tracing::info!(
                    target: "ttd_perf",
                    paper_id = %s2_paper_id,
                    "ttd_perf: background PDF full-text promotion complete"
                );
            }));
            continue;
        }

        // ── ar5iv promotion branch (arxiv:* hits) ───────────────────────
        let arxiv_id = if let Some(bare) = hit.source_id.strip_prefix("arxiv:") {
            bare.to_string()
        } else if hit.source_type == "arxiv" && !hit.source_id.starts_with("s2:") {
            hit.source_id.clone()
        } else {
            continue;
        };
        let paper_id = format!("arxiv:{arxiv_id}");
        let pool_clone = Arc::clone(pool_arc);
        let store_clone = Arc::clone(store_arc);
        let embedder_clone: Arc<dyn base::EmbeddingService> = Arc::clone(embedder_arc);
        let gateway_clone = Arc::clone(gateway);
        let arxiv_config = ctx.arxiv_client.config().clone();

        tracing::info!(
            target: "ttd_perf",
            arxiv_id = %arxiv_id,
            "ttd_perf: enqueueing background full-text promotion"
        );

        promotion_handles.push(tokio::spawn(async move {
            use search::{Acquire, ArxivClient, Endpoint, LitChunkConfig};

            let flight_key = format!("ar5iv:{arxiv_id}");

            if !gateway_clone.begin_flight(&flight_key) {
                return;
            }

            let already_indexed = search::has_fulltext(pool_clone.as_ref(), &paper_id).await.unwrap_or(false);
            if already_indexed {
                gateway_clone.end_flight(&flight_key);
                return;
            }

            if gateway_clone.fulltext_given_up(&paper_id) {
                gateway_clone.end_flight(&flight_key);
                return;
            }

            if gateway_clone.acquire(Endpoint::Ar5ivFetch).await == Acquire::BudgetExhausted {
                gateway_clone.end_flight(&flight_key);
                tracing::warn!(
                    arxiv_id = %arxiv_id,
                    "ttd_perf: ar5iv budget exhausted in background promotion"
                );
                set_wanted_status(&pool_clone, &paper_id, "failed").await;
                return;
            }

            if let Err(e) =
                search::set_fulltext_status(pool_clone.as_ref(), &paper_id, "pending").await
            {
                tracing::warn!(
                    arxiv_id = %arxiv_id,
                    error = %e,
                    "ttd_perf: set_fulltext_status(pending) failed — status may drift from chunk state"
                );
            }

            let client = match ArxivClient::new(arxiv_config) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(
                        arxiv_id = %arxiv_id,
                        error = %e,
                        "ttd_perf: background promotion: arxiv client build failed"
                    );
                    if let Err(se) = search::set_fulltext_status(
                        pool_clone.as_ref(),
                        &paper_id,
                        "failed",
                    )
                    .await
                    {
                        tracing::warn!(
                            arxiv_id = %arxiv_id,
                            error = %se,
                            "ttd_perf: set_fulltext_status(failed) failed — paper may be stuck pending"
                        );
                    }
                    gateway_clone.end_flight(&flight_key);
                    return;
                }
            };

            let row: Option<(String, Option<String>)> = sqlx::query_as(
                "SELECT title, abstract FROM papers WHERE paper_id = ? LIMIT 1",
            )
            .bind(&paper_id)
            .fetch_optional(pool_clone.as_ref())
            .await
            .ok()
            .flatten();

            let (title, abstract_text) = match row {
                Some((t, a)) => (t, a.unwrap_or_default()),
                None => (arxiv_id.clone(), String::new()),
            };

            let meta = search::ArxivResult {
                arxiv_id: arxiv_id.clone(),
                title,
                abstract_text,
                authors: vec![],
                published: String::new(),
            };

            let chunk_cfg = LitChunkConfig::default();

            if let Err(e) = search::promote_arxiv_fulltext(
                pool_clone.as_ref(),
                store_clone.as_ref(),
                embedder_clone.as_ref(),
                &client,
                &meta,
                &chunk_cfg,
            )
            .await
            {
                tracing::warn!(
                    arxiv_id = %arxiv_id,
                    error = %e,
                    "ttd_perf: background promotion failed"
                );
            }
            note_fulltext_try(&pool_clone, &gateway_clone, &paper_id).await;

            gateway_clone.end_flight(&flight_key);

            tracing::info!(
                target: "ttd_perf",
                arxiv_id = %arxiv_id,
                "ttd_perf: background full-text promotion complete"
            );
        }));
    }

    promotion_handles
}

/// One paper as a live service returned it.
enum Fetched {
    Arxiv(search::ArxivResult),
    S2(search::S2PaperFull),
}

/// The corpus id of a Semantic Scholar paper: its arXiv id when it has one.
fn s2_paper_id(p: &search::S2PaperFull) -> String {
    match &p.arxiv_id {
        Some(id) => format!("arxiv:{id}"),
        None => format!("s2:{}", p.s2_id),
    }
}

impl Fetched {
    fn id(&self) -> String {
        match self {
            Fetched::Arxiv(p) => format!("arxiv:{}", p.arxiv_id),
            Fetched::S2(p) => s2_paper_id(p),
        }
    }

    fn has_abstract(&self) -> bool {
        let text = match self {
            Fetched::Arxiv(p) => Some(&p.abstract_text),
            Fetched::S2(p) => p.abstract_text.as_ref(),
        };
        text.is_some_and(|t| !t.trim().is_empty())
    }

    /// Save the paper and embed its abstract.
    async fn save(&self, ctx: &LitContext) -> base::AlzinaResult<()> {
        let (pool, store) = (ctx.lit_pool.as_ref(), ctx.lit_store.as_ref());
        let embedder = ctx.embedder.as_ref();
        match self {
            Fetched::Arxiv(p) => search::persist_arxiv_abstract(pool, store, embedder, p).await,
            Fetched::S2(p) => match &p.arxiv_id {
                Some(id) => {
                    let meta = search::ArxivResult {
                        arxiv_id: id.clone(),
                        title: p.title.clone(),
                        abstract_text: p.abstract_text.clone().unwrap_or_default(),
                        authors: p.authors.clone(),
                        published: p
                            .year
                            .map(|y| format!("{y}-01-01T00:00:00Z"))
                            .unwrap_or_default(),
                    };
                    search::persist_arxiv_abstract(pool, store, embedder, &meta).await
                }
                None => search::persist_s2_abstract(pool, store, embedder, p).await,
            },
        }
    }
}

/// Papers saved at the same time. Each one waits for an embedding call.
const SAVES_AT_ONCE: usize = 8;
/// No save starts later than this after the first. With [`LIVE_LIMIT`] it
/// leaves a gap search 45 of its 180 seconds for everything else.
const SAVE_LIMIT: std::time::Duration = std::time::Duration::from_secs(45);

/// Save every paper the live services returned with an abstract, not only the
/// ones a lane puts forward. The local search that follows then ranks them all
/// by similarity to the question. Papers a lane puts forward are saved even
/// without an abstract, so that the panel can name them.
///
/// Both lanes are saved here, best first, so one paper is not saved twice.
async fn save_fetched(
    ctx: &LitContext,
    arxiv: Vec<Fetched>,
    s2: Vec<Fetched>,
    top_k: usize,
    limit: std::time::Duration,
) {
    let started = std::time::Instant::now();
    let ranked = |papers: Vec<Fetched>| papers.into_iter().enumerate();
    let mut papers: Vec<(usize, Fetched)> = ranked(arxiv).chain(ranked(s2)).collect();
    papers.sort_by_key(|(rank, _)| *rank);
    let mut seen = std::collections::HashSet::new();
    papers.retain(|(rank, p)| (*rank < top_k || p.has_abstract()) && seen.insert(p.id()));
    if papers.is_empty() {
        return;
    }

    let n_papers = papers.len();
    let (mut n_saved, mut n_known, mut n_late) = (0usize, 0usize, 0usize);
    let mut saves = tokio::task::JoinSet::new();
    let mut count = |saved: Result<bool, tokio::task::JoinError>| {
        n_saved += usize::from(matches!(saved, Ok(true)));
    };
    for (_, paper) in papers {
        let id = paper.id();
        match search::paper_is_ingested(ctx.lit_pool.as_ref(), &id).await {
            Ok(true) => {
                n_known += 1;
                ctx.gateway.record_save(&id, true);
                continue;
            }
            Ok(false) => {}
            Err(e) => tracing::warn!(
                paper_id = %id,
                error = %e,
                "synthesize: paper_is_ingested probe failed (DB fault, NOT a confirmed miss); proceeding to re-ingest"
            ),
        }
        // Lost until a save succeeds, in this search or a later one.
        ctx.gateway.record_save(&id, false);
        if saves.len() >= SAVES_AT_ONCE
            && let Some(saved) = saves.join_next().await
        {
            count(saved);
        }
        if started.elapsed() > limit {
            n_late += 1;
            continue;
        }
        let ctx = ctx.clone();
        saves.spawn(async move {
            let saved = paper.save(&ctx).await;
            if let Err(e) = &saved {
                tracing::warn!(paper_id = %id, error = %e, "synthesize: saving a paper failed; skipping");
            }
            ctx.gateway.record_save(&id, saved.is_ok());
            saved.is_ok()
        });
    }
    while let Some(saved) = saves.join_next().await {
        count(saved);
    }
    if n_late > 0 {
        tracing::warn!(n_late, n_papers, "synthesize: out of time to save every fetched paper");
    }
    tracing::info!(
        target: "ttd_perf",
        n_papers,
        n_saved,
        n_known,
        n_late,
        duration_ms = started.elapsed().as_millis() as u64,
        "ttd_perf: fetched papers saved (abstract only, skip-if-ingested)"
    );
}

/// How long one search may wait for arXiv and Semantic Scholar together. What
/// has arrived by then is used, and the local search runs whatever happened.
///
/// In three logged runs every arXiv search that got an answer had it within 68
/// seconds, queue included. A gap search is abandoned after 180 seconds with
/// nothing to show, so this leaves half of that for saving papers and for the
/// local search.
pub const LIVE_LIMIT: std::time::Duration = std::time::Duration::from_secs(90);

/// Fewer distinct arXiv papers than this, and the lane searches again with
/// looser queries.
const ARXIV_ENOUGH: usize = 5;
/// Papers to ask for in one live search. A call costs the same for 10 or 30,
/// every paper fetched is saved, and Stage 0 asks for as many.
const LIVE_RESULTS: usize = 30;

/// What a live lane lost.
#[derive(Debug, PartialEq)]
enum LaneLoss {
    /// Searches failed. Holds the first error as it came.
    Failed(String),
    /// Every one of this many queries was answered, and none matched a paper.
    NoMatch(usize),
}

/// What a live lane says about its losses, or `None` when they are few.
///
/// One query with no match is an ordinary answer. Several queries that all
/// match nothing mean the service or the queries are at fault. When half or
/// more were answered, the count at the end of the run is enough: see
/// [`lost_searches`].
fn live_lane_loss(n_queries: usize, n_papers: usize, errors: &[String]) -> Option<LaneLoss> {
    match errors {
        [] if n_papers == 0 && n_queries > 1 => Some(LaneLoss::NoMatch(n_queries)),
        [first, ..] if errors.len() * 2 > n_queries => Some(LaneLoss::Failed(first.clone())),
        _ => None,
    }
}

/// How a loss of the first search begins, for one live service.
fn search_failed(service: &str) -> String {
    format!("the {service} search failed")
}

/// The searches that one service left unanswered over the whole run.
#[derive(Debug, PartialEq)]
struct LostSearches {
    service: &'static str,
    /// More than half got no answer. The review was then built mostly without
    /// that service, and a reader should know before trusting what it says is
    /// missing from the literature. Fewer losses are a note, because other
    /// searches and the local corpus overlap them.
    mostly: bool,
    text: String,
}

/// One entry for each service that left a search unanswered, and one for papers
/// that were found but not saved: a paper that is not saved cannot be read.
fn lost_searches(gateway: &search::LitGateway) -> Vec<LostSearches> {
    let saves = gateway.save_tally();
    let unsaved = (saves.lost > 0).then(|| LostSearches {
        service: "store",
        mostly: saves.lost * 2 > saves.asked,
        text: format!(
            "{} of {} papers that the searches found could not be saved",
            saves.lost, saves.asked
        ),
    });
    [("arXiv", search::Endpoint::ArxivSearch), ("Semantic Scholar", search::Endpoint::S2)]
        .into_iter()
        .map(|(service, endpoint)| (service, gateway.search_tally(endpoint)))
        .filter(|(_, tally)| tally.lost > 0)
        .map(|(service, tally)| LostSearches {
            service,
            mostly: tally.lost * 2 > tally.asked,
            text: format!(
                "{} of {} {service} look-ups got no answer (refused, failed, too slow or over \
                 the run's limit)",
                tally.lost, tally.asked
            ),
        })
        .chain(unsaved)
        .collect()
}

/// Add the counts of lost searches to the `losses` of the first search. The
/// first search and the count can tell of the same outage, so a service that is
/// already among the losses gets its count there and no second entry. Returns
/// the counts that are only notes.
fn add_lost_searches(losses: &mut Vec<String>, counts: Vec<LostSearches>) -> Vec<String> {
    let mut notes = Vec::new();
    for LostSearches { service, mostly, text } in counts {
        if let Some(told) = losses.iter_mut().find(|l| l.starts_with(&search_failed(service))) {
            told.push_str(&format!(", and in the whole run {text}"));
        } else if mostly {
            losses.push(text);
        } else {
            notes.push(text);
        }
    }
    notes
}

/// arxiv lane — returns arXiv's own first `top_k` hits in arXiv's order, and
/// every paper it fetched. Full-text promotion fires later on top-k hits.
async fn run_arxiv_lane_for_synthesize(
    queries: &[String],
    top_k: usize,
    deadline: tokio::time::Instant,
    client: &search::ArxivClient,
    gateway: &Arc<search::LitGateway>,
) -> (Vec<search::ArxivHit>, Vec<Fetched>, Option<LaneLoss>) {
    use search::Endpoint;

    // Live probes 2026-07-02/03: this call was single-shot — one transport
    // blip degraded the arXiv lane for the whole run, twice in a row. Route
    // it through the gateway's clawd-parity backoff. Each ATTEMPT waits for a
    // paced slot (1 req/3s courtesy rate), so retrying can never exceed the
    // API rate. Only the first attempt spends budget.
    let search_start = std::time::Instant::now();
    let limit = top_k.max(LIVE_RESULTS);
    let ask = |expression: String| async move {
        gateway
            .arxiv_searches
            .get_or_fetch(&expression, limit, || {
                gateway.call(Endpoint::ArxivSearch, || async {
                    client
                        .search_up_to(&expression, limit)
                        .await
                        .map_err(|e| e.into_retry_advice())
                })
            })
            .await
    };
    let by_id = |p: &search::ArxivResult| p.arxiv_id.clone();
    let forms: Vec<_> = queries
        .iter()
        .filter_map(|q| search::ArxivQuery::from_text(q).map(|form| (q.as_str(), form)))
        .collect();

    let mut errors: Vec<String> = Vec::new();
    let mut strict = Vec::new();
    // One call for each query. Two in one call share its 30 places, and the
    // service gives them to whichever has more to say.
    for (query, form) in &forms {
        match search::in_time(deadline, ask(form.strict.clone())).await {
            Ok(papers) => strict.push(papers),
            Err(e) => {
                tracing::warn!(query = %query, error = %e, "arXiv search lost");
                errors.push(e);
            }
        }
    }
    let mut arxiv_results = search::merge_ranked(strict, by_id);
    // Too few papers match every term: accept any term, ranked below them. A
    // failure is not a lack of matches, so it does not set this off.
    if errors.is_empty() && arxiv_results.len() < ARXIV_ENOUGH.min(top_k) {
        let mut broad = Vec::new();
        for (query, form) in &forms {
            let Some(any_term) = form.broad.clone() else { continue };
            match search::in_time(deadline, ask(any_term)).await {
                Ok(papers) => broad.push(papers),
                Err(e) => {
                    tracing::warn!(query = %query, error = %e, "arXiv any-term search lost");
                    errors.push(e);
                }
            }
        }
        arxiv_results.extend(search::merge_ranked(broad, by_id));
        arxiv_results = search::merge_ranked(vec![arxiv_results], by_id);
    }
    for i in 0..queries.len() {
        gateway.record_search(Endpoint::ArxivSearch, i >= errors.len());
    }
    let notice = live_lane_loss(queries.len(), arxiv_results.len(), &errors);
    tracing::info!(
        target: "ttd_perf",
        n_results = arxiv_results.len(),
        duration_ms = search_start.elapsed().as_millis() as u64,
        "ttd_perf: arxiv API search"
    );

    let hits = arxiv_results
        .iter()
        .take(top_k)
        .enumerate()
        .map(|(i, r)| search::ArxivHit {
            arxiv_id: format!("arxiv:{}", r.arxiv_id),
            title: r.title.clone(),
            section: "Abstract".to_string(),
            content_preview: base::truncate_for_preview(&r.abstract_text),
            content: r.abstract_text.clone(),
            relevance: 1.0 / (i + 1) as f32,
        })
        .collect();

    (hits, arxiv_results.into_iter().map(Fetched::Arxiv).collect(), notice)
}

/// S2 lane — abstract-first, skip-if-ingested, canonical keying.
async fn run_s2_lane_for_synthesize(
    queries: &[String],
    top_k: usize,
    deadline: tokio::time::Instant,
    s2_client: &search::S2Client,
    gateway: &Arc<search::LitGateway>,
) -> (Vec<search::S2Hit>, Vec<Fetched>, Option<LaneLoss>) {
    // No key means no live traffic. Do not spend paced slots to learn that.
    if !s2_client.is_enabled() {
        return (vec![], vec![], None);
    }

    // Stage 0 asks for as many, so the two share answers.
    let limit = top_k.max(LIVE_RESULTS);
    let mut errors: Vec<String> = Vec::new();
    let mut answers = Vec::new();
    for query in queries {
        let answer = gateway.s2_searches.get_or_fetch(query, limit, || {
            gateway.call(search::Endpoint::S2, || async {
                s2_client.search_papers(query, limit).await.map_err(|e| e.into_retry_advice())
            })
        });
        let answer = search::in_time(deadline, answer).await;
        gateway.record_search(search::Endpoint::S2, answer.is_ok());
        match answer {
            Ok(papers) => answers.push(papers),
            Err(e) => {
                tracing::warn!(query = %query, error = %e, "Semantic Scholar search lost");
                errors.push(e);
            }
        }
    }
    let papers = search::merge_ranked(answers, |p| p.s2_id.clone());
    let notice = live_lane_loss(queries.len(), papers.len(), &errors);

    let hits = papers
        .iter()
        .take(top_k)
        .enumerate()
        .map(|(i, p)| {
            let body = p.abstract_text.clone().unwrap_or_default();
            search::S2Hit {
                paper_id: s2_paper_id(p),
                title: p.title.clone(),
                content_preview: base::truncate_for_preview(&body),
                content: body,
                relevance: 1.0 / (i + 1) as f32,
            }
        })
        .collect();

    (hits, papers.into_iter().map(Fetched::S2).collect(), notice)
}

// ── Citation metadata ──────────────────────────────────────────────────────

/// Resolve `source_id → (authors, year, title, url)` from `papers`.
async fn fetch_paper_meta(
    pool: &sqlx::SqlitePool,
    source_ids: &[String],
) -> std::collections::BTreeMap<String, PaperMeta> {
    let mut map = std::collections::BTreeMap::new();
    if source_ids.is_empty() {
        return map;
    }
    let placeholders = std::iter::repeat("?")
        .take(source_ids.len())
        .collect::<Vec<_>>()
        .join(",");
    let sql = format!(
        "SELECT paper_id, title, year, authors, url FROM papers WHERE paper_id IN ({placeholders})"
    );
    let mut q = sqlx::query_as::<_, (String, Option<String>, Option<i64>, String, Option<String>)>(
        &sql,
    );
    for sid in source_ids {
        q = q.bind(sid);
    }
    match q.fetch_all(pool).await {
        Ok(rows) => {
            for (paper_id, title, year, authors_json, url) in rows {
                let authors: Vec<String> = serde_json::from_str(&authors_json).unwrap_or_default();
                // The stored text decides: the label can say "indexed" for an abstract.
                let full_text = search::has_fulltext(pool, &paper_id)
                    .await
                    .inspect_err(|e| {
                        tracing::warn!(paper_id = %paper_id, error = %e, "full text check failed");
                    })
                    .ok();
                map.insert(paper_id, PaperMeta { authors, year, title, url, full_text });
            }
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "fetch_paper_meta: papers query failed; citations fall back to raw ids"
            );
        }
    }
    map
}

/// What to publish in place of each private name of a file added from disk:
/// `(private text, public text)`, longest first, so that no name is replaced
/// inside a longer one.
///
/// A stored id holds the path below the folder that was added, such as
/// `local:Client/2026/plan.pdf`, and the link is the whole path. Only the file
/// name goes out. Files that share a name are numbered. A model may also write
/// the path without `local:`, or cite (`named`) an id that is not in the store.
async fn public_local_ids(
    pool: &sqlx::SqlitePool,
    named: Vec<String>,
) -> anyhow::Result<Vec<(String, String)>> {
    let stored: Vec<(String, String)> =
        sqlx::query_as("SELECT paper_id, url FROM papers WHERE source = 'local' ORDER BY paper_id")
            .fetch_all(pool)
            .await?;
    let known: std::collections::BTreeSet<String> = stored.iter().map(|(id, _)| id.clone()).collect();
    let unknown = named.into_iter().filter(|id| id.starts_with("local:") && !known.contains(id));
    let mut files = stored.clone();
    files.extend(unknown.map(|id| (id, String::new())));

    let in_folder = |text: &str| text.contains(['/', '\\']);
    let mut used: std::collections::BTreeSet<String> =
        files.iter().filter(|(id, _)| !in_folder(id)).map(|(id, _)| id.clone()).collect();
    let mut names: std::collections::BTreeMap<String, String> = Default::default();
    for (id, url) in files {
        let mut public = id.clone();
        if in_folder(&id) && !names.contains_key(&id) {
            let name = id.rsplit(['/', '\\']).next().unwrap_or_default();
            public = (1..)
                .map(|n| if n == 1 { format!("local:{name}") } else { format!("local:{name} ({n})") })
                .find(|candidate| !used.contains(candidate))
                .expect("numbers do not run out");
            used.insert(public.clone());
            let bare = public.trim_start_matches("local:").to_string();
            names.insert(id.trim_start_matches("local:").to_string(), bare);
            names.insert(id, public.clone());
        }
        if in_folder(&url) {
            names.insert(url, public.trim_start_matches("local:").to_string());
        }
    }
    let mut names: Vec<(String, String)> = names.into_iter().collect();
    names.sort_by_key(|(private, _)| std::cmp::Reverse(private.len()));
    Ok(names)
}

fn replace_ids(text: &str, ids: &[(String, String)]) -> String {
    ids.iter().fold(text.to_string(), |text, (stored, public)| text.replace(stored, public))
}

/// The same for the sentences that the prose check quotes.
fn with_public_text(mut check: ProseCheck, ids: &[(String, String)]) -> ProseCheck {
    let changed = check.changes.iter_mut().flat_map(|c| [&mut c.before, &mut c.after, &mut c.why]);
    for text in check.doubtful.iter_mut().chain(changed) {
        *text = replace_ids(text, ids);
    }
    check
}

/// `ids` as the review may publish them.
fn public_names(ids: &[String], public: &[(String, String)]) -> Vec<String> {
    ids.iter().map(|id| replace_ids(id, public)).collect()
}

/// `synthesis` with every stored id, in any of its texts, replaced.
fn with_public_ids(
    synthesis: &SynthesisArtifact,
    ids: &[(String, String)],
) -> anyhow::Result<SynthesisArtifact> {
    fn walk(value: &mut serde_json::Value, ids: &[(String, String)]) {
        match value {
            serde_json::Value::String(text) => *text = replace_ids(text, ids),
            serde_json::Value::Array(items) => items.iter_mut().for_each(|v| walk(v, ids)),
            serde_json::Value::Object(fields) => fields.values_mut().for_each(|v| walk(v, ids)),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(synthesis)?;
    walk(&mut value, ids);
    Ok(serde_json::from_value(value)?)
}

// ── Orchestration ──────────────────────────────────────────────────────────

/// Run one literature review end to end: Stage-0 exploration → three-lane fusion
/// → topicality gate → `build_panel` → TTD engine → cited synthesis.
///
/// Never panics on a missing service: a degraded lane folds a notice and the run
/// continues on whatever sources it has. An empty panel returns a loud degraded
/// [`ReviewResult`], never an empty success.
pub async fn run_review(
    question: &str,
    opts: &ReviewOptions,
    ctx: &LitContext,
) -> anyhow::Result<ReviewResult> {
    let trimmed = question.trim().to_string();
    if trimmed.is_empty() {
        anyhow::bail!("question must not be empty");
    }

    let run_id = uuid::Uuid::new_v4().to_string();
    let question_id = uuid::Uuid::new_v4().to_string();
    let top_k = opts.top_k.clamp(1, TOP_K_HARD_CAP);
    let profile = opts.profile;
    let model = opts.model.as_str();

    let executor = Arc::clone(&ctx.executor);

    tracing::info!(
        run_id = %run_id,
        question_preview = %&trimmed[..trimmed.len().min(80)],
        top_k = top_k,
        profile = ?profile,
        s2_enabled = ctx.s2_enabled(),
        "synthesize: starting three-lane fusion + TTD run"
    );

    let handler_start = std::time::Instant::now();

    // Scope → policy. corpus-only scopes the live arxiv/S2 lanes out everywhere
    // (initial fusion + stage-1 graph gaps) and skips Stage-0 exploration, which
    // is S2-driven. The internal kNN lane (which surfaces source_type="local")
    // runs under both policies, so local docs are still retrieved.
    let live_policy = match opts.scope {
        Scope::CorpusOnly => RetrievalPolicy::LocalOnly,
        Scope::CorpusPlusWeb => RetrievalPolicy::Live,
    };

    // Two ways to build the initial panel:
    //  - seed-papers mode: build directly from user-supplied papers, skipping
    //    Stage-0, the three-lane fusion, and the topicality gate.
    //  - default: Stage-0 exploration → three-lane fusion → topicality gate.
    // Both yield `(fused_hits, fusion_notice, topicality_notice, seed_notice)`
    // with non-empty `fused_hits` (each path returns a degraded result early on
    // an empty panel). Stage-1/2 gap-fill runs identically afterwards.
    let mut gate_failure: Option<String> = None;
    let (fused_hits, fusion_notice, topicality_notice, seed_notice) = if !opts.seed_papers.is_empty()
    {
        let (seed_hits, failures) = crate::seed::resolve_seeds(&opts.seed_papers, ctx).await;
        for f in &failures {
            tracing::warn!(run_id = %run_id, seed_failure = %f, "synthesize: seed paper unresolved");
        }
        let seed_note = if failures.is_empty() {
            None
        } else {
            Some(format!(
                "{} of the {} seed papers could not be found, and the log says which",
                failures.len(),
                opts.seed_papers.len(),
            ))
        };

        if seed_hits.is_empty() {
            let detail = seed_note
                .as_ref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default();
            let notice =
                format!("⚠ Synthesis degraded: no seed papers resolved{detail}. No panel built.");
            tracing::warn!(run_id = %run_id, "synthesize: no seed papers resolved — degraded");
            return Ok(ReviewResult {
                synthesis_yaml: String::new(),
                review_markdown: String::new(),
                graph_markdown: String::new(),
                run_id,
                papers_collected: Some(0),
                quoted_citations: (0, 0),
                narrative: String::new(),
                degraded: true,
                notice,
            });
        }

        tracing::info!(
            run_id = %run_id,
            n_seeds = seed_hits.len(),
            "synthesize: seed-papers mode — Stage-0, fusion, and topicality gate skipped"
        );

        // Seed papers ground on full text too: promote ar5iv/PDF and await
        // before build_panel, mirroring the fusion path. Skipped under
        // corpus-only (no web fetches), where seeds stay abstract-only.
        if opts.scope == Scope::CorpusPlusWeb {
            let handles = spawn_fulltext_promotion(ctx, &seed_hits);
            await_promotions(handles, &run_id).await;
        }

        (seed_hits, Vec::new(), None, seed_note)
    } else {
        // Stage 0: citation-graph exploration (S2-driven). Skipped under
        // corpus-only (no web), and a cheap no-op when S2 is disabled (enrich
        // returns empty). Its short queries also drive the first live search.
        let mut live_queries = vec![trimmed.clone()];
        let mut losses = Vec::new();
        if opts.scope == Scope::CorpusPlusWeb {
            let stage0_start = std::time::Instant::now();
            let explore_cfg = search::ExploreConfig::from_env();
            live_queries = match decompose_seed_queries(&executor, &trimmed, model).await {
                Ok(queries) => queries,
                Err(e) => return Ok(refused_before_review(run_id, &e)),
            };
            if live_queries == [trimmed.clone()] {
                losses.push(
                    "the question was not split into short queries, so live search used it whole"
                        .to_string(),
                );
            }
            let stats = search::explore_from_queries(
                &trimmed,
                &live_queries,
                &explore_cfg,
                ctx.s2_client.as_ref(),
                &ctx.gateway,
                ctx.lit_pool.as_ref(),
                ctx.lit_store.as_ref(),
                ctx.embedder.as_ref(),
            )
            .await;
            tracing::info!(
                target: "ttd_perf",
                run_id = %run_id,
                papers_discovered = stats.papers_discovered,
                abstracts_indexed = stats.abstracts_indexed,
                s2_calls = stats.s2_calls,
                cache_hits = stats.s2_cache_hits,
                budget_exhausted = stats.budget_exhausted,
                seeds = ?stats.seeds,
                seeds_without_references = stats.seeds_without_references,
                duration_ms = stage0_start.elapsed().as_millis() as u64,
                "ttd_perf: stage-0 smart_explore"
            );
            for note in &stats.notes {
                tracing::warn!(run_id = %run_id, note = %note, "stage-0 exploration lost ground");
            }
        } else {
            tracing::info!(run_id = %run_id, "scope=corpus-only — skipping Stage-0 web exploration");
        }

        // Call site 1: initial-panel fusion (policy set by scope).
        let (fused_hits, fusion_losses, promotion_handles) =
            run_fusion_with_live_queries(ctx, &trimmed, &live_queries, top_k, live_policy).await;
        losses.extend(fusion_losses);
        let fusion_notice = losses;
        tracing::info!(
            target: "ttd_perf",
            run_id = %run_id,
            n_fused = fused_hits.len(),
            duration_ms = handler_start.elapsed().as_millis() as u64,
            "ttd_perf: initial panel fusion"
        );

        if fused_hits.is_empty() {
            let notice =
                if fusion_notice.is_empty() { "the first search found no papers".into() } else { fusion_notice.join("; ") };
            let notice_msg = format!(
                "⚠ Synthesis degraded: {notice}. No panel built — returning empty synthesis."
            );
            tracing::warn!(run_id = %run_id, reason = %notice, "synthesize: empty panel — degraded");
            return Ok(ReviewResult {
                synthesis_yaml: String::new(),
                review_markdown: String::new(),
                graph_markdown: String::new(),
                run_id,
                papers_collected: Some(0),
                quoted_citations: (0, 0),
                narrative: String::new(),
                degraded: true,
                notice: notice_msg,
            });
        }

        // Await initial-panel full-text promotion (bounded) BEFORE build_panel.
        await_promotions(promotion_handles, &run_id).await;

        // Lever A: topicality gate (LLM, binary drop).
        let (fused_hits, gate_notice) = if topicality_enabled() {
            match topicality_gate(&executor, &trimmed, fused_hits, model, ctx.lit_pool.as_ref())
                .await {
                Ok(screened) => screened,
                Err(e) => return Ok(refused_before_review(run_id, &e)),
            }
        } else {
            (fused_hits, None)
        };

        // A gate that failed is a loss. What a working one did is a note.
        let topicality_notice = match gate_notice {
            Some(GateNotice::Failed(raw)) => {
                gate_failure = Some(lost(
                    "the check for off-topic papers did not work",
                    &raw,
                    "with all sources kept",
                ));
                None
            }
            Some(GateNotice::Screened(notice)) => Some(notice),
            None => None,
        };
        (fused_hits, fusion_notice, topicality_notice, None)
    };

    let build_panel_start = std::time::Instant::now();
    let panel = match orchestration::adapter::build_panel(fused_hits, ctx.lit_pool.as_ref())
        .await
    {
        Ok(p) => p,
        Err(e) => {
            let notice =
                format!("⚠ Synthesis degraded: build_panel failed: {e}. Cannot ground synthesis.");
            tracing::warn!(run_id = %run_id, error = %e, "synthesize: build_panel failed");
            return Ok(ReviewResult {
                synthesis_yaml: String::new(),
                review_markdown: String::new(),
                graph_markdown: String::new(),
                run_id,
                papers_collected: Some(0),
                quoted_citations: (0, 0),
                narrative: String::new(),
                degraded: true,
                notice,
            });
        }
    };

    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        n_experts = panel.len(),
        duration_ms = build_panel_start.elapsed().as_millis() as u64,
        "ttd_perf: build_panel"
    );

    if panel.is_empty() {
        let notice =
            "⚠ Synthesis degraded: panel built but empty — no grounded synthesis possible."
                .to_string();
        tracing::warn!(run_id = %run_id, "synthesize: panel empty after build_panel");
        return Ok(ReviewResult {
            synthesis_yaml: String::new(),
            review_markdown: String::new(),
            graph_markdown: String::new(),
            run_id,
            papers_collected: Some(0),
            quoted_citations: (0, 0),
            narrative: String::new(),
            degraded: true,
            notice,
        });
    }

    // B3: persist the run's identity + options in `synthesis_runs` so a killed
    // run can be resumed. Failure is loud but never kills the run.
    let checkpoint_store = Arc::new(SqliteCheckpointStore::new((*ctx.lit_pool).clone()));
    let panel_source_ids: Vec<String> = panel
        .iter()
        .map(|e| e.expert_id.as_str().to_string())
        .collect();
    let record = build_run_record(
        &run_id,
        &trimmed,
        &question_id,
        opts,
        top_k,
        &panel_source_ids,
        orchestration::ttd::artifact::code_version(),
        chrono::Utc::now().to_rfc3339(),
    );
    if let Err(e) = checkpoint_store.record_run_start(&record).await {
        tracing::warn!(
            run_id = %run_id,
            error = %e,
            "synthesize: record_run_start failed — run continues without resume metadata"
        );
    }

    let pre_notices = PreNotices {
        fusion: fusion_notice,
        gate_failure,
        topicality: topicality_notice,
        seed: seed_notice,
        resumed: None,
        version: None,
        ..PreNotices::default()
    };
    store_notices(&checkpoint_store, &run_id, &pre_notices, &ctx.gateway).await;

    run_engine_and_finish(
        ctx,
        &trimmed,
        opts,
        run_id,
        &question_id,
        panel,
        ResumeState::default(),
        pre_notices,
        handler_start,
    )
    .await
}

/// Pre-engine degradation notices carried into [`run_engine_and_finish`].
///
/// One field per notice kind because the final composition gives each kind its
/// own prefix and drop rule (fusion is dropped entirely when the engine itself
/// fails) — a flat list cannot reproduce the exact strings. Fresh runs fill
/// these from the retrieval path; [`resume_review`] passes
/// `PreNotices::default()` (the retrieval path is skipped on resume).
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct PreNotices {
    /// What the first search lost, one entry each.
    fusion: Vec<String>,
    /// The topicality gate failed, so nothing was screened out.
    gate_failure: Option<String>,
    /// Topicality-gate outcome worth surfacing.
    topicality: Option<String>,
    /// Seed-paper resolution failures.
    seed: Option<String>,
    /// What a resumed run must say about its restart.
    resumed: Option<String>,
    /// The checkpoints came from another version of the code.
    version: Option<String>,
    /// Searches so far, and how many got no answer. A resumed run counts on.
    #[serde(default)]
    arxiv_searches: search::SearchTally,
    #[serde(default)]
    s2_searches: search::SearchTally,
    #[serde(default)]
    saves: std::collections::HashMap<String, bool>,
}

/// Where the notices from before the engine are kept for a resume: beside the
/// stage checkpoints, under a name of their own.
const NOTICES_STAGE: &str = "notices";

/// Where the notices are kept with the counts as they stood after `stage`.
fn notices_after(stage: &str) -> String {
    format!("{NOTICES_STAGE}:{stage}")
}

/// Keep the notices of the first start, with the searches counted so far.
async fn store_notices(
    store: &SqliteCheckpointStore,
    run_id: &str,
    notices: &PreNotices,
    gateway: &search::LitGateway,
) {
    store_notices_as(NOTICES_STAGE, store, run_id, notices, gateway).await;
}

/// Keep the notices and the counts so far under `name`. A failure is logged and
/// does not stop the run: a later resume then says that they were not kept.
async fn store_notices_as(
    name: &str,
    store: &SqliteCheckpointStore,
    run_id: &str,
    notices: &PreNotices,
    gateway: &search::LitGateway,
) {
    let notices = PreNotices {
        arxiv_searches: gateway.search_tally(search::Endpoint::ArxivSearch),
        s2_searches: gateway.search_tally(search::Endpoint::S2),
        saves: gateway.saves(),
        ..notices.clone()
    };
    let saved = match serde_json::to_string(&notices) {
        Ok(json) => {
            let version = orchestration::ttd::artifact::code_version();
            let saved = store.save_stage(run_id, name, &json, &version).await;
            saved.map_err(|e| e.to_string())
        }
        Err(e) => Err(e.to_string()),
    };
    if let Err(e) = saved {
        tracing::warn!(run_id = %run_id, error = %e, "synthesize: start notices not saved");
    }
}

/// The notices of the first start, read back for a resume.
///
/// A run from before notices were stored has none. The files then say so,
/// because "no notice" would read as "no loss".
async fn stored_notices(store: &SqliteCheckpointStore, run_id: &str) -> PreNotices {
    let stored = load_stage_lenient(store, run_id, NOTICES_STAGE).await;
    stored.and_then(|cp| serde_json::from_str(&cp.payload).ok()).unwrap_or_else(|| PreNotices {
        resumed: Some(
            "this run was resumed, and any losses from its first search were not kept".to_string(),
        ),
        ..PreNotices::default()
    })
}

/// The notices and counts for a resume that goes on after the stages in
/// `resume`. They replace the counts of the new process.
///
/// Each finished stage has counts of its own. A stage that was cut off is done
/// again, with its searches, so what it had counted is left out.
async fn notices_to_resume(
    store: &SqliteCheckpointStore,
    run_id: &str,
    resume: &ResumeState,
) -> PreNotices {
    let stages = [
        ("graph", resume.graph.is_some()),
        ("synthesis", resume.synthesis.is_some()),
        ("narrative", resume.narrative.is_some()),
    ];
    let Some((stage, _)) = stages.into_iter().take_while(|(_, done)| *done).last() else {
        return stored_notices(store, run_id).await;
    };
    let stored = load_stage_lenient(store, run_id, &notices_after(stage)).await;
    if let Some(notices) = stored.and_then(|cp| serde_json::from_str(&cp.payload).ok()) {
        return notices;
    }
    // An earlier version saved no counts with a stage, or the write failed.
    let mut notices = stored_notices(store, run_id).await;
    notices.resumed.get_or_insert_with(|| {
        "this run was resumed, and any searches it lost after its first one were not all kept"
            .to_string()
    });
    notices
}

/// Saves the counts of the run with each stage, for a resume from that stage.
struct CheckpointsWithCounts {
    store: Arc<SqliteCheckpointStore>,
    notices: PreNotices,
    gateway: Arc<search::LitGateway>,
}

#[async_trait::async_trait]
impl CheckpointStore for CheckpointsWithCounts {
    /// The counts go first. If the run dies between the two writes, the stage
    /// is not there, and the resume does not look at them.
    async fn save_stage(
        &self,
        run_id: &str,
        stage: &str,
        payload: &str,
        code_version: &str,
    ) -> base::AlzinaResult<()> {
        let name = notices_after(stage);
        store_notices_as(&name, &self.store, run_id, &self.notices, &self.gateway).await;
        self.store.save_stage(run_id, stage, payload, code_version).await
    }
    async fn record_run_start(&self, run: &RunRecord) -> base::AlzinaResult<()> {
        self.store.record_run_start(run).await
    }
    async fn load_run(&self, run_id: &str) -> base::AlzinaResult<Option<RunRecord>> {
        self.store.load_run(run_id).await
    }
    async fn load_stage(
        &self,
        run_id: &str,
        stage: &str,
    ) -> base::AlzinaResult<Option<StageCheckpoint>> {
        self.store.load_stage(run_id, stage).await
    }
    async fn mark_run_status(&self, run_id: &str, status: &str) -> base::AlzinaResult<()> {
        self.store.mark_run_status(run_id, status).await
    }
    async fn delete_checkpoints(&self, run_id: &str) -> base::AlzinaResult<()> {
        self.store.delete_checkpoints(run_id).await
    }
    async fn list_resumable_runs(&self) -> base::AlzinaResult<Vec<RunRecord>> {
        self.store.list_resumable_runs().await
    }
}

/// Cap on engine degradation reasons shown verbatim in the notice; the rest
/// fold into "and N more" (a 5-trajectory stage can trip the same guard 5
/// times — the notice must stay readable).
const MAX_DEGRADATION_REASONS: usize = 3;

/// Fold engine-internal degradation reasons (C3: bibliography write failures,
/// resource-guard truncations) into the composed `(degraded, notice)` pair.
///
/// - Empty reasons: pass-through, nothing changes.
/// - Non-empty reasons ALWAYS flip `degraded` to true. When a notice already
///   leads, the reasons are appended with the house `"; "` separator (appended,
///   never replacing); otherwise they start a fresh
///   `"⚠ Synthesis degraded: ..."` notice.
/// - Exact-duplicate reasons are dropped (order preserved); at most
///   [`MAX_DEGRADATION_REASONS`] are shown, then `" (and N more)"`.
/// Fold a note-class notice (topicality gate, seed resolution) into the
/// composed `(degraded, notice)` pair. Notes inform but never degrade:
/// `degraded` passes through unchanged, so a note-only run still exits 0.
/// A note starts a fresh `"⚠ Synthesis note: ..."` line only when nothing
/// leads yet; otherwise it appends with the house `"; "` separator.
fn fold_note(degraded: bool, notice: String, note: Option<String>) -> (bool, String) {
    match note {
        Some(n) if notice.is_empty() => (degraded, format!("⚠ Synthesis note: {n}")),
        Some(n) => (degraded, format!("{notice}; {n}")),
        None => (degraded, notice),
    }
}

/// Note for the papers that were read but that no claim cites, with their ids.
fn uncovered_papers_note(ids: &[String]) -> Option<String> {
    (!ids.is_empty()).then(|| {
        format!("papers read but not cited by any claim: {} ({})", ids.len(), ids.join(", "))
    })
}

/// What the published review says about its own making.
fn review_header(
    question: &str,
    opts: &ReviewOptions,
    run_id: &str,
    top_k: usize,
    papers_collected: Option<usize>,
    degraded: bool,
    notice: &str,
) -> ReviewHeader {
    ReviewHeader {
        question: question.to_string(),
        run: RunInfo {
            id: run_id.to_string(),
            degraded,
            notice: notice.to_string(),
            losses: Vec::new(),
            notes: Vec::new(),
            espigue_version: env!("CARGO_PKG_VERSION").to_string(),
            papers_collected,
            prose_check: None,
            settings: RunSettings {
                profile: prompt_profile_str(opts.profile).to_string(),
                scope: scope_str(opts.scope).to_string(),
                top_k,
                seed_papers: opts.seed_papers.clone(),
                embedding_model: opts.embedding_model.clone(),
            },
        },
        models: Models {
            draft: opts.model.clone(),
            merge: opts.merger_model.clone().unwrap_or_else(|| opts.model.clone()),
        },
    }
}

/// One loss in our own words: what failed, the HTTP status if there was one, and
/// what that means for the review.
///
/// `raw` is the error as it came. It can hold a provider's reply, an account
/// name or a path, so only the log gets it.
fn lost(what: &str, raw: &str, so: &str) -> String {
    tracing::warn!(loss = what, raw, "synthesize: the review lost something");
    format!("{what}{}, {so}", orchestration::ttd::config::http_status(raw))
}

/// What the three searches lost, one entry each.
fn lane_losses(
    arxiv: Option<LaneLoss>,
    s2: Option<LaneLoss>,
    local: Option<String>,
) -> Vec<String> {
    let so = "so papers it would have found may be missing";
    let mut losses = Vec::new();
    for (service, loss) in [("arXiv", arxiv), ("Semantic Scholar", s2)] {
        losses.extend(loss.map(|loss| match loss {
            LaneLoss::Failed(raw) => lost(&search_failed(service), &raw, so),
            LaneLoss::NoMatch(n) => format!(
                "{service} found nothing for any of {n} queries, so papers on the question may \
                 be missing"
            ),
        }));
    }
    losses.extend(local.map(|raw| lost("the search of the local store failed", &raw, so)));
    losses
}

/// Longest cause in the notice of a failed run, in characters.
const MAX_REASON_CHARS: usize = 200;

/// The start of an error, on one line: up to a JSON or HTML body, or to
/// [`MAX_REASON_CHARS`]. Only for the notice of a failed run, which goes to the
/// person who started it. Nothing from it is published.
fn short_reason(reason: &str) -> String {
    let line = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    let body = line.find(['{', '<']).unwrap_or(line.len());
    let kept: String = line[..body].chars().take(MAX_REASON_CHARS).collect();
    let kept = kept.trim_end_matches([' ', ':']);
    if kept.len() == line.len() { line } else { format!("{kept} …") }
}

/// Every loss of a run once, in the order the notice gives them.
fn all_losses(
    fusion: &[String],
    engine: &[String],
    coverage: &Option<String>,
) -> Vec<String> {
    let mut losses: Vec<String> = Vec::new();
    for loss in fusion.iter().chain(engine).chain(coverage) {
        if !losses.contains(loss) {
            losses.push(loss.clone());
        }
    }
    losses
}

/// Note for cited ids that match no stored paper, or `None` when all match.
fn unknown_papers_note(ids: &[String]) -> Option<String> {
    (!ids.is_empty()).then(|| {
        format!(
            "these cited ids match no paper in the store, so the paper may be miscounted or \
             wrongly named: {}",
            ids.join(", ")
        )
    })
}

/// Characters of paper text that one gap search may add to a prompt.
///
/// A chunk holds at most 8,000 and a median body chunk 4,400, so the default
/// search, 10 chunks from fewer papers, nearly always fits whole. The limit is
/// there for a large `--top-k`.
const GAP_TEXT_BUDGET: usize = 60_000;

/// Turn the hits for one gap into prompt text: whole chunks, best first, passing
/// over any that no longer fits. A cut chunk can lose the very passage that
/// matched, and nothing in the prompt would show it. Also returns how many hits
/// were left out.
fn gap_contexts(hits: Vec<FusedHit>) -> (Vec<orchestration::ttd::stages::RetrievedContext>, usize) {
    let n_hits = hits.len();
    let mut left = GAP_TEXT_BUDGET;
    let contexts: Vec<_> = hits
        .into_iter()
        .filter(|h| {
            let n_chars = h.content.chars().count();
            let fits = n_chars <= left;
            if fits {
                left -= n_chars;
            }
            fits
        })
        .map(|h| orchestration::ttd::stages::RetrievedContext {
            source_id: h.source_id,
            content: h.content,
            section: h.section,
        })
        .collect();
    let n_left_out = n_hits - contexts.len();
    (contexts, n_left_out)
}

/// Tell the reader how much of the panel was read in full, when only part was.
/// A panel with no full text at all is a degradation and has its own notice.
fn partial_coverage_note(n_fulltext: usize, n_experts: usize) -> Option<String> {
    (n_fulltext > 0 && n_fulltext < n_experts).then(|| {
        format!(
            "the first search chose {n_experts} papers, and the run had the full text of {n_fulltext} \
             and only the abstract of {}",
            n_experts - n_fulltext
        )
    })
}

/// How many of the `cited` papers have no full text because the download failed,
/// was refused by the run's budget, or did not end in time. A paper that offers
/// no full text is not one of them.
async fn count_undownloaded(pool: &sqlx::SqlitePool, cited: &[String]) -> usize {
    let mut n = 0;
    for paper_id in cited {
        let status = fulltext_status(pool, paper_id).await;
        let wanted = matches!(status.as_deref(), Some("failed" | "pending"));
        // An earlier run may have the full text, and a later try have failed.
        n += usize::from(wanted && !search::has_fulltext(pool, paper_id).await.unwrap_or(false));
    }
    n
}

/// Tell the reader why the review had only the abstract of some cited papers.
/// The section on trust says how many abstracts; this says what went wrong.
/// Also returns whether it was more than half, which is a loss and no note.
fn undownloaded_note(n: usize, n_cited: usize) -> Option<(bool, String)> {
    (n > 0).then(|| {
        (
            n * 2 > n_cited,
            format!("the full text of {n} of the {n_cited} cited papers could not be downloaded or read"),
        )
    })
}

/// Tell the reader that the gap searches found more than the prompts could hold.
fn passages_left_out_note(n: usize) -> Option<String> {
    (n > 0).then(|| {
        format!("{n} passage(s) found by gap searches did not fit in a prompt and were not read")
    })
}

/// Tell the reader about papers that a local search cannot find by abstract.
fn unsearchable_abstracts_note(n: usize) -> Option<String> {
    (n > 0).then(|| {
        format!(
            "{n} paper(s) in this store cannot be found by their abstract until they are \
             fetched again, for example with --seed-papers"
        )
    })
}

/// Note for internal ids left in running prose, or `None` when there are none.
fn leftover_ids_note(ids: &[String]) -> Option<String> {
    (!ids.is_empty()).then(|| {
        match ids {
            [one] => format!("the label {one} in the text is internal and means nothing to a reader"),
            [rest @ .., last] => format!(
                "the labels {} and {last} in the text are internal and mean nothing to a reader",
                rest.join(", ")
            ),
            [] => String::new(),
        }
    })
}

fn fold_engine_degradations(
    degraded: bool,
    notice: String,
    degradations: &[String],
) -> (bool, String) {
    if degradations.is_empty() {
        return (degraded, notice);
    }
    let mut seen = std::collections::HashSet::new();
    let unique: Vec<&String> = degradations.iter().filter(|r| seen.insert(r.as_str())).collect();
    let mut folded = unique
        .iter()
        .take(MAX_DEGRADATION_REASONS)
        .map(|r| r.as_str())
        .collect::<Vec<_>>()
        .join("; ");
    if unique.len() > MAX_DEGRADATION_REASONS {
        folded.push_str(&format!(" (and {} more)", unique.len() - MAX_DEGRADATION_REASONS));
    }
    if degraded {
        (true, format!("{notice}; {folded}"))
    } else {
        (true, format!("⚠ Synthesis degraded: {folded}"))
    }
}

/// Shared tail of a review run: full-text coverage accounting → stage
/// retrievers → TTD engine → bibliography count → notice composition.
/// Extracted verbatim from [`run_review`] so [`resume_review`] re-enters the
/// engine identically; `resume` (B2) is the only lever that differs — fresh
/// runs pass `ResumeState::default()`.
///
/// `run_id` and `question_id` are used verbatim (never regenerated). `top_k`
/// is re-clamped here (idempotent for both callers: `run_review` clamps at
/// entry, resume restores the stored clamped value).
#[allow(clippy::too_many_arguments)]
async fn run_engine_and_finish(
    ctx: &LitContext,
    question: &str,
    opts: &ReviewOptions,
    run_id: String,
    question_id: &str,
    panel: Vec<orchestration::adapter::ExpertResponse>,
    resume: ResumeState,
    pre_notices: PreNotices,
    handler_start: std::time::Instant,
) -> anyhow::Result<ReviewResult> {
    let top_k = opts.top_k.clamp(1, TOP_K_HARD_CAP);
    let profile = opts.profile;
    let model = opts.model.as_str();
    let executor = Arc::clone(&ctx.executor);
    let live_policy = match opts.scope {
        Scope::CorpusOnly => RetrievalPolicy::LocalOnly,
        Scope::CorpusPlusWeb => RetrievalPolicy::Live,
    };
    let checkpoint_store = Arc::new(SqliteCheckpointStore::new((*ctx.lit_pool).clone()));
    let checkpoints_with_counts = Arc::new(CheckpointsWithCounts {
        store: checkpoint_store.clone(),
        notices: pre_notices.clone(),
        gateway: ctx.gateway.clone(),
    });
    let PreNotices {
        fusion: mut fusion_notice,
        gate_failure,
        topicality: topicality_notice,
        seed: seed_notice,
        resumed: resumed_notice,
        version: version_note,
        ..
    } = pre_notices;

    match search::text_held_in_store(ctx.lit_pool.as_ref()).await {
        Ok(kinds) => emit_text_held(&run_id, "store", &kinds, None),
        Err(e) => tracing::warn!(run_id = %run_id, error = %e, "text held: store read failed"),
    }
    let panel_ids: Vec<String> = panel.iter().map(|e| e.expert_id.as_str().to_string()).collect();
    log_text_held(ctx.lit_pool.as_ref(), &run_id, "panel", &panel_ids, None).await;

    // Full-text coverage accounting (loud, F6).
    let mut n_fulltext = 0usize;
    for expert in &panel {
        let has_fulltext = match search::has_fulltext(ctx.lit_pool.as_ref(), expert.expert_id.as_str()).await
        {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    paper_id = %expert.expert_id,
                    error = %e,
                    "synthesize: full-text probe failed (DB fault, NOT abstract-only); counting as not-indexed"
                );
                false
            }
        };
        if has_fulltext {
            n_fulltext += 1;
        }
    }
    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        n_experts = panel.len(),
        n_fulltext,
        "ttd_perf: panel full-text coverage"
    );
    let coverage_notice: Option<String> = if n_fulltext == 0 {
        Some(format!(
            "panel grounded on abstracts only (0/{} experts have full text)",
            panel.len()
        ))
    } else {
        None
    };
    let coverage_note = partial_coverage_note(n_fulltext, panel.len());
    // Runs with web search mend such papers as they find them. This one cannot.
    let abstracts_note = if opts.scope == Scope::CorpusOnly {
        match search::count_unsearchable_abstracts(ctx.lit_pool.as_ref()).await {
            Ok(n) => unsearchable_abstracts_note(n),
            Err(e) => {
                tracing::warn!(run_id = %run_id, error = %e, "synthesize: abstract count failed");
                None
            }
        }
    } else {
        None
    };
    // Passages that gap searches found and no prompt had room for.
    let n_left_out_total = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // Two retrievers: stage-1 (graph) Live, stage-2 (synthesis) LocalOnly.
    let make_callback = |ctx_c: LitContext, top_k_c: usize, policy_c: RetrievalPolicy| {
        let n_left_out_total = Arc::clone(&n_left_out_total);
        let run_id = run_id.clone();
        CallbackLitSearch::new(move |query: String, _top_k_inner: usize| {
            let ctx_inner = ctx_c.clone();
            let n_left_out_total = Arc::clone(&n_left_out_total);
            let run_id = run_id.clone();
            async move {
                let fused = tokio::time::timeout(
                    std::time::Duration::from_secs(180),
                    run_three_lane_fusion(&ctx_inner, &query, top_k_c, policy_c),
                )
                .await;
                let (hits, _notice, _promotion_handles) = match fused {
                    Ok(r) => r,
                    Err(_elapsed) => {
                        tracing::warn!(
                            query = %query,
                            "synthesize: per-gap retrieval timed out after 180s — \
                             degrading to empty retrieval for this gap"
                        );
                        (Vec::new(), Vec::new(), Vec::new())
                    }
                };
                let found: Vec<String> = hits.iter().map(|h| h.source_id.clone()).collect();
                log_text_held(ctx_inner.lit_pool.as_ref(), &run_id, "gap", &found, None).await;
                let (contexts, n_left_out) = gap_contexts(hits);
                if n_left_out > 0 {
                    n_left_out_total.fetch_add(n_left_out, std::sync::atomic::Ordering::Relaxed);
                    tracing::warn!(
                        query = %query,
                        n_sent = contexts.len(),
                        n_left_out,
                        limit = GAP_TEXT_BUDGET,
                        "synthesize: gap search found more text than one prompt may carry"
                    );
                }
                Ok(contexts)
            }
        })
    };

    // Stage-1 (graph) gaps follow the scope policy; stage-2 stays LocalOnly.
    let live_search = make_callback(ctx.clone(), top_k, live_policy);
    let live_retriever: Arc<dyn orchestration::ttd::retrieval::Retriever> =
        Arc::new(LitRetriever::new(Arc::new(live_search)));

    let local_search = make_callback(ctx.clone(), top_k, RetrievalPolicy::LocalOnly);
    let local_retriever: Arc<dyn orchestration::ttd::retrieval::Retriever> =
        Arc::new(LitRetriever::new(Arc::new(local_search)));

    let bib_store: Arc<dyn BibliographyStore> =
        Arc::new(SqliteBibliographyStore::new((*ctx.lit_pool).clone()));

    let run_prefix = &run_id[..run_id.len().min(8)];
    let config = EngineConfig::new(
        TTD_AGENT_ID,
        model,
        format!("espigue-{run_prefix}"),
        "r1",
        question_id,
    )
    .with_run_id(run_id.clone())
    .with_question(question)
    .with_stage_retrievers(live_retriever, local_retriever)
    .with_checkpoint_store(checkpoints_with_counts)
    .with_resume(resume)
    .with_profile(profile)
    .with_panel_refresher(Arc::new(LitPanelRefresher {
        pool: (*ctx.lit_pool).clone(),
    }));

    let config = match opts.merger_model.as_deref() {
        Some(m) => config.with_merger_model(m),
        None => config,
    };

    let config = if plan_tournament_enabled() {
        tracing::info!(run_id = %run_id, "plan tournament ENABLED (PlanMode::Tournament)");
        config.with_plan_tournament()
    } else {
        config
    };

    let config = config.with_one_call_writer().with_prose_check();

    let engine_run_start = std::time::Instant::now();
    let engine_result = run_engine_with_bib(&panel, &config, executor, bib_store).await;
    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        ok = engine_result.is_ok(),
        duration_ms = engine_run_start.elapsed().as_millis() as u64,
        "ttd_perf: run_engine_with_bib"
    );

    // C3: engine-internal degradations (bib-write failures, guard truncations)
    // arrive on the success path — captured here, folded into the notice below.
    let mut engine_degradations: Vec<String> = Vec::new();
    let mut uncovered_papers: Vec<String> = Vec::new();
    let mut prose_check: Option<ProseCheck> = None;
    // Internal ids the writer left in running prose: a note for the reader.
    let mut leftover_ids: Vec<String> = Vec::new();
    // Cited ids with no stored paper: a mistyped id, or a failed lookup.
    let mut unknown_papers: Vec<String> = Vec::new();
    // The finished review, serialised once the run's notice is known.
    let mut published = None;
    let mut undownloaded = None;
    let (engine_yaml, graph_markdown, narrative, run_degraded, run_notice) = match engine_result {
        Ok(mut result) => {
            engine_degradations = std::mem::take(&mut result.degradations);
            let claims = &result.synthesis.claims;
            let cited: Vec<String> = claims.iter().flat_map(|c| c.sources.clone()).collect();
            let quotes: Vec<(String, bool)> = claims
                .iter()
                .flat_map(|c| &c.quotes)
                .map(|q| (q.source.clone(), q.status.as_deref() == Some("verified")))
                .collect();
            log_text_held(ctx.lit_pool.as_ref(), &run_id, "review", &cited, Some(&quotes)).await;
            let claims = &result.synthesis.claims;
            let named = claims.iter().flat_map(|c| {
                c.sources.iter().chain(c.quotes.iter().map(|q| &q.source)).cloned()
            });
            let public_ids = public_local_ids(ctx.lit_pool.as_ref(), named.collect()).await?;
            let graph_markdown = replace_ids(&result.graph.to_markdown(), &public_ids);
            // The published notes name these papers, so their private names go too.
            uncovered_papers = public_names(&result.uncovered_papers, &public_ids);
            prose_check = result.prose_check.take().map(|c| with_public_text(c, &public_ids));
            let narrative = result.synthesis.narrative.clone();
            let mut cited: Vec<String> = Vec::new();
            for c in &result.synthesis.claims {
                for s in &c.sources {
                    if !cited.contains(s) {
                        cited.push(s.clone());
                    }
                }
            }
            let n_undownloaded = count_undownloaded(ctx.lit_pool.as_ref(), &cited).await;
            undownloaded = undownloaded_note(n_undownloaded, cited.len());
            let mut meta = fetch_paper_meta(ctx.lit_pool.as_ref(), &cited).await;
            if !public_ids.is_empty() {
                result.synthesis = with_public_ids(&result.synthesis, &public_ids)?;
                result.yaml = result.synthesis.to_yaml()?;
                meta = meta
                    .into_iter()
                    .map(|(id, m)| (replace_ids(&id, &public_ids), m))
                    .collect();
            }
            let citations = apply_author_year_citations(&mut result.synthesis, &meta);
            leftover_ids = citations.leftover_ids;
            unknown_papers = citations.unknown_papers;
            published = Some((result.synthesis, citations.references));
            (result.yaml, graph_markdown, narrative, false, String::new())
        }
        Err(e) => {
            // B3: mark the run failed so it shows up as resumable. Loud but
            // never fatal — the degraded result must still reach the caller.
            if let Err(me) = checkpoint_store.mark_run_status(&run_id, "failed").await {
                tracing::warn!(
                    run_id = %run_id,
                    error = %me,
                    "synthesize: mark_run_status(failed) failed"
                );
            }
            let notice = format!(
                "⚠ Synthesis degraded: engine run failed: {}. Bibliography may be partial. \
                 Resume with: espigue resume {run_id}",
                short_reason(&e.to_string())
            );
            tracing::warn!(run_id = %run_id, error = %e, "synthesize: run_engine_with_bib failed");
            (String::new(), String::new(), String::new(), true, notice)
        }
    };

    // Every paper the run found: those its first search chose, and those it took a
    // passage from. The table has a row for each passage.
    let papers_collected: Option<usize> = sqlx::query_scalar::<_, String>(
        "SELECT DISTINCT source_id FROM synthesis_bibliography WHERE run_id = ?",
    )
    .bind(&run_id)
    .fetch_all(ctx.lit_pool.as_ref())
    .await
    .map(|ids| {
        let chosen = panel.iter().map(|expert| expert.expert_id.as_str().to_string());
        ids.into_iter().chain(chosen).collect::<std::collections::BTreeSet<_>>().len()
    })
    .inspect_err(|e| {
        tracing::warn!(run_id = %run_id, error = %e, "synthesize: paper count query failed");
    })
    .ok();

    // The gate runs before the engine, so its failure comes first.
    let engine_degradations: Vec<String> =
        gate_failure.into_iter().chain(engine_degradations).collect();

    let mut searches_notes = add_lost_searches(&mut fusion_notice, lost_searches(&ctx.gateway));
    if let Some((mostly, text)) = undownloaded {
        if mostly { fusion_notice.push(text) } else { searches_notes.push(text) }
    }

    // Every loss, for the YAML. The notice names only the first few.
    let losses = all_losses(&fusion_notice, &engine_degradations, &coverage_notice);

    // Compose the final notice.
    let (degraded, notice) = if run_degraded {
        (true, run_notice.clone())
    } else if !fusion_notice.is_empty() {
        (true, format!("⚠ Synthesis degraded (partial sources): {}", fusion_notice.join("; ")))
    } else {
        (false, String::new())
    };
    // C3: engine-internal degradations flip the run degraded and append their
    // reasons — never replacing the notices above.
    let (degraded, notice) = fold_engine_degradations(degraded, notice, &engine_degradations);
    let (degraded, notice) = match coverage_notice {
        Some(c) if !degraded => (true, format!("⚠ Synthesis degraded: {c}")),
        Some(c) => (degraded, format!("{notice}; {c}")),
        None => (degraded, notice),
    };
    let left_out_note =
        passages_left_out_note(n_left_out_total.load(std::sync::atomic::Ordering::Relaxed));
    let mut notes = searches_notes;
    notes.extend([
        coverage_note,
        left_out_note,
        abstracts_note,
        topicality_notice,
        seed_notice,
        resumed_notice,
        leftover_ids_note(&leftover_ids),
        uncovered_papers_note(&uncovered_papers),
        unknown_papers_note(&unknown_papers),
    ].into_iter().flatten());
    let (degraded, notice) = notes
        .iter()
        .fold((degraded, notice), |(d, n), note| fold_note(d, n, Some(note.clone())));
    // For whoever debugs the run: the YAML has it, the first screen does not.
    let (degraded, notice) = fold_note(degraded, notice, version_note);

    // A failed run publishes nothing, and its losses are saved for the resume,
    // which reports them. So it gives the cause once, and ends with the command.
    let notice = if run_degraded { run_notice } else { notice };

    let (synthesis_yaml, review_markdown) = match &published {
        None => (engine_yaml, String::new()),
        Some((synthesis, references)) => {
            let mut header = review_header(question, opts, &run_id, top_k, papers_collected, degraded, &notice);
            header.run.losses = losses;
            header.run.notes = notes;
            header.run.prose_check = prose_check;
            let yaml = match profile {
                PromptProfile::V1Delphi => engine_yaml,
                _ => emit_review(synthesis, &header, references).unwrap_or_else(|e| {
                    tracing::warn!(
                        run_id = %run_id,
                        error = %e,
                        "synthesize: citation re-serialise failed; emitting pre-citation yaml"
                    );
                    engine_yaml
                }),
            };
            (yaml, render_review(synthesis, &header, references))
        }
    };

    let quoted_citations = published.as_ref().map_or((0, 0), |(s, _)| count_quoted(s));

    tracing::info!(
        run_id = %run_id,
        papers_collected = ?papers_collected,
        degraded = degraded,
        duration_ms = handler_start.elapsed().as_millis() as u64,
        "synthesize: completed"
    );
    let gw = ctx.gateway.snapshot().await;
    tracing::info!(
        target: "ttd_perf",
        run_id = %run_id,
        arxiv_calls = gw.arxiv_calls,
        ar5iv_calls = gw.ar5iv_calls,
        s2_calls = gw.s2_calls,
        pdf_calls = gw.pdf_calls,
        backoffs = gw.backoffs,
        "ttd_perf: lit gateway run totals"
    );

    Ok(ReviewResult {
        synthesis_yaml,
        review_markdown,
        graph_markdown,
        run_id,
        papers_collected,
        quoted_citations,
        narrative,
        degraded,
        notice,
    })
}

// ── Resume ─────────────────────────────────────────────────────────────────

/// Rebuild [`ReviewOptions`] from a stored [`RunRecord`] (pure — unit-testable).
///
/// Inverts [`build_run_record`]: the stored strings parse back through the
/// same strict parsers `run_review` accepts. Any unknown value bails — a
/// resume must never silently run under different options.
fn review_options_from_record(rec: &RunRecord) -> anyhow::Result<ReviewOptions> {
    let profile = parse_prompt_profile(Some(&rec.profile))
        .map_err(|e| anyhow::anyhow!("resume: stored profile invalid: {e}"))?;
    let scope = match rec.scope.as_str() {
        "corpus-only" => Scope::CorpusOnly,
        "corpus+web" => Scope::CorpusPlusWeb,
        other => anyhow::bail!(
            "resume: unknown stored scope '{other}' (expected 'corpus-only' or 'corpus+web')"
        ),
    };
    let seed_papers: Vec<String> = serde_json::from_str(&rec.seed_papers)
        .map_err(|e| anyhow::anyhow!("resume: corrupt seed_papers JSON: {e}"))?;
    Ok(ReviewOptions {
        top_k: rec.top_k.clamp(1, TOP_K_HARD_CAP as i64) as usize,
        profile,
        model: rec.model.clone(),
        merger_model: rec.merger_model.clone(),
        scope,
        seed_papers,
        embedding_model: rec.embedding_model.clone(),
        embedding_dim: rec.embedding_dim.max(0) as usize,
    })
}

/// Decode one stage checkpoint payload. A payload that fails to deserialise
/// is NEVER fatal: warn and treat the stage as absent (it re-runs). On
/// success the checkpoint's `code_version` is pushed so the caller can note
/// a mismatch with the current HEAD.
fn decode_checkpoint<T: serde::de::DeserializeOwned>(
    cp: Option<StageCheckpoint>,
    stage: &str,
    versions: &mut Vec<String>,
    degradations: &mut Vec<String>,
) -> Option<T> {
    let cp = cp?;
    match decode_checkpoint_payload::<T>(&cp.payload) {
        Ok((v, saved)) => {
            versions.push(cp.code_version);
            // Each stage saves every loss so far, so later lists repeat earlier ones.
            for reason in saved {
                if !degradations.contains(&reason) {
                    degradations.push(reason);
                }
            }
            Some(v)
        }
        Err(e) => {
            tracing::warn!(
                stage = %stage,
                error = %e,
                "resume: checkpoint payload failed to deserialise — treating stage as \
                 absent (stage will re-run)"
            );
            None
        }
    }
}

/// Assemble a [`ResumeState`] from the three stage checkpoints (pure —
/// unit-testable). Payload formats per B2: graph/synthesis are JSON objects;
/// narrative is a JSON-quoted string. Returns the state plus the
/// `code_version`s of every checkpoint actually restored.
fn resume_state_from_checkpoints(
    graph: Option<StageCheckpoint>,
    synthesis: Option<StageCheckpoint>,
    narrative: Option<StageCheckpoint>,
) -> (ResumeState, Vec<String>) {
    let mut versions = Vec::new();
    let mut degradations = Vec::new();
    let graph = decode_checkpoint::<ArgumentationGraph>(graph, "graph", &mut versions, &mut degradations);
    let synthesis = decode_checkpoint::<SynthesisArtifact>(
        synthesis, "synthesis", &mut versions, &mut degradations,
    );
    let narrative =
        decode_checkpoint::<String>(narrative, "narrative", &mut versions, &mut degradations);
    (ResumeState { graph, synthesis, narrative, degradations }, versions)
}

/// Provenance note when restored checkpoints were written at a different
/// code_version than the current HEAD (pure — unit-testable). `None` when
/// every restored checkpoint matches. NON-degraded: resuming across a code
/// change is allowed, it just gets named in the notice.
fn code_version_mismatch_note(checkpoint_versions: &[String], current: &str) -> Option<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mismatched: Vec<&str> = checkpoint_versions
        .iter()
        .map(|v| v.as_str())
        .filter(|v| *v != current && seen.insert(*v))
        .collect();
    if mismatched.is_empty() {
        None
    } else {
        Some(format!(
            "resumed from checkpoints written at code_version {}; emit stamps current HEAD \
             {current}",
            mismatched.join(", ")
        ))
    }
}

/// Load one stage checkpoint, degrading a store read failure to "absent"
/// with a warning — a broken checkpoint row must never block a resume.
async fn load_stage_lenient(
    store: &SqliteCheckpointStore,
    run_id: &str,
    stage: &str,
) -> Option<StageCheckpoint> {
    match store.load_stage(run_id, stage).await {
        Ok(cp) => cp,
        Err(e) => {
            tracing::warn!(
                run_id = %run_id,
                stage = %stage,
                error = %e,
                "resume: checkpoint load failed — treating stage as absent"
            );
            None
        }
    }
}

/// Resume a failed run from its `synthesis_runs` record and stage checkpoints.
///
/// Restores the run's identity (`run_id`/`question_id` verbatim — never
/// regenerated), options, and panel, then re-enters the engine via the same
/// tail as [`run_review`] with completed stages skipped ([`ResumeState`]).
/// Marks nothing complete — the caller finalises via [`finalize_run`] after
/// outputs are safely on disk, exactly as for a fresh run. A resumed run that
/// fails again returns the same degraded result with the same resume hint.
pub async fn resume_review(run_id: &str, ctx: &LitContext) -> anyhow::Result<ReviewResult> {
    let handler_start = std::time::Instant::now();
    let store = SqliteCheckpointStore::new((*ctx.lit_pool).clone());

    let record = store
        .load_run(run_id)
        .await
        .map_err(|e| anyhow::anyhow!("resume: failed to read synthesis_runs for '{run_id}': {e}"))?
        .ok_or_else(|| {
            anyhow::anyhow!(
                "resume: unknown run_id '{run_id}' — no synthesis_runs row records it"
            )
        })?;
    if record.status == "complete" {
        anyhow::bail!("resume: run '{run_id}' already completed — nothing to resume");
    }

    let opts = review_options_from_record(&record)?;

    let panel_ids: Vec<String> = serde_json::from_str(&record.panel_source_ids)
        .map_err(|e| anyhow::anyhow!("resume: corrupt panel_source_ids for '{run_id}': {e}"))?;
    if panel_ids.is_empty() {
        anyhow::bail!(
            "resume: run '{run_id}' recorded no panel source ids — cannot rebuild the panel"
        );
    }
    let panel = panel_from_source_ids(ctx.lit_pool.as_ref(), &panel_ids)
        .await
        .map_err(|e| anyhow::anyhow!("resume: panel rebuild failed for '{run_id}': {e}"))?;
    if panel.is_empty() {
        anyhow::bail!(
            "resume: none of the {} recorded panel ids resolve to local text — cannot \
             ground a resumed synthesis for '{run_id}'",
            panel_ids.len()
        );
    }

    let graph_cp = load_stage_lenient(&store, run_id, "graph").await;
    let synthesis_cp = load_stage_lenient(&store, run_id, "synthesis").await;
    let narrative_cp = load_stage_lenient(&store, run_id, "narrative").await;
    let (resume, checkpoint_versions) =
        resume_state_from_checkpoints(graph_cp, synthesis_cp, narrative_cp);
    let version_note = code_version_mismatch_note(
        &checkpoint_versions,
        &orchestration::ttd::artifact::code_version(),
    );

    tracing::info!(
        run_id = %run_id,
        resume = ?resume,
        n_panel = panel.len(),
        n_panel_recorded = panel_ids.len(),
        "resume: run restored — re-entering engine with completed stages skipped"
    );

    let mut pre_notices = notices_to_resume(&store, run_id, &resume).await;
    pre_notices.version = version_note;
    ctx.gateway
        .restore_search_tally(search::Endpoint::ArxivSearch, pre_notices.arxiv_searches);
    ctx.gateway.restore_search_tally(search::Endpoint::S2, pre_notices.s2_searches);
    ctx.gateway.restore_saves(std::mem::take(&mut pre_notices.saves));

    run_engine_and_finish(
        ctx,
        &record.question,
        &opts,
        record.run_id.clone(),
        &record.question_id,
        panel,
        resume,
        pre_notices,
        handler_start,
    )
    .await
}

/// Finalise a successful run: mark `synthesis_runs.status = "complete"` and
/// delete its stage checkpoints.
///
/// Deliberately NOT called by [`run_review`]: the caller writes
/// synthesis.yaml/graph.md AFTER the run returns, so the caller finalises only
/// once those files are safely on disk. Finalising earlier would leave a crash
/// between engine success and file write marked "complete" with its
/// checkpoints deleted — unresumable and outputless.
pub async fn finalize_run(ctx: &LitContext, run_id: &str) -> anyhow::Result<()> {
    let store = SqliteCheckpointStore::new((*ctx.lit_pool).clone());
    store.mark_run_status(run_id, "complete").await?;
    store.delete_checkpoints(run_id).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In-memory store with the literature schema applied.
    async fn lit_pool() -> sqlx::SqlitePool {
        // sqlite-vec only attaches to connections opened after it registers.
        assert!(search::schema::register_sqlite_vec_extension());
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        search::lit_schema::migrate(&pool, 4).await.unwrap();
        pool
    }

    /// The quote checks load source text through this, so it must return every
    /// stored source asked for, including the 31st.
    #[tokio::test]
    async fn panel_refresher_returns_every_stored_source() {
        use orchestration::ttd::engine::PanelRefresher;
        let pool = lit_pool().await;
        let ids: Vec<String> = (0..31).map(|i| format!("arxiv:2501.{i:05}")).collect();
        for id in &ids {
            sqlx::query(
                "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at) \
                 VALUES (?, 'arxiv', '', '', '[]', '')",
            )
            .bind(id)
            .execute(&pool)
            .await
            .unwrap();
            sqlx::query(
                "INSERT INTO lit_chunks \
                 (source_type, source_id, chunk_index, content_preview, indexed_at, paper_id, content) \
                 VALUES ('arxiv', ?1, 0, '', '', ?1, 'stored text of ' || ?1)",
            )
            .bind(id)
            .execute(&pool)
            .await
            .unwrap();
        }

        let got = LitPanelRefresher { pool }.refresh(&ids).await.unwrap();

        assert_eq!(got.len(), 31);
        assert!(got.iter().all(|e| e.prose.ends_with(e.expert_id.as_str())));
    }

    #[test]
    fn parse_keep_indices_handles_clean_and_prose_replies() {
        assert_eq!(parse_keep_indices("0, 2, 5", 6), [0, 2, 5].into_iter().collect());
        assert_eq!(
            parse_keep_indices("Papers 0 and 3 are on-topic.", 6),
            [0, 3].into_iter().collect()
        );
        assert_eq!(parse_keep_indices("1, 9", 3), [1].into_iter().collect());
        assert_eq!(parse_keep_indices("none", 3), std::collections::BTreeSet::new());
    }

    #[test]
    fn parse_prompt_profile_allows_known_rejects_unknown() {
        assert_eq!(parse_prompt_profile(None).unwrap(), PromptProfile::V3LitReviewLong);
        assert_eq!(
            parse_prompt_profile(Some("v1/delphi")).unwrap(),
            PromptProfile::V1Delphi
        );
        assert_eq!(
            parse_prompt_profile(Some("V2/Lit-Review")).unwrap(),
            PromptProfile::V2LitReview
        );
        assert!(parse_prompt_profile(Some("bogus")).is_err());
    }

    #[test]
    fn prompt_profile_str_roundtrips_through_parser() {
        for profile in [
            PromptProfile::V1Delphi,
            PromptProfile::V2LitReview,
            PromptProfile::V3LitReviewLong,
        ] {
            assert_eq!(
                parse_prompt_profile(Some(prompt_profile_str(profile))).unwrap(),
                profile,
                "prompt_profile_str({profile:?}) must parse back"
            );
        }
    }

    /// Passes every sentence in the check of the finished text. No other call is
    /// expected.
    struct PassesTheProse;

    #[async_trait::async_trait]
    impl AgentExecutor for PassesTheProse {
        async fn execute(
            &self,
            _: &base::identity::AgentId,
            _: &str,
            _: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            assert_eq!(task, "prose_check");
            Ok("<r n=\"1\" shows=\"C1\" not=\"\">ok</r>".into())
        }
    }

    /// A question answered from three papers, with every stage already done, so
    /// that a run goes straight to the check of the text and to publishing.
    async fn publish(pre_notices: PreNotices, synthesis: &str) -> ReviewResult {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("t.db");
        let mut cfg = crate::context::ContextConfig::new(&db, "unused".into());
        cfg.rerank_model = None;
        let mut ctx = LitContext::open(cfg).await.unwrap();
        ctx.executor = Arc::new(PassesTheProse);
        sqlx::query(
            "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at) VALUES \
             ('local:Secret/a.pdf', 'local', 'a.pdf', '/Users/me/Secret/a.pdf', '[]', 'now'), \
             ('local:Other/a.pdf', 'local', 'a.pdf', '/Users/me/Other/a.pdf', '[]', 'now')",
        )
        .execute(ctx.lit_pool.as_ref())
        .await
        .unwrap();
        for (id, name) in [("arxiv:p1", "Ann Lee"), ("arxiv:p2", "Bo Roy"), ("arxiv:p3", "Cy Fox")] {
            sqlx::query(
                "INSERT INTO papers (paper_id, source, title, url, year, authors, fetched_at) \
                 VALUES (?, 'arxiv', 'A title', 'https://example.org/' || ?, 2024, ?, 'now')",
            )
            .bind(id)
            .bind(id)
            .bind(format!("[\"{name}\"]"))
            .execute(ctx.lit_pool.as_ref())
            .await
            .unwrap();
        }
        // The first search chose a fourth paper, and nothing was taken from it.
        for sql in [
            "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at) \
             VALUES ('arxiv:p4', 'arxiv', 'T', 'u', '[]', 'now')",
            "INSERT INTO lit_chunks (source_type, source_id, chunk_index, content_preview, \
             indexed_at, content, paper_id, section) \
             VALUES ('arxiv', 'p4', 0, 'x', 'now', 'Some text', 'arxiv:p4', 'Abstract')",
        ] {
            sqlx::query(sql).execute(ctx.lit_pool.as_ref()).await.unwrap();
        }
        let panel =
            panel_from_source_ids(ctx.lit_pool.as_ref(), &["arxiv:p4".to_string()]).await.unwrap();
        // Four passages from three papers.
        for (i, id) in ["arxiv:p1", "arxiv:p1", "arxiv:p2", "arxiv:p3"].iter().enumerate() {
            sqlx::query(
                "INSERT INTO synthesis_bibliography (run_id, source_id, expert_id, \
                 quote_normalised, stage, denoise_step, added_at) \
                 VALUES ('run-1', ?, ?, ?, 'graph', 0, 'now')",
            )
            .bind(id)
            .bind(id)
            .bind(format!("passage {i}"))
            .execute(ctx.lit_pool.as_ref())
            .await
            .unwrap();
        }
        let mut done = SynthesisArtifact::new("s", "r", "q", "small", "v3");
        done.claims = serde_yaml::from_str(synthesis).unwrap();
        let mut graph = ArgumentationGraph::new("s", "r", "q", "small", "v3");
        graph.nodes = serde_yaml::from_str(
            "[{id: n1, claim: A node., expert_id: 'local:Secret/a.pdf'}]",
        )
        .unwrap();
        #[allow(clippy::needless_update)] // the type may gain fields
        let resume = ResumeState {
            graph: Some(graph),
            synthesis: Some(done),
            narrative: Some("## Introduction\n\nIt helps [C1].".to_string()),
            ..ResumeState::default()
        };
        run_engine_and_finish(
            &ctx,
            "Does it help?",
            &ReviewOptions { model: "small".into(), ..ReviewOptions::default() },
            "run-1".to_string(),
            "q-1",
            panel,
            resume,
            pre_notices,
            std::time::Instant::now(),
        )
        .await
        .unwrap()
    }

    /// Losses from before the engine survive a restart, and a run that never
    /// stored them says so.
    #[tokio::test]
    async fn a_resumed_run_still_reports_its_first_losses() {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        search::lit_migrate(&pool, 8).await.unwrap();
        let store = SqliteCheckpointStore::new(pool);
        let first = PreNotices { fusion: vec!["S2 search failed".into()], ..PreNotices::default() };
        store_notices(&store, "new", &first, &search::LitGateway::new(0, 0, 0, false)).await;

        let r = publish(stored_notices(&store, "new").await, ONE_CLAIM).await;
        assert!(r.degraded && r.review_markdown.contains("S2 search failed"), "{}", r.notice);

        let r = publish(stored_notices(&store, "old").await, ONE_CLAIM).await;
        for file in [&r.review_markdown, &r.synthesis_yaml] {
            assert!(file.contains("losses from its first search were not kept"), "{file}");
        }
    }

    #[tokio::test]
    async fn a_cited_id_with_no_paper_is_reported() {
        let r = publish(PreNotices::default(), ONE_CLAIM).await;
        assert!(!r.notice.contains("match no paper"), "{}", r.notice);
        let typo = ONE_CLAIM.replace("'arxiv:p2'", "'arxiv:p'");
        let r = publish(PreNotices::default(), &typo).await;
        assert!(r.notice.contains("match no paper in the store") && r.notice.ends_with(": arxiv:p"));
        assert!(r.review_markdown.contains("match no paper in the store"), "{}", r.review_markdown);
        assert!(r.review_markdown.contains("1 of them cited. Of those 1,"), "{}", r.review_markdown);
    }

    /// A file added from disk is published by its name, never by its folders.
    #[tokio::test]
    async fn local_paths_stay_out_of_the_files() {
        let claims = ONE_CLAIM
            .replace("'arxiv:p1'", "'local:Secret/a.pdf'")
            .replace("'arxiv:p2'", "'local:Other/a.pdf', 'local:Secret/typo.pdf'")
            + "  method: Read Secret/a.pdf and /Users/me/Other/a.pdf
  counterarguments: [Not in Secret/a.pdf]
";
        let r = publish(PreNotices::default(), &claims).await;
        for file in [&r.review_markdown, &r.synthesis_yaml, &r.graph_markdown] {
            assert!(!file.contains("Secret") && !file.contains("/Users"), "{file}");
        }
        assert!(r.graph_markdown.contains("local:a.pdf"), "{}", r.graph_markdown);
        assert!(r.notice.contains("local:typo.pdf") && !r.notice.contains("Secret"), "{}", r.notice);
        assert_eq!(r.quoted_citations, (1, 3));
        assert!(r.synthesis_yaml.contains("Read a.pdf (2) and a.pdf"), "{}", r.synthesis_yaml);
        assert!(r.review_markdown.contains("(a.pdf (2); a.pdf†; typo.pdf†)"), "{}", r.review_markdown);
    }

    /// The whole way: the gate fails, the run dies, and the resumed review still
    /// says that nothing was screened. Everything else about the run is clean.
    #[tokio::test]
    async fn a_failed_gate_is_still_reported_after_a_resume() {
        struct Flat;
        #[async_trait::async_trait]
        impl base::EmbeddingService for Flat {
            async fn embed(&self, _: &str, _: EmbeddingTask) -> base::AlzinaResult<Vec<f32>> {
                Ok(vec![0.5; 8])
            }
            async fn embed_batch(
                &self,
                texts: &[String],
                _: EmbeddingTask,
            ) -> base::AlzinaResult<Vec<Vec<f32>>> {
                Ok(vec![vec![0.5; 8]; texts.len()])
            }
            fn dimensions(&self) -> usize {
                8
            }
        }
        struct Down;
        #[async_trait::async_trait]
        impl AgentExecutor for Down {
            async fn execute(
                &self,
                _: &base::identity::AgentId,
                _: &str,
                _: &str,
                _: &str,
            ) -> base::AlzinaResult<String> {
                Err(base::error::AlzinaError::Orchestration("HTTP 503".into()))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let docs = dir.path().join("docs");
        std::fs::create_dir(&docs).unwrap();
        for (name, text) in [("thaw.md", "Permafrost releases methane. "), ("food.md", "Cans keep food. ")] {
            std::fs::write(docs.join(name), text.repeat(40)).unwrap();
        }
        let db = dir.path().join("t.db");
        let mut cfg = crate::context::ContextConfig::new(&db, "unused".into());
        cfg.embedding_dim = 8;
        cfg.rerank_model = None;
        let mut ctx = LitContext::open(cfg).await.unwrap();
        ctx.embedder = Arc::new(Flat);
        ctx.executor = Arc::new(Down);
        assert_eq!(crate::ingest::ingest_dir(&docs, &ctx).await.unwrap().files_ingested, 2);
        let opts = ReviewOptions {
            scope: Scope::CorpusOnly,
            embedding_dim: 8,
            ..ReviewOptions::default()
        };
        let died = run_review("Does permafrost release methane?", &opts, &ctx).await.unwrap();
        assert!(died.synthesis_yaml.is_empty() && died.degraded, "{}", died.notice);

        // Stand in for the stages that a second try would finish.
        let store = SqliteCheckpointStore::new((*ctx.lit_pool).clone());
        let graph = ArgumentationGraph::new("s", "r", "q", "m", "v3");
        let synthesis = SynthesisArtifact::new("s", "r", "q", "m", "v3");
        for (stage, payload) in [
            ("graph", serde_json::to_string(&graph).unwrap()),
            ("synthesis", serde_json::to_string(&synthesis).unwrap()),
            ("narrative", "\"## Introduction\"".to_string()),
        ] {
            let version = orchestration::ttd::artifact::code_version();
            store.save_stage(&died.run_id, stage, &payload, &version).await.unwrap();
        }
        let r = resume_review(&died.run_id, &ctx).await.unwrap();
        assert!(r.degraded, "{}", r.notice);
        assert!(r.notice.starts_with("⚠ Synthesis degraded: the check for off-topic papers did not work (HTTP 503)"), "{}", r.notice);
        for file in [&r.review_markdown, &r.synthesis_yaml] {
            assert!(file.contains("all sources kept"), "{file}");
        }
    }

    /// The notice stops at a few losses. The files give them all.
    #[tokio::test]
    async fn every_loss_reaches_the_files() {
        let engine: Vec<String> = [1, 2, 3, 4, 5, 6, 6].map(|n| format!("draft {n} failed")).into();
        let losses = all_losses(&["S2 failed".into()], &engine, &Some("abstracts only".into()));
        assert_eq!(losses.len(), 8);
        assert_eq!((losses[0].as_str(), losses[6].as_str()), ("S2 failed", "draft 6 failed"));

        let lost = PreNotices {
            fusion: vec!["S2 failed".into()],
            gate_failure: Some("gate down".into()),
            ..PreNotices::default()
        };
        let r = publish(lost, ONE_CLAIM).await;
        let yaml: serde_yaml::Value = serde_yaml::from_str(&r.synthesis_yaml).unwrap();
        assert_eq!(yaml["run"]["losses"][0], "S2 failed");
        assert_eq!(yaml["run"]["losses"][1], "gate down");
        // The third is the test's own: its one chosen paper is an abstract.
        assert_eq!(yaml["run"]["losses"].as_sequence().unwrap().len(), 3);
        assert!(r.review_markdown.contains("**Lost in this run (3):** S2 failed; gate down; "), "{}", r.review_markdown);
    }

    /// A note for whoever debugs the run stays off the first screen.
    #[tokio::test]
    async fn the_code_version_note_is_only_in_the_yaml() {
        let lost = PreNotices { version: Some("written at v1".into()), ..PreNotices::default() };
        let r = publish(lost, ONE_CLAIM).await;
        assert!(r.synthesis_yaml.contains("written at v1"), "{}", r.synthesis_yaml);
        assert!(!r.review_markdown.contains("written at v1"), "{}", r.review_markdown);
    }

    /// Each failed search is its own loss, and nothing a provider wrote gets out.
    #[test]
    fn losses_are_told_one_by_one_in_our_own_words() {
        let losses = lane_losses(
            Some(LaneLoss::Failed("arxiv search failed: HTTP 503 <html>down</html>".into())),
            Some(LaneLoss::Failed(
                "S2 search failed: HTTP 429 {\"message\": \"key abc of jo@x.org\"}".into(),
            )),
            Some("lit kNN lane failed: disk full at /Users/jo/x.db".into()),
        );
        let so = "so papers it would have found may be missing";
        assert_eq!(
            losses,
            [
                format!("the arXiv search failed (HTTP 503), {so}"),
                format!("the Semantic Scholar search failed (HTTP 429), {so}"),
                format!("the search of the local store failed, {so}"),
            ]
        );
    }

    const ONE_CLAIM: &str = "- text: It helps.
  sources: ['arxiv:p1', 'arxiv:p2']
  quotes:
  - {source: 'arxiv:p1', text: It helps a great deal in every one of the tests, status: verified}
";

    /// What a run hands to the command line, from the real publishing code.
    #[tokio::test]
    async fn a_run_publishes_its_state_and_its_counts() {
        let lost = PreNotices { fusion: vec!["S2 search failed".into()], ..PreNotices::default() };
        let r = publish(lost, ONE_CLAIM).await;
        assert!(r.degraded);
        assert_eq!(r.quoted_citations, (1, 2));

        let yaml: serde_yaml::Value = serde_yaml::from_str(&r.synthesis_yaml).unwrap();
        assert_eq!(yaml["question"], "Does it help?");
        assert_eq!(yaml["run"]["degraded"], true);
        assert!(yaml["run"]["notice"].as_str().unwrap().contains("S2 search failed"));
        // Three with a passage, and the one that only the first search chose.
        assert_eq!(yaml["run"]["papers_collected"], 4);
        assert_eq!(yaml["references"][1]["label"], "Roy, 2024");

        assert!(r.review_markdown.starts_with("# Does it help?\n"), "{}", r.review_markdown);
        for want in ["S2 search failed", "Papers: 4 found in all searches, 2 of them cited.", "may not support its finding"] {
            assert!(r.review_markdown.contains(want), "no {want:?} in {}", r.review_markdown);
        }
    }

    #[tokio::test]
    async fn paper_meta_says_which_papers_were_read_in_full() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("t.db");
        let ctx = LitContext::open(crate::context::ContextConfig::new(&db, "unused".into()));
        let pool = ctx.await.unwrap().lit_pool;
        // p2 is labelled as full text, but only its abstract is stored.
        for (id, status, section) in
            [("p1", "indexed", "Method"), ("p2", "indexed", "Abstract"), ("p3", "none", "Abstract")]
        {
            sqlx::query(
                "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at, \
                 fulltext_status) VALUES (?, 'arxiv', 'T', 'u', '[\"Ann Lee\"]', 'now', ?)",
            )
            .bind(id)
            .bind(status)
            .execute(pool.as_ref())
            .await
            .unwrap();
            sqlx::query(
                "INSERT INTO lit_chunks (source_type, source_id, chunk_index, content_preview, \
                 indexed_at, content, paper_id, section) \
                 VALUES ('arxiv', 'c', 0, 'x', 'now', 'Some text', ?, ?)",
            )
            .bind(id)
            .bind(section)
            .execute(pool.as_ref())
            .await
            .unwrap();
        }
        let ids = ["p1", "p2", "p3"].map(str::to_string);
        let meta = fetch_paper_meta(&pool, &ids).await;
        assert_eq!(meta["p1"].authors, ["Ann Lee"]);
        assert_eq!(
            ids.map(|id| meta[&id].full_text),
            [Some(true), Some(false), Some(false)]
        );
    }

    #[test]
    fn review_header_names_both_models_and_the_run_state() {
        let opts = ReviewOptions {
            model: "small".into(),
            merger_model: Some("large".into()),
            ..ReviewOptions::default()
        };
        let h = review_header("Why?", &opts, "run-1", 7, Some(40), true, "a lane failed");
        assert_eq!((h.question.as_str(), h.run.id.as_str()), ("Why?", "run-1"));
        assert_eq!((h.models.draft.as_str(), h.models.merge.as_str()), ("small", "large"));
        assert_eq!((h.run.degraded, h.run.notice.as_str()), (true, "a lane failed"));
        assert_eq!((h.run.settings.top_k, h.run.papers_collected), (7, Some(40)));

        let one_model = ReviewOptions { merger_model: None, ..opts };
        let h = review_header("Why?", &one_model, "run-1", 7, Some(40), false, "");
        assert_eq!(h.models.merge, "small");
    }

    #[test]
    fn build_run_record_serialises_options_and_panel() {
        let opts = ReviewOptions {
            top_k: 999, // deliberately unclamped: build_run_record takes the effective value
            profile: PromptProfile::V2LitReview,
            model: "test/model".into(),
            merger_model: Some("test/merger".into()),
            scope: Scope::CorpusOnly,
            seed_papers: vec!["2401.00001".into(), "10.1000/x".into()],
            embedding_model: "test/embed".into(),
            embedding_dim: 42,
        };
        let panel_ids = vec!["p1".to_string(), "p2".to_string()];
        let rec = build_run_record(
            "run-1",
            "why?",
            "q-1",
            &opts,
            50,
            &panel_ids,
            "abc1234".into(),
            "2026-07-12T00:00:00+00:00".into(),
        );
        assert_eq!(rec.run_id, "run-1");
        assert_eq!(rec.question, "why?");
        assert_eq!(rec.question_id, "q-1");
        assert_eq!(rec.profile, "v2/lit-review");
        assert_eq!(rec.model, "test/model");
        assert_eq!(rec.merger_model.as_deref(), Some("test/merger"));
        assert_eq!(rec.top_k, 50, "record carries the clamped top_k, not opts.top_k");
        assert_eq!(rec.scope, "corpus-only");
        assert_eq!(rec.seed_papers, r#"["2401.00001","10.1000/x"]"#);
        assert_eq!(rec.embedding_model, "test/embed");
        assert_eq!(rec.embedding_dim, 42);
        assert_eq!(rec.panel_source_ids, r#"["p1","p2"]"#);
        assert_eq!(rec.code_version, "abc1234");
        assert_eq!(rec.status, "running");
        assert_eq!(rec.started_at, "2026-07-12T00:00:00+00:00");
        assert_eq!(rec.updated_at, rec.started_at);

        // Stored strings must parse back through the run_review entry parsers.
        assert_eq!(
            parse_prompt_profile(Some(&rec.profile)).unwrap(),
            PromptProfile::V2LitReview
        );
        let seeds: Vec<String> = serde_json::from_str(&rec.seed_papers).unwrap();
        assert_eq!(seeds, opts.seed_papers);
        let ids: Vec<String> = serde_json::from_str(&rec.panel_source_ids).unwrap();
        assert_eq!(ids, panel_ids);
    }

    // ── Resume (B4) ────────────────────────────────────────────────────────

    /// RunRecord → ReviewOptions must invert build_run_record: a resumed run
    /// re-enters the engine under exactly the recorded options.
    #[test]
    fn review_options_roundtrip_through_run_record() {
        let opts = ReviewOptions {
            top_k: 25,
            profile: PromptProfile::V2LitReview,
            model: "test/model".into(),
            merger_model: Some("test/merger".into()),
            scope: Scope::CorpusOnly,
            seed_papers: vec!["2401.00001".into(), "10.1000/x".into()],
            embedding_model: "test/embed".into(),
            embedding_dim: 42,
        };
        let rec = build_run_record(
            "run-1",
            "why?",
            "q-1",
            &opts,
            25,
            &["p1".to_string()],
            "abc1234".into(),
            "2026-07-12T00:00:00+00:00".into(),
        );
        let restored = review_options_from_record(&rec).unwrap();
        assert_eq!(restored.top_k, opts.top_k);
        assert_eq!(restored.profile, opts.profile);
        assert_eq!(restored.model, opts.model);
        assert_eq!(restored.merger_model, opts.merger_model);
        assert_eq!(restored.scope, opts.scope);
        assert_eq!(restored.seed_papers, opts.seed_papers);
        assert_eq!(restored.embedding_model, opts.embedding_model);
        assert_eq!(restored.embedding_dim, opts.embedding_dim);

        // corpus+web is the other canonical scope string.
        let rec2 = build_run_record(
            "run-2",
            "why?",
            "q-2",
            &ReviewOptions { scope: Scope::CorpusPlusWeb, ..ReviewOptions::default() },
            10,
            &[],
            "abc1234".into(),
            "2026-07-12T00:00:00+00:00".into(),
        );
        assert_eq!(
            review_options_from_record(&rec2).unwrap().scope,
            Scope::CorpusPlusWeb
        );
    }

    /// Unknown stored values must bail, never silently run under different
    /// options.
    #[test]
    fn review_options_from_record_rejects_corrupt_fields() {
        let base = build_run_record(
            "run-1",
            "why?",
            "q-1",
            &ReviewOptions::default(),
            10,
            &[],
            "abc1234".into(),
            "2026-07-12T00:00:00+00:00".into(),
        );

        let mut bad_scope = base.clone();
        bad_scope.scope = "corpus only".into();
        assert!(review_options_from_record(&bad_scope).is_err());

        let mut bad_profile = base.clone();
        bad_profile.profile = "v9/bogus".into();
        assert!(review_options_from_record(&bad_profile).is_err());

        let mut bad_seeds = base;
        bad_seeds.seed_papers = "{not json".into();
        assert!(review_options_from_record(&bad_seeds).is_err());
    }

    /// Test-fixture StageCheckpoint.
    fn cp(stage: &str, payload: String, code_version: &str) -> StageCheckpoint {
        StageCheckpoint {
            run_id: "run-1".into(),
            stage: stage.into(),
            payload,
            format: "json".into(),
            code_version: code_version.into(),
            created_at: "2026-07-12T00:00:00+00:00".into(),
        }
    }

    /// ResumeState assembly: graph/synthesis decode as JSON objects, the
    /// narrative decodes as a JSON-quoted string, and the restored
    /// checkpoints' code_versions are collected.
    #[test]
    fn resume_state_assembles_from_checkpoint_payloads() {
        let graph = ArgumentationGraph::new("s1", "r1", "q1", "m", "p1");
        let graph_json = serde_json::to_string(&graph).unwrap();
        // Narrative payloads are serde_json strings (quoted), per B2.
        let narrative_json = serde_json::to_string(&"The narrative.".to_string()).unwrap();
        assert!(narrative_json.starts_with('"'), "fixture must be a quoted JSON string");

        let (state, versions) = resume_state_from_checkpoints(
            Some(cp("graph", graph_json, "aaa1111")),
            None,
            Some(cp("narrative", narrative_json, "bbb2222")),
        );
        assert_eq!(state.graph.as_ref().map(|g| g.question_id.as_str()), Some("q1"));
        assert!(state.synthesis.is_none());
        assert_eq!(state.narrative.as_deref(), Some("The narrative."));
        assert_eq!(versions, vec!["aaa1111".to_string(), "bbb2222".to_string()]);
    }

    /// A corrupt payload is treated as absent (stage re-runs) and contributes
    /// no code_version — never fatal.
    #[test]
    fn resume_state_treats_corrupt_payload_as_absent() {
        let (state, versions) = resume_state_from_checkpoints(
            Some(cp("graph", "{definitely not json".into(), "aaa1111")),
            Some(cp("synthesis", "[3, 4]".into(), "bbb2222")), // valid JSON, wrong shape
            None,
        );
        assert!(state.graph.is_none());
        assert!(state.synthesis.is_none());
        assert!(state.narrative.is_none());
        assert!(versions.is_empty(), "corrupt checkpoints must not report a code_version");
    }

    /// #11: losses saved with a checkpoint come back on resume, once each.
    #[test]
    fn resume_state_restores_saved_degradations() {
        let graph = ArgumentationGraph::new("s1", "r1", "q1", "m", "p1");
        let lossy = serde_json::json!({"artifact": graph, "degradations": ["a"]}).to_string();
        let narrative = r#"{"artifact":"The narrative.","degradations":["a","b"]}"#;
        let (state, versions) = resume_state_from_checkpoints(
            Some(cp("graph", lossy, "v1")),
            None,
            Some(cp("narrative", narrative.into(), "v1")),
        );
        assert_eq!(state.graph.unwrap().question_id, "q1");
        assert_eq!(state.narrative.as_deref(), Some("The narrative."));
        assert_eq!(state.degradations, vec!["a", "b"]);
        assert_eq!(versions.len(), 2);
    }

    /// code_version note: silent on match, named on mismatch, distinct
    /// versions deduped in first-seen order.
    #[test]
    fn code_version_mismatch_note_fires_only_on_mismatch() {
        let same = vec!["head1".to_string(), "head1".to_string()];
        assert_eq!(code_version_mismatch_note(&same, "head1"), None);
        assert_eq!(code_version_mismatch_note(&[], "head1"), None);

        let mixed = vec!["old1".to_string(), "head1".to_string(), "old1".to_string()];
        assert_eq!(
            code_version_mismatch_note(&mixed, "head1").as_deref(),
            Some("resumed from checkpoints written at code_version old1; emit stamps current HEAD head1")
        );

        let two_olds = vec!["old1".to_string(), "old2".to_string()];
        assert_eq!(
            code_version_mismatch_note(&two_olds, "head1").as_deref(),
            Some(
                "resumed from checkpoints written at code_version old1, old2; emit stamps \
                 current HEAD head1"
            )
        );
    }

    /// The notice gives the number and the ids, and the run still exits 0.
    #[test]
    fn uncovered_papers_are_a_note_with_number_and_ids() {
        let ids = ["arxiv:1".to_string(), "s2:2".to_string()];
        let (degraded, notice) = fold_note(false, String::new(), uncovered_papers_note(&ids));
        assert!(!degraded);
        assert_eq!(
            notice,
            "⚠ Synthesis note: papers read but not cited by any claim: 2 (arxiv:1, s2:2)"
        );
        assert_eq!(uncovered_papers_note(&[]), None);

        // The review publishes its notes, so a file keeps its folder private.
        let public = [("local:Client/plan.pdf".to_string(), "local:plan.pdf".to_string())];
        let ids = public_names(&["local:Client/plan.pdf".to_string()], &public);
        assert!(uncovered_papers_note(&ids).unwrap().ends_with("1 (local:plan.pdf)"));
    }

    // ── C3: engine degradations fold into degraded + notice ──────────────────

    /// A result built from an engine run WITH degradations must come out
    /// degraded, with the reason in the notice under the house prefix.
    #[test]
    fn fold_engine_degradations_flips_degraded_and_prefixes() {
        let reason = "bibliography write failed at stage graph step 0: DB locked".to_string();
        let (degraded, notice) =
            fold_engine_degradations(false, String::new(), &[reason.clone()]);
        assert!(degraded, "C3: engine degradations must set degraded=true");
        assert!(
            notice.starts_with("⚠ Synthesis degraded: "),
            "C3: notice must lead with the house prefix, got {notice:?}"
        );
        assert!(notice.contains(&reason), "C3: notice must carry the reason verbatim");
    }

    /// When an earlier notice already leads, degradation reasons append with
    /// the house "; " separator — never replacing it. Duplicates fold away and
    /// the shown reasons cap at MAX_DEGRADATION_REASONS + "and N more".
    #[test]
    fn fold_engine_degradations_appends_dedups_and_caps() {
        let reasons: Vec<String> = vec![
            "stage narrative trajectory 0 truncated by wall-clock guard".into(),
            "stage narrative trajectory 0 truncated by wall-clock guard".into(), // dup — dropped
            "stage narrative trajectory 1 truncated by wall-clock guard".into(),
            "stage narrative trajectory 2 truncated by wall-clock guard".into(),
            "stage narrative trajectory 3 truncated by wall-clock guard".into(),
            "stage narrative trajectory 4 truncated by wall-clock guard".into(),
        ];
        let prior = "⚠ Synthesis degraded (partial sources): arXiv lane down".to_string();
        let (degraded, notice) = fold_engine_degradations(true, prior.clone(), &reasons);
        assert!(degraded);
        assert!(
            notice.starts_with(&format!("{prior}; ")),
            "C3: reasons are appended, never replacing the earlier notice: {notice:?}"
        );
        assert!(notice.contains("trajectory 0"));
        assert!(
            notice.contains("(and 2 more)"),
            "C3: 5 unique reasons cap at 3 shown + 'and 2 more', got {notice:?}"
        );
        assert!(
            !notice.contains("trajectory 4"),
            "C3: reasons past the cap must fold into the count, got {notice:?}"
        );
    }

    /// No degradations → pass-through: a clean run stays clean.
    #[test]
    fn fold_engine_degradations_passthrough_when_clean() {
        let (degraded, notice) = fold_engine_degradations(false, String::new(), &[]);
        assert!(!degraded);
        assert!(notice.is_empty());

        // Existing degraded state passes through untouched too.
        let (degraded, notice) =
            fold_engine_degradations(true, "⚠ Synthesis degraded: x".into(), &[]);
        assert!(degraded);
        assert_eq!(notice, "⚠ Synthesis degraded: x");
    }

    // ── Note-class notices: inform, never degrade ─────────────────────────────

    /// Every text gets the same vector, so any query finds every chunk.
    struct FlatEmbedder;

    #[async_trait::async_trait]
    impl base::EmbeddingService for FlatEmbedder {
        async fn embed(&self, _: &str, _: EmbeddingTask) -> base::AlzinaResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }
        async fn embed_batch(
            &self,
            texts: &[String],
            _: EmbeddingTask,
        ) -> base::AlzinaResult<Vec<Vec<f32>>> {
            Ok(vec![vec![1.0, 0.0, 0.0, 0.0]; texts.len()])
        }
        fn dimensions(&self) -> usize {
            4
        }
    }

    /// A gap search must hand the model the stored chunk, not its preview.
    #[tokio::test]
    async fn local_gap_search_returns_the_chunk_not_its_preview() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("lit.db");
        let mut ctx = LitContext::open(crate::context::ContextConfig {
            embedding_dim: 4,
            rerank_model: None,
            ..crate::context::ContextConfig::new(&db, "unused".into())
        })
        .await
        .unwrap();
        ctx.embedder = Arc::new(FlatEmbedder);
        let text = format!("{}The finding is here.", "Some words come first. ".repeat(130));
        assert!(text.len() > 3_000);
        sqlx::query(
            "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at) \
             VALUES ('arxiv:2501.00001', 'arxiv', 'T', '', '[]', '')",
        )
        .execute(ctx.lit_pool.as_ref())
        .await
        .unwrap();
        let chunk = search::LitChunk {
            section: "1 Results".into(),
            section_id: String::new(),
            content: text.clone(),
            chunk_index: 1,
        };
        search::persist_chunks_for_paper(
            &ctx.lit_pool, &ctx.lit_store, &FlatEmbedder, "arxiv:2501.00001", "arxiv", "T",
            None, &[chunk],
        )
        .await
        .unwrap();

        let (hits, notice, _) =
            run_three_lane_fusion(&ctx, "query", 10, RetrievalPolicy::LocalOnly).await;
        assert!(notice.is_empty());
        assert_eq!(hits[0].content_preview.len(), 200, "the reranker's input is unchanged");
        let (contexts, _) = gap_contexts(hits);

        assert_eq!(contexts.len(), 1);
        assert_eq!(contexts[0].content, text);
    }

    /// Finds a gap in every draft and records the prompts that resolve them.
    #[derive(Default)]
    struct GapExecutor(std::sync::Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl orchestration::executor::AgentExecutor for GapExecutor {
        async fn execute(
            &self,
            _: &base::identity::AgentId,
            instruction: &str,
            _: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            Ok(match task {
                "extract_single" => {
                    "<graph><node id=\"C1\" type=\"claim\"><text>A claim</text>\
                     <quote>The finding is here.</quote></node></graph>"
                }
                "synthesis_draft" | "synthesis_merger" => {
                    "<synthesis><claims><claim id=\"C1\"><text>A claim</text>\
                     <agreement_level>consensus</agreement_level>\
                     <sources><source id=\"arxiv:2501.00000\"/><source id=\"arxiv:2501.00001\"/></sources>\
                     <quotes><quote source=\"arxiv:2501.00000\">The finding is here.</quote>\
                     <quote source=\"arxiv:2501.00001\">Nobody wrote this.</quote></quotes>\
                     </claim></claims></synthesis>"
                }
                "gap_identify" => {
                    "<gaps><gap><description>D</description><query>Q</query></gap></gaps>"
                }
                "gap_resolve" | "gap_resolve_patch" => {
                    self.0.lock().unwrap().push(instruction.to_string());
                    "<graph/>"
                }
                "write_review" => "A claim [C1].",
                _ => "<fitness_evaluation><score>4</score><rationale>r</rationale></fitness_evaluation>",
            }
            .to_string())
        }
    }

    /// A whole run, with the model stubbed: the gap prompts carry the stored
    /// text past the preview, the notice reports each loss, and the log says at
    /// each step how much of each paper the store holds.
    #[tokio::test]
    async fn a_run_sends_whole_passages_and_reports_what_it_lost() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("lit.db");
        let mut ctx = LitContext::open(crate::context::ContextConfig {
            embedding_dim: 4,
            rerank_model: None,
            ..crate::context::ContextConfig::new(&db, "unused".into())
        })
        .await
        .unwrap();
        ctx.embedder = Arc::new(FlatEmbedder);
        let executor = Arc::new(GapExecutor::default());
        ctx.executor = executor.clone();
        // Nine papers of 7,840 characters: more than one gap prompt may hold.
        let text = format!("{}The finding is here.", "Some words come first. ".repeat(340));
        for i in 0..9 {
            let id = format!("arxiv:2501.{i:05}");
            sqlx::query(
                "INSERT INTO papers (paper_id, source, title, abstract, url, authors, fetched_at, \
                     fulltext_status) VALUES (?, 'arxiv', 'T', 'Lost.', '', '[]', '', ?)",
            )
            .bind(&id)
            .bind(if i == 0 { "indexed" } else { "none" })
            .execute(ctx.lit_pool.as_ref())
            .await
            .unwrap();
            let chunk = search::LitChunk {
                section: "1 Results".into(),
                section_id: String::new(),
                content: text.clone(),
                chunk_index: 1,
            };
            search::persist_chunks_for_paper(
                &ctx.lit_pool, &ctx.lit_store, &FlatEmbedder, &id, "arxiv", "T", None, &[chunk],
            )
            .await
            .unwrap();
        }
        let ids = ["arxiv:2501.00000".to_string(), "arxiv:2501.00001".to_string()];
        let panel = panel_from_source_ids(&ctx.lit_pool, &ids).await.unwrap();
        let opts = ReviewOptions { scope: Scope::CorpusOnly, ..ReviewOptions::default() };

        let result = run_engine_and_finish(
            &ctx,
            "question",
            &opts,
            "run-1".into(),
            "q-1",
            panel,
            ResumeState::default(),
            PreNotices::default(),
            std::time::Instant::now(),
        )
        .await
        .unwrap();

        let held: std::collections::BTreeSet<_> = TEXT_HELD_LINES.take().into_iter().collect();
        let want = [
            ("gap", [8, 1, 0], None),
            ("graph", [8, 1, 0], Some([(1, 0), (1, 0), (0, 0)])),
            ("panel", [1, 1, 0], None),
            ("review", [1, 1, 0], Some([(0, 1), (1, 0), (0, 0)])),
            ("store", [8, 1, 0], None),
        ];
        assert_eq!(held.into_iter().collect::<Vec<_>>(), want.map(|(s, p, q)| (s.to_string(), p, q)));

        let prompts = executor.0.lock().unwrap();
        assert!(!prompts.is_empty(), "the gap must reach a prompt");
        for prompt in prompts.iter() {
            assert!(prompt.contains("The finding is here."), "a preview reached the prompt");
        }
        for note in [
            "the first search chose 2 papers, and the run had the full text of 1",
            "found by gap searches did not fit in a prompt",
            "9 paper(s) in this store cannot be found by their abstract",
        ] {
            assert!(result.notice.contains(note), "{note:?} is missing: {}", result.notice);
            assert!(result.review_markdown.contains(note), "{note:?} is not in review.md");
            assert!(result.synthesis_yaml.contains(note), "{note:?} is not in synthesis.yaml");
        }
    }

    /// Whole chunks, best first, up to the limit; the rest are counted. The
    /// limit counts characters, not bytes, and never cuts a text.
    #[test]
    fn gap_text_is_whole_chunks_best_first() {
        let sizes = [8_000; 9].into_iter().chain([4_000, 1]);
        let hits: Vec<FusedHit> = sizes
            .enumerate()
            .map(|(i, n)| FusedHit {
                content: "字".repeat(n),
                ..synthetic_hits_for_ids(&[format!("arxiv:{i}")]).remove(0)
            })
            .collect();

        let (contexts, n_left_out) = gap_contexts(hits);

        let sent: Vec<_> =
            contexts.iter().map(|c| (c.source_id.as_str(), c.content.chars().count())).collect();
        let mut want: Vec<_> = ["arxiv:0", "arxiv:1", "arxiv:2", "arxiv:3", "arxiv:4", "arxiv:5", "arxiv:6"]
            .map(|id| (id, 8_000))
            .to_vec();
        want.push(("arxiv:9", 4_000));
        assert_eq!(sent, want);
        assert_eq!(n_left_out, 3);
    }

    #[test]
    fn partial_coverage_is_reported_as_a_ratio() {
        let note = partial_coverage_note(5, 8).unwrap();
        assert!(note.starts_with("the first search chose 8 papers, and the run had the full text of 5"), "{note}");
        assert_eq!(partial_coverage_note(8, 8), None);
        assert_eq!(partial_coverage_note(0, 8), None);
    }

    /// Regression: a note alone (topicality gate, seed resolution) must NOT
    /// flip `degraded` — note-only runs are clean and exit 0.
    #[test]
    fn fold_note_never_flips_degraded() {
        let (degraded, notice) = fold_note(
            false,
            String::new(),
            Some("topicality gate dropped 2 off-topic source(s)".into()),
        );
        assert!(!degraded, "a note alone must not degrade the run");
        assert!(
            notice.starts_with("⚠ Synthesis note: "),
            "a leading note takes the note prefix, got {notice:?}"
        );
        assert!(notice.contains("topicality gate dropped 2 off-topic source(s)"));
    }

    /// A note appends to an existing degraded notice without touching the flag.
    #[test]
    fn fold_note_appends_and_preserves_degraded() {
        let prior = "⚠ Synthesis degraded: x".to_string();
        let (degraded, notice) = fold_note(true, prior.clone(), Some("seed note".into()));
        assert!(degraded, "an existing degraded flag passes through");
        assert_eq!(notice, format!("{prior}; seed note"));

        // No note → pure pass-through.
        let (degraded, notice) = fold_note(false, String::new(), None);
        assert!(!degraded);
        assert!(notice.is_empty());
    }

    /// Two notes chain: the second appends to the first, still not degraded.
    #[test]
    fn fold_note_chains_notes_without_degrading() {
        let (degraded, notice) = fold_note(false, String::new(), Some("topicality".into()));
        let (degraded, notice) = fold_note(degraded, notice, Some("seed".into()));
        assert!(!degraded);
        assert_eq!(notice, "⚠ Synthesis note: topicality; seed");
    }

    /// #11: a refusal at the topicality gate must end the run before the panel
    /// is recorded: a resume would use the unscreened panel and not say so. An
    /// ordinary failure still keeps every source and says that.
    #[tokio::test]
    async fn refused_account_at_the_topicality_gate_records_no_run() {
        use async_trait::async_trait;
        use base::error::AlzinaError;

        struct FlatEmbedder;
        #[async_trait]
        impl base::EmbeddingService for FlatEmbedder {
            async fn embed(&self, _t: &str, _k: EmbeddingTask) -> base::AlzinaResult<Vec<f32>> {
                Ok(vec![0.5; 8])
            }
            async fn embed_batch(
                &self,
                texts: &[String],
                _k: EmbeddingTask,
            ) -> base::AlzinaResult<Vec<Vec<f32>>> {
                Ok(vec![vec![0.5; 8]; texts.len()])
            }
            fn dimensions(&self) -> usize {
                8
            }
        }
        /// Every model call fails, and the tasks are recorded in order.
        struct Down {
            refused: bool,
            tasks: std::sync::Mutex<Vec<String>>,
        }
        #[async_trait]
        impl AgentExecutor for Down {
            async fn execute(
                &self,
                _a: &base::identity::AgentId,
                _i: &str,
                _m: &str,
                task: &str,
            ) -> base::AlzinaResult<String> {
                self.tasks.lock().unwrap().push(task.to_string());
                Err(if self.refused {
                    AlzinaError::AccountRejected("HTTP 402".into())
                } else {
                    AlzinaError::Orchestration("HTTP 503: <html>down</html>".into())
                })
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let docs = tmp.path().join("docs");
        std::fs::create_dir(&docs).unwrap();
        for (name, text) in [
            ("thaw.md", "Permafrost thaw releases methane under warming. "),
            ("food.md", "Canned food shelf life depends on heat and storage. "),
        ] {
            std::fs::write(docs.join(name), text.repeat(20)).unwrap();
        }
        let db = Box::leak(tmp.path().join("t.db").into_boxed_path());
        let mut cfg = crate::context::ContextConfig::new(db, "k".into());
        cfg.embedding_dim = 8;
        cfg.rerank_model = None;
        let mut ctx = LitContext::open(cfg).await.unwrap();
        ctx.embedder = Arc::new(FlatEmbedder);
        assert_eq!(crate::ingest::ingest_dir(&docs, &ctx).await.unwrap().files_ingested, 2);
        let opts = ReviewOptions {
            scope: Scope::CorpusOnly,
            embedding_dim: 8,
            ..ReviewOptions::default()
        };

        for refused in [true, false] {
            let model = Arc::new(Down { refused, tasks: Default::default() });
            ctx.executor = model.clone();
            let result =
                run_review("Does permafrost thaw release methane?", &opts, &ctx).await.unwrap();
            let tasks = model.tasks.lock().unwrap().clone();
            assert_eq!(tasks[0], "topicality_gate", "the gate must have run");
            assert_eq!(tasks.len() == 1, refused, "{tasks:?}");
            assert!(result.degraded);
            let store = SqliteCheckpointStore::new((*ctx.lit_pool).clone());
            let recorded = store.load_run(&result.run_id).await.unwrap().is_some();
            assert_eq!(recorded, !refused, "{}", result.notice);
            if refused {
                assert!(result.notice.contains("model account rejected"), "{}", result.notice);
            } else {
                // The failed run names its own cause. The resume reports this one.
                let kept = stored_notices(&store, &result.run_id).await.gate_failure.unwrap();
                assert!(kept.contains("all sources kept"), "{kept}");
                assert_eq!(result.notice.matches("HTTP 503").count(), 1, "{}", result.notice);
                assert!(!result.notice.contains("<html>"), "{}", result.notice);
                let command = format!("Resume with: espigue resume {}", result.run_id);
                assert!(result.notice.ends_with(&command), "{}", result.notice);
            }
        }
    }

    /// #11: the seed query passes a refusal up too. Only the function is tested:
    /// the step after it searches the web.
    #[tokio::test]
    async fn refused_account_at_the_seed_query_is_an_error() {
        struct Fails(bool);
        #[async_trait::async_trait]
        impl AgentExecutor for Fails {
            async fn execute(
                &self,
                _a: &base::identity::AgentId,
                _i: &str,
                _m: &str,
                _t: &str,
            ) -> base::AlzinaResult<String> {
                Err(if self.0 {
                    base::error::AlzinaError::AccountRejected("HTTP 402".into())
                } else {
                    base::error::AlzinaError::Orchestration("HTTP 503".into())
                })
            }
        }
        let refused: Arc<dyn AgentExecutor> = Arc::new(Fails(true));
        let result = decompose_seed_queries(&refused, "the question", "m").await;
        assert!(matches!(result, Err(base::error::AlzinaError::AccountRejected(_))), "{result:?}");

        let outage: Arc<dyn AgentExecutor> = Arc::new(Fails(false));
        let queries = decompose_seed_queries(&outage, "the question", "m").await.unwrap();
        assert_eq!(queries, vec!["the question"]);
    }

    /// A run loses something before the engine, loses a trajectory in Stage 1,
    /// and dies in Stage 2. Its graph also holds a verdict that is now wrong.
    /// The resumed review gives each loss once, and counts the checked quote,
    /// which replaces one that the model made up.
    #[tokio::test]
    async fn a_resumed_review_gives_each_loss_once_and_counts_rechecked_quotes() {
        use base::error::AlzinaError;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        const QUOTE: &str = "Permafrost thaw releases methane under warming in every year of the study.";
        #[derive(Default)]
        struct Model {
            healthy: AtomicBool,
            gaps_asked: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl AgentExecutor for Model {
            async fn execute(
                &self,
                _: &base::identity::AgentId,
                _: &str,
                _: &str,
                task: &str,
            ) -> base::AlzinaResult<String> {
                let healthy = self.healthy.load(Ordering::SeqCst);
                let lost = match task {
                    "topicality_gate" | "synthesis_draft" => !healthy,
                    "gap_identify" => self.gaps_asked.fetch_add(1, Ordering::SeqCst) == 0,
                    _ => false,
                };
                if lost {
                    return Err(AlzinaError::Orchestration(format!("{task} is down")));
                }
                Ok(match task {
                    "extract_single" => format!(
                        "<graph><node id=\"n1\"><text>Permafrost thaw releases methane under warming.</text><quote>{QUOTE}</quote></node></graph>"
                    ),
                    "gap_identify" | "synthesis_gap_identify" => "<gaps></gaps>".into(),
                    t if t.starts_with("synthesis") => "<synthesis><narrative>N [C1].</narrative><claims>\
                        <claim id=\"C1\"><text>Permafrost thaw releases methane under warming.</text>\
                        <sources><source id=\"local:thaw.md\"/></sources>\
                        <quotes><quote source=\"local:thaw.md\">Not in the file.</quote></quotes></claim></claims></synthesis>".into(),
                    "write_review" => "Thaw releases methane [C1].".into(),
                    _ => "<fitness_evaluation><score>4</score></fitness_evaluation>".into(),
                })
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let docs = tmp.path().join("docs");
        std::fs::create_dir(&docs).unwrap();
        std::fs::write(docs.join("thaw.md"), format!("{QUOTE} ").repeat(9)).unwrap();
        std::fs::write(docs.join("food.md"), "Canned food keeps for years. ".repeat(20)).unwrap();
        let db = tmp.path().join("t.db");
        let mut ctx = LitContext::open(crate::context::ContextConfig {
            embedding_dim: 4,
            rerank_model: None,
            ..crate::context::ContextConfig::new(&db, "unused".into())
        })
        .await
        .unwrap();
        ctx.embedder = Arc::new(FlatEmbedder);
        let model = Arc::new(Model::default());
        ctx.executor = model.clone();
        crate::ingest::ingest_dir(&docs, &ctx).await.unwrap();
        let opts = ReviewOptions {
            scope: Scope::CorpusOnly,
            embedding_dim: 4,
            ..ReviewOptions::default()
        };

        let first = run_review("Does thaw release methane?", &opts, &ctx).await.unwrap();
        assert!(first.review_markdown.is_empty(), "stage 2 is down");
        // As if an older rule had rejected the quotes.
        let changed = sqlx::query(
            "UPDATE run_checkpoints SET payload = replace(payload, '\"verified\"', '\"absent\"') \
             WHERE stage = 'graph' AND payload LIKE '%\"verified\"%'",
        )
        .execute(ctx.lit_pool.as_ref())
        .await
        .unwrap();
        assert_eq!(changed.rows_affected(), 1);

        model.healthy.store(true, Ordering::SeqCst);
        let resumed = resume_review(&first.run_id, &ctx).await.unwrap();
        let yaml: serde_yaml::Value = serde_yaml::from_str(&resumed.synthesis_yaml).unwrap();
        let losses: Vec<String> = serde_yaml::from_value(yaml["run"]["losses"].clone()).unwrap();
        for loss in ["the check for off-topic papers did not work", "stopped refining after 0 of 2"] {
            assert_eq!(losses.iter().filter(|l| l.contains(loss)).count(), 1, "{loss}: {losses:?}");
            assert_eq!(resumed.notice.matches(loss).count(), 1, "{loss}: {}", resumed.notice);
        }
        assert!(!resumed.notice.contains("is down"), "the raw error got out: {}", resumed.notice);
        assert!(resumed.degraded);
        assert_eq!(resumed.quoted_citations, (1, 1), "{}", resumed.synthesis_yaml);
    }
}
