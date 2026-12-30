//! Stage-2 synthesis task implementations.
//!
//! Implements the stage-task traits over `SynthesisArtifact` for the TTD
//! Stage-2 synthesis pipeline. Mirrors `consensus/src/consensus/diffusion/
//! synthesis_tasks.py`.
//!
//! ## use_graph_draft branch (synthesis_tasks.py:131-133)
//!
//! When an `ArgumentationGraph` is present and `use_graph_draft=true` (the
//! consensus default), `SynthesisDraftGen::generate` picks the `draft_graph`
//! prompt that seeds the synthesis from the graph structure rather than the
//! raw expert prose. When `graph=None`, it falls back to `draft`.
//!
//! ## Heuristic fallbacks
//!
//! Both gap-identify and gap-resolve have heuristic fallbacks:
//! - `_heuristic_identify` fires when `gap_identify` returns no gaps or parse
//!   fails (synthesis_tasks.py:424-430).
//! - `_heuristic_resolve` finds single-source claims and marks them for
//!   additional evidence (synthesis_tasks.py:432-614).
//!
//! ## Trust boundary (T-23-07)
//!
//! Retrieved text and `ExpertResponse.prose` stay in the data section of
//! rendered prompts — never the instruction position (mirrors Phase 22 adapter).

use std::sync::Arc;

use async_trait::async_trait;

use crate::adapter::ExpertResponse;
use crate::executor::AgentExecutor;
use crate::ttd::artifact::{ArgumentationGraph, Gap, SynthesisArtifact};
use crate::ttd::config::TtdConfig;
use crate::ttd::fitness::{is_valid_synthesis, is_valid_v2, traceability_veto_synthesis, FitnessEval};
use crate::ttd::mod_types::TtdError;
use crate::ttd::stages::{DraftGen, EvalFitness, GapIdentify, GapResolve, Merger, RetrievedContext};
use crate::ttd::state::IdentifiedGap;
use crate::ttd::term_sheet::{normalise_support_level, PromptProfile};
use crate::ttd::weights::{SYNTHESIS_WEIGHTS, V2_SYNTHESIS_WEIGHTS};

// ── SynthesisDraftGen ──────────────────────────────────────────────────────────

/// Stage-2 draft generation: seeded from the Stage-1 argumentation graph.
///
/// When `graph` is `Some`, the draft uses `draft_graph.mustache` (the consensus
/// default: `use_graph_draft=true`, synthesis_tasks.py:131-133). When `graph`
/// is `None`, falls back to `draft.mustache`.
///
/// The Stage-1 `ArgumentationGraph` must be threaded in here — NOT omitted
/// (Anti-Pattern "Stage threading omission").
pub struct SynthesisDraftGen {
    /// Agent ID for synthesis draft spawns.
    pub agent_id: String,
    /// Model to use for synthesis spawns.
    pub model: String,
    /// Prompt version string for provenance stamping.
    pub prompt_version: String,
    /// Stage-1 argumentation graph (None → fall back to plain draft).
    /// The consensus default is `use_graph_draft=True` — this field should
    /// normally be `Some`.
    pub graph: Option<ArgumentationGraph>,
    /// Prompt/schema dialect. Defaults to V1Delphi — existing callers unaffected.
    pub profile: PromptProfile,
}

impl SynthesisDraftGen {
    pub fn new(
        agent_id: impl Into<String>,
        model: impl Into<String>,
        prompt_version: impl Into<String>,
        graph: Option<ArgumentationGraph>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            model: model.into(),
            prompt_version: prompt_version.into(),
            graph,
            profile: PromptProfile::V1Delphi, // default: backward compat
        }
    }

    /// Set the prompt/schema profile (consuming builder, matches EngineConfig pattern).
    pub fn with_profile(mut self, profile: PromptProfile) -> Self {
        self.profile = profile;
        self
    }
}

#[async_trait]
impl DraftGen<SynthesisArtifact> for SynthesisDraftGen {
    /// Generate one synthesis draft.
    ///
    /// Picks `draft_graph` when `self.graph.is_some()` (use_graph_draft=true,
    /// the consensus default). Falls back to `draft` when graph is None.
    async fn generate(
        &self,
        inputs: &[ExpertResponse],
        executor: &Arc<dyn AgentExecutor>,
        config: &TtdConfig,
        persona_prompt: Option<&str>,
        sampling: Option<crate::executor::SamplingParams>,
    ) -> Result<SynthesisArtifact, TtdError> {
        use crate::ttd::prompts::synthesis::{
            render_synthesis_draft, render_synthesis_draft_graph,
            SynthesisDraftGraphInput, SynthesisDraftInput,
        };
        use base::identity::AgentId;

        // The caller's research question, when supplied, fills the prompt's
        // "## Research question" slot; empty keeps the pre-question
        // placeholder (byte-stable for existing callers).
        let question = config.question.trim();

        // use_graph_draft branch (synthesis_tasks.py:131-133):
        // Pick draft_graph when self._graph is not None.
        // B2: fork on profile — V2LitReview uses lit_review:: render functions.
        // Decision 0: v3 = v2 at Stage 2 (long-form changes Stage-3 shape only).
        let prompt = match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                // v2 path: paper-framing, no Delphi dressing, guards, quality gate.
                if let Some(ref graph) = self.graph {
                    tracing::debug!(
                        n_nodes = graph.nodes.len(),
                        "SynthesisDraftGen: v2 graph-based draft"
                    );
                    let question = if question.is_empty() {
                        format!("Synthesise the argumentation graph from {} papers", inputs.len())
                    } else {
                        question.to_string()
                    };
                    crate::ttd::prompts::lit_review::render_synthesis_draft_graph_v2(
                        &question,
                        graph,
                        inputs,
                        "500-800",
                    )
                } else {
                    tracing::debug!("SynthesisDraftGen: v2 plain draft");
                    crate::ttd::prompts::lit_review::render_synthesis_draft_v2(
                        if question.is_empty() { "Synthesise the papers" } else { question },
                        inputs,
                        "500-800",
                    )
                }
            }
            PromptProfile::V1Delphi => {
                // v1 path (byte-identical to pre-B2).
                if let Some(ref graph) = self.graph {
                    tracing::debug!(
                        n_nodes = graph.nodes.len(),
                        n_edges = graph.edges.len(),
                        "SynthesisDraftGen: using graph-based draft template (use_graph_draft=true)"
                    );

                    let unverified_nodes: Vec<(String, String)> = graph
                        .nodes
                        .iter()
                        .filter(|n| {
                            n.verification_status
                                .as_deref()
                                .map_or(false, |s| s == "failed" || s == "unverified")
                        })
                        .map(|n| (n.id.clone(), n.claim.chars().take(100).collect()))
                        .collect();

                    render_synthesis_draft_graph(&SynthesisDraftGraphInput {
                        question: format!(
                            "Synthesise the argumentation graph from {} expert responses",
                            inputs.len()
                        ),
                        expert_count: inputs.len(),
                        graph,
                        has_unverified_nodes: !unverified_nodes.is_empty(),
                        unverified_nodes: &unverified_nodes,
                        target_length: "500-800",
                    })
                } else {
                    tracing::debug!(
                        "SynthesisDraftGen: graph is None — using plain draft template (use_graph_draft=false)"
                    );

                    let responses: Vec<(String, Vec<String>)> = inputs
                        .iter()
                        .map(|r| {
                            (
                                r.expert_id.as_str().to_string(),
                                vec![r.prose.clone()],
                            )
                        })
                        .collect();

                    render_synthesis_draft(&SynthesisDraftInput {
                        question: "Synthesise the expert responses".into(),
                        responses: &responses,
                    })
                }
            }
        };

        // EXT-01 Phase 24: when a persona prompt is supplied, prefix it so the
        // trajectory adopts the persona's analytical lens. None → existing template
        // behaviour preserved (Phase 23 reproduction semantics).
        let effective_prompt = if let Some(persona) = persona_prompt {
            format!("{}\n\n---\n\n{}", persona, prompt)
        } else {
            prompt
        };

        // Execute through governed AgentExecutor (ENGINE-05).
        // EXT-01 Phase 24: call execute_with_sampling to thread per-trajectory
        // sampling params to the sidecar. Default impl falls through to execute()
        // when sampling=None (Pitfall 3 — backward compatible).
        let agent_id = AgentId::new(self.agent_id.as_str());
        let output = executor
            .execute_with_sampling(&agent_id, &effective_prompt, &self.model, "synthesis_draft", sampling)
            .await
            .map_err(TtdError::Executor)?;

        // Parse the XML output into a SynthesisArtifact.
        parse_synthesis_reply(&output, &self.model, &self.prompt_version, self.profile)
            .map(|reply| keep_and_report(reply, "draft", config))
    }
}

// ── SynthesisGapIdentify ───────────────────────────────────────────────────────

/// Stage-2 gap identification: identifies 3-5 gaps in one synthesis draft.
///
/// Fires `_heuristic_identify` when the LLM returns no gaps or parse fails
/// (synthesis_tasks.py:424-430). Heuristic rules:
/// - Single-source claims → "Find additional evidence for…"
/// - majority/consensus without counterarguments → "Find dissenting views on…"
/// - agreement > 2× disagreement → "Check for additional areas of disagreement"
/// - No uncertainties → "Identify uncertainties"
pub struct SynthesisGapIdentify {
    pub agent_id: String,
    pub model: String,
    /// Prompt/schema dialect. Defaults to V1Delphi — existing callers unaffected.
    pub profile: PromptProfile,
}

impl SynthesisGapIdentify {
    pub fn new(agent_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            agent_id: agent_id.into(),
            model: model.into(),
            profile: PromptProfile::V1Delphi,
        }
    }

    pub fn with_profile(mut self, profile: PromptProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Heuristic gap identification fallback (synthesis_tasks.py:432-464).
    ///
    /// Returns `IdentifiedGap` where `description == query` (description doubles
    /// as the retrieval query for heuristic gaps).
    fn heuristic_identify(&self, draft: &SynthesisArtifact) -> Vec<IdentifiedGap> {
        let mut gaps: Vec<String> = Vec::new();

        // Single-source claims → request additional evidence
        for claim in &draft.claims {
            if claim.sources.len() == 1 {
                let text_snippet: String = claim.text.chars().take(50).collect();
                gaps.push(format!("Find additional evidence for: {text_snippet}..."));
            }
            // majority/consensus without counterarguments → dissenting views
            if matches!(
                claim.agreement_level.as_deref(),
                Some("consensus") | Some("majority")
            ) && claim.counterarguments.is_empty()
            {
                let text_snippet: String = claim.text.chars().take(50).collect();
                gaps.push(format!("Find dissenting views on: {text_snippet}..."));
            }
        }

        // Agreement vs disagreement imbalance
        if draft.areas_of_agreement.len() > 2 * draft.areas_of_disagreement.len() {
            gaps.push("Check for additional areas of disagreement".into());
        }

        // Missing uncertainties
        if draft.uncertainties.is_empty() {
            gaps.push("Identify uncertainties in the expert responses".into());
        }

        // description doubles as query for heuristic gaps (synthesis_tasks.py:473)
        gaps.into_iter()
            .map(|g| IdentifiedGap {
                description: g.clone(),
                query: g,
            })
            .collect()
    }
}

#[async_trait]
impl GapIdentify<SynthesisArtifact> for SynthesisGapIdentify {
    async fn identify(
        &self,
        draft: &SynthesisArtifact,
        fitness: &FitnessEval,
        executor: &Arc<dyn AgentExecutor>,
        config: &TtdConfig,
    ) -> Result<Vec<IdentifiedGap>, TtdError> {
        use crate::ttd::fitness::generate_feedback;
        use crate::ttd::prompts::synthesis::{render_synthesis_gap_identify, SynthesisGapIdentifyInput};
        use base::identity::AgentId;

        // Build fitness feedback for injection into prompt.
        let fitness_feedback = if config.use_fitness_feedback && !fitness.all_none() {
            Some(generate_feedback(fitness, config.fitness_threshold))
        } else {
            None
        };

        // Decision 0: v3 = v2.
        let prompt = match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                // Serialize the synthesis to XML for the gap identify prompt context.
                // Claims are included with support level and sources — the prompt asks
                // the model to name claims needing stronger support, which it cannot do
                // from the narrative alone.
                let claims_xml: String = draft
                    .claims
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let support = c.support_level.as_deref().unwrap_or("unknown");
                        let sources = c.sources.join(", ");
                        format!(
                            "<claim id=\"C{n}\" support_level=\"{support}\" sources=\"{sources}\">{text}</claim>",
                            n = i + 1,
                            text = c.text,
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let synthesis_xml = format!(
                    "<synthesis>\n<narrative>{}</narrative>\n<claims>\n{}\n</claims>\n</synthesis>",
                    draft.narrative, claims_xml
                );
                crate::ttd::prompts::lit_review::render_synthesis_gap_identify_v2(
                    &synthesis_xml,
                    if config.question.trim().is_empty() {
                        "Identify coverage gaps"
                    } else {
                        config.question.trim()
                    },
                    fitness_feedback.as_deref(),
                )
            }
            PromptProfile::V1Delphi => {
                render_synthesis_gap_identify(&SynthesisGapIdentifyInput {
                    draft,
                    fitness_feedback: fitness_feedback.as_deref(),
                })
            }
        };

        let agent_id = AgentId::new(self.agent_id.as_str());
        let output = executor
            .execute(&agent_id, &prompt, &self.model, "synthesis_gap_identify")
            .await
            .map_err(TtdError::Executor)?;

        // Parse XML gaps response.
        match parse_gaps_xml(&output) {
            Ok(gaps) if !gaps.is_empty() => Ok(gaps),
            Ok(_) => {
                tracing::debug!(
                    "SynthesisGapIdentify: returned no gaps — firing heuristic fallback"
                );
                Ok(self.heuristic_identify(draft))
            }
            Err(e) => {
                tracing::debug!(
                    error = %e,
                    "SynthesisGapIdentify: parse failed — firing heuristic fallback"
                );
                Ok(self.heuristic_identify(draft))
            }
        }
    }
}

// ── SynthesisGapResolve ───────────────────────────────────────────────────────

/// Stage-2 gap resolution: three-tier fallback chain.
///
/// 1. `gap_resolve_patch` (patch-based incremental — default).
/// 2. `gap_resolve` (full regeneration) on parse failure.
/// 3. `_heuristic_resolve` (finds single-source claims) on that failure.
///
/// Empty-retrieved guard lives in `run.rs` — by the time `resolve()` is called,
/// retrieved is guaranteed non-empty.
pub struct SynthesisGapResolve {
    pub agent_id: String,
    pub model: String,
    /// Prompt/schema dialect. Defaults to V1Delphi — existing callers unaffected.
    pub profile: PromptProfile,
}

impl SynthesisGapResolve {
    pub fn new(agent_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            agent_id: agent_id.into(),
            model: model.into(),
            profile: PromptProfile::V1Delphi,
        }
    }

    pub fn with_profile(mut self, profile: PromptProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Heuristic resolve: marks single-source claims with additional sourcing notes.
    ///
    /// Returns the draft with a note added to single-source claims.
    fn heuristic_resolve(
        &self,
        draft: &SynthesisArtifact,
        retrieved: &[RetrievedContext],
    ) -> SynthesisArtifact {
        tracing::debug!(
            n_retrieved = retrieved.len(),
            "SynthesisGapResolve: heuristic_resolve — adding retrieved source IDs to single-source claims"
        );
        let mut refined = draft.clone();
        // Add retrieved source IDs to single-source claims (heuristic resolution).
        let new_source_ids: Vec<String> = retrieved.iter().map(|r| r.source_id.clone()).collect();
        for claim in &mut refined.claims {
            if claim.sources.len() == 1 {
                for sid in &new_source_ids {
                    if !claim.sources.contains(sid) {
                        claim.sources.push(sid.clone());
                    }
                }
            }
        }
        refined
    }
}

#[async_trait]
impl GapResolve<SynthesisArtifact> for SynthesisGapResolve {
    async fn resolve(
        &self,
        draft: &SynthesisArtifact,
        _fitness: &FitnessEval, // Stage 2 resolve is retrieval-driven; fitness ignored (byte-stable)
        gaps: &[IdentifiedGap],
        retrieved: &[RetrievedContext],
        executor: &Arc<dyn AgentExecutor>,
        config: &TtdConfig,
    ) -> Result<SynthesisArtifact, TtdError> {
        use crate::ttd::prompts::synthesis::{
            render_synthesis_gap_resolve, render_synthesis_gap_resolve_patch,
            SynthesisGapResolveInput,
        };
        use base::identity::AgentId;

        let agent_id = AgentId::new(self.agent_id.as_str());

        // Tier 1: patch-based incremental resolve.
        // B2: fork prompt — v2 uses lit_review:: render; v1 path unchanged.
        let retrieved_as_expert: Vec<crate::adapter::ExpertResponse> = retrieved
            .iter()
            .filter_map(|r| {
                // Only build ExpertResponse from retrieved context when provenance is available.
                // Fall back: skip items without a valid source_id for the v2 render path.
                crate::adapter::SourceId::try_new(r.source_id.clone()).ok().map(|sid| {
                    use crate::adapter::ResponseProvenance;
                    crate::adapter::ExpertResponse {
                        expert_id: sid.clone(),
                        prose: r.content.clone(),
                        provenance: ResponseProvenance {
                            source_id: sid,
                            title: r.source_id.clone(), // no title from RetrievedContext
                            year: None,
                            authors: vec![],
                            credibility_tier: search::CredibilityTier::Unknown,
                        },
                    }
                })
            })
            .collect();

        // Decision 0: v3 = v2.
        let patch_prompt = match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                let synthesis_xml = format!("<synthesis><narrative>{}</narrative></synthesis>", draft.narrative);
                let gap_desc = gaps.iter().map(|g| g.description.as_str()).collect::<Vec<_>>().join("; ");
                crate::ttd::prompts::lit_review::render_synthesis_gap_resolve_patch_v2(
                    &synthesis_xml,
                    &gap_desc,
                    &retrieved_as_expert,
                    "500-800",
                )
            }
            PromptProfile::V1Delphi => {
                render_synthesis_gap_resolve_patch(&SynthesisGapResolveInput {
                    draft,
                    gaps,
                    retrieved,
                    fitness_feedback: None,
                })
            }
        };

        let patch_output = executor
            .execute(&agent_id, &patch_prompt, &self.model, "synthesis_gap_resolve_patch")
            .await
            .map_err(TtdError::Executor)?;

        match apply_synthesis_patch(draft, &patch_output) {
            Ok(refined) => return Ok(refined),
            Err(patch_err) => {
                // #24: the v2/v3 prompt asks for a full <synthesis>, not a
                // <patch>. Use that answer instead of paying for it twice.
                // One without claims would wipe the draft, so ask again.
                if extract_xml_block(&patch_output, "patch").is_none() {
                    let full = parse_synthesis_reply(
                        &patch_output, &self.model, &draft.prompt_version, self.profile,
                    );
                    if let Some(refined) = full.ok().filter(|(s, _)| !s.claims.is_empty()) {
                        return Ok(keep_and_report(refined, "refinement", config));
                    }
                }
                tracing::debug!(
                    error = %patch_err,
                    "SynthesisGapResolve: patch failed — trying full-regen fallback"
                );
            }
        }

        // Tier 2: full regeneration.
        // Decision 0: v3 = v2.
        let full_prompt = match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                let synthesis_xml = format!("<synthesis><narrative>{}</narrative></synthesis>", draft.narrative);
                let gap_desc = gaps.iter().map(|g| g.description.as_str()).collect::<Vec<_>>().join("; ");
                crate::ttd::prompts::lit_review::render_synthesis_gap_resolve_full_v2(
                    &synthesis_xml,
                    &gap_desc,
                    &retrieved_as_expert,
                    "500-800",
                )
            }
            PromptProfile::V1Delphi => {
                render_synthesis_gap_resolve(&SynthesisGapResolveInput {
                    draft,
                    gaps,
                    retrieved,
                    fitness_feedback: None,
                })
            }
        };

        let full_output = executor
            .execute(&agent_id, &full_prompt, &self.model, "synthesis_gap_resolve")
            .await
            .map_err(TtdError::Executor)?;

        match parse_synthesis_reply(&full_output, &self.model, &draft.prompt_version, self.profile) {
            Ok(refined) => Ok(keep_and_report(refined, "refinement", config)),
            Err(full_err) => {
                tracing::debug!(
                    error = %full_err,
                    "SynthesisGapResolve: full-regen failed — using heuristic_resolve"
                );
                // Tier 3: heuristic fallback
                Ok(self.heuristic_resolve(draft, retrieved))
            }
        }
    }
}

// ── SynthesisMerger ───────────────────────────────────────────────────────────

/// Stage-2 merger: folds sorted candidates into one synthesis via a governed spawn.
///
/// Receives candidates in best-first order from `sort_candidates_best_first`.
/// Calls the `Synthesise` merger prompt to fold them into the final synthesis.
pub struct SynthesisMerger {
    pub agent_id: String,
    pub model: String,
    pub prompt_version: String,
    /// Prompt/schema dialect. Defaults to V1Delphi — existing callers unaffected.
    pub profile: PromptProfile,
    /// F14: Stage-1 graph, used to resolve each candidate's cited `node_refs`
    /// into the verified-quote evidence the merger copies from. `None` keeps the
    /// pre-F14 behaviour (merger folds candidates with no node evidence).
    pub graph: Option<crate::ttd::artifact::ArgumentationGraph>,
    /// The stage-2 panel: the text round each quote, and the source list.
    pub panel: Vec<crate::adapter::ExpertResponse>,
    /// Stage-2 credibility soft-filter: `source_id -> tier`, derived once from the
    /// panel provenance. Tags each source header in the merger evidence so Opus
    /// down-weights weak sources on its own. Empty keeps the untagged baseline.
    pub tier_map: std::collections::BTreeMap<String, search::CredibilityTier>,
    /// Reads the stored text of quoted papers that are not in the panel.
    pub refresher: Option<Arc<dyn crate::ttd::engine::PanelRefresher>>,
}

impl SynthesisMerger {
    pub fn new(
        agent_id: impl Into<String>,
        model: impl Into<String>,
        prompt_version: impl Into<String>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            model: model.into(),
            prompt_version: prompt_version.into(),
            profile: PromptProfile::V1Delphi,
            graph: None,
            panel: Vec::new(),
            tier_map: std::collections::BTreeMap::new(),
            refresher: None,
        }
    }

    pub fn with_refresher(
        mut self,
        refresher: Option<Arc<dyn crate::ttd::engine::PanelRefresher>>,
    ) -> Self {
        self.refresher = refresher;
        self
    }

    /// Every paper that the candidates cite or quote, as the store has it, by id.
    /// `None` when neither the panel nor the store has the paper.
    async fn cited_papers(
        &self,
        candidates: &[SynthesisArtifact],
    ) -> std::collections::BTreeMap<String, Option<crate::adapter::ExpertResponse>> {
        let panel_ids = self.tier_map.keys().cloned().collect();
        let mut papers: std::collections::BTreeMap<String, Option<_>> = candidates
            .iter()
            .flat_map(|c| &c.claims)
            .flat_map(|c| c.sources.iter().chain(c.quotes.iter().map(|q| &q.source)))
            .filter(|id| crate::ttd::term_sheet::is_valid_source_id(id, &panel_ids))
            .map(|id| (id.clone(), self.panel.iter().find(|p| p.expert_id.as_str() == id).cloned()))
            .collect();
        let others: Vec<String> =
            papers.iter().filter(|(_, p)| p.is_none()).map(|(id, _)| id.clone()).collect();
        if let Some(refresher) = self.refresher.as_ref().filter(|_| !others.is_empty()) {
            match refresher.refresh(&others).await {
                Ok(found) => {
                    for p in found {
                        papers.insert(p.expert_id.as_str().to_string(), Some(p));
                    }
                }
                Err(e) => tracing::warn!(
                    error = %e,
                    n_papers = others.len(),
                    "merger: cited papers could not be read; they are shown without title and context"
                ),
            }
        }
        papers
    }

    pub fn with_profile(mut self, profile: PromptProfile) -> Self {
        self.profile = profile;
        self
    }

    /// F14: inject the Stage-1 graph so the merger can resolve cited node ids
    /// into verified-quote evidence (the relevant sections it copies from).
    pub fn with_graph(mut self, graph: Option<crate::ttd::artifact::ArgumentationGraph>) -> Self {
        self.graph = graph;
        self
    }

    /// Inject the stage-2 panel, whose papers need no reading from the store.
    pub fn with_panel(mut self, panel: &[crate::adapter::ExpertResponse]) -> Self {
        self.panel = panel.to_vec();
        // Stage-2 soft-filter: derive the tier per source once from provenance.
        // The renderer skips `Unknown`, so carrying every entry here is harmless.
        self.tier_map = panel
            .iter()
            .map(|r| {
                (
                    r.expert_id.as_str().to_string(),
                    r.provenance.credibility_tier,
                )
            })
            .collect();
        self
    }
}

/// F14 (option B, probe-23 follow-up): build the merger's quote evidence from
/// the FULL Stage-1 graph, not from draft-emitted `node_refs`.
///
/// Probe 23 proved the cheap haiku drafts emit zero `node_refs`, so evidence
/// built from cited ids was always empty. Instead, render every DB-verified,
/// quote-bearing graph node — grouped by source paper — as the verbatim
/// evidence base. The Opus merger (capable of the attribution haiku is not)
/// selects, per claim, the node(s) under the claim's cited sources and copies a
/// verbatim quote, tagging the node id.
///
/// Only `verification_status == "verified"` nodes with a non-empty quote are
/// included: their quotes are guaranteed verbatim-in-source, so a copied quote
/// survives the post-process re-verify. Returns empty when no such node exists.
///
/// Depth-probe B superseded both production call sites with
/// [`build_graph_evidence_with_sections`] (which equals this output when its
/// panel is empty). Retained as the node-anchors-only byte-identity baseline the
/// section builder is tested against.
#[allow(dead_code)]
pub(crate) fn build_graph_evidence(graph: &crate::ttd::artifact::ArgumentationGraph) -> String {
    use std::collections::BTreeMap;
    let mut by_source: BTreeMap<&str, Vec<&crate::ttd::artifact::GraphNode>> = BTreeMap::new();
    for node in &graph.nodes {
        let has_quote = node.quote.as_deref().map_or(false, |q| !q.trim().is_empty());
        let verified = node.verification_status.as_deref() == Some("verified");
        if has_quote && verified {
            by_source.entry(node.expert_id.as_str()).or_default().push(node);
        }
    }
    let mut out = String::new();
    for (src, nodes) in &by_source {
        out.push_str(&format!("### {src}\n"));
        for node in nodes {
            out.push_str(&format!(
                "- node `{id}`\n  claim: {claim}\n  quote: \"{quote}\"\n",
                id = node.id,
                claim = node.claim.trim(),
                quote = node.quote.as_deref().unwrap_or("").trim(),
            ));
        }
    }
    out
}

/// Depth-probe B (2026-06-16): widen the merger/revision evidence from a single
/// one-sentence node quote to the `## section` each quote sits in.
///
/// The one-sentence quote is verbatim-guaranteed but field-level — it tells the
/// merger WHAT a paper claims, never HOW the approach works. The enclosing
/// section carries the mechanism: the architecture, the ablation that isolates
/// the contribution, the assumption. Feeding it lets the merger author
/// idea-level claims a PhD reader can grep, while the node quote stays the tagged
/// verbatim anchor (post-process still verifies it against the same panel prose,
/// so the fidelity invariant is untouched).
///
/// `panel_prose` is `(expert_id, prose)` from the stage-2 panel — the same prose
/// post-process verifies against. Sections are located by the quote check's own
/// rule (`verify_quote_status`), deduped per paper, and bounded ([`MAX_SECTIONS_PER_SOURCE`] sections,
/// [`MAX_SECTION_CHARS`] chars each) to keep the Opus merger input in budget.
/// With an empty `panel_prose` the output is byte-identical to
/// [`build_graph_evidence`] — the section loop simply adds nothing.
pub(crate) fn build_graph_evidence_with_sections(
    graph: &crate::ttd::artifact::ArgumentationGraph,
    panel_prose: &[(String, String)],
    tier_map: &std::collections::BTreeMap<String, search::CredibilityTier>,
) -> String {
    /// Per-section char cap — generous enough to hold a method or ablation
    /// paragraph, bounded enough that ~10 papers stay within the merger budget.
    const MAX_SECTION_CHARS: usize = 3000;
    /// Sections per source. Verified quotes usually land in 1-2 sections; the cap
    /// guards against a pathological paper dumping its whole body.
    const MAX_SECTIONS_PER_SOURCE: usize = 3;

    render_graph_evidence(graph, tier_map, |src, nodes| {
        // Section context: the prose sections that contain this source's quotes.
        let Some((_, prose)) = panel_prose.iter().find(|(id, _)| id == src) else {
            return String::new();
        };
        let mut out = String::new();
        let sections = crate::ttd::plan::split_sections(prose);
        let mut included: Vec<String> = Vec::new();
        for (heading, body) in &sections {
            if included.len() >= MAX_SECTIONS_PER_SOURCE {
                break;
            }
            if included.contains(heading) {
                continue;
            }
            let contains_quote = nodes.iter().any(|n| {
                n.quote.as_deref().map_or(false, |q| {
                    crate::ttd::stages::graph::verify_quote_status(q, body) == "verified"
                })
            });
            if contains_quote {
                let ctx: String = body.trim().chars().take(MAX_SECTION_CHARS).collect();
                out.push_str(&format!(
                    "\n  context section \"{heading}\":\n  {ctx}\n",
                    heading = heading.trim(),
                    ctx = ctx,
                ));
                included.push(heading.clone());
            }
        }
        out
    })
}

/// Each paper's verified graph quotes with their node ids, and `more` below them.
fn render_graph_evidence(
    graph: &ArgumentationGraph,
    tier_map: &std::collections::BTreeMap<String, search::CredibilityTier>,
    mut more: impl FnMut(&str, &[&crate::ttd::artifact::GraphNode]) -> String,
) -> String {
    use std::collections::BTreeMap;
    let mut by_source: BTreeMap<&str, Vec<&crate::ttd::artifact::GraphNode>> = BTreeMap::new();
    for node in &graph.nodes {
        let has_quote = node.quote.as_deref().map_or(false, |q| !q.trim().is_empty());
        let verified = node.verification_status.as_deref() == Some("verified");
        if has_quote && verified {
            by_source.entry(node.expert_id.as_str()).or_default().push(node);
        }
    }
    let mut out = String::new();
    for (src, nodes) in &by_source {
        // Soft-filter (visibility only): tag the source header with its mechanical
        // credibility tier so the merger down-weights weak sources on its own.
        // `Unknown` renders no tag — absence of a signal is not a judgment, and an
        // empty `tier_map` keeps the output byte-identical to the untagged baseline.
        let tier = tier_map
            .get(*src)
            .filter(|t| **t != search::CredibilityTier::Unknown);
        match tier {
            Some(t) => out.push_str(&format!("### {src} — {tier}\n", tier = t.label())),
            None => out.push_str(&format!("### {src}\n")),
        }
        // Node anchors: verbatim quote + id, exactly as build_graph_evidence.
        for node in nodes {
            out.push_str(&format!(
                "- node `{id}`\n  claim: {claim}\n  quote: \"{quote}\"\n",
                id = node.id,
                claim = node.claim.trim(),
                quote = node.quote.as_deref().unwrap_or("").trim(),
            ));
        }
        out.push_str(&more(src, nodes));
    }
    out
}

/// The merger's evidence: every verified graph quote, and every quote of the
/// drafts with the stored text round it, grouped by paper.
///
/// The drafts quote what gap searches found, also in graph papers, so a quote of
/// theirs is often no node quote. The merger can only use what it sees here.
/// Papers without a verified node are marked `retrieved (no graph node)`.
///
/// `texts` holds the stored text of each quoted paper. A paper without one keeps
/// its quotes and gets no context. Draft quotes are model-authored: the
/// post-process check decides on each merged quote. Made-up ids stay out.
pub(crate) fn build_merger_evidence(
    candidates: &[SynthesisArtifact],
    graph: Option<&ArgumentationGraph>,
    texts: &std::collections::BTreeMap<String, String>,
    tier_map: &std::collections::BTreeMap<String, search::CredibilityTier>,
) -> String {
    use crate::ttd::stages::graph::collapse_whitespace;
    use std::collections::BTreeMap;

    let panel_ids = tier_map.keys().cloned().collect();
    let mut by_source: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for quote in candidates.iter().flat_map(|c| &c.claims).flat_map(|c| &c.quotes) {
        let (src, text) = (quote.source.trim(), collapse_whitespace(&quote.text));
        if text.is_empty() || !crate::ttd::term_sheet::is_valid_source_id(src, &panel_ids) {
            continue;
        }
        let quotes = by_source.entry(src).or_default();
        if !quotes.contains(&text) {
            quotes.push(text);
        }
    }

    // What the drafts add under a paper, below its node quotes.
    let from_drafts = |src: &str, node_quotes: &[String]| {
        let Some(quotes) = by_source.get(src) else {
            return String::new();
        };
        let mut out = String::new();
        for q in quotes.iter().filter(|q| !node_quotes.iter().any(|n| n.contains(*q))) {
            out.push_str(&format!("- retrieved quote: \"{q}\"\n"));
        }
        out + &texts.get(src).map(|text| context_round(text, quotes)).unwrap_or_default()
    };

    let mut out = String::new();
    let mut in_graph = std::collections::BTreeSet::new();
    if let Some(graph) = graph {
        out = render_graph_evidence(graph, tier_map, |src, nodes| {
            in_graph.insert(src.to_string());
            let quotes: Vec<String> =
                nodes.iter().filter_map(|n| n.quote.as_deref()).map(collapse_whitespace).collect();
            from_drafts(src, &quotes)
        });
    }
    for src in by_source.keys().filter(|src| !in_graph.contains(**src)) {
        out.push_str(&format!("### {src} — retrieved (no graph node)\n{}", from_drafts(src, &[])));
    }
    out
}

/// The stored text round each quote, by section, with overlapping parts joined.
/// `quotes` have single spaces. One that is not in the text is passed over.
fn context_round(text: &str, quotes: &[String]) -> String {
    /// Text on each side of a quote: enough for the method or the result that
    /// the quote is about.
    const CONTEXT_CHARS: usize = 1000;

    let mut sections = crate::ttd::plan::split_sections(text);
    if sections.is_empty() {
        sections.push(("text".into(), text.into()));
    }
    let mut left: Vec<&String> = quotes.iter().collect();
    let mut out = String::new();
    for (heading, body) in sections {
        let body = crate::ttd::stages::graph::collapse_whitespace(&body);
        let mut parts: Vec<(usize, usize)> = Vec::new();
        left.retain(|q| {
            let Some(at) = body.find(q.as_str()) else {
                return true;
            };
            let (before, after) = (&body[..at], &body[at + q.len()..]);
            // Cut at a space, so that no half word can be copied.
            let start = before.char_indices().rev().nth(CONTEXT_CHARS).map_or(0, |(i, _)| {
                before[i..].find(' ').map_or(at, |space| i + space + 1)
            });
            let end = after.char_indices().nth(CONTEXT_CHARS).map_or(after.len(), |(i, _)| {
                after[..i].rfind(' ').unwrap_or(0)
            });
            parts.push((start, at + q.len() + end));
            false
        });
        parts.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for (start, end) in parts {
            match joined.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => joined.push((start, end)),
            }
        }
        for (start, end) in joined {
            out.push_str(&format!("\n  context section \"{heading}\":\n  {}\n", &body[start..end]));
        }
    }
    out
}

#[async_trait]
impl Merger<SynthesisArtifact> for SynthesisMerger {
    async fn merge(
        &self,
        candidates: &[SynthesisArtifact],
        executor: &Arc<dyn AgentExecutor>,
        config: &TtdConfig,
    ) -> Result<SynthesisArtifact, TtdError> {
        use crate::ttd::prompts::synthesis::{render_synthesis_merger, SynthesisMergerInput};
        use base::identity::AgentId;

        if candidates.is_empty() {
            return Err(TtdError::NoCandidates);
        }

        // B2: fork prompt on profile — v2 uses lit_review::render_synthesis_merger_v2.
        // Decision 0: v3 = v2 (Stage-2 merger; the 500-800 target is the synthesis
        // narrative length, NOT the Stage-3 constraint — untouched by Phase 0).
        // v2/v3 renders as a (system, user) pair: stable instructions ride the
        // system channel where chat APIs weight them highest; executors without
        // a system channel concatenate via the trait default.
        let (system, prompt) = match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                let candidate_refs: Vec<&SynthesisArtifact> = candidates.iter().collect();
                // The merger can only cite well what it can read: all verified
                // graph quotes, and each draft quote with the text round it.
                let papers = self.cited_papers(candidates).await;
                let texts = papers
                    .iter()
                    .filter_map(|(id, p)| Some((id.clone(), p.as_ref()?.prose.clone())))
                    .collect();
                let node_evidence =
                    build_merger_evidence(candidates, self.graph.as_ref(), &texts, &self.tier_map);
                // Diagnostic: how much verified-quote evidence reached the merger,
                // and how many draft node_refs survived (now informational only —
                // the merger no longer depends on them).
                {
                    let cited_node_refs: usize = candidates
                        .iter()
                        .flat_map(|c| c.claims.iter())
                        .map(|cl| cl.node_refs.len())
                        .sum();
                    let (graph_nodes, verified_quote_nodes) = match self.graph.as_ref() {
                        Some(g) => (
                            g.nodes.len(),
                            g.nodes
                                .iter()
                                .filter(|n| {
                                    n.verification_status.as_deref() == Some("verified")
                                        && n.quote.as_deref().map_or(false, |q| !q.trim().is_empty())
                                })
                                .count(),
                        ),
                        None => (0, 0),
                    };
                    tracing::info!(
                        target: "ttd_perf",
                        n_candidates = candidates.len(),
                        graph_nodes,
                        verified_quote_nodes,
                        node_evidence_chars = node_evidence.len(),
                        draft_cited_node_refs = cited_node_refs,
                        "ttd_perf: F14 merger graph-evidence (option B — full graph to Opus)"
                    );
                    // Source-breadth at merger entry (bench 2026-07: run 3 merged
                    // down to 6 distinct sources / 0 multi-source claims). These
                    // counters say whether breadth was already gone in the drafts
                    // or was lost in the merge — compare against the same counts
                    // on the merged output.
                    let distinct_sources = |c: &SynthesisArtifact| -> usize {
                        c.claims
                            .iter()
                            .flat_map(|cl| cl.sources.iter())
                            .collect::<std::collections::HashSet<_>>()
                            .len()
                    };
                    let multi_source_claims = |c: &SynthesisArtifact| -> usize {
                        c.claims.iter().filter(|cl| cl.sources.len() >= 2).count()
                    };
                    let per_candidate_distinct: Vec<usize> =
                        candidates.iter().map(distinct_sources).collect();
                    let per_candidate_multi: Vec<usize> =
                        candidates.iter().map(multi_source_claims).collect();
                    let union_distinct = candidates
                        .iter()
                        .flat_map(|c| c.claims.iter())
                        .flat_map(|cl| cl.sources.iter())
                        .collect::<std::collections::HashSet<_>>()
                        .len();
                    let graph_quote_sources = match self.graph.as_ref() {
                        Some(g) => g
                            .nodes
                            .iter()
                            .filter(|n| {
                                n.verification_status.as_deref() == Some("verified")
                                    && n.quote.as_deref().map_or(false, |q| !q.trim().is_empty())
                            })
                            .map(|n| n.expert_id.as_str())
                            .collect::<std::collections::HashSet<_>>()
                            .len(),
                        None => 0,
                    };
                    tracing::info!(
                        target: "ttd_perf",
                        per_candidate_distinct_sources = ?per_candidate_distinct,
                        per_candidate_multi_source_claims = ?per_candidate_multi,
                        union_distinct_sources = union_distinct,
                        graph_quote_sources,
                        retrieved_evidence_sources =
                            node_evidence.matches("— retrieved (no graph node)").count(),
                        draft_quotes_no_node = node_evidence.matches("- retrieved quote: ").count(),
                        "ttd_perf: merger-entry source breadth"
                    );
                }
                let (system, user) = crate::ttd::prompts::lit_review::render_synthesis_merger_v2_split(
                    &candidate_refs,
                    if config.question.trim().is_empty() {
                        "Merge synthesis candidates"
                    } else {
                        config.question.trim()
                    },
                    "500-800",
                    &crate::ttd::prompts::lit_review::render_source_list(&papers),
                    &node_evidence,
                    &self.tier_map,
                );
                (Some(system), user)
            }
            PromptProfile::V1Delphi => {
                (None, render_synthesis_merger(&SynthesisMergerInput { candidates }))
            }
        };
        let agent_id = AgentId::new(self.agent_id.as_str());

        let output = match system {
            Some(sys) => {
                executor
                    .execute_with_system(&agent_id, &sys, &prompt, &self.model, "synthesis_merger")
                    .await
            }
            None => executor.execute(&agent_id, &prompt, &self.model, "synthesis_merger").await,
        }
        .map_err(TtdError::Executor)?;

        parse_synthesis_reply(&output, &self.model, &self.prompt_version, self.profile)
            .map(|reply| keep_and_report(reply, "merge", config))
    }
}

// ── SynthesisEvalFitness ───────────────────────────────────────────────────────

/// Stage-2 fitness evaluation: sequential judge spawns per evaluate() call.
///
/// Profile fork:
/// - `V1Delphi` (default): 6 v1 dims; `is_valid_synthesis`; `SYNTHESIS_WEIGHTS`. Byte-identical to pre-B3.
/// - `V2LitReview`: 5 v2 lit-review dims; `is_valid_v2`; `V2_SYNTHESIS_WEIGHTS`; synthesis traceability veto.
///
/// Cross-trajectory concurrency is capped externally by the `max_concurrent_fitness_evals`
/// semaphore in TtdMachine::run() (A5 rung 4). Returns a `FitnessEval` with `Option<u8>` per dim.
pub struct SynthesisEvalFitness {
    pub agent_id: String,
    pub model: String,
    /// Prompt/schema dialect. Defaults to V1Delphi — existing callers unaffected.
    pub profile: PromptProfile,
    /// Known panel expert-id set. Threaded at machine build time (stage-2 panel).
    /// Used by `traceability_veto_synthesis` on the v2 arm only. Empty default is
    /// safe because the shape lane (arxiv:/s2:) covers non-panel paper sources.
    pub panel_ids: std::collections::HashSet<String>,
}

impl SynthesisEvalFitness {
    pub fn new(agent_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            agent_id: agent_id.into(),
            model: model.into(),
            profile: PromptProfile::V1Delphi, // default: backward compat
            panel_ids: std::collections::HashSet::new(),
        }
    }

    /// Set the prompt/schema profile (consuming builder).
    pub fn with_profile(mut self, profile: PromptProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Set the panel expert-id set (consuming builder).
    /// Call at machine build time with the stage-2 panel ids (F13 allowlist).
    pub fn with_panel_ids(mut self, panel_ids: std::collections::HashSet<String>) -> Self {
        self.panel_ids = panel_ids;
        self
    }
}

#[async_trait]
impl EvalFitness<SynthesisArtifact> for SynthesisEvalFitness {
    async fn evaluate(
        &self,
        draft: &SynthesisArtifact,
        executor: &Arc<dyn AgentExecutor>,
        _config: &TtdConfig,
    ) -> Result<FitnessEval, TtdError> {
        use base::identity::AgentId;

        let agent_id = AgentId::new(self.agent_id.as_str());

        match self.profile {
            // Decision 0: v3 scores with the v2 judges unchanged (no judge changes).
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                // v2 path: 5 dims from V2_JUDGE_DIMS, anchored lit-review prompts.
                use crate::ttd::prompts::lit_review::render_fitness_judge_v2_synthesis;
                use crate::ttd::term_sheet::V2_JUDGE_DIMS;

                let mut scores: Vec<(String, Option<u8>)> = Vec::with_capacity(5);
                let mut rationales: Vec<(String, String)> = Vec::with_capacity(5);

                // WR-05: degrade a failed spawn to None, do NOT abort.
                for dim in &V2_JUDGE_DIMS {
                    let prompt = render_fitness_judge_v2_synthesis(dim, draft);
                    let score = match executor.execute(&agent_id, &prompt, &self.model, dim.name).await {
                        Ok(output) => {
                            let parsed = crate::ttd::fitness::parse_fitness_response(&output);
                            if !parsed.rationale.trim().is_empty() {
                                rationales.push((dim.name.to_string(), parsed.rationale));
                            }
                            parsed.score
                        }
                        Err(e @ base::error::AlzinaError::AccountRejected(_)) => return Err(TtdError::Executor(e)),
                        Err(e) => {
                            tracing::debug!(
                                dimension = dim.name,
                                error = %e,
                                "SynthesisEvalFitness (v2): judge spawn failed — score=None"
                            );
                            None
                        }
                    };
                    scores.push((dim.name.to_string(), score));
                }

                // Deterministic traceability veto — computed on the draft structure,
                // NOT via an LLM judge. Attached before returning (T-B3-01 closure).
                // Vetoed candidates still get judge scores and feedback — the denoise
                // loop can repair them (veto bites at selection, matching "sort only,
                // never terminate" semantics).
                // F13: pass panel_ids so the allowlist covers panel-member expert ids
                // (shape lane handles non-panel arxiv:/s2: ids without panel data).
                let veto = traceability_veto_synthesis(draft, &self.panel_ids);
                let eval = FitnessEval::new(scores).with_rationales(rationales);
                Ok(if let Some(reason) = veto { eval.with_veto(reason) } else { eval })
            }

            PromptProfile::V1Delphi => {
                // v1 path: 6 dims, existing v1 prompts (byte-identical to pre-B3).
                use crate::ttd::prompts::synthesis::{
                    render_synthesis_fitness_completeness,
                    render_synthesis_fitness_dissent_visibility,
                    render_synthesis_fitness_faithfulness,
                    render_synthesis_fitness_neutrality,
                    render_synthesis_fitness_structural_clarity,
                    render_synthesis_fitness_traceability,
                    SynthesisFitnessInput,
                };

                let input = SynthesisFitnessInput { draft };

                let dimensions: &[(&str, fn(&SynthesisFitnessInput) -> String)] = &[
                    ("faithfulness", |i| render_synthesis_fitness_faithfulness(i)),
                    ("completeness", |i| render_synthesis_fitness_completeness(i)),
                    ("traceability", |i| render_synthesis_fitness_traceability(i)),
                    ("neutrality", |i| render_synthesis_fitness_neutrality(i)),
                    ("dissent_visibility", |i| render_synthesis_fitness_dissent_visibility(i)),
                    ("structural_clarity", |i| render_synthesis_fitness_structural_clarity(i)),
                ];

                let mut scores: Vec<(String, Option<u8>)> = Vec::with_capacity(6);

                for (dim_name, render_fn) in dimensions {
                    let prompt = render_fn(&input);
                    let result = executor
                        .execute(&agent_id, &prompt, &self.model, dim_name)
                        .await;

                    let score = match result {
                        Ok(output) => parse_fitness_score(&output),
                        Err(e @ base::error::AlzinaError::AccountRejected(_)) => return Err(TtdError::Executor(e)),
                        Err(e) => {
                            tracing::debug!(
                                dimension = *dim_name,
                                error = %e,
                                "SynthesisEvalFitness: judge spawn failed — score=None (parse failure)"
                            );
                            None
                        }
                    };
                    scores.push((dim_name.to_string(), score));
                }

                // v1 path: no veto (None by default in FitnessEval::new).
                Ok(FitnessEval::new(scores))
            }
        }
    }

    fn validity_fn(&self) -> fn(&FitnessEval) -> bool {
        match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => is_valid_v2,
            PromptProfile::V1Delphi => is_valid_synthesis,
        }
    }

    fn weights(&self) -> &'static [(&'static str, f32)] {
        match self.profile {
            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => V2_SYNTHESIS_WEIGHTS,
            PromptProfile::V1Delphi => SYNTHESIS_WEIGHTS,
        }
    }
}

// ── XML parsing helpers ───────────────────────────────────────────────────────

/// Parse a `<synthesis>` XML block from LLM output into a `SynthesisArtifact`.
///
/// The `profile` parameter selects the active dialect:
/// - `V1Delphi`: byte-for-byte existing behaviour; `claim_agreement` pre-initialised
///   to "divided" and normalised to "divided" for out-of-vocab (the all-divided
///   mechanism — kept as-is for v1).
/// - `V2LitReview`: no fabricated "divided"; out-of-vocab `support_level` → None
///   + warn; `agreement_level` set ONLY when explicit child/attribute is in v1 vocab.
///   Also accepts v2 child elements (`<support_level>`, `<evidence_grade>`,
///   `<method>`, `<year>`, `<lineage>`) and a `<gaps>` section.
///
/// Both dialects accept the new v2 child elements — v1 models never emit them so
/// acceptance costs nothing; the values are stored on v2 fields if present.
///
/// # Security note (T-B1-01 / T-B1-02)
///
/// `support_level` passes closed-vocabulary normalisation; all free-string fields
/// are stored verbatim and never interpolated into SQL or shell. T-B1-02
/// acceptance: v2 removes the v1 deterministic-override design (T-23-08); the
/// named closure path is B3's traceability VETO.
///
/// Also returns what was lost, in our own words, when the parser stops early.
pub(crate) fn parse_synthesis_reply(
    output: &str,
    model: &str,
    prompt_version: &str,
    profile: PromptProfile,
) -> Result<(SynthesisArtifact, Option<String>), TtdError> {
    // Extract the <synthesis> block from noisy LLM output.
    let xml_block = extract_xml_block(output, "synthesis").ok_or_else(|| {
        TtdError::ParseFailed("no <synthesis> block in LLM output".into())
    })?;
    let xml_block = escape_stray_marks(&xml_block);
    let (artifact, _marks, whole) = parse_synthesis_block(&xml_block, model, prompt_version, profile);
    let loss = (!whole).then(|| {
        format!(
            "the reply could be read only in part, {} of {} claims kept",
            artifact.claims.len(),
            xml_block.matches("</claim>").count(),
        )
    });

    // Provenance drift guard: claims without ANY sources mean the model's
    // XML shape diverged from what this parser captures (or the model omitted
    // sources). Downstream this silently degrades agreement levels and kills
    // traceability — make it loud.
    if !artifact.claims.is_empty()
        && artifact.claims.iter().all(|c| c.sources.is_empty())
    {
        tracing::warn!(
            n_claims = artifact.claims.len(),
            "parse_synthesis_xml: ALL claims parsed with empty sources — \
             provenance lost (model output shape drift or sources omitted)"
        );
    }

    Ok((artifact, loss))
}

/// Keep what was read of a reply, and report the part that was not.
fn keep_and_report(
    (artifact, loss): (SynthesisArtifact, Option<String>),
    what: &str,
    config: &TtdConfig,
) -> SynthesisArtifact {
    if let Some(loss) = loss {
        config.degradation_sink.push(format!("stage synthesis {what}: {loss}"), "");
    }
    artifact
}

/// `parse_synthesis_reply` for tests that do not look at the loss.
#[cfg(test)]
pub(crate) fn parse_synthesis_xml(
    output: &str,
    model: &str,
    prompt_version: &str,
    profile: PromptProfile,
) -> Result<SynthesisArtifact, TtdError> {
    parse_synthesis_reply(output, model, prompt_version, profile).map(|(artifact, _loss)| artifact)
}

/// A revision reply: claims to change or add, not a whole synthesis (#31).
pub(crate) struct RevisionReply {
    /// Holds the returned claims only.
    pub edits: SynthesisArtifact,
    /// What each claim in `edits` says about its place, in the same order.
    pub marks: Vec<ClaimMark>,
    /// Claims in the reply that did not parse or were empty.
    pub n_unreadable: usize,
}

/// The parts of a returned claim that are not part of the claim itself.
#[derive(Debug, Default)]
pub(crate) struct ClaimMark {
    /// The `id` attribute; empty when absent.
    pub id: String,
    /// `<words>`: the words of the named claim that the reply bears on.
    pub words: String,
}

/// Parse the `<revision>` block that `V2_REVISION_SCHEMA` asks for.
///
/// A reply in any other shape is an error. A whole `<synthesis>` in particular
/// may number its claims afresh, so its ids cannot be trusted as claim names.
/// An empty block is valid: the model found nothing to change.
pub(crate) fn parse_revision_xml(
    output: &str,
    model: &str,
    prompt_version: &str,
) -> Result<RevisionReply, TtdError> {
    // From the first opening tag to the last closing tag: a model may show an
    // empty <revision></revision> in its remarks before the real one.
    let block = match (output.find("<revision"), output.rfind("</revision>")) {
        (Some(start), Some(end)) if start < end => &output[start..end],
        (Some(start), _) if output[start..].starts_with("<revision/>")
            || output[start..].starts_with("<revision />") => "",
        _ => return Err(TtdError::ParseFailed("no <revision> block in LLM output".into())),
    };

    // Parse each claim alone. A stray `<` in one, or a missing closing tag, must
    // not take the claims after it along.
    let mut reply = RevisionReply {
        edits: parse_synthesis_block("", model, prompt_version, PromptProfile::V2LitReview).0,
        marks: Vec::new(),
        n_unreadable: 0,
    };
    for claim in block.split("<claim").skip(1).filter(|c| !c.starts_with("s>")) {
        let parsed = claim.rfind("</claim>").and_then(|end| {
            let xml = escape_stray_marks(&format!("<claim{}</claim>", &claim[..end]));
            let (one, marks, _whole) =
                parse_synthesis_block(&xml, model, prompt_version, PromptProfile::V2LitReview);
            one.claims.into_iter().next().zip(marks.into_iter().next())
        });
        if let Some((claim, mark)) = parsed {
            reply.edits.claims.push(claim);
            reply.marks.push(mark);
        } else {
            tracing::warn!(xml = %claim, "revision claim could not be read");
            reply.n_unreadable += 1;
        }
    }
    Ok(reply)
}

/// Escape each `<` and `&` that is part of the text, so that the parser reads it.
///
/// A quote is copied from a paper as it stands, and papers write "< 0.1" and
/// "R&D". The parser stops at such a `<`, which loses all that follows, and it
/// empties a text with such an `&`. So only a tag of our formats is a tag, and
/// only a valid entity is an entity. The inside of a tag stays as it is.
pub(crate) fn escape_stray_marks(xml: &str) -> String {
    const TAGS: [&str; 40] = [
        // Stage 2 and the revision
        "synthesis", "revision", "claims", "claim", "text", "words", "quotes", "quote", "sources",
        "source", "node_refs", "ref", "agreement_level", "support_level", "evidence_grade", "method",
        "year", "lineage", "counterarguments", "counterargument", "areas_of_agreement",
        "areas_of_disagreement", "area", "uncertainties", "uncertainty", "item", "narrative",
        // gaps and patches
        "gaps", "gap", "description", "query", "patch", "add",
        // Stage 1
        "graph", "nodes", "node", "edges", "edge", "resolution", "merges",
    ];
    let is_tag = |rest: &str| {
        let name = rest[1..].strip_prefix('/').unwrap_or(&rest[1..]);
        rest.starts_with("<!--")
            || TAGS.iter().any(|t| {
                name.strip_prefix(t)
                    .is_some_and(|after| after.starts_with(|c: char| c.is_whitespace() || c == '>' || c == '/'))
            })
    };
    let is_entity = |rest: &str| {
        rest.find(';').is_some_and(|end| quick_xml::escape::unescape(&rest[..=end]).is_ok())
    };

    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(at) = rest.find(['<', '&']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        // How much of `rest` is markup and stays as it is.
        let keep = if rest.starts_with('<') && is_tag(rest) {
            rest.find('>').map_or(rest.len(), |end| end + 1)
        } else if rest.starts_with('&') && is_entity(rest) {
            1
        } else {
            out.push_str(if rest.starts_with('<') { "&lt;" } else { "&amp;" });
            rest = &rest[1..];
            continue;
        };
        out.push_str(&rest[..keep]);
        rest = &rest[keep..];
    }
    out + rest
}

/// Parse the claims and sections inside one XML block. Also returns the mark of
/// each claim, in claim order, and whether the block was read to its end.
fn parse_synthesis_block(
    xml_block: &str,
    model: &str,
    prompt_version: &str,
    profile: PromptProfile,
) -> (SynthesisArtifact, Vec<ClaimMark>, bool) {
    use quick_xml::events::Event;
    use quick_xml::Reader;

    let mut reader = Reader::from_str(xml_block);
    reader.trim_text(true);

    let mut artifact = SynthesisArtifact {
        schema_version: "1.0".into(),
        study_id: String::new(),
        round_id: String::new(),
        question_id: String::new(),
        generated_at: chrono::Utc::now(),
        model: model.to_string(),
        prompt_version: prompt_version.to_string(),
        code_version: crate::ttd::artifact::code_version(),
        claims: vec![],
        areas_of_agreement: vec![],
        areas_of_disagreement: vec![],
        uncertainties: vec![],
        minority_reports: vec![],
        narrative: String::new(),
        narrative_statements: vec![],
        gaps: vec![],
    };

    let mut whole = true;
    let mut buf = Vec::new();
    let mut current_section = String::new();
    let mut current_text = String::new();
    let mut in_narrative = false;
    let mut in_claim = false;
    let mut claim_mark = ClaimMark::default();
    let mut claim_marks: Vec<ClaimMark> = vec![];
    let mut in_words = false;
    // V1: pre-initialised to "divided" (existing mechanism preserved).
    // V2: None initially; set only on explicit child/attribute.
    let mut claim_agreement: Option<String> = None;
    let mut claim_sources: Vec<String> = vec![];
    let mut claim_counterarguments: Vec<String> = vec![];
    let mut in_claim_text = false;
    let mut claim_text = String::new();
    let mut in_claim_agreement = false;
    let mut in_counterargument = false;
    let mut counter_text = String::new();
    // v2 per-claim fields
    let mut claim_support_level: Option<String> = None;
    let mut claim_evidence_grade: Option<String> = None;
    let mut claim_method: Option<String> = None;
    let mut claim_year: Option<String> = None;
    let mut claim_lineage: Option<String> = None;
    let mut in_v2_field: Option<&'static str> = None; // tag name for active v2 field
    let mut v2_field_text = String::new();
    // v2 per-claim quotes (worklist item 4): <quotes><quote source="...">text</quote></quotes>
    let mut claim_quotes: Vec<crate::ttd::artifact::ClaimQuote> = vec![];
    let mut in_claim_quote = false;
    let mut claim_quote_source = String::new();
    let mut claim_quote_text = String::new();
    let mut claim_quote_node: Option<String> = None;
    // F14 node-cited drafts: <node_refs><ref>node_id</ref></node_refs>
    let mut claim_node_refs: Vec<String> = vec![];
    let mut in_claim_ref = false;
    let mut claim_ref_text = String::new();
    // v2 gaps section
    let mut in_gaps = false;
    let mut in_gap = false;
    let mut gap_type: Option<String> = None;
    let mut gap_text = String::new();
    let mut in_gap_text = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "narrative" => { in_narrative = true; current_text.clear(); }
                    "claim" => {
                        in_claim = true;
                        claim_text.clear();
                        // V1: pre-initialise to "divided" (the existing all-divided mechanism).
                        // V2: None — set only if the model provides an explicit value.
                        claim_agreement = match profile {
                            PromptProfile::V1Delphi => Some("divided".into()),
                            // Decision 0: v3 parses as v2 (schema_version stays 2.0).
                            PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => None,
                        };
                        claim_sources.clear();
                        claim_counterarguments.clear();
                        claim_quotes.clear();
                        claim_node_refs.clear();
                        claim_support_level = None;
                        claim_evidence_grade = None;
                        claim_method = None;
                        claim_year = None;
                        claim_lineage = None;
                        claim_mark = ClaimMark::default();
                        // The aggregator_revision format carries agreement as a
                        // `<claim agreement="...">` ATTRIBUTE (not the
                        // `<agreement_level>` child the diffusion format uses).
                        // Read it as the initial value; a child element still
                        // overrides it below.
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"agreement" {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    claim_agreement = Some(v.trim().to_string());
                                }
                            } else if attr.key.as_ref() == b"id" {
                                claim_mark.id = String::from_utf8_lossy(&attr.value).trim().to_string();
                            }
                        }
                    }
                    "text" if in_claim => { in_claim_text = true; claim_text.clear(); }
                    "words" if in_claim => { in_words = true; }
                    "agreement_level" if in_claim => { in_claim_agreement = true; }
                    "source" if in_claim => {
                        // Two source dialects exist in the prompt set:
                        // diffusion format `<source id="...">`, revision format
                        // `<source expert_id="...">`. Accept both.
                        for attr in e.attributes().flatten() {
                            if matches!(attr.key.as_ref(), b"id" | b"expert_id") {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    claim_sources.push(v.to_string());
                                }
                            }
                        }
                    }
                    "counterargument" if in_claim => {
                        in_counterargument = true;
                        counter_text.clear();
                    }
                    // F14 node-cited drafts: <node_refs><ref>node_id</ref></node_refs>
                    "ref" if in_claim => {
                        in_claim_ref = true;
                        claim_ref_text.clear();
                    }
                    // v2 claim quotes: <quote source="...">verbatim</quote>
                    "quote" if in_claim => {
                        in_claim_quote = true;
                        claim_quote_text.clear();
                        claim_quote_source.clear();
                        claim_quote_node = None;
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"source" {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    claim_quote_source = v.trim().to_string();
                                }
                            } else if attr.key.as_ref() == b"node" {
                                // F14: the merger tags each authored quote with
                                // the graph node id it was copied from.
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    let n = v.trim();
                                    if !n.is_empty() {
                                        claim_quote_node = Some(n.to_string());
                                    }
                                }
                            }
                        }
                    }
                    // v2 per-claim fields — accepted in both dialects (v1 models never emit them).
                    "support_level" if in_claim => {
                        in_v2_field = Some("support_level");
                        v2_field_text.clear();
                    }
                    "evidence_grade" if in_claim => {
                        in_v2_field = Some("evidence_grade");
                        v2_field_text.clear();
                    }
                    "method" if in_claim => {
                        in_v2_field = Some("method");
                        v2_field_text.clear();
                    }
                    "year" if in_claim => {
                        in_v2_field = Some("year");
                        v2_field_text.clear();
                    }
                    "lineage" if in_claim => {
                        in_v2_field = Some("lineage");
                        v2_field_text.clear();
                    }
                    // v2 gaps section
                    "gaps" => { in_gaps = true; }
                    "gap" if in_gaps => {
                        in_gap = true;
                        gap_text.clear();
                        // Read gap_type from the `type` attribute.
                        gap_type = None;
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"type" {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    let v = v.trim().to_string();
                                    if !v.is_empty() { gap_type = Some(v); }
                                }
                            }
                        }
                        in_gap_text = true; // gap body is free text (inline, not child element)
                    }
                    "areas_of_agreement" | "areas_of_disagreement" | "uncertainties" => {
                        current_section = tag.clone();
                    }
                    "area" | "item" | "uncertainty" => {
                        current_text.clear();
                    }
                    _ => {}
                }
            }
            // Self-closing tags (`<source id="x"/>`, `<gap/>`) arrive as Event::Empty,
            // NOT Event::Start — the shape the prompt format examples show.
            // Missing this arm silently dropped every spec-compliant source
            // (probe 10: all claims emitted with sources: []).
            Ok(Event::Empty(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "source" if in_claim => {
                        for attr in e.attributes().flatten() {
                            if matches!(attr.key.as_ref(), b"id" | b"expert_id") {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    claim_sources.push(v.to_string());
                                }
                            }
                        }
                    }
                    // Self-closing `<gap type="..."/>` — no body text.
                    "gap" if in_gaps => {
                        let mut gt: Option<String> = None;
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"type" {
                                if let Ok(v) = std::str::from_utf8(&attr.value) {
                                    let v = v.trim().to_string();
                                    if !v.is_empty() { gt = Some(v); }
                                }
                            }
                        }
                        // Empty gap with no description — skip (no meaningful content).
                        let _ = gt; // gap_type without description is dropped
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(e)) => {
                let text = e.unescape().unwrap_or_default().to_string();
                if in_narrative {
                    current_text.push_str(&text);
                } else if in_words {
                    claim_mark.words.push_str(text.trim());
                } else if in_gap_text && in_gap {
                    gap_text.push_str(&text);
                } else if in_claim_text {
                    claim_text.push_str(&text);
                } else if in_claim_agreement {
                    // claim_agreement receives the text of <agreement_level> child.
                    claim_agreement = Some(text.trim().to_string());
                } else if in_claim_quote {
                    claim_quote_text.push_str(&text);
                } else if in_claim_ref {
                    claim_ref_text.push_str(&text);
                } else if in_v2_field.is_some() {
                    v2_field_text.push_str(&text);
                } else if in_counterargument {
                    counter_text.push_str(&text);
                } else if matches!(current_section.as_str(), "areas_of_agreement" | "areas_of_disagreement" | "uncertainties") {
                    current_text.push_str(&text);
                }
            }
            Ok(Event::End(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "narrative" => {
                        artifact.narrative = current_text.trim().to_string();
                        in_narrative = false;
                        current_text.clear();
                    }
                    "gap" if in_gaps => {
                        let desc = gap_text.trim().to_string();
                        if !desc.is_empty() {
                            artifact.gaps.push(Gap { description: desc, gap_type: gap_type.take() });
                        }
                        in_gap = false;
                        in_gap_text = false;
                        gap_text.clear();
                        gap_type = None;
                    }
                    "gaps" => {
                        in_gaps = false;
                    }
                    "claim" => {
                        // A revision may back a claim's words without a new text.
                        if !claim_text.is_empty() || !claim_mark.words.is_empty() {
                            use crate::ttd::artifact::Claim;
                            // Normalise agreement level — dialect-specific.
                            let agreement_level = match profile {
                                PromptProfile::V1Delphi => {
                                    // v1: normalise out-of-vocab to "divided" (existing mechanism).
                                    let raw = claim_agreement.as_deref().unwrap_or("divided");
                                    let level = if matches!(
                                        raw,
                                        "consensus" | "majority" | "divided" | "minority"
                                    ) {
                                        raw.to_string()
                                    } else {
                                        "divided".to_string()
                                    };
                                    Some(level)
                                }
                                PromptProfile::V2LitReview | PromptProfile::V3LitReviewLong => {
                                    // v2: preserve explicit in-vocab label if present; otherwise None.
                                    // Never fabricate "divided". Decision 0: v3 parses as v2.
                                    claim_agreement.as_deref().and_then(|raw| {
                                        if matches!(raw, "consensus" | "majority" | "divided" | "minority") {
                                            Some(raw.to_string())
                                        } else {
                                            None
                                        }
                                    })
                                }
                            };
                            // Normalise support_level via closed vocabulary (T-B1-01).
                            let support_level = if let Some(ref raw) = claim_support_level {
                                match normalise_support_level(raw) {
                                    Some(canonical) => Some(canonical.to_string()),
                                    None => {
                                        tracing::warn!(
                                            raw = %raw,
                                            "parse_synthesis_xml: out-of-vocabulary support_level rejected \
                                             (storing None — claim retained)"
                                        );
                                        None
                                    }
                                }
                            } else {
                                None
                            };
                            claim_marks.push(std::mem::take(&mut claim_mark));
                            artifact.claims.push(Claim {
                                text: claim_text.trim().to_string(),
                                agreement_level,
                                sources: claim_sources.clone(),
                                counterarguments: claim_counterarguments.clone(),
                                support_level,
                                evidence_grade: claim_evidence_grade.take(),
                                method: claim_method.take(),
                                year: claim_year.take(),
                                lineage: claim_lineage.take(),
                                quotes: std::mem::take(&mut claim_quotes),
                                node_refs: std::mem::take(&mut claim_node_refs),
                                citation: None,
                            });
                        }
                        in_claim = false;
                        in_claim_text = false;
                        in_claim_agreement = false;
                        in_v2_field = None;
                        claim_support_level = None;
                        v2_field_text.clear();
                    }
                    "text" if in_claim => { in_claim_text = false; }
                    "words" => { in_words = false; }
                    "agreement_level" if in_claim => { in_claim_agreement = false; }
                    "ref" if in_claim => {
                        let r = claim_ref_text.trim().to_string();
                        if !r.is_empty() {
                            claim_node_refs.push(r);
                        }
                        in_claim_ref = false;
                    }
                    "quote" if in_claim => {
                        let q = claim_quote_text.trim().to_string();
                        let src = claim_quote_source.trim().to_string();
                        // Source-less or empty quotes are dropped — a quote
                        // that names no source cannot be verified.
                        if !q.is_empty() && !src.is_empty() {
                            claim_quotes.push(crate::ttd::artifact::ClaimQuote {
                                source: src,
                                text: q,
                                status: None,
                                snapped: false,
                                inherited: false,
                                node_id: claim_quote_node.take(),
                            });
                        }
                        in_claim_quote = false;
                        claim_quote_text.clear();
                        claim_quote_source.clear();
                    }
                    "support_level" if in_claim => {
                        claim_support_level = Some(v2_field_text.trim().to_string());
                        in_v2_field = None;
                        v2_field_text.clear();
                    }
                    "evidence_grade" if in_claim => {
                        let v = v2_field_text.trim().to_string();
                        if !v.is_empty() { claim_evidence_grade = Some(v); }
                        in_v2_field = None;
                        v2_field_text.clear();
                    }
                    "method" if in_claim => {
                        let v = v2_field_text.trim().to_string();
                        if !v.is_empty() { claim_method = Some(v); }
                        in_v2_field = None;
                        v2_field_text.clear();
                    }
                    "year" if in_claim => {
                        let v = v2_field_text.trim().to_string();
                        if !v.is_empty() { claim_year = Some(v); }
                        in_v2_field = None;
                        v2_field_text.clear();
                    }
                    "lineage" if in_claim => {
                        let v = v2_field_text.trim().to_string();
                        if !v.is_empty() { claim_lineage = Some(v); }
                        in_v2_field = None;
                        v2_field_text.clear();
                    }
                    "counterargument" => {
                        if !counter_text.is_empty() {
                            claim_counterarguments.push(counter_text.trim().to_string());
                        }
                        in_counterargument = false;
                        counter_text.clear();
                    }
                    "area" | "item" => {
                        let text = current_text.trim().to_string();
                        if !text.is_empty() {
                            match current_section.as_str() {
                                "areas_of_agreement" => artifact.areas_of_agreement.push(text),
                                "areas_of_disagreement" => artifact.areas_of_disagreement.push(text),
                                "uncertainties" => artifact.uncertainties.push(text),
                                _ => {}
                            }
                        }
                        current_text.clear();
                    }
                    "uncertainty" => {
                        let text = current_text.trim().to_string();
                        if !text.is_empty() {
                            artifact.uncertainties.push(text);
                        }
                        current_text.clear();
                    }
                    "areas_of_agreement" | "areas_of_disagreement" | "uncertainties" => {
                        current_section.clear();
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => {
                tracing::warn!(error = %e, "a synthesis reply could not be read to its end");
                whole = false;
                break;
            }
            _ => {}
        }
        buf.clear();
    }

    (artifact, claim_marks, whole)
}

/// Extract the first occurrence of `<tag>...</tag>` from noisy LLM output.
pub(crate) fn extract_xml_block(output: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");

    let start = output.find(&open)?;
    let end = output[start..].find(&close).map(|i| start + i + close.len())?;
    Some(output[start..end].to_string())
}

/// Parse `<gaps>` XML into `Vec<IdentifiedGap>`.
///
/// T1 ruled contract: missing or empty `<gaps>` block → `Ok(vec![])` (never
/// `Err`, never a bare `Vec`). A gap is valid iff it has a non-empty
/// `<description>`; `<query>` defaults to the description when absent.
///
/// Canonical copy for all three stages — narrative.rs and graph.rs import it
/// from here, so the parse behaviour cannot drift between stages.
pub(crate) fn parse_gaps_xml(output: &str) -> Result<Vec<IdentifiedGap>, TtdError> {
    let xml_block = match extract_xml_block(output, "gaps") {
        Some(block) => escape_stray_marks(&block),
        None => return Ok(Vec::new()),
    };

    use quick_xml::events::Event;
    use quick_xml::Reader;

    let mut reader = Reader::from_str(&xml_block);
    reader.trim_text(true);

    let mut gaps = Vec::new();
    let mut buf = Vec::new();
    let mut in_description = false;
    let mut in_query = false;
    let mut description = String::new();
    let mut query = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "gap" => {
                        description.clear();
                        query.clear();
                    }
                    "description" => { in_description = true; }
                    "query" => { in_query = true; }
                    _ => {}
                }
            }
            Ok(Event::Text(e)) => {
                let text = e.unescape().unwrap_or_default().to_string();
                if in_description {
                    description.push_str(&text);
                } else if in_query {
                    query.push_str(&text);
                }
            }
            Ok(Event::End(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "description" => { in_description = false; }
                    "query" => { in_query = false; }
                    "gap" => {
                        if !description.is_empty() {
                            gaps.push(IdentifiedGap {
                                description: description.trim().to_string(),
                                query: if query.is_empty() {
                                    description.trim().to_string()
                                } else {
                                    query.trim().to_string()
                                },
                            });
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => {
                tracing::warn!(error = %e, "a <gaps> reply could not be read to its end");
                break;
            }
            _ => {}
        }
        buf.clear();
    }

    Ok(gaps)
}

/// Parse a fitness score from a fitness-judge LLM response.
///
/// WR-08: delegates to the single canonical parser
/// `fitness::parse_fitness_response`. This carries the empty/whitespace → `None`
/// abstain (WR-03) and the integer CLAMP to `[1,5]` (CR-03). One source of truth
/// across all three stages.
pub(crate) fn parse_fitness_score(output: &str) -> Option<u8> {
    crate::ttd::fitness::parse_fitness_response(output).score
}

/// Apply a `<patch>` XML document to a synthesis draft.
///
/// Mirrors `gap_resolve_patch` semantics: add/modify/remove claims.
pub(crate) fn apply_synthesis_patch(
    draft: &SynthesisArtifact,
    patch_output: &str,
) -> Result<SynthesisArtifact, TtdError> {
    // For Phase 23, a patch that can't be parsed returns an error so the
    // full-regen fallback fires. A "<patch/>" empty patch is a no-op success.
    let xml_block = extract_xml_block(patch_output, "patch").ok_or_else(|| {
        TtdError::ParseFailed("no <patch> block in LLM output".into())
    })?;

    // Empty patch (<patch/> or <patch></patch>) is a no-op — return draft unchanged.
    let trimmed = xml_block
        .trim()
        .replace("<patch/>", "")
        .replace("<patch></patch>", "");
    if trimmed.trim().is_empty() {
        return Ok(draft.clone());
    }

    // For non-empty patches, the approach is best-effort: parse <add> blocks
    // and append new claims. Full patch semantics (modify/remove) are complex
    // XML operations; the fallback to full-regen handles the complex cases.
    use quick_xml::events::Event;
    use quick_xml::Reader;

    let mut refined = draft.clone();
    let xml_block = escape_stray_marks(&xml_block);
    let mut reader = Reader::from_str(&xml_block);
    reader.trim_text(true);
    let mut buf = Vec::new();
    let mut in_add = false;
    let mut in_add_claim = false;
    let mut claim_text = String::new();
    let mut in_text = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "add" => { in_add = true; }
                    "claim" if in_add => { in_add_claim = true; claim_text.clear(); }
                    "text" if in_add_claim => { in_text = true; }
                    _ => {}
                }
            }
            Ok(Event::Text(e)) => {
                if in_text {
                    claim_text.push_str(&e.unescape().unwrap_or_default());
                }
            }
            Ok(Event::End(e)) => {
                let tag = std::str::from_utf8(e.name().as_ref()).unwrap_or("").to_string();
                match tag.as_str() {
                    "text" if in_add_claim => { in_text = false; }
                    "claim" if in_add => {
                        if !claim_text.is_empty() {
                            use crate::ttd::artifact::Claim;
                            refined.claims.push(Claim {
                                text: claim_text.trim().to_string(),
                                agreement_level: Some("divided".into()),
                                sources: vec![],
                                counterarguments: vec![],
                                support_level: None,
                                evidence_grade: None,
                                method: None,
                                year: None,
                                lineage: None,
                                quotes: vec![],
                                node_refs: vec![],
                                citation: None,
                            });
                        }
                        in_add_claim = false;
                        claim_text.clear();
                    }
                    "add" => { in_add = false; }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => {
                tracing::warn!(error = %e, "a <patch> reply could not be read to its end");
                break;
            }
            _ => {}
        }
        buf.clear();
    }

    Ok(refined)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use async_trait::async_trait;

    use crate::adapter::ExpertResponse;
    use crate::adapter::SourceId;
    use crate::executor::AgentExecutor;
    use crate::ttd::artifact::{ArgumentationGraph, GraphNode};
    use crate::ttd::config::TtdConfig;
    use crate::ttd::fitness::FitnessEval;
    use crate::ttd::stages::RetrievedContext;
    use crate::ttd::state::IdentifiedGap;

    // ── Mock executor ─────────────────────────────────────────────────────────

    /// Records which tasks were invoked and returns a canned response.
    struct RecordingExecutor {
        response: String,
        invocations: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl AgentExecutor for RecordingExecutor {
        async fn execute(
            &self,
            _agent_id: &base::identity::AgentId,
            _instruction: &str,
            _model: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            self.invocations.lock().unwrap().push(task.to_string());
            Ok(self.response.clone())
        }
    }

    fn make_synthesis_xml_response() -> String {
        r#"<synthesis>
  <narrative>Test narrative.</narrative>
  <claims>
    <claim id="C1">
      <text>Climate change accelerates permafrost thaw.</text>
      <agreement_level>consensus</agreement_level>
      <sources>
        <source id="arxiv:2105.14103"/>
        <source id="arxiv:2105.14104"/>
      </sources>
      <counterarguments>
        <counterargument>Rate is uncertain.</counterargument>
      </counterarguments>
    </claim>
  </claims>
  <areas_of_agreement>
    <area>Experts agree on the mechanism</area>
  </areas_of_agreement>
  <areas_of_disagreement>
    <area>Rate of change is contested</area>
  </areas_of_disagreement>
  <uncertainties>
    <uncertainty>Long-term feedback loops remain unclear</uncertainty>
  </uncertainties>
</synthesis>"#
            .to_string()
    }

    fn make_graph() -> ArgumentationGraph {
        let mut g = ArgumentationGraph::new("study-1", "round-1", "q-1", "model", "v1/graph");
        g.nodes.push(GraphNode {
            id: "arxiv:2105.14103_c001".into(),
            claim: "Permafrost thaw releases methane.".into(),
            expert_id: "arxiv:2105.14103".into(),
            quote: Some("permafrost thaw".into()),
            verification_status: Some("verified".into()),
        });
        g
    }

    fn make_config() -> TtdConfig {
        TtdConfig::default()
    }

    fn make_expert_response() -> ExpertResponse {
        use crate::adapter::ResponseProvenance;
        ExpertResponse {
            expert_id: SourceId::new("arxiv:2105.14103"),
            prose: "Permafrost thaw accelerates under warming.".into(),
            provenance: ResponseProvenance {
                source_id: SourceId::new("arxiv:2105.14103"),
                title: "Permafrost Thaw Study".into(),
                year: Some(2021),
                authors: vec![],
                credibility_tier: search::CredibilityTier::Unknown,
            },
        }
    }

    // ── Test 1: use_graph_draft selects draft_graph ───────────────────────────

    /// When graph is Some, the executor is invoked with task="synthesis_draft"
    /// and the prompt contains graph-seeded content. When graph is None, it uses
    /// the plain draft path.
    ///
    /// Both branches must produce a SynthesisArtifact (from mock XML output).
    #[tokio::test]
    async fn use_graph_draft_selects_draft_graph() {
        let invocations = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let executor: Arc<dyn AgentExecutor> = Arc::new(RecordingExecutor {
            response: make_synthesis_xml_response(),
            invocations: invocations.clone(),
        });

        // Branch 1: graph present → use_graph_draft path
        let draft_gen_with_graph = SynthesisDraftGen::new(
            "synth-agent",
            "test-model",
            "v1/synthesis",
            Some(make_graph()),
        );

        let inputs = vec![make_expert_response()];
        let config = make_config();

        let result = draft_gen_with_graph
            .generate(&inputs, &executor, &config, None, None)
            .await
            .expect("generate with graph must succeed");

        assert!(
            !result.claims.is_empty(),
            "parsed synthesis must contain claims"
        );

        let invoked = invocations.lock().unwrap().clone();
        assert!(
            invoked.contains(&"synthesis_draft".to_string()),
            "executor must be called with task=synthesis_draft"
        );

        // Branch 2: graph = None → plain draft path
        invocations.lock().unwrap().clear();
        let draft_gen_no_graph = SynthesisDraftGen::new(
            "synth-agent",
            "test-model",
            "v1/synthesis",
            None, // no graph
        );

        let result_no_graph = draft_gen_no_graph
            .generate(&inputs, &executor, &config, None, None)
            .await
            .expect("generate without graph must succeed");

        assert!(
            !result_no_graph.claims.is_empty(),
            "plain draft must also produce claims"
        );
    }

    /// F14 option B: build_graph_evidence renders ALL verified-quote nodes
    /// grouped by source, independent of any draft node_refs, and skips
    /// unverified / quoteless nodes.
    #[test]
    fn build_graph_evidence_renders_verified_quote_nodes_only() {
        use crate::ttd::artifact::{ArgumentationGraph, GraphNode};
        let mut g = ArgumentationGraph::new("s", "r", "q", "m", "v2/lit-review");
        g.nodes.push(GraphNode {
            id: "arxiv:1_C1".into(),
            claim: "verified claim".into(),
            expert_id: "arxiv:1".into(),
            quote: Some("a verbatim verified passage".into()),
            verification_status: Some("verified".into()),
        });
        g.nodes.push(GraphNode {
            id: "arxiv:1_C2".into(),
            claim: "absent claim".into(),
            expert_id: "arxiv:1".into(),
            quote: Some("this one is not verified".into()),
            verification_status: Some("absent".into()),
        });
        g.nodes.push(GraphNode {
            id: "arxiv:2_C1".into(),
            claim: "quoteless".into(),
            expert_id: "arxiv:2".into(),
            quote: None,
            verification_status: Some("verified".into()),
        });

        let ev = build_graph_evidence(&g);
        assert!(ev.contains("### arxiv:1"), "verified node's source grouped: {ev}");
        assert!(ev.contains("arxiv:1_C1"), "verified node id present: {ev}");
        assert!(ev.contains("a verbatim verified passage"), "verified quote present: {ev}");
        assert!(!ev.contains("not verified"), "absent-status node excluded: {ev}");
        assert!(!ev.contains("arxiv:2"), "quoteless node excluded entirely: {ev}");
    }

    /// Depth-probe B: with panel prose, the evidence widens to the `## section`
    /// holding the verified quote; with an empty panel it is byte-identical to
    /// the node-anchors-only baseline (the F14 fidelity path is unchanged).
    #[test]
    fn build_graph_evidence_with_sections_adds_enclosing_section() {
        use crate::ttd::artifact::{ArgumentationGraph, GraphNode};
        let mut g = ArgumentationGraph::new("s", "r", "q", "m", "v2/lit-review");
        g.nodes.push(GraphNode {
            id: "arxiv:1_C1".into(),
            claim: "the LG/ME ablation".into(),
            expert_id: "arxiv:1".into(),
            quote: Some("removing the ME module degrades multi-hop reasoning".into()),
            verification_status: Some("verified".into()),
        });

        // Panel prose: a labelled method section whose body holds the quote plus
        // the surrounding mechanism the one-sentence quote omits.
        let prose = "## Introduction\n\nWe study memory modules.\n\n## Method\n\n\
            The architecture pairs a latent-graph (LG) module with a \
            memory-encoder (ME) module. In ablation, removing the ME module \
            degrades multi-hop reasoning by 23 points, isolating its contribution."
            .to_string();
        let panel = vec![("arxiv:1".to_string(), prose)];

        let widened = build_graph_evidence_with_sections(&g, &panel, &std::collections::BTreeMap::new());
        assert!(widened.contains("arxiv:1_C1"), "node anchor still present: {widened}");
        assert!(
            widened.contains("removing the ME module degrades multi-hop reasoning"),
            "verbatim quote anchor still present: {widened}"
        );
        assert!(
            widened.contains("context section \"Method\""),
            "enclosing section labelled: {widened}"
        );
        assert!(
            widened.contains("degrades multi-hop reasoning by 23 points"),
            "mechanism prose from the section reaches the merger: {widened}"
        );
        assert!(
            !widened.contains("We study memory modules"),
            "non-matching section excluded: {widened}"
        );

        // Empty panel ⇒ byte-identical to the node-anchors-only baseline.
        assert_eq!(
            build_graph_evidence_with_sections(&g, &[], &std::collections::BTreeMap::new()),
            build_graph_evidence(&g),
            "empty panel must equal the pre-B baseline"
        );
    }

    /// A quote the check accepts despite odd spacing must bring its section too.
    #[test]
    fn section_lookup_follows_the_quote_check_on_spacing() {
        use crate::ttd::artifact::{ArgumentationGraph, GraphNode};
        let mut g = ArgumentationGraph::new("s", "r", "q", "m", "v2/lit-review");
        g.nodes.push(GraphNode {
            id: "arxiv:a_C1".into(),
            claim: "a claim".into(),
            expert_id: "arxiv:a".into(),
            quote: Some("our first result holds".into()),
            verification_status: Some("verified".into()),
        });
        let prose = "## Intro\n\nNothing here.\n\n## Results\n\nNow our  first \nresult holds, by ablation.";
        let out = build_graph_evidence_with_sections(
            &g,
            &[("arxiv:a".to_string(), prose.to_string())],
            &std::collections::BTreeMap::new(),
        );
        assert!(out.contains("context section \"Results\""), "{out}");
        assert!(out.contains("by ablation"), "{out}");
        assert!(!out.contains("context section \"Intro\""), "{out}");
    }

    /// Stage-2 soft-filter: a rated source tags its `### header`; `Unknown` does
    /// not; an absent source does not. Tagging is independent of the section path.
    #[test]
    fn build_graph_evidence_tags_source_with_credibility_tier() {
        use crate::ttd::artifact::{ArgumentationGraph, GraphNode};
        use search::CredibilityTier;
        use std::collections::BTreeMap;

        let mut g = ArgumentationGraph::new("s", "r", "q", "m", "v2/lit-review");
        for src in ["arxiv:high", "arxiv:unknown", "arxiv:absent"] {
            g.nodes.push(GraphNode {
                id: format!("{src}_C1"),
                claim: "a claim".into(),
                expert_id: src.into(),
                quote: Some(format!("verbatim from {src}")),
                verification_status: Some("verified".into()),
            });
        }

        let mut tier_map = BTreeMap::new();
        tier_map.insert("arxiv:high".to_string(), CredibilityTier::High);
        tier_map.insert("arxiv:unknown".to_string(), CredibilityTier::Unknown);
        // "arxiv:absent" intentionally not in the map.

        let out = build_graph_evidence_with_sections(&g, &[], &tier_map);
        assert!(
            out.contains("### arxiv:high — high credibility"),
            "rated source tagged: {out}"
        );
        assert!(
            out.contains("### arxiv:unknown\n"),
            "Unknown renders no tag: {out}"
        );
        assert!(
            out.contains("### arxiv:absent\n"),
            "absent source renders no tag: {out}"
        );
    }

    // ── Test 2: heuristic_identify fires on no gaps ───────────────────────────

    /// When gap_identify returns no gaps (empty XML or no <gap> elements), the
    /// heuristic fires and produces IdentifiedGap items where description == query.
    #[tokio::test]
    async fn heuristic_identify_fires_on_no_gaps() {
        // Empty <gaps/> response → heuristic fires
        let invocations = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let executor: Arc<dyn AgentExecutor> = Arc::new(RecordingExecutor {
            response: "<gaps/>".to_string(), // no gaps
            invocations: invocations.clone(),
        });

        let gap_identify = SynthesisGapIdentify::new("gap-agent", "test-model");

        // Build a draft with one single-source claim (heuristic should catch it)
        use crate::ttd::artifact::{Claim, SynthesisArtifact};
        let mut draft = SynthesisArtifact::new(
            "study-1", "round-1", "q-1", "model", "v1/synthesis",
        );
        draft.claims.push(Claim {
            text: "Climate change is accelerating".into(),
            agreement_level: Some("consensus".into()),
            sources: vec!["arxiv:2105.14103".into()], // single source
            counterarguments: vec![],                  // no counterargs
            support_level: None,
            evidence_grade: None,
            method: None,
            year: None,
            lineage: None,
            quotes: vec![],
            node_refs: vec![],
            citation: None,
        });
        // no uncertainties (another heuristic trigger)

        let config = make_config();
        let fitness = FitnessEval::new(vec![]);

        let gaps = gap_identify
            .identify(&draft, &fitness, &executor, &config)
            .await
            .expect("identify must succeed");

        // Heuristic should have produced gaps
        assert!(
            !gaps.is_empty(),
            "heuristic_identify must produce at least one gap"
        );

        // description == query for heuristic gaps
        for gap in &gaps {
            assert_eq!(
                gap.description, gap.query,
                "heuristic gap: description must equal query (synthesis_tasks.py:473)"
            );
        }
    }

    // ── Test 3: synthesis_gap_resolve_fallback ────────────────────────────────

    /// patch → full-regen → heuristic three-tier fallback.
    /// Tier 1 (patch): returns invalid XML → falls through.
    /// Tier 2 (full-regen): also returns invalid XML → falls through.
    /// Tier 3 (heuristic): returns draft with retrieved IDs added.
    #[tokio::test]
    async fn synthesis_gap_resolve_fallback() {
        let invocations = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        // Both spawns return invalid XML so both tiers 1 and 2 fail
        let executor: Arc<dyn AgentExecutor> = Arc::new(RecordingExecutor {
            response: "not xml".to_string(),
            invocations: invocations.clone(),
        });

        let gap_resolve = SynthesisGapResolve::new("resolve-agent", "test-model");

        use crate::ttd::artifact::{Claim, SynthesisArtifact};
        let mut draft = SynthesisArtifact::new(
            "study-1", "round-1", "q-1", "model", "v1/synthesis",
        );
        draft.claims.push(Claim {
            text: "Permafrost thaw is accelerating".into(),
            agreement_level: Some("majority".into()),
            sources: vec!["arxiv:2105.14103".into()],
            counterarguments: vec![],

            support_level: None,

            evidence_grade: None,

            method: None,

            year: None,

            lineage: None,
            quotes: vec![],
            node_refs: vec![],
            citation: None,
        });

        let gaps = vec![IdentifiedGap {
            description: "Find more evidence".into(),
            query: "permafrost thaw evidence".into(),
        }];

        let retrieved = vec![RetrievedContext {
            source_id: "arxiv:9999.00001".into(),
            content: "Additional evidence on permafrost thaw.".into(),
            section: None,
        }];

        let config = make_config();

        let result = gap_resolve
            .resolve(&draft, &FitnessEval::new(vec![]), &gaps, &retrieved, &executor, &config)
            .await
            .expect("resolve with all-fail tiers must still succeed via heuristic");

        // Heuristic resolve adds the retrieved source ID to single-source claims
        let claim = &result.claims[0];
        assert!(
            claim.sources.contains(&"arxiv:9999.00001".to_string()),
            "heuristic_resolve must add retrieved source IDs to single-source claims"
        );

        // Two spawns must have been invoked (patch + full-regen), then heuristic
        let invoked = invocations.lock().unwrap().clone();
        assert!(
            invoked.contains(&"synthesis_gap_resolve_patch".to_string()),
            "tier 1: patch spawn must be attempted"
        );
        assert!(
            invoked.contains(&"synthesis_gap_resolve".to_string()),
            "tier 2: full-regen spawn must be attempted"
        );
    }

    // ── Test 4: heuristic_gap_description_doubles_as_query ───────────────────

    /// The heuristic_identify method's gaps have description == query.
    #[test]
    fn heuristic_gap_description_doubles_as_query() {
        let gap_identify = SynthesisGapIdentify::new("gap-agent", "test-model");

        use crate::ttd::artifact::{Claim, SynthesisArtifact};
        let mut draft = SynthesisArtifact::new(
            "study-1", "round-1", "q-1", "model", "v1/synthesis",
        );
        draft.claims.push(Claim {
            text: "Test claim with single source".into(),
            agreement_level: Some("consensus".into()),
            sources: vec!["s001".into()], // single source → triggers heuristic
            counterarguments: vec![],

            support_level: None,

            evidence_grade: None,

            method: None,

            year: None,

            lineage: None,
            quotes: vec![],
            node_refs: vec![],
            citation: None,
        });

        let gaps = gap_identify.heuristic_identify(&draft);
        assert!(!gaps.is_empty(), "heuristic must produce gaps for single-source claim");
        for gap in &gaps {
            assert_eq!(
                gap.description, gap.query,
                "description must equal query for heuristic gaps"
            );
        }
    }

    // ── Test 5: parse_synthesis_xml round-trip ────────────────────────────────

    #[test]
    fn parse_synthesis_xml_extracts_claims() {
        let xml = make_synthesis_xml_response();
        let artifact = parse_synthesis_xml(&xml, "test-model", "v1/synthesis", PromptProfile::V1Delphi)
            .expect("parse must succeed on valid XML");

        assert_eq!(artifact.claims.len(), 1);
        assert_eq!(artifact.claims[0].text, "Climate change accelerates permafrost thaw.");
        assert_eq!(artifact.claims[0].agreement_level.as_deref(), Some("consensus"));
        assert_eq!(artifact.areas_of_agreement.len(), 1);
        assert_eq!(artifact.areas_of_disagreement.len(), 1);
        assert_eq!(artifact.uncertainties.len(), 1);
    }

    // ── Probe-10 provenance regression: source tag dialects ──────────────────

    /// Self-closing `<source id="x"/>` (the diffusion prompt format example)
    /// arrives as Event::Empty and MUST be captured. Probe 10 shipped every
    /// claim with sources: [] because this arm was missing.
    #[test]
    fn parse_self_closing_source_ids() {
        let xml = r#"<synthesis>
  <claims>
    <claim id="C1">
      <text>Permafrost thaw releases methane.</text>
      <agreement_level>consensus</agreement_level>
      <sources>
        <source id="arxiv:2105.14103"/>
        <source id="s2:abc123"/>
      </sources>
    </claim>
  </claims>
</synthesis>"#;
        let artifact = parse_synthesis_xml(xml, "test-model", "v1/synthesis", PromptProfile::V1Delphi)
            .expect("parse must succeed");
        assert_eq!(artifact.claims.len(), 1);
        assert_eq!(
            artifact.claims[0].sources,
            vec!["arxiv:2105.14103".to_string(), "s2:abc123".to_string()],
            "self-closing <source id=.../> must be captured (Event::Empty arm)"
        );
    }

    /// Worklist item 4 (quote-grounded synthesis): v2 claim quotes
    /// `<quotes><quote source="...">text</quote></quotes>` parse into
    /// `Claim.quotes` with status None (verification stamps later).
    /// Source-less quotes are dropped — unverifiable.
    #[test]
    fn parse_v2_claim_quotes() {
        let xml = r#"<synthesis>
  <claims>
    <claim id="C1">
      <text>Permafrost thaw releases methane.</text>
      <sources><source id="arxiv:2105.14103"/></sources>
      <quotes>
        <quote source="arxiv:2105.14103">observed methane flux increased by 38%</quote>
        <quote>source-less quote must be dropped</quote>
      </quotes>
    </claim>
  </claims>
</synthesis>"#;
        let artifact =
            parse_synthesis_xml(xml, "test-model", "v2/lit-review", PromptProfile::V2LitReview)
                .expect("parse must succeed");
        assert_eq!(artifact.claims.len(), 1);
        let quotes = &artifact.claims[0].quotes;
        assert_eq!(quotes.len(), 1, "source-less quote must be dropped");
        assert_eq!(quotes[0].source, "arxiv:2105.14103");
        assert_eq!(quotes[0].text, "observed methane flux increased by 38%");
        assert_eq!(quotes[0].status, None, "status stamps only at verification");
    }

    /// F14: node-cited drafts emit `<node_refs><ref>node_id</ref></node_refs>`
    /// per claim instead of authored quotes. The parser must capture them into
    /// `Claim.node_refs` so the Opus merger and the deterministic floor can
    /// resolve each claim's supporting graph nodes by exact id.
    #[test]
    fn parse_v2_claim_node_refs() {
        let xml = r#"<synthesis>
  <claims>
    <claim id="C1">
      <text>Abrupt thaw outpaces gradual thaw.</text>
      <sources><source id="arxiv:2105.14103"/></sources>
      <node_refs><ref>p001_c1</ref><ref>p004_c2</ref><ref>  </ref></node_refs>
    </claim>
  </claims>
</synthesis>"#;
        let artifact =
            parse_synthesis_xml(xml, "test-model", "v2/lit-review", PromptProfile::V2LitReview)
                .expect("parse must succeed");
        assert_eq!(artifact.claims.len(), 1);
        assert_eq!(
            artifact.claims[0].node_refs,
            vec!["p001_c1".to_string(), "p004_c2".to_string()],
            "non-empty <ref> node ids captured in order; blank refs dropped"
        );
        assert!(
            artifact.claims[0].quotes.is_empty(),
            "node-cited drafts author no quotes"
        );
    }

    /// The aggregator_revision output format uses `<claim agreement="...">`
    /// (attribute) and `<source expert_id="...">` (different attribute name).
    /// The parser must speak this dialect too — the revision output REPLACES
    /// the synthesis, so missing it launders provenance and agreement away.
    #[test]
    fn parse_revision_dialect_sources_and_agreement() {
        let xml = r#"<synthesis>
  <claims>
    <claim id="C1" agreement="majority" corroboration_count="3">
      <text>Permafrost thaw releases methane.</text>
      <sources>
        <source expert_id="arxiv:2105.14103">
          <quote>permafrost thaw releases significant methane</quote>
        </source>
      </sources>
    </claim>
  </claims>
</synthesis>"#;
        let artifact = parse_synthesis_xml(xml, "test-model", "v1/synthesis", PromptProfile::V1Delphi)
            .expect("parse must succeed");
        assert_eq!(artifact.claims.len(), 1);
        assert_eq!(
            artifact.claims[0].sources,
            vec!["arxiv:2105.14103".to_string()],
            "revision-format <source expert_id=...> must be captured"
        );
        assert_eq!(
            artifact.claims[0].agreement_level.as_deref(),
            Some("majority"),
            "revision-format <claim agreement=...> attribute must be read"
        );
    }

    // ── V2 profile selection tests ────────────────────────────────────────────

    /// V2LitReview profile returns V2_SYNTHESIS_WEIGHTS (5 dims) and is_valid_v2.
    #[test]
    fn v2_synthesis_fitness_returns_v2_weights_and_validity_fn() {
        use crate::ttd::fitness::FitnessEval;
        use crate::ttd::term_sheet::PromptProfile;
        use crate::ttd::weights::{SYNTHESIS_WEIGHTS, V2_SYNTHESIS_WEIGHTS};

        let v2 = SynthesisEvalFitness::new("agent", "model")
            .with_profile(PromptProfile::V2LitReview);
        assert_eq!(
            v2.weights(),
            V2_SYNTHESIS_WEIGHTS,
            "V2LitReview must return V2_SYNTHESIS_WEIGHTS"
        );
        assert_eq!(
            v2.weights().len(),
            5,
            "V2 synthesis weight table must have 5 dims"
        );
        let vfn = v2.validity_fn();
        let ok = FitnessEval::new(vec![("faithfulness".into(), Some(4))]);
        assert!(vfn(&ok), "faithfulness=4 must be valid for V2 synthesis");
        let fail = FitnessEval::new(vec![("faithfulness".into(), Some(3))]);
        assert!(!vfn(&fail), "faithfulness=3 must be invalid for V2 synthesis");

        // V1 path unchanged
        let v1 = SynthesisEvalFitness::new("agent", "model");
        assert_eq!(
            v1.weights(),
            SYNTHESIS_WEIGHTS,
            "V1Delphi must return SYNTHESIS_WEIGHTS"
        );
        assert_eq!(
            v1.weights().len(),
            6,
            "V1 synthesis weight table must have 6 dims"
        );
    }

    // ╔═══════════════════════════════════════════════════════════════════════╗
    // ║ SEAM F4a — SYNTHESIS parser (characterisation net, W-522022c5)          ║
    // ║ Reaches the file-level `parse_gaps_xml` (pub(crate)) via super::super.   ║
    // ║ PINS THE T1 RULED CONTRACT: missing/empty <gaps> → Ok(vec![]); a gap is  ║
    // ║ valid iff non-empty <description>; <query> defaults to description.      ║
    // ║ (Re-baselined from the prior Err-on-missing split per the trip-wire      ║
    // ║  protocol — the contract change is INTENDED under Skuld's T1 ruling.)    ║
    // ╚═══════════════════════════════════════════════════════════════════════╝
    mod retrieved_evidence {
        use super::*;
        use crate::ttd::artifact::{Claim, ClaimQuote};

        fn artifact_with_quotes(quotes: Vec<(&str, &str)>) -> SynthesisArtifact {
            SynthesisArtifact {
                schema_version: "2.0".into(),
                study_id: String::new(),
                round_id: String::new(),
                question_id: String::new(),
                generated_at: chrono::Utc::now(),
                model: "m".into(),
                prompt_version: "v".into(),
                code_version: crate::ttd::artifact::code_version(),
                claims: vec![Claim {
                    text: "c".into(),
                    agreement_level: None,
                    sources: quotes.iter().map(|(s, _)| s.to_string()).collect(),
                    counterarguments: vec![],
                    support_level: None,
                    evidence_grade: None,
                    method: None,
                    year: None,
                    lineage: None,
                    quotes: quotes
                        .into_iter()
                        .map(|(s, t)| ClaimQuote {
                            source: s.into(),
                            text: t.into(),
                            status: None,
                            snapped: false,
                            inherited: false,
                            node_id: None,
                        })
                        .collect(),
                    node_refs: vec![],
                    citation: None,
                }],
                areas_of_agreement: vec![],
                areas_of_disagreement: vec![],
                uncertainties: vec![],
                minority_reports: vec![],
                narrative: String::new(),
                narrative_statements: vec![],
                gaps: vec![],
            }
        }

        fn build(cands: &[SynthesisArtifact], graph: Option<&ArgumentationGraph>, texts: &[(&str, &str)]) -> String {
            let texts = texts.iter().map(|(id, t)| (id.to_string(), t.to_string())).collect();
            super::super::build_merger_evidence(cands, graph, &texts, &Default::default())
        }

        /// Every draft quote is shown once with the text round it, whether the
        /// paper is in the graph or not. A node quote is not listed twice.
        #[test]
        fn each_draft_quote_comes_with_the_text_round_it() {
            let mut graph = ArgumentationGraph::new("s", "r", "q", "m", "v");
            graph.nodes.push(GraphNode {
                id: "arxiv:1_n1".into(),
                claim: "a claim".into(),
                expert_id: "arxiv:1".into(),
                quote: Some("Thaw is fast here.".into()),
                verification_status: Some("verified".into()),
            });
            let cands = [
                artifact_with_quotes(vec![("arxiv:1", "Thaw is fast"), ("arxiv:1", "Lakes  drain late."), ("arxiv:2", "Moss dries.")]),
                artifact_with_quotes(vec![("arxiv:1", "Lakes drain late."), ("arxiv:3", "Not stored.")]),
            ];
            let far = "Filler words. ".repeat(300);
            let one = format!("## Start\n\nTold first. {far}\n## Results\n\n{far}Before it.\nThaw is fast here. After it. Lakes drain\nlate. {far}The end.");
            let out = build(&cands, Some(&graph), &[("arxiv:1", &one), ("arxiv:2", "All else. Moss dries. And more.")]);

            let (first, rest) = out.split_once("### arxiv:2 — retrieved (no graph node)\n").unwrap();
            assert!(first.contains("### arxiv:1\n- node `arxiv:1_n1`"), "{first}");
            assert_eq!(first.matches("- retrieved quote: ").count(), 1, "one is a node quote, one a repeat: {first}");
            assert!(first.contains("- retrieved quote: \"Lakes drain late.\"\n"));
            assert_eq!(first.matches("context section \"Results\"").count(), 1, "the two parts are joined: {first}");
            assert!(first.contains("Before it. Thaw is fast here. After it. Lakes drain late. Filler"), "{first}");
            assert!(!first.contains("Told first") && !first.contains("The end"), "only the text near a quote: {first}");
            assert!(first.contains("\n  words. Filler") || first.contains("\n  Filler"), "cut at a space: {first}");

            assert!(rest.contains("- retrieved quote: \"Moss dries.\"\n"));
            assert!(rest.contains("All else. Moss dries. And more."), "{rest}");
            assert!(rest.contains("### arxiv:3 — retrieved (no graph node)\n- retrieved quote: \"Not stored.\"\n"));
        }

        /// The window counts characters, not bytes, and never ends in a word.
        #[test]
        fn context_is_cut_between_words() {
            let side = "déjà ".repeat(400);
            let text = format!("## R\n{side}QUOTE, {side}");
            let out = super::super::context_round(&text, &["QUOTE".to_string()]);
            let body = out.trim().lines().last().unwrap().trim();
            assert!(body.split(' ').all(|w| w == "déjà" || w == "QUOTE,"), "{body}");
            assert!((1900..=2010).contains(&body.chars().count()), "{}", body.chars().count());
        }

        /// Fabricated ids (run 4: `C14_synthesis_reference`) never become evidence.
        #[test]
        fn junk_ids_and_empty_quotes_stay_out() {
            let cand = artifact_with_quotes(vec![("C14_synthesis_reference", "fabricated id quote"), ("arxiv:1", " ")]);
            assert_eq!(build(&[cand], None, &[]), "");
        }

        /// The merger reads papers outside the panel through the refresher. When
        /// that fails, their quotes are still shown.
        #[tokio::test]
        async fn the_merger_fetches_the_text_of_quoted_papers() {
            struct Store(bool, std::sync::Mutex<Vec<String>>);
            #[async_trait]
            impl crate::ttd::engine::PanelRefresher for Store {
                async fn refresh(&self, ids: &[String]) -> Result<Vec<ExpertResponse>, String> {
                    self.1.lock().unwrap().extend_from_slice(ids);
                    let mut paper = make_expert_response();
                    paper.expert_id = SourceId::new("arxiv:2");
                    paper.prose = "## Method\nAll else. Moss dries. And more.".into();
                    paper.provenance.title = "Moss Study".into();
                    paper.provenance.year = Some(2020);
                    paper.provenance.authors = vec!["Ann Lee".into(), "Bo Ray".into()];
                    if self.0 { Ok(vec![paper]) } else { Err("locked".into()) }
                }
            }
            struct Seen(std::sync::Mutex<String>);
            #[async_trait]
            impl AgentExecutor for Seen {
                async fn execute(&self, _a: &base::identity::AgentId, prompt: &str, _m: &str, _t: &str) -> base::AlzinaResult<String> {
                    *self.0.lock().unwrap() = prompt.to_string();
                    Ok(NEW_SYNTHESIS.into())
                }
            }
            for works in [true, false] {
                let store = Arc::new(Store(works, Default::default()));
                let seen = Arc::new(Seen(Default::default()));
                let exec: Arc<dyn AgentExecutor> = seen.clone();
                let mut cand = artifact_with_quotes(vec![("arxiv:2", "Moss dries."), ("arxiv:2105.14103", "thaw accelerates")]);
                cand.claims[0].sources = ["arxiv:4", "Candidate1"].map(String::from).to_vec();
                SynthesisMerger::new("a", "m", "v")
                    .with_profile(PromptProfile::V2LitReview)
                    .with_panel(&[make_expert_response()])
                    .with_refresher(Some(store.clone()))
                    .merge(&[cand], &exec, &make_config())
                    .await
                    .unwrap();
                assert_eq!(*store.1.lock().unwrap(), ["arxiv:2", "arxiv:4"], "the panel paper is at hand");
                let prompt = seen.0.lock().unwrap().clone();
                assert!(prompt.contains("- retrieved quote: \"Moss dries.\""));
                assert_eq!(prompt.contains("All else. Moss dries. And more."), works);
                assert!(prompt.contains("Permafrost thaw accelerates under warming."), "panel text");
                // The list names every cited paper, also one that could not be read.
                assert!(prompt.contains("- arxiv:2105.14103: Permafrost Thaw Study (2021) — "), "{prompt}");
                let title = if works { "Moss Study (2020) — Ann Lee et al." } else { "title unknown" };
                assert!(prompt.contains(&format!("- arxiv:2: {title}\n")), "{prompt}");
                assert!(prompt.contains("- arxiv:4: title unknown\n"), "{prompt}");
                assert!(!prompt.contains("- Candidate1"), "no paper id");
            }
        }
    }

    mod f4a_synthesis_parser {
        #[test]
        fn f4_synthesis_desc_only_yields_one_gap() {
            let xml = "<gaps><gap><description>a gap</description></gap></gaps>";
            let out = super::super::parse_gaps_xml(xml).expect("synthesis: desc-only must be Ok");
            assert_eq!(out.len(), 1, "F4: synthesis emits a gap on desc-only (query defaults to desc)");
            assert_eq!(out[0].query, out[0].description, "F4: synthesis defaults query→description");
        }

        #[test]
        fn f4_synthesis_missing_block_is_ok_empty() {
            // PINS THE T1 RULED CONTRACT: missing block → Ok(vec![]) (never Err).
            let out = super::super::parse_gaps_xml("no gaps block here at all");
            assert!(
                matches!(out, Ok(ref v) if v.is_empty()),
                "F4: synthesis MUST return Ok(vec![]) on missing block (T1 contract: never Err)"
            );
        }

        #[test]
        fn f4_synthesis_does_not_panic_on_multibyte_unterminated() {
            // Probe fixtures I2/A3 shapes — must not panic, returns Err for unterminated.
            let multibyte_unterminated = "<gaps><gap><description>café — naïve</description>";
            let r = std::panic::catch_unwind(|| super::super::parse_gaps_xml(multibyte_unterminated));
            assert!(r.is_ok(), "F4: synthesis must not PANIC on multibyte/unterminated input");
        }
    }

    /// Returns `replies` in order (the last one repeats) and records each task.
    struct Scripted {
        replies: Vec<&'static str>,
        tasks: std::sync::Mutex<Vec<String>>,
    }
    #[async_trait]
    impl AgentExecutor for Scripted {
        async fn execute(
            &self,
            _a: &base::identity::AgentId,
            _i: &str,
            _m: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            let mut tasks = self.tasks.lock().unwrap();
            let reply = self.replies[tasks.len().min(self.replies.len() - 1)];
            tasks.push(task.to_string());
            Ok(reply.to_string())
        }
    }

    const OLD_SYNTHESIS: &str = r#"<synthesis><narrative>N</narrative><claims><claim id="C1"><text>Old.</text><sources><source id="arxiv:2105.14103"/></sources></claim></claims></synthesis>"#;
    const NEW_SYNTHESIS: &str = r#"<synthesis><narrative>N</narrative><claims><claim id="C1"><text>New.</text><sources><source id="arxiv:2105.14103"/></sources></claim></claims></synthesis>"#;

    /// Resolve a one-claim draft in the v3 profile; return claim texts and call count.
    async fn resolve_v3(replies: Vec<&'static str>) -> (Vec<String>, usize) {
        let profile = PromptProfile::V3LitReviewLong;
        let scripted = Arc::new(Scripted { replies, tasks: Default::default() });
        let exec: Arc<dyn AgentExecutor> = scripted.clone();
        let resolver = SynthesisGapResolve { agent_id: "a".into(), model: "m".into(), profile };
        let draft = parse_synthesis_xml(OLD_SYNTHESIS, "m", "v", profile).unwrap();
        let gaps = [IdentifiedGap { description: "g".into(), query: "q".into() }];
        let hits = [RetrievedContext {
            source_id: "arxiv:2105.14104".into(),
            content: "body".into(),
            section: None,
        }];
        let out = resolver
            .resolve(&draft, &FitnessEval::new(vec![]), &gaps, &hits, &exec, &make_config())
            .await
            .unwrap();
        let calls = scripted.tasks.lock().unwrap().len();
        (out.claims.into_iter().map(|c| c.text).collect(), calls)
    }

    /// #24: a full <synthesis> in the first reply is the answer. One call, not two.
    #[tokio::test]
    async fn full_synthesis_in_first_reply_is_used() {
        assert_eq!(resolve_v3(vec![NEW_SYNTHESIS]).await, (vec!["New.".to_string()], 1));
    }

    /// #24: an unusable first reply still gets a second attempt.
    #[tokio::test]
    async fn unusable_first_synthesis_reply_gets_a_second_attempt() {
        for bad in [
            "no xml here",
            "<synthesis><claims><claim id=\"cut",
            "<synthesis><narrative>N</narrative></synthesis>",
        ] {
            let got = resolve_v3(vec![bad, NEW_SYNTHESIS]).await;
            assert_eq!(got, (vec!["New.".to_string()], 2), "first reply: {bad}");
        }
    }

    #[test]
    fn only_our_tags_and_valid_entities_are_markup() {
        for same in [
            r#"<claim id="a&b"><year>2026</year><source id="x"/></claim>"#,
            "<!-- a note --><claims\n></claims>",
            "a &lt; b &amp; c &#60; d",
        ] {
            assert_eq!(escape_stray_marks(same), same);
        }
        assert_eq!(
            escape_stray_marks("<text>x<y, <think>, <texts>, R&D; &nbsp; 5 <</text>"),
            "<text>x&lt;y, &lt;think>, &lt;texts>, R&amp;D; &amp;nbsp; 5 &lt;</text>"
        );
    }

    const STRAY: &str = "loss < 0.1 in R&D at x<y";

    #[test]
    fn stray_marks_cost_no_claim_and_no_gap() {
        let claim = format!(r#"<claim><text>{STRAY}</text><quotes><quote source="arxiv:1">{STRAY}</quote></quotes></claim>"#);
        let xml = format!(
            "<synthesis><claims>{claim}{claim}</claims><uncertainties><uncertainty>{STRAY}</uncertainty></uncertainties></synthesis>"
        );
        let (read, loss) = parse_synthesis_reply(&xml, "m", "v", PromptProfile::V2LitReview).unwrap();
        assert_eq!(loss, None);
        assert_eq!(read.claims.len(), 2);
        assert!(read.claims.iter().all(|c| c.text == STRAY && c.quotes[0].text == STRAY));
        assert_eq!(read.uncertainties, [STRAY]);

        let gap = format!("<gap><description>{STRAY}</description><query>{STRAY}</query></gap>");
        let gaps = parse_gaps_xml(&format!("<gaps>{gap}{gap}</gaps>")).unwrap();
        assert_eq!(gaps.len(), 2);
        assert!(gaps.iter().all(|g| g.description == STRAY && g.query == STRAY));

        let patch = format!("<patch><add>{claim}{claim}</add></patch>");
        let patched = apply_synthesis_patch(&read, &patch).unwrap();
        assert_eq!(patched.claims.len(), 4);
        assert_eq!(patched.claims[3].text, STRAY);
    }

    /// A reply that cannot be read to its end loses claims, so the run must say so.
    #[tokio::test]
    async fn a_reply_read_in_part_is_reported() {
        const BROKEN: &str = r#"<synthesis><claims><claim><text>Kept.</text><sources><source id="arxiv:1"/></sources></claim><claim><text>Lost.</quote></claim></claims></synthesis>"#;
        let profile = PromptProfile::V2LitReview;
        let exec: Arc<dyn AgentExecutor> =
            Arc::new(RecordingExecutor { response: BROKEN.into(), invocations: Default::default() });
        // The second refinement reply is the first that can be used.
        let second: Arc<dyn AgentExecutor> =
            Arc::new(Scripted { replies: vec!["no xml here", BROKEN], tasks: Default::default() });
        let config = make_config();
        let resolver = SynthesisGapResolve { agent_id: "a".into(), model: "m".into(), profile };
        let old = parse_synthesis_xml(OLD_SYNTHESIS, "m", "v", profile).unwrap();
        let fitness = FitnessEval::new(vec![]);
        let kept = [
            SynthesisDraftGen::new("a", "m", "v", None)
                .with_profile(profile)
                .generate(&[make_expert_response()], &exec, &config, None, None)
                .await,
            resolver.resolve(&old, &fitness, &[], &[], &exec, &config).await,
            resolver.resolve(&old, &fitness, &[], &[], &second, &config).await,
            SynthesisMerger::new("a", "m", "v").merge(std::slice::from_ref(&old), &exec, &config).await,
        ];
        for reply in kept {
            assert_eq!(reply.unwrap().claims.len(), 1);
        }
        let lost = |what| format!("stage synthesis {what}: the reply could be read only in part, 1 of 2 claims kept");
        assert_eq!(
            config.degradation_sink.drain(),
            [lost("draft"), lost("refinement"), lost("refinement"), lost("merge")]
        );
    }
}
