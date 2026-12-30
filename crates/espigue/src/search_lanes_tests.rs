//! Tests of the path from live search to the panel, against mock services.
//! A child of `pipeline` so it can reach the private lane functions.

use super::*;
use crate::context::ContextConfig;
use base::error::AlzinaResult;
use search::{ArxivClient, ArxivConfig, ArxivResult, LitGateway, S2Client, S2Config};
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const DIM: usize = 256;

/// Embeds text as a bag of words, so similarity is word overlap.
struct WordEmbedder;

#[async_trait::async_trait]
impl base::EmbeddingService for WordEmbedder {
    async fn embed(&self, text: &str, _task: EmbeddingTask) -> AlzinaResult<Vec<f32>> {
        let mut v = vec![0.0f32; DIM];
        for w in text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            let h = w
                .bytes()
                .fold(5381usize, |h, b| h.wrapping_mul(33) ^ b as usize);
            v[h % DIM] += 1.0;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        Ok(v.into_iter().map(|x| x / norm).collect())
    }

    async fn embed_batch(
        &self,
        texts: &[String],
        task: EmbeddingTask,
    ) -> AlzinaResult<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for t in texts {
            out.push(self.embed(t, task).await?);
        }
        Ok(out)
    }

    fn dimensions(&self) -> usize {
        DIM
    }
}

/// Mock arXiv and Semantic Scholar servers plus a context that points at them.
struct Rig {
    arxiv: MockServer,
    s2: MockServer,
    ctx: LitContext,
    _dir: tempfile::TempDir,
}

/// `calls` is the per-run budget of each search service. Full-text budgets are
/// zero, so nothing here can reach a real host.
async fn rig(calls: usize) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("lit.db");
    let mut cfg = ContextConfig::new(&db, "test-key".into());
    cfg.embedding_dim = DIM;
    cfg.rerank_model = None;
    let mut ctx = LitContext::open(cfg).await.unwrap();

    let arxiv = MockServer::start().await;
    let s2 = MockServer::start().await;
    ctx.embedder = Arc::new(WordEmbedder);
    ctx.arxiv_client = Arc::new(
        ArxivClient::new(ArxivConfig {
            base_url: arxiv.uri(),
            ar5iv_base_url: arxiv.uri(),
            min_interval_ms: 0,
            ..ArxivConfig::default()
        })
        .unwrap(),
    );
    ctx.s2_client = Arc::new(
        S2Client::with_config(
            S2Config { base_url: s2.uri(), min_interval_ms: 0, ..S2Config::default() },
            true,
        )
        .unwrap(),
    );
    ctx.gateway = Arc::new(LitGateway::new_with_pdf(calls, 0, calls, 0, true));
    Rig { arxiv, s2, ctx, _dir: dir }
}

/// An Atom feed of `(arxiv id, title)` in the given order.
fn feed(papers: &[(&str, &str)]) -> ResponseTemplate {
    let entries: String = papers
        .iter()
        .map(|(id, title)| {
            format!(
                "<entry><id>http://arxiv.org/abs/{id}v1</id><title>{title}</title>\
                 <summary>Abstract of {title}</summary>\
                 <published>2024-01-01T00:00:00Z</published>\
                 <author><name>A. Author</name></author></entry>"
            )
        })
        .collect();
    ResponseTemplate::new(200).set_body_string(format!(
        "<?xml version=\"1.0\"?><feed xmlns=\"http://www.w3.org/2005/Atom\">{entries}</feed>"
    ))
}

/// A Semantic Scholar search reply of `(id, arxiv id, title)`.
fn s2_reply(papers: &[(&str, Option<&str>, &str)]) -> ResponseTemplate {
    let data: Vec<_> = papers
        .iter()
        .map(|(id, arxiv, title)| {
            json!({
                "paperId": id,
                "title": title,
                "abstract": format!("Abstract of {title}"),
                "year": 2024,
                "citationCount": 1,
                "authors": [{"name": "A. Author"}],
                "externalIds": arxiv.map(|a| json!({"ArXiv": a})).unwrap_or(json!({})),
            })
        })
        .collect();
    ResponseTemplate::new(200).set_body_json(json!({ "data": data }))
}

async fn mount_arxiv(server: &MockServer, reply: ResponseTemplate) {
    Mock::given(method("GET")).and(path("/query")).respond_with(reply).mount(server).await;
}

async fn mount_s2(server: &MockServer, reply: ResponseTemplate) {
    Mock::given(method("GET"))
        .and(path("/paper/search"))
        .respond_with(reply)
        .mount(server)
        .await;
}

/// Store one abstract in the local corpus.
async fn store_paper(ctx: &LitContext, arxiv_id: &str, title: &str, abstract_text: &str) {
    let meta = ArxivResult {
        arxiv_id: arxiv_id.into(),
        title: title.into(),
        abstract_text: abstract_text.into(),
        authors: vec!["A. Author".into()],
        published: "2020-01-01T00:00:00Z".into(),
    };
    search::persist_arxiv_abstract(&ctx.lit_pool, &ctx.lit_store, ctx.embedder.as_ref(), &meta)
        .await
        .unwrap();
}

fn soon() -> tokio::time::Instant {
    tokio::time::Instant::now() + LIVE_LIMIT
}

fn ids(hits: &[FusedHit]) -> Vec<&str> {
    hits.iter().map(|h| h.source_id.as_str()).collect()
}

// ── #38: the arXiv lane returns arXiv's papers ─────────────────────────────

#[tokio::test]
async fn arxiv_lane_returns_the_feed_in_feed_order() {
    let r = rig(5).await;
    // The local corpus matches the query far better than the feed does.
    for i in 0..12 {
        store_paper(&r.ctx, &format!("1001.{i:05}"), "bee waggle dance", "bee waggle dance").await;
    }
    mount_arxiv(
        &r.arxiv,
        feed(&[("2401.00003", "Third"), ("2401.00001", "First"), ("2401.00002", "Second")]),
    )
    .await;

    let (hits, _, degraded) = run_arxiv_lane_for_synthesize(
        &["bee waggle dance".to_string()],
        7,
        soon(),
        &r.ctx.arxiv_client,
        &r.ctx.gateway,
    )
    .await;

    assert_eq!(degraded, None);
    let got: Vec<_> = hits.iter().map(|h| (h.arxiv_id.as_str(), h.title.as_str())).collect();
    assert_eq!(
        got,
        [
            ("arxiv:2401.00003", "Third"),
            ("arxiv:2401.00001", "First"),
            ("arxiv:2401.00002", "Second"),
        ]
    );
    assert_eq!(hits[0].content, "Abstract of Third");
    // A call costs the same for 30 papers as for 7. The lane puts 7 forward.
    assert_eq!(sent(&r.arxiv, "max_results").await[0], "30");
}

/// The local lane searches after the live lanes save, so a paper new today can
/// be the closest match, ahead of what the corpus already held.
#[tokio::test]
async fn todays_papers_compete_for_local_votes() {
    let r = rig(5).await;
    for i in 0..3 {
        store_paper(&r.ctx, &format!("1001.0000{i}"), "bee foraging", "bee foraging").await;
    }
    mount_arxiv(&r.arxiv, feed(&[("2401.00009", "Other"), ("2401.00001", "bee dance")])).await;
    mount_s2(&r.s2, s2_reply(&[])).await;

    let (hits, _, _) =
        run_three_lane_fusion(&r.ctx, "bee dance", 10, RetrievalPolicy::Live).await;
    assert_eq!(ids(&hits)[0], "arxiv:2401.00001");
}

/// A paper new today, found by both services and then by the local search over
/// what they saved, is one entry and comes first.
#[tokio::test]
async fn paper_found_by_every_lane_appears_once_and_first() {
    let r = rig(5).await;
    store_paper(&r.ctx, "1001.00001", "bee foraging", "bee foraging").await;
    mount_arxiv(&r.arxiv, feed(&[("2401.00009", "Other"), ("2401.00001", "bee dance")])).await;
    mount_s2(&r.s2, s2_reply(&[("abc", Some("2401.00001"), "bee dance")])).await;

    let (hits, _, _) =
        run_three_lane_fusion(&r.ctx, "bee dance", 10, RetrievalPolicy::Live).await;

    assert_eq!(ids(&hits), ["arxiv:2401.00001", "arxiv:1001.00001", "arxiv:2401.00009"]);
}

// ── #42 (part): repeat searches share one outside call ─────────────────────

/// Stage 0 has already asked Semantic Scholar these questions. The fusion lane
/// reuses the answers, and so does a second gap with the same query.
#[tokio::test]
async fn repeat_searches_cost_one_outside_call() {
    let r = rig(20).await;
    let papers: Vec<String> = (0..5).map(|i| format!("2401.0000{i}")).collect();
    let papers: Vec<(&str, &str)> = papers.iter().map(|id| (id.as_str(), "bee dance")).collect();
    mount_arxiv(&r.arxiv, feed(&papers)).await;
    mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;

    search::explore_from_queries(
        "how do bees dance",
        &["bee dance".to_string()],
        &search::ExploreConfig { max_depth: 0, ..Default::default() },
        &r.ctx.s2_client,
        &r.ctx.gateway,
        &r.ctx.lit_pool,
        &r.ctx.lit_store,
        r.ctx.embedder.as_ref(),
    )
    .await;
    for query in ["bee dance", "Bee dance"] {
        let (hits, _, _) =
            run_three_lane_fusion(&r.ctx, query, 10, RetrievalPolicy::Live).await;
        assert!(ids(&hits).contains(&"s2:abc"));
    }

    assert_eq!(r.s2.received_requests().await.unwrap().len(), 1);
    assert_eq!(r.arxiv.received_requests().await.unwrap().len(), 1);
}

// ── #37: the first search sends short queries ──────────────────────────────

/// Answers the seed-query task and refuses every other one, so a review runs
/// as far as its first search and then stops.
struct SplitsTheQuestion(&'static str);

#[async_trait::async_trait]
impl AgentExecutor for SplitsTheQuestion {
    async fn execute(
        &self,
        _agent: &base::identity::AgentId,
        _prompt: &str,
        _model: &str,
        task: &str,
    ) -> AlzinaResult<String> {
        if task == "seed_query_decompose" {
            return Ok(self.0.to_string());
        }
        Err(base::error::AlzinaError::Search(base::error::SearchDetail {
            message: "test executor stops here".into(),
            degraded: true,
            degradation_reason: None,
        }))
    }
}

/// The search terms each request sent, decoded.
async fn sent(server: &MockServer, param: &str) -> Vec<String> {
    let requests = server.received_requests().await.unwrap();
    requests
        .iter()
        .filter_map(|r| r.url.query_pairs().find(|(k, _)| k == param).map(|(_, v)| v.into_owned()))
        .collect()
}

const FIVE_PAPERS: &[(&str, &str)] = &[
    ("2401.00001", "one"),
    ("2401.00002", "two"),
    ("2401.00003", "three"),
    ("2401.00004", "four"),
    ("2401.00005", "five"),
];

#[tokio::test]
async fn first_search_sends_the_short_queries_never_the_question() {
    let mut r = rig(20).await;
    r.ctx.executor = Arc::new(SplitsTheQuestion("bee waggle dance\nhoneybee foraging"));
    mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
    mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;

    let question = "How does the waggle dance of the bee tell the hive about food?";
    let _ = run_review(question, &ReviewOptions::default(), &r.ctx).await;

    assert_eq!(
        sent(&r.arxiv, "search_query").await,
        ["all:bee AND all:waggle AND all:dance", "all:honeybee AND all:foraging"]
    );
    // Stage 0 asked first, and the first search reused its answers.
    assert_eq!(sent(&r.s2, "query").await, ["bee waggle dance", "honeybee foraging"]);
}

/// Few strict matches: the lane searches again for any term, and ranks those
/// papers below the strict ones.
#[tokio::test]
async fn thin_strict_search_falls_back_to_any_term() {
    let r = rig(5).await;
    Mock::given(method("GET"))
        .and(wiremock::matchers::query_param("search_query", "all:bee AND all:dance"))
        .respond_with(feed(&[("2401.00005", "five")]))
        .mount(&r.arxiv)
        .await;
    Mock::given(method("GET"))
        .and(wiremock::matchers::query_param("search_query", "all:bee OR all:dance"))
        .respond_with(feed(FIVE_PAPERS))
        .mount(&r.arxiv)
        .await;

    let (hits, _, notice) = run_arxiv_lane_for_synthesize(
        &["bee dance".to_string()],
        10,
        soon(),
        &r.ctx.arxiv_client,
        &r.ctx.gateway,
    )
    .await;
    assert_eq!(notice, None);
    let got: Vec<_> = hits.iter().map(|h| h.title.as_str()).collect();
    assert_eq!(got, ["five", "one", "two", "three", "four"]);
}

/// A service that finds nothing for every short query says so, and the run's
/// notice carries it.
#[tokio::test]
async fn silent_service_is_named_in_the_notice() {
    let r = rig(20).await;
    mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
    mount_s2(&r.s2, s2_reply(&[])).await;

    let queries = ["bee dance".to_string(), "honeybee foraging".to_string()];
    let (hits, notice, _) =
        run_fusion_with_live_queries(&r.ctx, "bees?", &queries, 10, RetrievalPolicy::Live).await;
    assert_eq!(hits.len(), 5);
    assert_eq!(notice.len(), 1, "{notice:?}");
    assert!(
        notice[0].starts_with("Semantic Scholar found nothing for any of 2 queries"),
        "{notice:?}"
    );
}

// ── #39: the local lane counts papers, not chunks ──────────────────────────

/// Store `n` chunks of one paper that all say the same thing.
async fn store_chunks(ctx: &LitContext, id: &str, text: &str, n: i64) {
    use base::{EmbeddingService, VectorStore};
    let vector = WordEmbedder.embed(text, EmbeddingTask::Passage).await.unwrap();
    for chunk_index in 0..n {
        ctx.lit_store
            .insert(
                &vector,
                base::VectorMetadata {
                    source_type: "arxiv".into(),
                    source_id: id.into(),
                    chunk_index,
                    content_preview: text.into(),
                    source_agent: None,
                    source_date: None,
                    weave_id: None,
                    section: None,
                    domain: None,
                    indexed_at: "2024-01-01T00:00:00Z".into(),
                },
            )
            .await
            .unwrap();
    }
}

/// One paper with 150 near-identical chunks, all closer to the query than nine
/// papers with one chunk each: more than the first fetch for `top_k` 10 holds.
#[tokio::test]
async fn long_paper_does_not_crowd_out_short_ones() {
    let r = rig(0).await;
    store_chunks(&r.ctx, "arxiv:long", "bee waggle dance", 150).await;
    for i in 0..9 {
        store_chunks(&r.ctx, &format!("arxiv:short{i}"), &format!("bee dance topic{i}"), 1).await;
    }
    let (hits, notice, _) =
        run_three_lane_fusion(&r.ctx, "bee waggle dance", 10, RetrievalPolicy::LocalOnly).await;
    let got = ids(&hits);
    assert_eq!(got.len(), 10, "{got:?}");
    assert_eq!(got[0], "arxiv:long");
    assert!(notice.is_empty(), "{notice:?}");
}

// ── #40: relevance judges see titles ───────────────────────────────────────

/// Gives one fixed reply and keeps every prompt it was sent.
struct Replies {
    reply: &'static str,
    prompts: std::sync::Mutex<Vec<String>>,
}

#[async_trait::async_trait]
impl AgentExecutor for Replies {
    async fn execute(
        &self,
        _agent: &base::identity::AgentId,
        prompt: &str,
        _model: &str,
        _task: &str,
    ) -> AlzinaResult<String> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        Ok(self.reply.to_string())
    }
}

/// Papers only the local lane knows, each matched on a chunk that says neither
/// its title nor its topic.
async fn local_hits(ctx: &LitContext, n: usize) -> Vec<FusedHit> {
    let mut hits = Vec::new();
    for i in 0..n {
        let id = format!("1001.{i:05}");
        store_paper(ctx, &id, &format!("Waggle dance {i}"), &format!("Bees dance, part {i}.")).await;
        hits.push(FusedHit {
            source_type: "arxiv".into(),
            source_id: format!("arxiv:{id}"),
            title: String::new(),
            section: None,
            content: "p < 0.05 in table 4".into(),
            content_preview: "p < 0.05 in table 4".into(),
            relevance: 1.0,
        });
    }
    hits
}

#[tokio::test]
async fn topicality_prompt_shows_title_year_and_abstract() {
    let r = rig(0).await;
    let mut hits = local_hits(&r.ctx, 2).await;
    hits.push(FusedHit { source_id: "arxiv:unknown".into(), title: "Lane title".into(), ..hits[0].clone() });
    let seen = Arc::new(Replies { reply: "0, 1, 2", prompts: Default::default() });
    let executor: Arc<dyn AgentExecutor> = seen.clone();
    let (kept, notice) =
        topicality_gate(&executor, "bees?", hits, "m", r.ctx.lit_pool.as_ref()).await.unwrap();
    assert_eq!((kept.len(), notice), (3, None));

    let prompt = &seen.prompts.lock().unwrap()[0];
    assert!(prompt.contains("[1] Waggle dance 1 (2020)\nBees dance, part 1."), "{prompt}");
    // No record: the lane's own title and the matched text stand in.
    assert!(prompt.contains("[2] Lane title\np < 0.05 in table 4"), "{prompt}");
}

/// Give the context a reranker that always sends these results.
async fn use_reranker(ctx: &mut LitContext, results: serde_json::Value) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "results": results })))
        .mount(&server)
        .await;
    ctx.reranker = Some(crate::context::Reranker {
        svc: Arc::new(
            search::JinaRerankService::with_base_url("k".into(), "m".into(), server.uri()).unwrap(),
        ),
        min_score: 0.0,
    });
    server
}

#[tokio::test]
async fn reranker_reads_title_year_and_abstract() {
    let mut r = rig(0).await;
    store_paper(&r.ctx, "1001.00001", "Waggle dance", "Bees dance.").await;
    let server = use_reranker(&mut r.ctx, json!([{"index": 0, "relevance_score": 0.9}])).await;

    run_three_lane_fusion(&r.ctx, "bees", 10, RetrievalPolicy::LocalOnly).await;

    let body: serde_json::Value =
        server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["documents"], json!(["Waggle dance (2020)\nBees dance."]));
}

#[tokio::test]
async fn one_kept_paper_does_not_make_a_panel_of_one() {
    let r = rig(0).await;
    let hits = local_hits(&r.ctx, 10).await;
    let executor: Arc<dyn AgentExecutor> =
        Arc::new(Replies { reply: "7", prompts: Default::default() });
    let (kept, notice) =
        topicality_gate(&executor, "bees?", hits, "m", r.ctx.lit_pool.as_ref()).await.unwrap();
    // The paper the gate chose, plus the two best-ranked of the rest.
    assert_eq!(ids(&kept), ["arxiv:1001.00000", "arxiv:1001.00001", "arxiv:1001.00007"]);
    let Some(GateNotice::Screened(notice)) = notice else { panic!("{notice:?}") };
    assert!(notice.contains("only 1 of 10 sources on topic"), "{notice}");
}

// ── #41: exploration starts on topic ───────────────────────────────────────

#[tokio::test]
async fn explorer_starts_from_on_topic_papers_not_famous_ones() {
    let r = rig(20).await;
    let paper = |id: &str, title: &str, cited: i64| {
        json!({"paperId": id, "title": title, "citationCount": cited, "authors": []})
    };
    let mut angle = paper("s1", "bee waggle dance", 50);
    angle["abstract"] = json!("angle angle angle angle");
    let search = ResponseTemplate::new(200).set_body_json(json!({"data": [
        paper("famous", "robot arm control", 5000),
        angle,
        paper("s2", "bee waggle dance speed", 50),
        paper("s3", "bee waggle dance noise", 50),
    ]}));
    mount_s2(&r.s2, search).await;
    // One seed's neighbours: one on topic, one that resembles only the seed.
    Mock::given(method("GET"))
        .and(path("/paper/s1/references"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
            {"citedPaper": paper("near", "waggle dance of the bee", 1)},
            {"citedPaper": paper("far", "angle angle angle", 1)},
        ]})))
        .mount(&r.s2)
        .await;
    let stats = search::explore_from_queries(
        "bee waggle dance",
        &["bee dance".to_string()],
        &search::ExploreConfig::default(),
        &r.ctx.s2_client,
        &r.ctx.gateway,
        &r.ctx.lit_pool,
        &r.ctx.lit_store,
        r.ctx.embedder.as_ref(),
    )
    .await;

    assert_eq!(
        stats.seeds,
        ["bee waggle dance speed", "bee waggle dance noise", "bee waggle dance"]
    );
    // Three starts and "near". "far" resembles only the start that cites it.
    assert_eq!(stats.papers_discovered, 4, "{:?}", stats.notes);
}

// ── Time limit on live search ──────────────────────────────────────────────

/// arXiv hangs. The search still ends on time, with what the corpus and the
/// other service gave, and says what it lost.
#[tokio::test]
async fn a_hanging_service_costs_the_limit_and_nothing_else() {
    let mut r = rig(20).await;
    r.ctx.live_limit = std::time::Duration::from_secs(2);
    store_paper(&r.ctx, "1001.00001", "bee foraging", "bee foraging").await;
    mount_arxiv(&r.arxiv, feed(FIVE_PAPERS).set_delay(std::time::Duration::from_secs(30))).await;
    mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;

    let queries = ["bee dance", "honeybee foraging", "bee hive", "bee food"].map(String::from);
    let started = std::time::Instant::now();
    let (hits, notice, _) =
        run_fusion_with_live_queries(&r.ctx, "bees", &queries, 10, RetrievalPolicy::Live).await;

    assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
    let mut got = ids(&hits);
    got.sort();
    assert_eq!(got, ["arxiv:1001.00001", "s2:abc"]);
    assert_eq!(notice, ["the arXiv search failed, so papers it would have found may be missing"]);
    assert_eq!(r.ctx.gateway.snapshot().await.arxiv_calls, 1, "no slot spent after the limit");
}

// ── Every fetched abstract is saved ────────────────────────────────────────

/// The best paper comes back last, below the cut. It is saved like the rest,
/// so the local search finds it and it reaches the panel.
#[tokio::test]
async fn a_paper_below_the_cut_is_saved_and_can_win() {
    let r = rig(20).await;
    let off_topic = [
        ("2401.00001", "tax law"),
        ("2401.00002", "tax rate"),
        ("2401.00003", "tax audit"),
        ("2401.00004", "tax form"),
    ];
    mount_arxiv(&r.arxiv, feed(&[&off_topic[..], &[("2401.00005", "bee waggle dance")]].concat()))
        .await;
    let mut no_abstract = json!({"data": []});
    for i in 0..3 {
        no_abstract["data"].as_array_mut().unwrap().push(
            json!({"paperId": format!("p{i}"), "title": "tax", "abstract": null, "authors": []}),
        );
    }
    mount_s2(&r.s2, ResponseTemplate::new(200).set_body_json(no_abstract)).await;

    let (hits, _, _) =
        run_three_lane_fusion(&r.ctx, "bee waggle dance", 2, RetrievalPolicy::Live).await;
    assert!(ids(&hits).contains(&"arxiv:2401.00005"), "{:?}", ids(&hits));

    // All five abstracts, and only the two bare papers the S2 lane put forward.
    let mut saved: Vec<String> = sqlx::query_scalar("SELECT paper_id FROM papers")
        .fetch_all(r.ctx.lit_pool.as_ref())
        .await
        .unwrap();
    saved.sort();
    let abstracts = (1..=5).map(|i| format!("arxiv:2401.0000{i}"));
    let bare = ["s2:p0".to_string(), "s2:p1".to_string()];
    assert_eq!(saved, abstracts.chain(bare).collect::<Vec<_>>());
}

/// Two papers that arXiv also returns. One matched locally on a stored passage,
/// which stays. For the other the store holds a preview, and the abstract stands
/// in for it.
#[tokio::test]
async fn a_stored_passage_stays_and_a_bare_preview_gives_way() {
    let r = rig(5).await;
    store_chunks(&r.ctx, "arxiv:2401.00001", "bee one", 1).await;
    store_chunks(&r.ctx, "arxiv:2401.00002", "bee two", 1).await;
    sqlx::query("UPDATE lit_chunks SET content = 'bee one' WHERE source_id = 'arxiv:2401.00001'")
        .execute(r.ctx.lit_pool.as_ref())
        .await
        .unwrap();
    // Papers the store knows, so that nothing is saved over the chunks.
    for i in 1..3 {
        sqlx::query(
            "INSERT INTO papers (paper_id, source, title, url, authors, fetched_at) \
             VALUES (?, 'arxiv', '', '', '[]', '')",
        )
        .bind(format!("arxiv:2401.0000{i}"))
        .execute(r.ctx.lit_pool.as_ref())
        .await
        .unwrap();
    }
    mount_arxiv(&r.arxiv, feed(&[("2401.00001", "one"), ("2401.00002", "two")])).await;

    let (got, _, _) = run_three_lane_fusion(&r.ctx, "bee", 10, RetrievalPolicy::Live).await;
    for (id, text) in [("arxiv:2401.00001", "bee one"), ("arxiv:2401.00002", "Abstract of two")] {
        assert_eq!(got.iter().find(|h| h.source_id == id).unwrap().content, text, "{id}");
    }
}

// ── Order without a reranker ───────────────────────────────────────────────

/// Both services put an off-topic paper first, so it has the most votes. With
/// no reranker the paper closest to the query comes first. A reranker that did
/// run has the last word.
#[tokio::test]
async fn similarity_orders_hits_unless_a_reranker_did() {
    let mut r = rig(20).await;
    let papers = [("2401.00001", "tax law"), ("2401.00002", "bee dance")];
    mount_arxiv(&r.arxiv, feed(&papers)).await;
    let s2_papers = papers.map(|(id, title)| (id, Some(id), title));
    mount_s2(&r.s2, s2_reply(&s2_papers[..1])).await;
    store_paper(&r.ctx, "1001.00001", "bee foraging", "bee foraging").await;
    store_paper(&r.ctx, "1001.00002", "bee foraging", "bee foraging").await;

    let query = "bee dance";
    let (hits, _, _) = run_three_lane_fusion(&r.ctx, query, 10, RetrievalPolicy::Live).await;
    assert_eq!(ids(&hits)[0], "arxiv:2401.00002");
    assert_eq!(ids(&hits)[3], "arxiv:2401.00001");

    // The votes put the off-topic paper first, and this reranker keeps it there.
    let scores: Vec<_> =
        (0..4).map(|i| json!({"index": i, "relevance_score": 0.9 - i as f64 / 10.0})).collect();
    let _server = use_reranker(&mut r.ctx, json!(scores)).await;
    let (hits, _, _) = run_three_lane_fusion(&r.ctx, query, 10, RetrievalPolicy::Live).await;
    assert_eq!(ids(&hits)[0], "arxiv:2401.00001");
}

// ── Lost searches are counted and told ─────────────────────────────────────

/// Stage 0, the first search and the gaps all count. A few losses are a note,
/// and more than half of one service's searches makes the review degraded.
#[tokio::test]
async fn lost_searches_are_counted_for_each_service() {
    // One slot each: every later search finds the budget spent.
    let r = rig(1).await;
    assert_eq!(lost_searches(&r.ctx.gateway), []);
    mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
    mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;

    // Stage 0: one search answered, then the citation lists find no slot left.
    search::explore_from_queries(
        "bee dance",
        &["bee dance".to_string()],
        &search::ExploreConfig::default(),
        &r.ctx.s2_client,
        &r.ctx.gateway,
        &r.ctx.lit_pool,
        &r.ctx.lit_store,
        r.ctx.embedder.as_ref(),
    )
    .await;
    assert_eq!(
        r.ctx.gateway.search_tally(search::Endpoint::S2),
        search::SearchTally { asked: 2, lost: 1 }
    );
    // A gap both services answer: arXiv with its one slot, the other from memory.
    run_three_lane_fusion(&r.ctx, "bee dance", 10, RetrievalPolicy::Live).await;
    let lost = lost_searches(&r.ctx.gateway);
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert!(!lost[0].mostly);
    assert!(lost[0].text.starts_with("1 of 3 Semantic Scholar look-ups got no answer"));

    // Two more gaps that nobody answers.
    for query in ["bee foraging", "bee hive"] {
        run_three_lane_fusion(&r.ctx, query, 10, RetrievalPolicy::Live).await;
    }
    let lost = lost_searches(&r.ctx.gateway);
    assert!(lost.iter().all(|l| l.mostly), "{lost:?}");
    assert!(lost[0].text.starts_with("2 of 3 arXiv look-ups"), "{lost:?}");
    assert!(lost[1].text.starts_with("3 of 5 Semantic Scholar look-ups"), "{lost:?}");
}

/// Losing one query of several does not degrade the first search by itself.
#[test]
fn a_lane_speaks_up_only_when_it_lost_more_than_half() {
    let errors = |n| vec!["429".to_string(); n];
    assert_eq!(live_lane_loss(8, 20, &errors(4)), None);
    assert_eq!(live_lane_loss(8, 20, &errors(5)), Some(LaneLoss::Failed("429".into())));
    assert_eq!(live_lane_loss(1, 0, &errors(0)), None);
}

// ── Branches that no other test noticed ────────────────────────────────────

/// A failed strict search is not a lack of matches: no any-term search follows.
#[tokio::test]
async fn a_failed_search_does_not_set_off_the_any_term_search() {
    let r = rig(5).await;
    mount_arxiv(&r.arxiv, ResponseTemplate::new(400).set_body_string("bad query")).await;
    let (_, _, notice) = run_arxiv_lane_for_synthesize(
        &["bee dance".to_string()],
        10,
        soon(),
        &r.ctx.arxiv_client,
        &r.ctx.gateway,
    )
    .await;
    assert!(notice.is_some());
    assert_eq!(sent(&r.arxiv, "search_query").await, ["all:bee AND all:dance"]);
}

/// The Semantic Scholar lane asks for 30 papers however few it puts forward, or
/// more when the caller wants more.
#[tokio::test]
async fn semantic_scholar_is_asked_for_thirty_papers() {
    let r = rig(5).await;
    mount_s2(&r.s2, s2_reply(&[])).await;
    for (query, top_k) in [("bee dance", 3), ("bee hive", 50)] {
        let queries = [query.to_string()];
        run_s2_lane_for_synthesize(&queries, top_k, soon(), &r.ctx.s2_client, &r.ctx.gateway).await;
    }
    assert_eq!(sent(&r.s2, "limit").await, ["30", "50"]);
}

/// With no key the lane returns at once. It spends no slot and reports no loss.
#[tokio::test]
async fn no_key_means_no_wait_and_no_loss() {
    let r = rig(5).await;
    let off = S2Client::with_config(
        S2Config { base_url: r.s2.uri(), ..S2Config::default() },
        false,
    )
    .unwrap();
    let queries = ["bee dance".to_string(), "bee hive".to_string()];
    let (hits, papers, notice) =
        run_s2_lane_for_synthesize(&queries, 10, soon(), &off, &r.ctx.gateway).await;
    assert!(hits.is_empty() && papers.is_empty());
    assert_eq!(notice, None);
    assert_eq!(r.ctx.gateway.snapshot().await.s2_calls, 0);
    assert_eq!(r.ctx.gateway.search_tally(search::Endpoint::S2), Default::default());
}

/// When the model gives no short queries, the whole question is searched, and
/// the review says so. Nothing is found here, so the notice comes straight back.
#[tokio::test]
async fn an_unsplit_question_is_named_in_the_notice() {
    let mut r = rig(20).await;
    r.ctx.executor = Arc::new(SplitsTheQuestion(""));
    mount_arxiv(&r.arxiv, feed(&[])).await;
    mount_s2(&r.s2, s2_reply(&[])).await;
    let review = run_review("How do bees dance?", &ReviewOptions::default(), &r.ctx).await.unwrap();
    assert!(review.notice.contains("was not split into short queries"), "{}", review.notice);
}

// ── Whole runs ─────────────────────────────────────────────────────────────

/// A model that answers every step of a run. `gate` is its reply to the check
/// for off-topic papers.
struct WholeRun {
    gate: &'static str,
    /// Drafts of the synthesis fail, and each time an arXiv search is lost here.
    down: Option<Arc<LitGateway>>,
}

#[async_trait::async_trait]
impl AgentExecutor for WholeRun {
    async fn execute(
        &self,
        _agent: &base::identity::AgentId,
        _prompt: &str,
        _model: &str,
        task: &str,
    ) -> AlzinaResult<String> {
        if let ("synthesis_draft", Some(gateway)) = (task, &self.down) {
            gateway.record_search(search::Endpoint::ArxivSearch, false);
            gateway.record_save("arxiv:lost", false);
            return Err(base::error::AlzinaError::Orchestration("down".into()));
        }
        Ok(match task {
            "topicality_gate" => self.gate,
            "seed_query_decompose" => "bee dance\nbee food",
            "extract_single" => {
                "<graph><node id=\"n1\"><text>Bees dance to tell others where food is.</text></node></graph>"
            }
            "gap_identify" | "synthesis_gap_identify" => "<gaps></gaps>",
            t if t.starts_with("synthesis") => {
                "<synthesis><narrative>N [C1].</narrative><claims><claim id=\"C1\">\
                 <text>Bees dance to tell others where food is.</text>\
                 <sources><source id=\"arxiv:2401.00001\"/></sources></claim></claims></synthesis>"
            }
            t if t.starts_with("narrative") => "Bees dance [C1].",
            _ => "<fitness_evaluation><score>4</score></fitness_evaluation>",
        }
        .to_string())
    }
}

/// `run.losses` and `run.notes` of a finished review that mention `text`.
fn told(review: &ReviewResult, text: &str) -> (Vec<String>, Vec<String>) {
    let yaml: serde_yaml::Value = serde_yaml::from_str(&review.synthesis_yaml).unwrap();
    let list = |name: &str| -> Vec<String> {
        let all: Vec<String> = serde_yaml::from_value(yaml["run"][name].clone()).unwrap_or_default();
        all.into_iter().filter(|entry| entry.contains(text)).collect()
    };
    (list("losses"), list("notes"))
}

/// The first screen of a finished review names what the services left
/// unanswered: as a loss when it was most of the searches, else as a note.
#[tokio::test]
async fn a_finished_review_tells_how_many_searches_were_lost() {
    for lost_before in [30, 1] {
        let mut r = rig(20).await;
        r.ctx.executor = Arc::new(WholeRun { gate: "0, 1, 2, 3, 4, 5", down: None });
        mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
        mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;
        for _ in 0..lost_before {
            r.ctx.gateway.record_search(search::Endpoint::ArxivSearch, false);
        }
        let review = run_review("How do bees dance?", &ReviewOptions::default(), &r.ctx).await.unwrap();

        let (losses, notes) = told(&review, "arXiv");
        let mostly = lost_before == 30;
        assert_eq!((losses.len(), notes.len()), if mostly { (1, 0) } else { (0, 1) }, "{}", review.notice);
        let count = format!("{lost_before} of {} arXiv look-ups got no answer", lost_before + 2);
        assert!(review.notice.contains(&count), "{}", review.notice);
        let first_screen = review.review_markdown.lines().find(|l| l.contains(&count)).unwrap();
        assert_eq!(first_screen.contains("Lost in this run"), mostly, "{first_screen}");
    }
}

/// arXiv refuses every search. The first search fails by it, and the count of
/// the whole run includes it. The review tells of the outage once.
#[tokio::test]
async fn one_outage_is_told_once() {
    let mut r = rig(20).await;
    r.ctx.executor = Arc::new(WholeRun { gate: "0, 1, 2, 3, 4, 5", down: None });
    mount_arxiv(&r.arxiv, ResponseTemplate::new(400).set_body_string("account of jo")).await;
    mount_s2(&r.s2, s2_reply(&[("abc", Some("2401.00001"), "bee dance"), ("abd", None, "bees")])).await;
    let review = run_review("How do bees dance?", &ReviewOptions::default(), &r.ctx).await.unwrap();

    let (losses, notes) = told(&review, "arXiv");
    assert_eq!((losses.len(), notes.len()), (1, 0), "{}", review.notice);
    assert!(losses[0].starts_with("the arXiv search failed (HTTP 400), so"), "{losses:?}");
    assert!(losses[0].contains("2 of 2 arXiv look-ups got no answer"), "{losses:?}");
    assert!(review.review_markdown.contains(&losses[0]), "{}", review.review_markdown);
    assert!(!review.review_markdown.contains("account of"), "{}", review.review_markdown);
}

/// Three papers and one of them on topic: the gate brings the other two back, to
/// make a panel. It worked, so the review has a note and no loss.
#[tokio::test]
async fn a_gate_that_brings_every_paper_back_has_not_failed() {
    let mut r = rig(0).await;
    r.ctx.executor = Arc::new(WholeRun { gate: "0", down: None });
    for i in 1..4 {
        store_paper(&r.ctx, &format!("2401.0000{i}"), &format!("Waggle dance {i}"), "Bees dance.").await;
    }
    let opts = ReviewOptions { scope: Scope::CorpusOnly, ..ReviewOptions::default() };
    let review = run_review("How do bees dance?", &opts, &r.ctx).await.unwrap();

    assert_eq!(told(&review, "check for off-topic papers"), (vec![], vec![]), "{}", review.notice);
    let (losses, notes) = told(&review, "only 1 of 3 sources on topic");
    assert_eq!((losses.len(), notes.len()), (0, 1), "{}", review.notice);
}

/// A stage loses searches and a save, and fails. The resumed run does the stage
/// again without a loss, so they are gone. What the first search lost stays.
#[tokio::test]
async fn a_stage_that_is_done_again_does_not_count_its_first_try() {
    let mut r = rig(20).await;
    let gate = "0, 1, 2, 3, 4, 5";
    r.ctx.executor = Arc::new(WholeRun { gate, down: Some(r.ctx.gateway.clone()) });
    mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
    mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;
    let died = run_review("How do bees dance?", &ReviewOptions::default(), &r.ctx).await.unwrap();
    assert!(died.review_markdown.is_empty(), "stage 2 is down");
    let lost_in_the_stage = |r: &Rig| {
        let arxiv = r.ctx.gateway.search_tally(search::Endpoint::ArxivSearch);
        (arxiv.lost, r.ctx.gateway.save_tally().lost)
    };
    assert!(lost_in_the_stage(&r).0 > 0 && lost_in_the_stage(&r).1 > 0);
    let first_search = r.ctx.gateway.search_tally(search::Endpoint::S2);
    assert!(first_search.lost > 0);

    r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(20, 0, 20, 0, true));
    r.ctx.executor = Arc::new(WholeRun { gate, down: None });
    let review = resume_review(&died.run_id, &r.ctx).await.unwrap();
    assert_eq!(lost_in_the_stage(&r), (0, 0), "{}", review.notice);
    assert_eq!(r.ctx.gateway.search_tally(search::Endpoint::S2), first_search);
}

/// A stage saved without its counts, as earlier versions did. The review says
/// that some may be missing.
#[tokio::test]
async fn a_stage_without_counts_is_told() {
    let r = rig(0).await;
    let store = SqliteCheckpointStore::new((*r.ctx.lit_pool).clone());
    store_notices(&store, "run", &PreNotices::default(), &r.ctx.gateway).await;
    let nothing_done = ResumeState::default();
    assert_eq!(notices_to_resume(&store, "run", &nothing_done).await.resumed, None);

    // A run that died between the counts of a stage and the stage itself: the
    // stage is done again, so its counts are not used.
    r.ctx.gateway.record_search(search::Endpoint::ArxivSearch, false);
    store_notices_as(&notices_after("graph"), &store, "died", &PreNotices::default(), &r.ctx.gateway).await;
    store_notices(&store, "died", &PreNotices::default(), &LitGateway::new(0, 0, 0, true)).await;
    assert_eq!(notices_to_resume(&store, "died", &nothing_done).await.arxiv_searches.lost, 0);

    let graph = orchestration::ttd::artifact::ArgumentationGraph::new("s", "r", "q", "m", "v3");
    let graph_done = ResumeState { graph: Some(graph), ..ResumeState::default() };
    let told = notices_to_resume(&store, "run", &graph_done).await.resumed.unwrap();
    assert!(told.contains("not all kept"), "{told}");
}

/// Answers as [`WholeRun`] does. Stages 1 and 2 lose a search and a save with
/// each draft and each look for gaps. At the first task named `stop_at` it says
/// so and never answers, so that a test can kill the run there.
struct LosesSearches {
    gateway: Arc<LitGateway>,
    stop_at: Option<&'static str>,
    stopped: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl AgentExecutor for LosesSearches {
    async fn execute(
        &self,
        agent: &base::identity::AgentId,
        prompt: &str,
        model: &str,
        task: &str,
    ) -> AlzinaResult<String> {
        if ["extract_single", "gap_identify", "synthesis_draft", "synthesis_gap_identify"]
            .contains(&task)
        {
            self.gateway.record_search(search::Endpoint::ArxivSearch, false);
            self.gateway.record_search(search::Endpoint::S2, true);
            self.gateway.record_save(&format!("arxiv:{task}"), false);
        }
        if self.stop_at == Some(task) {
            self.stopped.notify_one();
            std::future::pending::<()>().await;
        }
        WholeRun { gate: "0, 1, 2, 3, 4, 5", down: None }.execute(agent, prompt, model, task).await
    }
}

/// A run is killed in or after each stage, and a new process with counts at
/// zero resumes it. It ends with the counts of a run that nobody killed.
#[tokio::test]
async fn a_killed_run_ends_with_the_counts_of_an_unbroken_one() {
    let counts = |r: &Rig| {
        let tally = |endpoint| r.ctx.gateway.search_tally(endpoint);
        (
            tally(search::Endpoint::ArxivSearch),
            tally(search::Endpoint::S2),
            r.ctx.gateway.saves(),
        )
    };
    let start = |r: &mut Rig, stop_at| {
        let stopped = Arc::new(tokio::sync::Notify::new());
        r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(20, 0, 20, 0, true));
        r.ctx.executor = Arc::new(LosesSearches {
            gateway: r.ctx.gateway.clone(),
            stop_at,
            stopped: stopped.clone(),
        });
        stopped
    };
    let mut unbroken = None;
    for stop_at in [
        None,
        Some("extract_single"),
        Some("gap_identify"),
        Some("synthesis_draft"),
        Some("synthesis_gap_identify"),
        Some("narrative_draft"),
        Some("the end"),
    ] {
        let mut r = rig(20).await;
        mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
        mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;
        let stopped = start(&mut r, stop_at);
        let pool = Arc::clone(&r.ctx.lit_pool);
        let ctx = r.ctx.clone();
        let mut run = tokio::spawn(async move {
            run_review("How do bees dance?", &ReviewOptions::default(), &ctx).await.unwrap()
        });
        tokio::select! {
            _ = stopped.notified() => run.abort(),
            done = &mut run => {
                done.unwrap();
                assert!(matches!(stop_at, None | Some("the end")), "never came to {stop_at:?}");
            }
        }
        if stop_at.is_none() {
            assert!(counts(&r).0.lost > 0 && !counts(&r).2.is_empty());
            unbroken = Some(counts(&r));
            continue;
        }
        // "The end": every stage is saved, but the files were never written, so
        // the caller did not mark the run as complete.
        let run_id: String = sqlx::query_scalar("SELECT run_id FROM synthesis_runs")
            .fetch_one(pool.as_ref())
            .await
            .unwrap();
        start(&mut r, None);
        let review = resume_review(&run_id, &r.ctx).await.unwrap();
        assert_eq!(Some(counts(&r)), unbroken, "killed at {stop_at:?}");
        let lost = counts(&r).0;
        let told_once = told(&review, &format!("{} of {} arXiv look-ups", lost.lost, lost.asked));
        assert_eq!(told_once.0.len() + told_once.1.len(), 1, "{}", review.notice);
    }
}

// ── Stage 0 obeys the same limits as the lanes ─────────────────────────────

/// Explore from three queries and return how long it took.
async fn explore(r: &Rig, limit_secs: u64) -> (search::ExploreStats, std::time::Duration) {
    let started = std::time::Instant::now();
    let stats = search::explore_from_queries(
        "bee dance",
        &["bee dance", "bee hive", "bee food"].map(String::from),
        &search::ExploreConfig {
            time_limit: std::time::Duration::from_secs(limit_secs),
            ..Default::default()
        },
        &r.ctx.s2_client,
        &r.ctx.gateway,
        &r.ctx.lit_pool,
        &r.ctx.lit_store,
        r.ctx.embedder.as_ref(),
    )
    .await;
    (stats, started.elapsed())
}

#[tokio::test]
async fn stage_0_ends_on_time_when_the_service_hangs() {
    let r = rig(20).await;
    let slow = s2_reply(&[]).set_delay(std::time::Duration::from_secs(30));
    mount_s2(&r.s2, slow).await;
    let (stats, took) = explore(&r, 2).await;
    assert!(took.as_secs() < 5, "{took:?}");
    assert!(stats.notes[0].contains("'bee dance' failed: no answer"), "{:?}", stats.notes);
    // All three were wanted and none was answered. Only one was sent.
    assert_eq!(
        r.ctx.gateway.search_tally(search::Endpoint::S2),
        search::SearchTally { asked: 3, lost: 3 }
    );
    assert_eq!(stats.s2_calls, 1);
}

/// A service that asks for an hour is asked once, by Stage 0 and by the lane
/// after it.
#[tokio::test]
async fn stage_0_leaves_a_service_alone_when_told_to() {
    let r = rig(20).await;
    mount_s2(&r.s2, ResponseTemplate::new(429).insert_header("retry-after", "3600")).await;
    explore(&r, 60).await;
    run_three_lane_fusion(&r.ctx, "bee flight", 10, RetrievalPolicy::Live).await;
    assert_eq!(r.s2.received_requests().await.unwrap().len(), 1);
}

/// Stage 0 draws on the run's retries: here three, for a budget of two calls.
#[tokio::test]
async fn stage_0_shares_the_limit_on_retries() {
    let r = rig(2).await;
    mount_s2(&r.s2, ResponseTemplate::new(429).insert_header("retry-after", "0")).await;
    let (stats, _) = explore(&r, 60).await;
    assert_eq!(r.s2.received_requests().await.unwrap().len(), 2 + 3);
    assert!(stats.budget_exhausted);
}

// ── Saving: best first, once each, within a limit ──────────────────────────

/// Takes a while over each passage and keeps what it was asked to embed.
#[derive(Default)]
struct SlowEmbedder(std::sync::Mutex<Vec<String>>);

#[async_trait::async_trait]
impl base::EmbeddingService for SlowEmbedder {
    async fn embed(&self, text: &str, task: EmbeddingTask) -> AlzinaResult<Vec<f32>> {
        self.0.lock().unwrap().push(text.to_string());
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        WordEmbedder.embed(text, task).await
    }
    async fn embed_batch(
        &self,
        texts: &[String],
        task: EmbeddingTask,
    ) -> AlzinaResult<Vec<Vec<f32>>> {
        WordEmbedder.embed_batch(texts, task).await
    }
    fn dimensions(&self) -> usize {
        DIM
    }
}

/// Two services with ten papers each, the first paper the same. Time allows
/// one batch of eight: the best of both lists, and the shared paper once.
#[tokio::test]
async fn saves_go_best_first_and_stop_at_the_limit() {
    let mut r = rig(0).await;
    let embedder = Arc::new(SlowEmbedder::default());
    r.ctx.embedder = embedder.clone();
    let paper = |id: String, title: String| ArxivResult {
        arxiv_id: id,
        abstract_text: "text".into(),
        title,
        authors: vec![],
        published: "2024-01-01T00:00:00Z".into(),
    };
    let list = |service: &str| -> Vec<Fetched> {
        (0..10)
            .map(|i| match i {
                0 => paper("2401.00000".into(), "shared".into()),
                _ => paper(format!("2401.{service}{i}"), format!("{service} rank{i}")),
            })
            .map(Fetched::Arxiv)
            .collect()
    };
    let limit = std::time::Duration::from_secs(1);
    save_fetched(&r.ctx, list("1000"), list("2000"), 10, limit).await;

    let mut saved: Vec<String> = sqlx::query_scalar("SELECT title FROM papers")
        .fetch_all(r.ctx.lit_pool.as_ref())
        .await
        .unwrap();
    saved.sort();
    assert_eq!(
        saved,
        [
            "1000 rank1", "1000 rank2", "1000 rank3", "1000 rank4", "2000 rank1", "2000 rank2",
            "2000 rank3", "shared"
        ]
    );
    assert_eq!(embedder.0.lock().unwrap().len(), 8, "no paper embedded twice");
}

/// A reranker that fails gave no order, so similarity decides, as it does with
/// no reranker. The votes put the off-topic paper first.
#[tokio::test]
async fn similarity_orders_hits_when_the_reranker_fails() {
    let mut r = rig(20).await;
    mount_arxiv(&r.arxiv, feed(&[("2401.00001", "tax law"), ("2401.00002", "bee dance")])).await;
    mount_s2(&r.s2, s2_reply(&[("abc", Some("2401.00001"), "tax law")])).await;
    for id in ["1001.00001", "1001.00002"] {
        store_paper(&r.ctx, id, "bee foraging", "bee foraging").await;
    }
    let server = use_reranker(&mut r.ctx, json!([])).await;
    server.reset().await;
    Mock::given(method("POST")).respond_with(ResponseTemplate::new(500)).mount(&server).await;

    let (hits, notice, _) =
        run_three_lane_fusion(&r.ctx, "bee dance", 10, RetrievalPolicy::Live).await;
    assert!(notice.iter().any(|n| n.contains("reranker")), "{notice:?}");
    assert_eq!(ids(&hits)[0], "arxiv:2401.00002");
    assert_eq!(ids(&hits)[3], "arxiv:2401.00001");
}

/// Half lost is still a note. One more makes the review degraded.
#[test]
fn a_review_is_degraded_only_past_half() {
    let gateway = LitGateway::new(1, 1, 1, true);
    for answered in [true, true, false, false] {
        gateway.record_search(search::Endpoint::S2, answered);
    }
    assert!(!lost_searches(&gateway)[0].mostly);
    gateway.record_search(search::Endpoint::S2, false);
    assert!(lost_searches(&gateway)[0].mostly);
}

/// One write stalls, as on a busy disk, for longer than SQLite waits for a
/// lock. The saves behind it wait their turn, and none is lost.
#[tokio::test]
async fn a_stalled_write_loses_no_paper() {
    let r = rig(0).await;
    let pool = Arc::clone(&r.ctx.lit_pool);
    let mut stalled = pool.acquire().await.unwrap();
    sqlx::query("BEGIN IMMEDIATE").execute(&mut *stalled).await.unwrap();
    let papers = (0..12)
        .map(|i| {
            Fetched::Arxiv(ArxivResult {
                arxiv_id: format!("2401.{i:05}"),
                title: format!("paper {i}"),
                abstract_text: "bee dance".into(),
                authors: vec![],
                published: "2024-01-01T00:00:00Z".into(),
            })
        })
        .collect();
    let release = async {
        tokio::time::sleep(std::time::Duration::from_secs(6)).await;
        sqlx::query("COMMIT").execute(&mut *stalled).await.unwrap();
        drop(stalled);
    };
    tokio::join!(save_fetched(&r.ctx, papers, vec![], 12, SAVE_LIMIT), release);

    let searchable: i64 = sqlx::query_scalar("SELECT count(*) FROM lit_chunks")
        .fetch_one(pool.as_ref())
        .await
        .unwrap();
    assert_eq!(searchable, 12);
}

/// Cannot embed a passage with the word "broken".
struct RefusesBroken;

#[async_trait::async_trait]
impl base::EmbeddingService for RefusesBroken {
    async fn embed(&self, text: &str, task: EmbeddingTask) -> AlzinaResult<Vec<f32>> {
        if text.contains("broken") {
            return Err(base::error::AlzinaError::Search(base::error::SearchDetail {
                message: "no embedding".into(),
                degraded: true,
                degradation_reason: None,
            }));
        }
        WordEmbedder.embed(text, task).await
    }
    async fn embed_batch(
        &self,
        texts: &[String],
        task: EmbeddingTask,
    ) -> AlzinaResult<Vec<Vec<f32>>> {
        WordEmbedder.embed_batch(texts, task).await
    }
    fn dimensions(&self) -> usize {
        DIM
    }
}

/// A paper that could not be saved is told as a loss, whether the save failed
/// or never started. More than half of them makes the review degraded.
#[tokio::test]
async fn papers_that_could_not_be_saved_are_counted() {
    let mut r = rig(0).await;
    r.ctx.embedder = Arc::new(RefusesBroken);
    let papers = |titles: &[&str]| -> Vec<Fetched> {
        titles
            .iter()
            .map(|title| {
                Fetched::Arxiv(ArxivResult {
                    arxiv_id: format!("2401.{title}"),
                    title: title.to_string(),
                    abstract_text: "text".into(),
                    authors: vec![],
                    published: "2024-01-01T00:00:00Z".into(),
                })
            })
            .collect()
    };
    save_fetched(&r.ctx, papers(&["a", "broken", "c"]), vec![], 10, SAVE_LIMIT).await;
    let note = "1 of 3 papers that the searches found could not be saved";
    let lost = lost_searches(&r.ctx.gateway);
    assert_eq!((lost.len(), lost[0].mostly, lost[0].text.as_str()), (1, false, note));

    let no_time = std::time::Duration::ZERO;
    save_fetched(&r.ctx, papers(&["d", "e"]), vec![], 10, no_time).await;
    let note = "3 of 5 papers that the searches found could not be saved";
    let lost = lost_searches(&r.ctx.gateway);
    assert_eq!((lost.len(), lost[0].mostly, lost[0].text.as_str()), (1, true, note));

    // The same papers, found too late once more, are no new losses.
    save_fetched(&r.ctx, papers(&["d", "e"]), vec![], 10, no_time).await;
    assert_eq!(lost_searches(&r.ctx.gateway)[0].text, note);

    // A later search saves them all.
    r.ctx.embedder = Arc::new(WordEmbedder);
    save_fetched(&r.ctx, papers(&["broken", "d", "e"]), vec![], 10, SAVE_LIMIT).await;
    assert_eq!(lost_searches(&r.ctx.gateway), []);

    // In a new run on this store, papers it already holds count as found.
    r.ctx.gateway = Arc::new(LitGateway::new(0, 0, 0, true));
    r.ctx.embedder = Arc::new(RefusesBroken);
    save_fetched(&r.ctx, papers(&["a", "c", "broken 2"]), vec![], 10, SAVE_LIMIT).await;
    let note = "1 of 3 papers that the searches found could not be saved";
    assert_eq!(lost_searches(&r.ctx.gateway)[0].text, note);
}

/// Two searches save the same paper at once, and one of them fails. The paper
/// is saved, whichever ends last.
#[test]
fn a_saved_paper_stays_saved() {
    let gateway = LitGateway::new(1, 1, 1, true);
    for saved in [false, true, false] {
        gateway.record_save("arxiv:1", saved);
    }
    assert_eq!(gateway.save_tally(), search::SearchTally { asked: 1, lost: 0 });
}

// ── Full texts ─────────────────────────────────────────────────────────────

/// Look for the full text of each paper, as one search does for its hits.
async fn fetch_full_texts(r: &Rig, ids: &[&str]) {
    let hits: Vec<FusedHit> = ids
        .iter()
        .map(|id| FusedHit {
            source_type: "arxiv".into(),
            source_id: id.to_string(),
            title: String::new(),
            section: None,
            content: String::new(),
            content_preview: String::new(),
            relevance: 1.0,
        })
        .collect();
    for handle in spawn_fulltext_promotion(&r.ctx, &hits) {
        handle.await.unwrap();
    }
}

/// The papers whose full text was asked for, in order.
async fn asked_for_full_text(r: &Rig) -> Vec<String> {
    let requests = r.arxiv.received_requests().await.unwrap();
    requests.iter().filter_map(|q| q.url.path().strip_prefix("/abs/").map(String::from)).collect()
}

/// Every page answers with `status` from now on.
async fn pages_answer(r: &Rig, status: u16) {
    Mock::given(wiremock::matchers::path_regex("^/abs/"))
        .respond_with(ResponseTemplate::new(status))
        .mount(&r.arxiv)
        .await;
}

async fn minutes_pass(n: u64) {
    tokio::time::pause();
    tokio::time::advance(std::time::Duration::from_secs(n * 60)).await;
    tokio::time::resume();
}

/// Two failures close together tell of one outage, and the paper is tried
/// again. One that fails again minutes later is left alone.
#[tokio::test]
async fn a_full_text_is_left_alone_after_two_failures_minutes_apart() {
    let mut r = rig(0).await;
    r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(0, 9, 0, 0, true));
    let paper = ["arxiv:2401.00001"];
    pages_answer(&r, 500).await;
    fetch_full_texts(&r, &paper).await;
    fetch_full_texts(&r, &paper).await;
    minutes_pass(4).await;
    fetch_full_texts(&r, &paper).await;
    assert_eq!(asked_for_full_text(&r).await.len(), 3, "an outage does not rule a paper out");
    minutes_pass(4).await;
    fetch_full_texts(&r, &paper).await;
    assert_eq!(asked_for_full_text(&r).await.len(), 3, "failed twice, minutes apart");
}

async fn seed_paper(ctx: &LitContext, id: &str) {
    sqlx::query(
        "INSERT INTO papers (paper_id, source, title, abstract, url, authors, fetched_at) \
         VALUES (?, 'arxiv', 'T', 'text', '', '[]', '')",
    )
    .bind(id)
    .execute(ctx.lit_pool.as_ref())
    .await
    .unwrap();
}

/// A page that is not there will not come, so it is asked for once.
#[tokio::test]
async fn a_missing_page_is_asked_for_once() {
    let mut r = rig(0).await;
    r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(0, 9, 0, 0, true));
    seed_paper(&r.ctx, "arxiv:2401.00001").await;
    pages_answer(&r, 404).await;
    for _ in 0..3 {
        fetch_full_texts(&r, &["arxiv:2401.00001"]).await;
    }
    assert_eq!(asked_for_full_text(&r).await.len(), 1);
}

/// The review tells why it had only the abstract of the paper it cites. A page
/// that is not there is no failure, and is not told.
#[tokio::test]
async fn a_review_tells_which_full_texts_it_could_not_download() {
    for (slots, reply, told_as_loss) in [(9, 500, true), (0, 500, true), (9, 404, false)] {
        let mut r = rig(20).await;
        r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(20, slots, 20, 0, true));
        r.ctx.executor = Arc::new(WholeRun { gate: "0, 1, 2, 3, 4, 5", down: None });
        Mock::given(wiremock::matchers::path_regex("^/abs/"))
            .respond_with(ResponseTemplate::new(reply))
            .mount(&r.arxiv)
            .await;
        mount_arxiv(&r.arxiv, feed(FIVE_PAPERS)).await;
        mount_s2(&r.s2, s2_reply(&[("abc", None, "bee dance")])).await;
        let review = run_review("How do bees dance?", &ReviewOptions::default(), &r.ctx).await.unwrap();
        let text = "the full text of 1 of the 1 cited papers could not be downloaded";
        let (losses, notes) = told(&review, text);
        assert_eq!((losses.len(), notes.len()), (usize::from(told_as_loss), 0), "{}", review.notice);
        assert_eq!(review.review_markdown.matches(text).count(), losses.len());
    }
}

/// Half of the cited papers is still a note. One more makes it a loss.
#[test]
fn undownloaded_papers_are_a_loss_only_past_half() {
    assert_eq!(undownloaded_note(0, 4), None);
    assert!(!undownloaded_note(2, 4).unwrap().0);
    assert!(undownloaded_note(3, 4).unwrap().0);
}

/// A paper has no page. A later run finds it when its budget is gone. That is
/// still no failed download.
#[tokio::test]
async fn a_refused_try_does_not_hide_that_a_paper_has_no_page() {
    let mut r = rig(0).await;
    seed_paper(&r.ctx, "arxiv:2401.00001").await;
    seed_paper(&r.ctx, "arxiv:2401.00002").await;
    pages_answer(&r, 404).await;
    r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(0, 1, 0, 0, true));
    fetch_full_texts(&r, &["arxiv:2401.00001"]).await;
    r.ctx.gateway = Arc::new(LitGateway::new_with_pdf(0, 0, 0, 0, true));
    let both = ["arxiv:2401.00001", "arxiv:2401.00002"];
    fetch_full_texts(&r, &both).await;
    let cited = both.map(String::from);
    assert_eq!(count_undownloaded(&r.ctx.lit_pool, &cited[..1]).await, 0);
    assert_eq!(count_undownloaded(&r.ctx.lit_pool, &cited).await, 1, "the other was refused");
}
