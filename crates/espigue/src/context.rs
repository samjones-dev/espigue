//! `LitContext` — the owned, daemon-free home for the synthesis pipeline's
//! dependencies.
//!
//! The daemon reads these off a long-lived `AppState`. The standalone CLI owns
//! them for the life of one review: a literature DB pool + vec store, the
//! OpenRouter executor + embedder, an S2 client (disabled when `S2_API_KEY` is
//! absent), an optional reranker, and a per-run `LitGateway`. The pipeline
//! ([`crate::pipeline`]) rebinds every `state.X` to `ctx.X`.

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use base::EmbeddingService;
use orchestration::AgentExecutor;
use search::{ArxivClient, ArxivConfig, JinaRerankService, LitGateway, S2Client, SqliteVecStore};

use crate::claude_code::ClaudeCodeExecutor;
use crate::openrouter::embeddings::{OpenRouterEmbeddingService, DEFAULT_DIMENSIONS, DEFAULT_MODEL};
use crate::openrouter::executor::OpenRouterExecutor;
use crate::openrouter::rerank::{openrouter_reranker_with_model, DEFAULT_RERANK_MODEL};

/// Where generation calls go.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// OpenRouter chat completions.
    #[default]
    OpenRouter,
    /// The local `claude` CLI, on its own login. For development runs.
    ClaudeCode,
}

/// A reranker paired with its cross-encoder drop floor (mirrors the daemon's
/// `LitReranker`). Hits scoring below `min_score` are dropped as off-topic.
#[derive(Clone)]
pub struct Reranker {
    pub svc: Arc<JinaRerankService>,
    pub min_score: f32,
}

/// Owned dependency bundle for one synthesis run.
///
/// `Clone` is cheap (every field is an `Arc`); the per-gap retriever closures
/// clone it the way the daemon clones `AppState`.
#[derive(Clone)]
pub struct LitContext {
    /// Literature DB pool — `papers`, `lit_chunks`, `synthesis_bibliography`.
    pub lit_pool: Arc<sqlx::SqlitePool>,
    /// kNN store over `lit_vec0` / `lit_chunks`.
    pub lit_store: Arc<SqliteVecStore>,
    /// Query + passage embeddings (OpenRouter).
    pub embedder: Arc<dyn EmbeddingService>,
    /// Generation executor for the TTD stages (OpenRouter chat).
    pub executor: Arc<dyn AgentExecutor>,
    /// arXiv search client.
    pub arxiv_client: Arc<ArxivClient>,
    /// Semantic Scholar client. Always present, but `is_enabled() == false`
    /// when `S2_API_KEY` is absent — `enrich` then returns empty (clean
    /// degrade, never an anonymous live call).
    pub s2_client: Arc<S2Client>,
    /// Cross-encoder reranker (Lever B). `None` disables reranking.
    pub reranker: Option<Reranker>,
    /// Per-run pacing + budget gateway, shared across lanes / gaps.
    pub gateway: Arc<LitGateway>,
    /// How long one search may wait for the live services. See
    /// [`crate::pipeline::LIVE_LIMIT`].
    pub live_limit: std::time::Duration,
}

/// Construction parameters for [`LitContext::open`].
pub struct ContextConfig<'a> {
    /// Path to the literature DB (created if missing).
    pub db_path: &'a Path,
    /// The `OPENROUTER_API_KEY`. May be empty when nothing in this config
    /// calls OpenRouter.
    pub api_key: String,
    /// Where generation calls go.
    pub backend: Backend,
    /// OpenAI-compatible base URL for embeddings, such as a local Ollama
    /// server. `None` uses OpenRouter.
    pub embedding_base_url: Option<String>,
    /// Key for `embedding_base_url`. The OpenRouter key is never sent there.
    pub embedding_api_key: Option<String>,
    /// Embedding model slug (default [`DEFAULT_MODEL`]).
    pub embedding_model: String,
    /// Embedding dimension (default [`DEFAULT_DIMENSIONS`]). Threaded to the
    /// embedder, the schema migration, and the vec store in lockstep.
    pub embedding_dim: usize,
    /// Rerank model slug; `None` disables reranking entirely.
    pub rerank_model: Option<String>,
    /// Cross-encoder drop floor (only used when `rerank_model` is `Some`).
    pub rerank_min_score: f32,
}

impl<'a> ContextConfig<'a> {
    /// Defaults: `text-embedding-3-small` @ 1536 dims, `cohere/rerank-4-fast`
    /// reranking on, drop floor 0.0 (reorder only, no drop).
    pub fn new(db_path: &'a Path, api_key: String) -> Self {
        Self {
            db_path,
            api_key,
            backend: Backend::default(),
            embedding_base_url: None,
            embedding_api_key: None,
            embedding_model: DEFAULT_MODEL.to_string(),
            embedding_dim: DEFAULT_DIMENSIONS,
            rerank_model: Some(DEFAULT_RERANK_MODEL.to_string()),
            rerank_min_score: 0.0,
        }
    }
}

impl LitContext {
    /// Open the literature DB, migrate the schema at the configured dimension,
    /// and wire the OpenRouter clients. `S2_API_KEY` is read from the
    /// environment (absent → S2 lane disabled, local + arXiv only).
    pub async fn open(cfg: ContextConfig<'_>) -> anyhow::Result<Self> {
        if let Some(parent) = cfg.db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        // Register sqlite-vec BEFORE opening the pool. `sqlite3_auto_extension`
        // only affects connections opened after registration, and sqlx caches a
        // connection at `connect_with` time — registering first guarantees every
        // pooled connection (migrate, kNN, persist) has the vec0 module. Mirrors
        // the daemon's ordering (builder registers before opening the lit pool).
        if !search::schema::register_sqlite_vec_extension() {
            anyhow::bail!("failed to register sqlite-vec extension (vec0 module unavailable)");
        }

        // Open the pool directly (do NOT run the memory schema migration here).
        //
        // One connection, so writes queue here in turn. SQLite takes one writer
        // at a time, and with more connections a write waits for the lock only
        // 5 seconds. One slow write then failed every save behind it. No code
        // may hold this connection while it asks the pool for another.
        let lit_pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(
                sqlx::sqlite::SqliteConnectOptions::from_str(&format!(
                    "sqlite:{}",
                    cfg.db_path.display()
                ))?
                .create_if_missing(true),
            )
            .await?;

        // Migrate at the configured embedding dimension (lit_vec0 = float[dim]).
        search::lit_migrate(&lit_pool, cfg.embedding_dim)
            .await
            .map_err(|e| anyhow::anyhow!("literature schema migrate: {e}"))?;

        let lit_pool = Arc::new(lit_pool);

        let lit_store = Arc::new(
            SqliteVecStore::with_table_names(
                (*lit_pool).clone(),
                cfg.embedding_dim,
                "lit_vec0",
                "lit_chunks",
            )
            .await
            .map_err(|e| anyhow::anyhow!("lit vec store init: {e}"))?,
        );

        let embedder: Arc<dyn EmbeddingService> = Arc::new(match cfg.embedding_base_url {
            Some(url) => OpenRouterEmbeddingService::with_base_url(
                // Local servers ignore the key, but the client needs a value.
                cfg.embedding_api_key.unwrap_or_else(|| "none".to_string()),
                cfg.embedding_model,
                cfg.embedding_dim,
                url.trim_end_matches('/'),
            )?,
            None => OpenRouterEmbeddingService::new(
                cfg.api_key.clone(),
                cfg.embedding_model,
                cfg.embedding_dim,
            )?,
        });

        let executor: Arc<dyn AgentExecutor> = match cfg.backend {
            Backend::OpenRouter => Arc::new(OpenRouterExecutor::new(cfg.api_key.clone())?),
            Backend::ClaudeCode => Arc::new(ClaudeCodeExecutor::new()),
        };

        let arxiv_client = Arc::new(
            ArxivClient::new(ArxivConfig::default())
                .map_err(|e| anyhow::anyhow!("arXiv client build: {e}"))?,
        );

        // S2 client honours S2_API_KEY: keyed → live, unkeyed → disabled.
        let s2_client = Arc::new(
            search::s2_client_for_lit()
                .map_err(|e| anyhow::anyhow!("S2 client build: {e}"))?,
        );
        let s2_keyed = s2_client.is_enabled();

        let reranker = match cfg.rerank_model {
            Some(model) => Some(Reranker {
                svc: Arc::new(openrouter_reranker_with_model(&cfg.api_key, &model)?),
                min_score: cfg.rerank_min_score,
            }),
            None => None,
        };

        // One per-run gateway: arXiv/S2/ar5iv/PDF budgets reset each process.
        let gateway = Arc::new(LitGateway::from_env(s2_keyed));

        Ok(Self {
            lit_pool,
            lit_store,
            embedder,
            executor,
            arxiv_client,
            s2_client,
            reranker,
            gateway,
            live_limit: crate::pipeline::LIVE_LIMIT,
        })
    }

    /// Whether the S2 lane will fire live calls (true only with `S2_API_KEY`).
    pub fn s2_enabled(&self) -> bool {
        self.s2_client.is_enabled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn open(db: &Path) -> anyhow::Result<LitContext> {
        LitContext::open(ContextConfig {
            embedding_dim: 4,
            rerank_model: None,
            ..ContextConfig::new(db, "unused".into())
        })
        .await
    }

    /// Opening a store must not write to it: several runs may share one, and
    /// one may be read-only. The rows here are what earlier versions left when
    /// full text replaced an abstract, which is the case that tempts a repair.
    #[tokio::test]
    async fn open_writes_nothing_and_works_beside_a_writer_and_read_only() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("lit.db");
        let ctx = open(&db).await.unwrap();
        for sql in [
            "INSERT INTO papers (paper_id, source, title, abstract, url, authors, fetched_at, \
                 fulltext_status) \
             VALUES ('arxiv:1', 'arxiv', 'T', 'The abstract.', '', '[]', '', 'indexed')",
            "INSERT INTO lit_chunks (source_type, source_id, chunk_index, content_preview, \
                 indexed_at, paper_id, section, content) \
             VALUES ('arxiv', 'arxiv:1', 0, '', '', 'arxiv:1', 'S1', 'Body.')",
        ] {
            sqlx::query(sql).execute(ctx.lit_pool.as_ref()).await.unwrap();
        }
        ctx.lit_pool.close().await;
        let before = std::fs::read(&db).unwrap();

        let opts = sqlx::sqlite::SqliteConnectOptions::new().filename(&db);
        let mut writer = <sqlx::SqliteConnection as sqlx::Connection>::connect_with(&opts)
            .await
            .unwrap();
        sqlx::query("BEGIN IMMEDIATE").execute(&mut writer).await.unwrap();
        let beside_writer = open(&db).await;
        sqlx::query("ROLLBACK").execute(&mut writer).await.unwrap();
        drop(writer);
        beside_writer.expect("another run may be writing").lit_pool.close().await;

        let mut perms = std::fs::metadata(&db).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&db, perms).unwrap();
        open(&db).await.expect("the store may be read-only").lit_pool.close().await;

        assert!(std::fs::read(&db).unwrap() == before, "opening changed the store");
    }

    /// Every row of every plain table, and the text of the whole schema.
    async fn contents(pool: &sqlx::SqlitePool) -> (Vec<String>, Vec<String>) {
        let schema: Vec<(String, String)> = sqlx::query_as(
            "SELECT name, coalesce(sql, '') FROM sqlite_master ORDER BY name",
        )
        .fetch_all(pool)
        .await
        .unwrap();
        let mut rows = Vec::new();
        for (name, sql) in &schema {
            if sql.starts_with("CREATE TABLE") {
                let columns: Vec<String> =
                    sqlx::query_scalar(&format!("SELECT name FROM pragma_table_info('{name}')"))
                        .fetch_all(pool)
                        .await
                        .unwrap();
                let quoted: Vec<String> =
                    columns.iter().map(|c| format!("quote(\"{c}\")")).collect();
                let select =
                    format!("SELECT {} FROM \"{name}\"", quoted.join(" || '|' || "));
                let found: Vec<String> = sqlx::query_scalar(&select).fetch_all(pool).await.unwrap();
                rows.extend(found.into_iter().map(|row| format!("{name}: {row}")));
            }
        }
        (schema.into_iter().map(|(name, sql)| format!("{name}: {sql}")).collect(), rows)
    }

    /// A store from before the index gets it when it is opened, and nothing
    /// else in it changes. The delete before each insert then uses it. A
    /// read-only store without the index still opens.
    #[tokio::test]
    async fn an_older_store_gets_the_source_index_and_no_other_change() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("lit.db");
        let ctx = open(&db).await.unwrap();
        for sql in [
            "INSERT INTO papers (paper_id, source, title, abstract, url, authors, fetched_at) \
             VALUES ('arxiv:1', 'arxiv', 'T', 'The abstract.', '', '[]', '')",
            "INSERT INTO lit_chunks (source_type, source_id, chunk_index, content_preview, \
                 indexed_at, paper_id, section, content) \
             VALUES ('arxiv', 'arxiv:1', 0, '', '', 'arxiv:1', 'Abstract', 'The abstract.')",
            "DROP INDEX IF EXISTS idx_lit_chunks_source",
        ] {
            sqlx::query(sql).execute(ctx.lit_pool.as_ref()).await.unwrap();
        }
        let (old_schema, old_rows) = contents(&ctx.lit_pool).await;
        ctx.lit_pool.close().await;

        let set_readonly = |readonly| {
            let mut perms = std::fs::metadata(&db).unwrap().permissions();
            perms.set_readonly(readonly);
            std::fs::set_permissions(&db, perms).unwrap();
        };
        set_readonly(true);
        open(&db).await.expect("a read-only store opens").lit_pool.close().await;
        set_readonly(false);

        let ctx = open(&db).await.unwrap();
        let (schema, rows) = contents(&ctx.lit_pool).await;
        let new: Vec<_> = schema.iter().filter(|s| !old_schema.contains(s)).collect();
        assert!(new.len() == 1 && new[0].starts_with("idx_lit_chunks_source"), "{new:?}");
        assert_eq!(schema.len(), old_schema.len() + 1);
        assert_eq!(rows, old_rows);

        let plan: Vec<(i64, i64, i64, String)> = sqlx::query_as(
            "EXPLAIN QUERY PLAN DELETE FROM lit_chunks \
             WHERE source_type = ? AND source_id = ? AND chunk_index = ?",
        )
        .fetch_all(ctx.lit_pool.as_ref())
        .await
        .unwrap();
        assert!(plan.iter().any(|step| step.3.contains("idx_lit_chunks_source")), "{plan:?}");
    }
}
