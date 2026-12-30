//! Read from a run's database how much of each paper it holds.

use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use std::collections::BTreeSet;
use std::path::Path;

/// Stored text outside the abstract, in characters, that counts as the full
/// text. An error page saved in place of a paper is shorter than this, and
/// real papers hold far more.
const FULL_TEXT: i64 = 4000;

/// The papers whose full text is in the database. This reads the text itself:
/// the `fulltext_status` label can say `indexed` for a paper with no body.
pub fn full_text_papers(db: &Path, study_id: &str) -> Result<BTreeSet<String>, String> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let options = SqliteConnectOptions::new().filename(db).read_only(true);
        let pool = SqlitePoolOptions::new().max_connections(1).connect_with(options).await.map_err(|e| e.to_string())?;
        let runs: Vec<String> = sqlx::query_scalar("SELECT run_id FROM synthesis_runs")
            .fetch_all(&pool)
            .await
            .map_err(|e| e.to_string())?;
        if !runs.iter().any(|id| study_id.ends_with(id.split('-').next().unwrap_or(id))) {
            return Err("it does not hold this run".into());
        }
        let papers: Vec<String> = sqlx::query_scalar(
            "SELECT source_id FROM lit_chunks WHERE COALESCE(section, '') <> 'Abstract' \
             GROUP BY source_id HAVING SUM(LENGTH(COALESCE(content, content_preview))) >= ?",
        )
        .bind(FULL_TEXT)
        .fetch_all(&pool)
        .await
        .map_err(|e| e.to_string())?;
        Ok(papers.into_iter().collect())
    })
}
