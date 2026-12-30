//! arxiv Atom search + ar5iv full-text fetch client.
//!
//! Phase 21 Plan 02. Modelled exactly on `s2_enrichment.rs`.
//!
//! ## Endpoints
//!
//! - Atom search: `GET {base_url}/query?search_query=<q>&max_results=10`
//!   Returns Atom XML; each `<entry>` has `<id>`, `<title>`, `<summary>`
//!   (abstract), `<author>`, `<published>`.
//! - ar5iv full-text: `GET {ar5iv_base_url}/abs/{arxiv_id}`
//!   Returns HTML with `section.ltx_section` elements. Use the labs URL
//!   directly (`ar5iv.labs.arxiv.org`) to avoid a 301 redirect hop.
//!
//! ## Fallback
//!
//! When a paper has no ar5iv render (404, not LaTeX-sourced), the client
//! returns an `ArxivFullText` carrying the Atom abstract as the body with
//! `had_ar5iv: false`. The paper is still indexable; provenance is intact.
//!
//! ## Rate limiting + etiquette
//!
//! arxiv asks for ≤3 req/sec with a `User-Agent` identifying the client.
//! We self-throttle at 500 ms between requests (~2 req/sec) via the same
//! `tokio::sync::Mutex<Option<Instant>>` pattern as `s2_enrichment.rs`.
//!
//! ## SSRF mitigation (T-21-03)
//!
//! Base URLs are hardcoded constants in `ArxivConfig::default()`. Only the
//! `arxiv_id` path segment derives from upstream Atom data; caller-supplied
//! full URLs are never accepted.

use crate::s2_enrichment::{parse_retry_after, S2CallError};
use crate::http_cap::{read_text_capped, API_BODY_MAX_BYTES, LARGE_BODY_MAX_BYTES};
use base::error::{AlzinaError, AlzinaResult, SearchDetail};
use quick_xml::events::Event;
use quick_xml::reader::Reader;

// ── Public output types ───────────────────────────────────────────────────

/// One arxiv search hit, parsed from the Atom feed.
#[derive(Debug, Clone)]
pub struct ArxivResult {
    /// arxiv ID without version suffix, e.g. `"2105.14103"`.
    pub arxiv_id: String,
    pub title: String,
    /// The Atom `<summary>` field (abstract).
    pub abstract_text: String,
    pub authors: Vec<String>,
    pub published: String,
}

/// Full-text content for one arxiv paper.
/// When `had_ar5iv=false`, `body` holds the Atom abstract.
#[derive(Debug, Clone)]
pub struct ArxivFullText {
    pub arxiv_id: String,
    /// Raw HTML string when `had_ar5iv=true`, plain abstract text otherwise.
    pub body: String,
    /// `true` if the body came from an ar5iv HTML render.
    pub had_ar5iv: bool,
}

// ── Query builder ─────────────────────────────────────────────────────────

/// Words that carry no topic. arXiv joins bare words with `OR`, so each one of
/// these left in a query matches most of the archive.
const STOP_WORDS: &[&str] = &[
    "a", "about", "across", "after", "all", "among", "an", "and", "any", "are", "as", "at", "be",
    "been", "before", "being", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "during", "each", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it",
    "its", "may", "might", "more", "most", "not", "of", "on", "or", "other", "our", "over",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "under", "using", "versus", "via", "vs",
    "was", "we", "were", "what", "when", "where", "whether", "which", "while", "who", "why",
    "will", "with", "within", "without", "would",
];

/// Above this many terms an `AND` query matches almost nothing.
const MAX_AND_TERMS: usize = 5;

/// One search in arXiv's query syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArxivQuery {
    /// Try this first: every term must match, when there are few enough.
    pub strict: String,
    /// Any term may match. `None` when `strict` already allows that.
    pub broad: Option<String>,
}

/// Blank out punctuation, but keep what is part of a word or number: the
/// hyphen and slash between letters, the point in "3.5", the end of "C++".
fn clean(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let at = |i: Option<usize>| i.and_then(|i| chars.get(i)).copied().unwrap_or(' ');
    let symbol = |c: char| c == '+' || c == '#';
    let keep = |i: usize| {
        let (before, after) = (at(i.checked_sub(1)), at(Some(i + 1)));
        match chars[i] {
            '"' => true,
            c if c.is_alphanumeric() => true,
            '-' | '/' => {
                (before.is_alphanumeric() || symbol(before)) && after.is_alphanumeric()
            }
            '.' => before.is_ascii_digit() && after.is_ascii_digit(),
            c if symbol(c) => {
                (before.is_alphanumeric() || before == c) && !after.is_alphanumeric()
            }
            _ => false,
        }
    };
    (0..chars.len()).map(|i| if keep(i) { chars[i] } else { ' ' }).collect()
}

impl ArxivQuery {
    /// Build a query from free text: drop stop words, search quoted, hyphenated
    /// and "A/B" words as phrases. `None` when nothing is left to search for.
    pub fn from_text(text: &str) -> Option<Self> {
        let text = clean(text);
        let mut terms: Vec<String> = Vec::new();
        let mut add = |words: Vec<&str>| {
            let term = words.join(" ").to_lowercase();
            if term.is_empty() {
                return;
            }
            // A bare term may hold only letters and digits.
            let term = if term.chars().all(char::is_alphanumeric) {
                format!("all:{term}")
            } else {
                format!("all:\"{term}\"")
            };
            if !terms.contains(&term) {
                terms.push(term);
            }
        };
        let joined = |c: char| c == '-' || c == '/' || c.is_whitespace();
        // Every second piece sits between quotes. An unclosed quote is not one.
        let pieces: Vec<&str> = text.split('"').collect();
        for (i, piece) in pieces.iter().enumerate() {
            if i % 2 == 1 && i + 1 < pieces.len() {
                add(piece.split(joined).filter(|w| !w.is_empty()).collect());
                continue;
            }
            for token in piece.split_whitespace() {
                // "A/B" is one term. "CRISPR/Cas9" is two.
                let letters = token.split('/').all(|side| side.chars().count() == 1);
                let sides: Vec<&str> =
                    if letters { vec![token] } else { token.split('/').collect() };
                for side in sides {
                    let parts: Vec<&str> = side.split(joined).filter(|w| !w.is_empty()).collect();
                    let topic = |w: &&str| {
                        w.chars().count() > 1 && !STOP_WORDS.contains(&w.to_lowercase().as_str())
                    };
                    if parts.len() > 1 || parts.iter().all(topic) {
                        add(parts);
                    }
                }
            }
        }
        let any = terms.join(" OR ");
        match terms.len() {
            0 => None,
            2..=MAX_AND_TERMS => Some(Self { strict: terms.join(" AND "), broad: Some(any) }),
            _ => Some(Self { strict: any, broad: None }),
        }
    }
}

// ── Config + client ────────────────────────────────────────────────────────

/// Configuration knobs for the arxiv/ar5iv client.
#[derive(Debug, Clone)]
pub struct ArxivConfig {
    /// Base URL for the arxiv Atom API (no trailing slash).
    pub base_url: String,
    /// Base URL for ar5iv HTML renders (no trailing slash).
    pub ar5iv_base_url: String,
    /// Min duration between requests. Default 500ms (~2 req/sec).
    pub min_interval_ms: u64,
    /// Per-request timeout in seconds, for searches. Default 15.
    pub timeout_secs: u64,
    /// How long a full-text download may bring nothing, in seconds. This covers
    /// the wait for the connection too. Default 30.
    pub fulltext_silence_secs: u64,
    /// How long a full-text download may take in all, in seconds. Default 180,
    /// the time a run waits for the full texts of its first papers.
    pub fulltext_timeout_secs: u64,
    /// Max search results to return. Default 10.
    pub limit: usize,
    /// User-Agent header. arxiv etiquette requires identification.
    pub user_agent: String,
}

impl Default for ArxivConfig {
    fn default() -> Self {
        Self {
            base_url: "https://export.arxiv.org/api".into(),
            ar5iv_base_url: "https://ar5iv.labs.arxiv.org".into(),
            min_interval_ms: 500,
            timeout_secs: 15,
            fulltext_silence_secs: 30,
            fulltext_timeout_secs: 180,
            limit: 10,
            user_agent: "alzina/0.1 (mailto:sam@axiotic.ai)".into(),
        }
    }
}

/// arxiv/ar5iv client. Cheap to construct; share across queries.
/// Owns a `reqwest::Client` + rate-limit state.
pub struct ArxivClient {
    client: reqwest::Client,
    /// For full texts: a page can be over a megabyte, so a slow line needs
    /// longer than a search does.
    fulltext_client: reqwest::Client,
    config: ArxivConfig,
    /// Wall-clock instant of the last outbound request. `tokio::sync::Mutex`
    /// so it is held safely across await points.
    last_request_at: tokio::sync::Mutex<Option<std::time::Instant>>,
}

// ── Private helper ─────────────────────────────────────────────────────────

fn search_err(message: impl Into<String>, reason: impl Into<String>) -> AlzinaError {
    let reason = reason.into();
    AlzinaError::Search(SearchDetail {
        message: message.into(),
        degraded: true,
        degradation_reason: Some(reason),
    })
}

impl ArxivClient {
    /// Construct with explicit config.
    pub fn new(config: ArxivConfig) -> AlzinaResult<Self> {
        let built = |client: reqwest::ClientBuilder| {
            client.user_agent(&config.user_agent).build().map_err(|e| {
                search_err(
                    format!("reqwest client build: {e}"),
                    format!("reqwest client build failed: {e}"),
                )
            })
        };
        let secs = std::time::Duration::from_secs;
        let client = built(reqwest::Client::builder().timeout(secs(config.timeout_secs)))?;
        let fulltext_client = built(
            reqwest::Client::builder()
                .read_timeout(secs(config.fulltext_silence_secs))
                .timeout(secs(config.fulltext_timeout_secs)),
        )?;
        Ok(Self {
            client,
            fulltext_client,
            config,
            last_request_at: tokio::sync::Mutex::new(None),
        })
    }

    /// The settings this client was made with.
    pub fn config(&self) -> &ArxivConfig {
        &self.config
    }

    // ── Rate-limit gate (verbatim from s2_enrichment.rs:174-185) ─────────

    async fn rate_limit_gate(&self) {
        let mut last = self.last_request_at.lock().await;
        if let Some(prev) = *last {
            let min = std::time::Duration::from_millis(self.config.min_interval_ms);
            let elapsed = prev.elapsed();
            if elapsed < min {
                let sleep_for = min - elapsed;
                tokio::time::sleep(sleep_for).await;
            }
        }
        *last = Some(std::time::Instant::now());
    }

    // ── Atom search ────────────────────────────────────────────────────────

    /// Search arxiv via the Atom API. Returns up to `config.limit` results.
    ///
    /// On HTTP non-2xx returns `Err(AlzinaError::Search { degraded: true, ... })`.
    pub async fn search(&self, query: &str) -> AlzinaResult<Vec<ArxivResult>> {
        self.search_up_to(query, self.config.limit)
            .await
            .map_err(|e| search_err(e.message.clone(), e.message))
    }

    /// [`search`](Self::search) with a caller-chosen result limit, and an error
    /// that says whether to retry and how long arXiv asks to be left alone.
    pub async fn search_up_to(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<ArxivResult>, S2CallError> {
        self.rate_limit_gate().await;

        let limit_str = limit.to_string();
        let url = format!("{}/query", self.config.base_url.trim_end_matches('/'));
        let no_exchange = |message| S2CallError { status: None, retry_after: None, message };

        let resp = self
            .client
            .get(&url)
            .query(&[("search_query", query), ("max_results", &limit_str)])
            .send()
            .await
            .map_err(|e| no_exchange(format!("arxiv send failed: {e}")))?;

        let status = resp.status();
        if !status.is_success() {
            let retry_after = parse_retry_after(resp.headers());
            let body_text = read_text_capped(resp, API_BODY_MAX_BYTES, "arxiv Atom")
                .await
                .unwrap_or_else(|_| "<unreadable>".into());
            tracing::warn!(status = %status, body = %body_text, "arxiv API non-2xx response");
            return Err(S2CallError {
                status: Some(status.as_u16()),
                retry_after,
                message: format!("arxiv HTTP {status}: {body_text}"),
            });
        }

        let xml = read_text_capped(resp, API_BODY_MAX_BYTES, "arxiv Atom")
            .await
            .map_err(|e| no_exchange(format!("arxiv Atom body read failed: {e}")))?;

        // arXiv sometimes says "Rate exceeded." with status 200. Taken for an
        // empty feed, it would be remembered as "no papers" for the whole run.
        if !xml.contains("<feed") {
            let start: String = xml.chars().take(200).collect();
            return Err(no_exchange(format!("arxiv sent no feed: {start}")));
        }

        parse_atom_xml(&xml).map_err(|e| S2CallError {
            status: Some(status.as_u16()),
            retry_after: None,
            message: e.to_string(),
        })
    }

    /// Fetch metadata for specific arxiv ids in one batched Atom call.
    ///
    /// Uses the arxiv API `id_list` parameter (comma-separated). Returns one
    /// `ArxivResult` per resolvable id (authors + published populated). Used by
    /// the author/year backfill — keep batches modest (≤ ~100 ids) so the URL
    /// and `max_results` stay within arxiv's limits.
    ///
    /// SSRF: ids are sent only as the `id_list` query value against the
    /// hardcoded base url; no caller-supplied URLs are used.
    pub async fn fetch_by_ids(&self, ids: &[String]) -> AlzinaResult<Vec<ArxivResult>> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        self.rate_limit_gate().await;

        let id_list = ids.join(",");
        let max_results = ids.len().to_string();
        let url = format!("{}/query", self.config.base_url.trim_end_matches('/'));

        let resp = self
            .client
            .get(&url)
            .query(&[("id_list", id_list.as_str()), ("max_results", &max_results)])
            .send()
            .await
            .map_err(|e| {
                search_err(
                    format!("arxiv id_list send failed: {e}"),
                    format!("arxiv unreachable: {e}"),
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = read_text_capped(resp, API_BODY_MAX_BYTES, "arxiv id_list")
                .await
                .unwrap_or_else(|_| "<unreadable>".into());
            let reason = match status.as_u16() {
                429 => "arxiv rate-limited; retry later".to_string(),
                _ => format!("arxiv returned {status}"),
            };
            return Err(search_err(
                format!("arxiv id_list HTTP {status}: {body_text}"),
                reason,
            ));
        }

        let xml = read_text_capped(resp, API_BODY_MAX_BYTES, "arxiv id_list").await.map_err(|e| {
            search_err(
                format!("arxiv id_list body read failed: {e}"),
                format!("arxiv Atom response unreadable: {e}"),
            )
        })?;

        parse_atom_xml(&xml)
    }

    // ── ar5iv full-text fetch ─────────────────────────────────────────────

    /// Fetch the ar5iv HTML full-text for a given `arxiv_id`.
    ///
    /// On 404 (no LaTeX render) returns `ArxivFullText { had_ar5iv: false,
    /// body: abstract_fallback }` — still indexable, provenance intact.
    ///
    /// SSRF: `arxiv_id` is used only as a path segment appended to the
    /// hardcoded `ar5iv_base_url`. Caller-supplied full URLs are never used.
    pub async fn fetch_fulltext(
        &self,
        arxiv_id: &str,
        abstract_fallback: &str,
    ) -> AlzinaResult<ArxivFullText> {
        self.rate_limit_gate().await;

        // SSRF guard: only the path segment is caller-supplied.
        let url = format!(
            "{}/abs/{}",
            self.config.ar5iv_base_url.trim_end_matches('/'),
            arxiv_id
        );

        let resp = self
            .fulltext_client
            .get(&url)
            .send()
            .await
            .map_err(|e| {
                tracing::warn!(error = %e, "ar5iv fetch send failed");
                search_err(
                    format!("ar5iv send failed: {e}"),
                    format!("ar5iv unreachable: {e}"),
                )
            })?;

        let status = resp.status();

        // 404 → no LaTeX render; fall back to abstract. Not degraded.
        if status.as_u16() == 404 {
            tracing::info!(arxiv_id = %arxiv_id, "ar5iv: 404 — no LaTeX render; using Atom abstract");
            return Ok(ArxivFullText {
                arxiv_id: arxiv_id.to_string(),
                body: abstract_fallback.to_string(),
                had_ar5iv: false,
            });
        }

        if !status.is_success() {
            let body_text = read_text_capped(resp, LARGE_BODY_MAX_BYTES, "ar5iv")
                .await
                .unwrap_or_else(|_| "<unreadable>".into());
            tracing::warn!(arxiv_id = %arxiv_id, status = %status, body = %body_text, "ar5iv non-2xx response");
            let reason = format!("ar5iv returned {status} for {arxiv_id}");
            return Err(search_err(
                format!("ar5iv HTTP {status}: {body_text}"),
                reason,
            ));
        }

        let html = read_text_capped(resp, LARGE_BODY_MAX_BYTES, "ar5iv").await.map_err(|e| {
            search_err(
                format!("ar5iv body read failed: {e}"),
                format!("ar5iv HTML unreadable: {e}"),
            )
        })?;

        Ok(ArxivFullText {
            arxiv_id: arxiv_id.to_string(),
            body: html,
            had_ar5iv: true,
        })
    }
}

// ── Atom XML parser ────────────────────────────────────────────────────────

/// Parse an arxiv Atom XML feed into `Vec<ArxivResult>`.
/// Uses `quick_xml::Reader` — not regex (per Don't-Hand-Roll).
fn parse_atom_xml(xml: &str) -> AlzinaResult<Vec<ArxivResult>> {
    let mut reader = Reader::from_str(xml);
    reader.trim_text(true);

    let mut results = Vec::new();
    let mut in_entry = false;
    let mut current: Option<AtomEntry> = None;
    let mut current_tag: Option<String> = None;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let name = std::str::from_utf8(e.name().as_ref())
                    .unwrap_or("")
                    .to_string();
                // Strip namespace prefix (e.g. "feed" not "ns:feed")
                let local = name.split(':').last().unwrap_or(&name).to_string();
                if local == "entry" {
                    in_entry = true;
                    current = Some(AtomEntry::default());
                }
                if in_entry {
                    current_tag = Some(local);
                }
            }
            Ok(Event::End(ref e)) => {
                let name = std::str::from_utf8(e.name().as_ref())
                    .unwrap_or("")
                    .to_string();
                let local = name.split(':').last().unwrap_or(&name).to_string();
                if local == "entry" {
                    if let Some(entry) = current.take() {
                        if let Some(result) = entry.into_arxiv_result() {
                            results.push(result);
                        }
                    }
                    in_entry = false;
                }
                current_tag = None;
            }
            Ok(Event::Text(ref e)) => {
                if !in_entry {
                    buf.clear();
                    continue;
                }
                let text = e.unescape().unwrap_or_default().trim().to_string();
                if text.is_empty() {
                    buf.clear();
                    continue;
                }
                if let (Some(tag), Some(ref mut entry)) =
                    (current_tag.as_deref(), current.as_mut())
                {
                    match tag {
                        "id" => {
                            entry.id = strip_arxiv_id(&text);
                        }
                        "title" => {
                            if entry.title.is_empty() {
                                entry.title = text;
                            }
                        }
                        "summary" => {
                            entry.summary = text;
                        }
                        "published" => {
                            entry.published = text;
                        }
                        "name" => {
                            // Inside <author><name>
                            entry.authors.push(text);
                        }
                        _ => {}
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => {
                return Err(search_err(
                    format!("arxiv Atom XML parse error: {e}"),
                    format!("arxiv returned malformed Atom XML: {e}"),
                ));
            }
            _ => {}
        }
        buf.clear();
    }

    Ok(results)
}

/// Strip the arxiv ID URL prefix and version suffix.
/// `"http://arxiv.org/abs/2105.14103v2"` → `"2105.14103"`
fn strip_arxiv_id(raw: &str) -> String {
    let stripped = raw
        .trim_start_matches("http://arxiv.org/abs/")
        .trim_start_matches("https://arxiv.org/abs/");
    // Remove version suffix vN
    if let Some(pos) = stripped.rfind('v') {
        let after = &stripped[pos + 1..];
        if after.chars().all(|c| c.is_ascii_digit()) && !after.is_empty() {
            return stripped[..pos].to_string();
        }
    }
    stripped.to_string()
}

// ── Entry accumulator ──────────────────────────────────────────────────────

#[derive(Default)]
struct AtomEntry {
    id: String,
    title: String,
    summary: String,
    authors: Vec<String>,
    published: String,
}

impl AtomEntry {
    fn into_arxiv_result(self) -> Option<ArxivResult> {
        if self.id.is_empty() {
            return None;
        }
        Some(ArxivResult {
            arxiv_id: self.id,
            title: self.title,
            abstract_text: self.summary,
            authors: self.authors,
            published: self.published,
        })
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn cfg_for(server: &MockServer) -> ArxivConfig {
        ArxivConfig {
            base_url: server.uri(),
            ar5iv_base_url: server.uri(),
            min_interval_ms: 100,
            timeout_secs: 10,
            limit: 10,
            user_agent: "test-agent/0.1".into(),
            ..ArxivConfig::default()
        }
    }

    fn atom_xml_one_entry() -> &'static str {
        r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2105.14103v2</id>
    <title>An Attention Free Transformer</title>
    <summary>We introduce a simple yet effective attention-free architecture.</summary>
    <published>2021-05-28T20:45:30Z</published>
    <author><name>Shuangfei Zhai</name></author>
    <author><name>Walter Talbott</name></author>
  </entry>
</feed>"#
    }

    // ── Test 1: Atom parse + ID stripping ─────────────────────────────────

    #[tokio::test]
    async fn enabled_client_calls_endpoint_and_parses() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/query"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(atom_xml_one_entry())
                    .insert_header("content-type", "application/atom+xml"),
            )
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let results = client.search("attention transformer").await.expect("ok");

        assert_eq!(results.len(), 1);
        let r = &results[0];
        // ID must be stripped of URL prefix and version suffix
        assert_eq!(r.arxiv_id, "2105.14103");
        assert_eq!(r.title, "An Attention Free Transformer");
        assert!(
            r.abstract_text.contains("attention-free"),
            "abstract: {}",
            r.abstract_text
        );
        assert_eq!(r.authors, vec!["Shuangfei Zhai", "Walter Talbott"]);
        assert!(!r.published.is_empty());
    }

    // ── Test 1b: fetch_by_ids (id_list batch) ──────────────────────────────

    #[tokio::test]
    async fn fetch_by_ids_parses_authors_and_year() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/query"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(atom_xml_one_entry())
                    .insert_header("content-type", "application/atom+xml"),
            )
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let results = client
            .fetch_by_ids(&["2105.14103".to_string()])
            .await
            .expect("ok");

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].arxiv_id, "2105.14103");
        assert_eq!(results[0].authors, vec!["Shuangfei Zhai", "Walter Talbott"]);
        assert!(results[0].published.starts_with("2021"));

        // Empty input short-circuits without a request.
        assert!(client.fetch_by_ids(&[]).await.unwrap().is_empty());
    }

    // ── Test 2: ar5iv 404 fallback ─────────────────────────────────────────

    #[tokio::test]
    async fn fallback_on_404_returns_abstract_not_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/abs/2105.14103"))
            .respond_with(ResponseTemplate::new(404).set_body_string("Not Found"))
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let result = client
            .fetch_fulltext("2105.14103", "The abstract text from Atom feed.")
            .await
            .expect("should not error on 404");

        assert!(!result.had_ar5iv, "had_ar5iv should be false on 404");
        assert_eq!(result.arxiv_id, "2105.14103");
        assert_eq!(result.body, "The abstract text from Atom feed.");
    }

    // ── Test 3: ar5iv 200 returns HTML ─────────────────────────────────────

    #[tokio::test]
    async fn fulltext_fetch_returns_html_on_200() {
        let html = r#"<html><body><section id="S1" class="ltx_section"><h2>Introduction</h2><p>Hello</p></section></body></html>"#;
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/abs/2105.14103"))
            .respond_with(ResponseTemplate::new(200).set_body_string(html))
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let result = client
            .fetch_fulltext("2105.14103", "fallback abstract")
            .await
            .expect("ok");

        assert!(result.had_ar5iv, "had_ar5iv should be true on 200");
        assert_eq!(result.arxiv_id, "2105.14103");
        assert!(result.body.contains("ltx_section"));
    }

    // ── Test 4: rate-limit enforced between calls ──────────────────────────

    /// Serve one page of `total` pieces, one every 400 ms, and send only the
    /// first `sent` of them. Returns what the client made of it, and how long it
    /// took. A search may take 1 second, and a download may be silent for 1
    /// second and take 3 in all.
    async fn download(total: usize, sent: usize) -> (AlzinaResult<ArxivFullText>, f32) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = ArxivClient::new(ArxivConfig {
            ar5iv_base_url: format!("http://{}", listener.local_addr().unwrap()),
            min_interval_ms: 0,
            timeout_secs: 1,
            fulltext_silence_secs: 1,
            fulltext_timeout_secs: 3,
            ..ArxivConfig::default()
        })
        .unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = socket.read(&mut [0u8; 4096]).await;
            let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", total * 5);
            let _ = socket.write_all(head.as_bytes()).await;
            for _ in 0..sent {
                let _ = socket.write_all(b"piece").await;
                tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            }
            std::future::pending::<()>().await;
        });
        let started = std::time::Instant::now();
        let page = client.fetch_fulltext("2401.00001", "").await;
        server.abort();
        (page, started.elapsed().as_secs_f32())
    }

    #[tokio::test]
    async fn a_download_goes_on_while_data_still_comes() {
        let (page, _) = download(5, 5).await;
        assert_eq!(page.expect("slow, but never silent").body, "piece".repeat(5));
    }

    #[tokio::test]
    async fn a_silent_download_ends_early() {
        let (page, secs) = download(5, 1).await;
        assert!(page.is_err() && secs < 2.5, "ended after {secs} s");
    }

    #[tokio::test]
    async fn an_endless_download_ends_at_the_overall_limit() {
        let (page, secs) = download(100, 100).await;
        assert!(page.is_err() && (2.5..6.0).contains(&secs), "ended after {secs} s");
    }

    #[tokio::test]
    async fn rate_limit_enforced_between_calls() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/query"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(atom_xml_one_entry())
                    .insert_header("content-type", "application/atom+xml"),
            )
            .mount(&server)
            .await;

        let mut cfg = cfg_for(&server);
        cfg.min_interval_ms = 200;
        let client = ArxivClient::new(cfg).expect("builds");

        let start = std::time::Instant::now();
        client.search("a").await.expect("ok");
        client.search("b").await.expect("ok");
        let elapsed = start.elapsed();

        assert!(
            elapsed >= std::time::Duration::from_millis(200),
            "expected >= 200ms between two calls, got {elapsed:?}"
        );
    }

    // ── Test 5: HTTP 500 returns degraded error ────────────────────────────

    /// The wait that arXiv asks for reaches the caller.
    #[tokio::test]
    async fn a_refusal_carries_the_wait_arxiv_asked_for() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "7"))
            .mount(&server)
            .await;
        let client = ArxivClient::new(cfg_for(&server)).unwrap();
        let err = client.search_up_to("bees", 5).await.unwrap_err();
        assert_eq!(err.status, Some(429));
        assert_eq!(err.retry_after, Some(std::time::Duration::from_secs(7)));
    }

    #[tokio::test]
    async fn search_returns_degraded_on_http_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/query"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal Error"))
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let err = client.search("foo").await.expect_err("should fail");
        match err {
            AlzinaError::Search(d) => {
                assert!(d.degraded);
                assert!(d.degradation_reason.is_some());
            }
            other => panic!("expected Search error, got {other:?}"),
        }
    }

    // ── Test 5b: ar5iv over-cap body degrades loudly (T-lq4-02) ────────────

    #[tokio::test]
    async fn fulltext_over_cap_body_degrades_loudly() {
        let server = MockServer::start().await;
        let huge = vec![b'a'; LARGE_BODY_MAX_BYTES + 1];
        Mock::given(method("GET"))
            .and(path("/abs/2105.14103"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(huge))
            .mount(&server)
            .await;

        let client = ArxivClient::new(cfg_for(&server)).expect("builds");
        let err = client
            .fetch_fulltext("2105.14103", "fallback abstract")
            .await
            .expect_err("over-cap body must error, not buffer");
        match err {
            AlzinaError::Search(d) => {
                assert!(d.degraded);
                let reason = d.degradation_reason.expect("has reason");
                assert!(
                    reason.contains(&LARGE_BODY_MAX_BYTES.to_string()),
                    "reason names the cap: {reason}"
                );
            }
            other => panic!("expected Search error, got {other:?}"),
        }
    }

    // ── Test 6: arxiv ID stripping edge cases ─────────────────────────────

    #[test]
    fn strip_arxiv_id_strips_url_and_version() {
        assert_eq!(strip_arxiv_id("http://arxiv.org/abs/2105.14103v2"), "2105.14103");
        assert_eq!(strip_arxiv_id("http://arxiv.org/abs/2105.14103"), "2105.14103");
        assert_eq!(strip_arxiv_id("http://arxiv.org/abs/1706.03762v5"), "1706.03762");
        assert_eq!(strip_arxiv_id("2105.14103"), "2105.14103");
    }

    #[test]
    fn query_drops_stop_words_and_keeps_phrases() {
        let q = ArxivQuery::from_text("How does sleep affect the \"working memory\" of night-shift nurses?")
            .unwrap();
        assert_eq!(
            q.strict,
            "all:sleep AND all:affect AND all:\"working memory\" AND all:\"night shift\" AND all:nurses"
        );
        assert_eq!(q.broad.unwrap(), q.strict.replace(" AND ", " OR "));
    }

    /// A long query cannot match on every term, so it goes straight to `OR`:
    /// one call, not two.
    #[test]
    fn long_query_has_no_strict_form() {
        let q = ArxivQuery::from_text(
            "What is known about how the loss of sleep in early childhood changes memory, \
             attention and mood in the years that follow?",
        )
        .unwrap();
        assert_eq!(q.broad, None);
        for term in q.strict.split(" OR ") {
            let word = term.strip_prefix("all:").unwrap();
            assert!(!STOP_WORDS.contains(&word), "stop word {word:?} in {}", q.strict);
        }
        assert!(q.strict.starts_with("all:known OR all:loss OR all:sleep"), "{}", q.strict);
    }

    #[test]
    fn query_edge_cases() {
        assert_eq!(ArxivQuery::from_text("how is it?"), None);
        let one = ArxivQuery::from_text("sleep Sleep").unwrap();
        assert_eq!((one.strict.as_str(), one.broad), ("all:sleep", None));
        // An unclosed quote does not swallow the rest of the query.
        assert_eq!(ArxivQuery::from_text("sleep \"loss").unwrap().strict, "all:sleep AND all:loss");
    }

    /// A 200 reply that is not a feed is a passing fault, not "no papers". An
    /// empty feed is an answer.
    #[tokio::test]
    async fn a_reply_without_a_feed_is_an_error_to_retry() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("Rate exceeded."))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<feed></feed>"))
            .mount(&server)
            .await;
        let client = ArxivClient::new(cfg_for(&server)).unwrap();
        let err = client.search_up_to("bees", 5).await.unwrap_err();
        assert!(err.message.contains("Rate exceeded."));
        assert!(matches!(
            err.into_retry_advice(),
            crate::lit_gateway::RetryAdvice::Retry { .. }
        ));
        assert!(client.search_up_to("bees", 5).await.unwrap().is_empty());
    }

    #[test]
    fn names_with_symbols_keep_them() {
        let strict = |text| ArxivQuery::from_text(text).unwrap().strict;
        assert_eq!(
            strict("GPT-4 vs GPT-3.5 for code review"),
            "all:\"gpt 4\" AND all:\"gpt 3.5\" AND all:code AND all:review"
        );
        assert_eq!(strict("C++ memory safety"), "all:\"c++\" AND all:memory AND all:safety");
        assert_eq!(strict("C/C++ and C#"), "all:\"c++\" AND all:\"c#\"");
        assert_eq!(strict("A/B testing"), "all:\"a b\" AND all:testing");
        assert_eq!(
            strict("CRISPR/Cas9 off-target effects"),
            "all:crispr AND all:cas9 AND all:\"off target\" AND all:effects"
        );
        // Ordinary punctuation still goes.
        assert_eq!(strict("sleep, memory. (Naps?) e.g. dreams -"), "all:sleep AND all:memory AND all:naps AND all:dreams");
        assert_eq!(strict("\"chain-of-thought\" 3.5% gains"), "all:\"chain of thought\" AND all:\"3.5\" AND all:gains");
    }
}
