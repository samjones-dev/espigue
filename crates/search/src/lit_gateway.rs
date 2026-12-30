//! Literature gateway — the single chokepoint for external literature traffic.
//!
//! Every arxiv search, ar5iv full-text fetch, and Semantic Scholar call made
//! during a TTD run goes through one `Arc<LitGateway>` shared across lanes,
//! gaps, and (future) parallel trajectories. Upstream parallelism therefore
//! cannot multiply external API pressure.
//!
//! Semantics are a precise port of clawd's lit-review rate limiting
//! (`~/clawd/skills/lit-review/scripts/semantic_scholar.py` +
//! `lib/retrieval.py::S2RateLimiter`), per operator instruction 2026-06-11:
//!
//! - **Token bucket per endpoint**: capacity 1, refill = 1/min_interval,
//!   acquire-before-call. S2 spacing: 1.1s with an API key (clawd uses 1.0s;
//!   we stay just below S2's 1-req/s cumulative threshold per its issuance
//!   email), 0.5s without (`RATE_LIMIT_DELAY`). arxiv API uses 3s (arxiv's
//!   published courtesy rate); ar5iv fetches use 1s.
//! - **Per-run budget cap**: `S2_MAX_CALLS_PER_RUN`-style hard caps. When a
//!   budget is exhausted the gateway returns `BudgetExhausted` — callers
//!   degrade to local-only retrieval LOUDLY, never error.
//! - **Backoff**: `MAX_RETRIES = 3`, `BACKOFF_BASE = 2.0`, honouring
//!   Retry-After when the caller surfaces it (clawd `_request` semantics).
//! - **Single-flight**: concurrent identical requests (same key) coalesce so
//!   two trajectories promoting the same paper trigger one fetch.
//!
//! Probe-10 evidence motivating this module: unpaced per-gap fusion drove
//! arxiv to HTTP 500 and S2 to 429 by denoise step 1, silently collapsing
//! live exploration to internal-only — the opposite of the design intent.
//!
//! clawd's disk response cache (`S2Cache`) is NOT ported here — it lands with
//! the smart_explore port where batch ID lookups make it pay. This module is
//! pacing + budgets + backoff + single-flight only.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use tokio::sync::{Mutex, OnceCell};
use tokio::time::Instant;

// ── clawd-parity constants ────────────────────────────────────────────────────

/// clawd `RATE_LIMIT_DELAY` — S2 spacing without an API key.
pub const S2_DELAY_UNKEYED: Duration = Duration::from_millis(500);
/// Keyed S2 spacing. clawd uses 1.0s (`delay = 1.0 if self.api_key else
/// RATE_LIMIT_DELAY`), but S2's key-issuance email sets the limit at 1 req/s
/// cumulative and asks callers to stay *below* the threshold. 1.0s sits exactly
/// at the line, so clock jitter on S2's side can count two calls in one window
/// → an avoidable 429. 1100ms keeps cumulative throughput provably under 1/s
/// (margin ~100ms/call), costing ~4s on a 40-call run. Deliberate divergence
/// from clawd, per operator instruction 2026-06-12.
pub const S2_DELAY_KEYED: Duration = Duration::from_millis(1100);
/// arxiv API courtesy rate (arxiv ToS: no more than 1 request per 3 seconds).
pub const ARXIV_DELAY: Duration = Duration::from_secs(3);
/// ar5iv full-text fetch spacing.
pub const AR5IV_DELAY: Duration = Duration::from_secs(1);
/// PDF full-text fetch spacing (F10). Targets are mixed publisher hosts — 1s
/// is polite and matches the ar5iv lane sizing rationale.
pub const PDF_DELAY: Duration = Duration::from_secs(1);

/// clawd `MAX_RETRIES`.
pub const MAX_RETRIES: u32 = 3;
/// The longest a service may ask a run to wait before a retry. A longer request
/// ends the call: asking sooner than told is rude, and waiting would hold up a
/// search that has local results to fall back on.
pub const MAX_RETRY_WAIT: Duration = Duration::from_secs(30);
/// clawd `BACKOFF_BASE`.
pub const BACKOFF_BASE: f64 = 2.0;

// F4 sizing (probe 11 → probe 12):
//
// Probe-11 exhausted 20/20 arxiv and 20/20 S2 ~2.5 min into the 6.6-min graph stage.
// This is a deliberate divergence from clawd's default of 20 for both endpoints.
//
//   arxiv: 40 slots × 3s spacing = 120s — fits within graph stage; leaves room for gap fills.
//          Budgets are shared across Stage 0 (smart_explore) + initial fusion + gap fills.
//   S2 keyed: 40 slots × 1.0s keyed spacing = 40s — well within graph stage budget.
//          Covers smart_explore depth-2 traversal + per-paper citation/ref calls.
//   ar5iv: 150 (raised from 30, operator sizing 2026-06-12 after probe 17). The 30
//          was sized at probe 11, before stage-0 explore, canonical S2→arxiv keying,
//          and the F10 PDF lane multiplied promotion candidates; probe 17 exhausted
//          30 mid-graph-stage and dozens of gap-fill papers degraded to abstract-only.
//
// Env overrides (ALZINA_ARXIV_MAX_CALLS_PER_RUN, ALZINA_S2_MAX_CALLS_PER_RUN,
// ALZINA_AR5IV_MAX_CALLS_PER_RUN) remain the operator lever for further tuning.
//
// Note: S2_API_KEY must be exported by the launching shell — there is NO dotenv
// loader in any crate under crates/; a key in `.env` does NOT reach the daemon.
// The key flows into S2Client via std::env::var("S2_API_KEY") in s2_enrichment.rs.
// LitGateway receives only the `s2_keyed` bool — the key itself never enters this module
// and must never be logged.
/// clawd `S2_MAX_CALLS_PER_RUN` default — raised to 40 (F4 sizing, probe-11 exhaustion).
const DEFAULT_S2_BUDGET: usize = 40;
/// arxiv default — raised to 40 (F4 sizing, probe-11 exhaustion).
const DEFAULT_ARXIV_BUDGET: usize = 40;
/// ar5iv default — raised to 150 (probe-17 exhausted 30 mid-graph-stage;
/// operator sizing 2026-06-12).
const DEFAULT_AR5IV_BUDGET: usize = 150;
/// PDF fetch default — 30 (F10; fetches fire only on s2:* promotion hits, matching ar5iv sizing).
const DEFAULT_PDF_BUDGET: usize = 30;

// ── Types ─────────────────────────────────────────────────────────────────────

/// External endpoints the gateway paces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endpoint {
    /// arxiv Atom search API.
    ArxivSearch,
    /// ar5iv HTML full-text fetch.
    Ar5ivFetch,
    /// Semantic Scholar graph API.
    S2,
    /// Open-access PDF full-text fetch (F10). Mixed publisher hosts.
    PdfFetch,
}

impl Endpoint {
    fn label(&self) -> &'static str {
        match self {
            Endpoint::ArxivSearch => "arxiv_search",
            Endpoint::Ar5ivFetch => "ar5iv_fetch",
            Endpoint::S2 => "s2",
            Endpoint::PdfFetch => "pdf_fetch",
        }
    }
}

/// Outcome of an acquire attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acquire {
    /// Token granted — proceed with the external call.
    Proceed,
    /// Per-run budget exhausted — degrade to local-only, loudly.
    BudgetExhausted,
}

/// Per-endpoint pacing + budget state (one token-bucket lane).
struct Lane {
    min_interval: Duration,
    max_calls: usize,
    state: Mutex<LaneState>,
}

struct LaneState {
    /// When the next call may fire.
    next_allowed: Instant,
    calls_made: usize,
    /// Retries this run may still make. They spend no budget, so they need a
    /// limit of their own.
    retries_left: usize,
    /// Set when the service asked for a wait over [`MAX_RETRY_WAIT`].
    closed_until: Option<Instant>,
}

impl Lane {
    fn new(min_interval: Duration, max_calls: usize) -> Self {
        Self {
            min_interval,
            max_calls,
            state: Mutex::new(LaneState {
                next_allowed: Instant::now(),
                calls_made: 0,
                // One retry for every two calls. In a logged run that hit rate
                // limits, 19 of 40 calls were refused.
                retries_left: (max_calls / 2).max(MAX_RETRIES as usize),
                closed_until: None,
            }),
        }
    }

    /// Token-bucket acquire: waits out the spacing interval, enforces budget.
    ///
    /// Mirrors clawd `S2RateLimiter.acquire` (capacity 1, refill 1/interval,
    /// budget checked first — an exhausted budget never sleeps).
    async fn acquire(&self) -> Acquire {
        // Hold the lock across the wait so concurrent acquirers queue FIFO
        // and each reserves its own slot (capacity-1 bucket semantics).
        let mut s = self.state.lock().await;
        if s.calls_made >= self.max_calls {
            return Acquire::BudgetExhausted;
        }
        s.calls_made += 1;
        let wait_until = Self::reserve(&mut s, self.min_interval);
        drop(s);

        tokio::time::sleep_until(wait_until).await;
        Acquire::Proceed
    }

    /// Wait for the next slot without spending budget. `false` when the run has
    /// no retries left.
    async fn pace_retry(&self) -> bool {
        let mut s = self.state.lock().await;
        if s.retries_left == 0 {
            return false;
        }
        s.retries_left -= 1;
        let wait_until = Self::reserve(&mut s, self.min_interval);
        drop(s);
        tokio::time::sleep_until(wait_until).await;
        true
    }

    /// The service asked for a wait: every caller of this lane obeys it.
    async fn hold_for(&self, wait: Duration) {
        let mut s = self.state.lock().await;
        let until = Instant::now() + wait;
        if wait > MAX_RETRY_WAIT {
            s.closed_until = Some(until);
        } else {
            s.next_allowed = s.next_allowed.max(until);
        }
    }

    async fn is_closed(&self) -> bool {
        self.state.lock().await.closed_until.is_some_and(|until| Instant::now() < until)
    }

    /// Reserve the next slot and return when it opens.
    fn reserve(s: &mut LaneState, min_interval: Duration) -> Instant {
        let wait_until = s.next_allowed.max(Instant::now());
        s.next_allowed = wait_until + min_interval;
        wait_until
    }

    async fn calls_made(&self) -> usize {
        self.state.lock().await.calls_made
    }
}

/// Snapshot of gateway counters for run-end logging.
#[derive(Debug, Clone)]
pub struct GatewaySnapshot {
    pub arxiv_calls: usize,
    pub arxiv_budget: usize,
    pub ar5iv_calls: usize,
    pub ar5iv_budget: usize,
    pub s2_calls: usize,
    pub s2_budget: usize,
    pub pdf_calls: usize,
    pub pdf_budget: usize,
    pub backoffs: usize,
}

/// Tries at the full text of one paper in a run.
const FULLTEXT_TRIES: u32 = 2;
/// A failure this soon after the last one tells of the same outage, not of the
/// paper, and does not count.
const FULLTEXT_OUTAGE: Duration = Duration::from_secs(180);

/// Searches a run wanted from one service, and how many got no answer. Also
/// used for the papers it wanted to save.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SearchTally {
    pub asked: usize,
    pub lost: usize,
}

// ── Search memo ──────────────────────────────────────────────────────────────

/// The answer of `search`, unless `deadline` comes first.
pub async fn in_time<T>(
    deadline: Instant,
    search: impl std::future::Future<Output = Result<T, String>>,
) -> Result<T, String> {
    // A poll after the deadline could still spend a budget slot.
    if Instant::now() < deadline
        && let Ok(answer) = tokio::time::timeout_at(deadline, search).await
    {
        return answer;
    }
    Err("no answer within the time limit".to_string())
}

/// One shared answer, filled by the first caller to get one.
type SharedAnswer<T> = Arc<OnceCell<Vec<T>>>;

/// Search answers already fetched this run, by normalised query and limit: an
/// answer cut at 5 papers cannot serve a caller who wants 50.
///
/// Callers that ask the same thing share one outside call, even when they ask
/// at the same moment. A failed search is not kept, so the next caller tries
/// again.
pub struct SearchMemo<T> {
    cells: StdMutex<HashMap<(usize, String), SharedAnswer<T>>>,
}

impl<T> Default for SearchMemo<T> {
    fn default() -> Self {
        Self { cells: StdMutex::new(HashMap::new()) }
    }
}

impl<T: Clone> SearchMemo<T> {
    /// The stored answer of up to `limit` papers, or the one `fetch` returns.
    pub async fn get_or_fetch<E, F, Fut>(
        &self,
        query: &str,
        limit: usize,
        fetch: F,
    ) -> Result<Vec<T>, E>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Vec<T>, E>>,
    {
        let key = query.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let cell = Arc::clone(self.cells.lock().unwrap().entry((limit, key)).or_default());
        cell.get_or_try_init(fetch).await.cloned()
    }
}

// ── LitGateway ────────────────────────────────────────────────────────────────

/// One instance per run, `Arc`-shared by every caller that touches an
/// external literature endpoint.
pub struct LitGateway {
    arxiv: Lane,
    ar5iv: Lane,
    s2: Lane,
    pdf: Lane,
    /// Count of backoff sleeps taken (observability).
    backoffs: StdMutex<usize>,
    /// Single-flight: keys currently being fetched. A second caller asking
    /// for the same key gets `false` from `begin_flight` and should skip.
    in_flight: StdMutex<HashSet<String>>,
    tallies: StdMutex<HashMap<Endpoint, SearchTally>>,
    /// Each paper the run wanted to save, and whether it is saved by now.
    saves: StdMutex<HashMap<String, bool>>,
    /// Failed tries at the full text of each paper, and when the last one that
    /// counted was.
    fulltext_failures: StdMutex<HashMap<String, (u32, tokio::time::Instant)>>,
    /// arXiv searches answered this run.
    pub arxiv_searches: SearchMemo<crate::arxiv::ArxivResult>,
    /// Semantic Scholar searches answered this run, shared by Stage 0 and the
    /// fusion lane.
    pub s2_searches: SearchMemo<crate::s2_enrichment::S2PaperFull>,
}

impl LitGateway {
    /// Build with explicit budgets. `s2_keyed` selects clawd's keyed vs
    /// unkeyed S2 spacing.
    pub fn new(
        arxiv_budget: usize,
        ar5iv_budget: usize,
        s2_budget: usize,
        s2_keyed: bool,
    ) -> Self {
        Self::new_with_pdf(arxiv_budget, ar5iv_budget, s2_budget, DEFAULT_PDF_BUDGET, s2_keyed)
    }

    /// Build with explicit budgets including the PDF lane.
    pub fn new_with_pdf(
        arxiv_budget: usize,
        ar5iv_budget: usize,
        s2_budget: usize,
        pdf_budget: usize,
        s2_keyed: bool,
    ) -> Self {
        let s2_delay = if s2_keyed { S2_DELAY_KEYED } else { S2_DELAY_UNKEYED };
        Self {
            arxiv: Lane::new(ARXIV_DELAY, arxiv_budget),
            ar5iv: Lane::new(AR5IV_DELAY, ar5iv_budget),
            s2: Lane::new(s2_delay, s2_budget),
            pdf: Lane::new(PDF_DELAY, pdf_budget),
            backoffs: StdMutex::new(0),
            in_flight: StdMutex::new(HashSet::new()),
            tallies: StdMutex::new(HashMap::new()),
            saves: StdMutex::default(),
            fulltext_failures: StdMutex::default(),
            arxiv_searches: SearchMemo::default(),
            s2_searches: SearchMemo::default(),
        }
    }

    /// Build from env overrides, falling back to F4-sized defaults.
    ///
    /// - `ALZINA_ARXIV_MAX_CALLS_PER_RUN` (default 40, raised from clawd's 20 — F4 sizing)
    /// - `ALZINA_AR5IV_MAX_CALLS_PER_RUN` (default 150, raised from 30 — probe-17 sizing)
    /// - `ALZINA_S2_MAX_CALLS_PER_RUN` (default 40, raised from clawd's 20 — F4 sizing)
    /// - `ALZINA_PDF_MAX_CALLS_PER_RUN` (default 30, F10)
    ///
    /// **S2_API_KEY requirement:** the launching shell must export `S2_API_KEY`.
    /// There is NO dotenv loader in any crate; a key in `.env` is inert for
    /// the daemon process. LitGateway receives only the `s2_keyed` bool — the
    /// key itself flows through `S2Client::from_env()` in s2_enrichment.rs and
    /// must never be logged or included in fixtures.
    pub fn from_env(s2_keyed: bool) -> Self {
        fn env_usize(key: &str, default: usize) -> usize {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(default)
        }
        Self::new_with_pdf(
            env_usize("ALZINA_ARXIV_MAX_CALLS_PER_RUN", DEFAULT_ARXIV_BUDGET),
            env_usize("ALZINA_AR5IV_MAX_CALLS_PER_RUN", DEFAULT_AR5IV_BUDGET),
            env_usize("ALZINA_S2_MAX_CALLS_PER_RUN", DEFAULT_S2_BUDGET),
            env_usize("ALZINA_PDF_MAX_CALLS_PER_RUN", DEFAULT_PDF_BUDGET),
            s2_keyed,
        )
    }

    fn lane(&self, endpoint: Endpoint) -> &Lane {
        match endpoint {
            Endpoint::ArxivSearch => &self.arxiv,
            Endpoint::Ar5ivFetch => &self.ar5iv,
            Endpoint::S2 => &self.s2,
            Endpoint::PdfFetch => &self.pdf,
        }
    }

    /// Acquire a slot for one external call: budget check + paced wait.
    ///
    /// `BudgetExhausted` is logged loudly here (one place) so every caller's
    /// degrade path is observable without per-call-site discipline.
    pub async fn acquire(&self, endpoint: Endpoint) -> Acquire {
        let outcome = self.lane(endpoint).acquire().await;
        if outcome == Acquire::BudgetExhausted {
            tracing::warn!(
                endpoint = endpoint.label(),
                budget = self.lane(endpoint).max_calls,
                "lit_gateway: per-run budget exhausted — degrading to local-only"
            );
        }
        outcome
    }

    /// Run `op` with clawd-parity backoff: up to `MAX_RETRIES` attempts;
    /// retryable failures sleep `BACKOFF_BASE^attempt` seconds (or the
    /// server-provided Retry-After if the caller surfaces one).
    ///
    /// `op` returns `Ok(T)` or `Err(RetryAdvice)`. Non-retryable errors
    /// surface immediately.
    pub async fn with_backoff<T, F, Fut>(
        &self,
        endpoint: Endpoint,
        mut op: F,
    ) -> Result<T, String>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T, RetryAdvice>>,
    {
        let mut last_err = String::new();
        for attempt in 0..MAX_RETRIES {
            match op().await {
                Ok(v) => return Ok(v),
                Err(RetryAdvice::Fatal(e)) => return Err(e),
                Err(RetryAdvice::Retry { error, retry_after })
                    if retry_after.is_some_and(|wait| wait > MAX_RETRY_WAIT) =>
                {
                    return Err(format!(
                        "{} asked for a wait of {} s, over the {} s limit: {error}",
                        endpoint.label(),
                        retry_after.unwrap_or_default().as_secs(),
                        MAX_RETRY_WAIT.as_secs(),
                    ));
                }
                Err(RetryAdvice::Retry { error, retry_after }) => {
                    last_err = error;
                    let wait = retry_after.unwrap_or_else(|| {
                        Duration::from_secs_f64(BACKOFF_BASE.powi(attempt as i32))
                    });
                    {
                        let mut b = self.backoffs.lock().unwrap();
                        *b += 1;
                    }
                    tracing::warn!(
                        endpoint = endpoint.label(),
                        attempt,
                        wait_secs = wait.as_secs_f64(),
                        error = %last_err,
                        "lit_gateway: retryable failure — backing off"
                    );
                    tokio::time::sleep(wait).await;
                }
            }
        }
        Err(format!(
            "{} failed after {MAX_RETRIES} attempts: {last_err}",
            endpoint.label()
        ))
    }

    /// Note whether a wanted search or lookup got an answer. Refusals, faults, a
    /// spent budget and a missed deadline all count as lost.
    pub fn record_search(&self, endpoint: Endpoint, answered: bool) {
        let mut tallies = self.tallies.lock().unwrap();
        let tally = tallies.entry(endpoint).or_default();
        tally.asked += 1;
        tally.lost += usize::from(!answered);
    }

    /// What [`record_search`](Self::record_search) has counted for `endpoint`.
    pub fn search_tally(&self, endpoint: Endpoint) -> SearchTally {
        self.tallies.lock().unwrap().get(&endpoint).copied().unwrap_or_default()
    }

    /// Go on counting for `endpoint` from `tally`, for a run that starts again.
    pub fn restore_search_tally(&self, endpoint: Endpoint, tally: SearchTally) {
        self.tallies.lock().unwrap().insert(endpoint, tally);
    }

    /// Note whether a paper that a search found is saved now. A later search may
    /// save a paper that failed before, and a saved paper stays saved.
    pub fn record_save(&self, paper_id: &str, saved: bool) {
        *self.saves.lock().unwrap().entry(paper_id.to_string()).or_default() |= saved;
    }

    /// The papers noted by [`record_save`](Self::record_save), and how many of
    /// them are still not saved.
    pub fn save_tally(&self) -> SearchTally {
        let saves = self.saves.lock().unwrap();
        SearchTally { asked: saves.len(), lost: saves.values().filter(|saved| !**saved).count() }
    }

    /// What [`record_save`](Self::record_save) has noted, to keep for a resume.
    pub fn saves(&self) -> HashMap<String, bool> {
        self.saves.lock().unwrap().clone()
    }

    /// Go on from `saves`, for a run that starts again.
    pub fn restore_saves(&self, saves: HashMap<String, bool>) {
        *self.saves.lock().unwrap() = saves;
    }

    /// Note that a try at the full text of a paper failed.
    pub fn record_fulltext_failure(&self, paper_id: &str) {
        let now = tokio::time::Instant::now();
        let mut failures = self.fulltext_failures.lock().unwrap();
        let (n, counted_at) = failures.entry(paper_id.to_string()).or_insert((0, now));
        if *n == 0 || now.duration_since(*counted_at) >= FULLTEXT_OUTAGE {
            (*n, *counted_at) = (*n + 1, now);
        }
    }

    /// Note that a paper has no full text to fetch, so that it is not tried again.
    pub fn record_no_fulltext(&self, paper_id: &str) {
        let settled = (FULLTEXT_TRIES, tokio::time::Instant::now());
        self.fulltext_failures.lock().unwrap().insert(paper_id.to_string(), settled);
    }

    /// Whether the full text of a paper failed [`FULLTEXT_TRIES`] times, minutes
    /// apart, or there is none. Each try
    /// spends a budget slot that another paper could use.
    pub fn fulltext_given_up(&self, paper_id: &str) -> bool {
        self.fulltext_failures.lock().unwrap().get(paper_id).is_some_and(|(n, _)| *n >= FULLTEXT_TRIES)
    }

    /// Whether the run has made every call it may make to `endpoint`.
    pub async fn budget_spent(&self, endpoint: Endpoint) -> bool {
        self.lane(endpoint).calls_made().await >= self.lane(endpoint).max_calls
    }

    /// One outside call, retried with [`with_backoff`](Self::with_backoff).
    ///
    /// The first attempt spends a budget slot. A retry waits its turn like any
    /// call but spends one of the run's retries instead: half as many as calls.
    /// When the service names a wait, every later call to it waits that long.
    /// `Err` when the budget is gone or every attempt failed.
    pub async fn call<T, F, Fut>(&self, endpoint: Endpoint, mut op: F) -> Result<T, String>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T, RetryAdvice>>,
    {
        if self.lane(endpoint).is_closed().await {
            return Err(format!("{} asked for a long wait — not asked again yet", endpoint.label()));
        }
        if self.acquire(endpoint).await == Acquire::BudgetExhausted {
            return Err(format!(
                "{} per-run call budget exhausted — lane degraded to local",
                endpoint.label()
            ));
        }
        let mut retry = false;
        self.with_backoff(endpoint, || {
            let wait_turn = std::mem::replace(&mut retry, true);
            let attempt = op();
            async move {
                if wait_turn && !self.lane(endpoint).pace_retry().await {
                    return Err(RetryAdvice::Fatal(format!(
                        "{} refused, and the run has no retries left",
                        endpoint.label()
                    )));
                }
                let answer = attempt.await;
                if let Err(RetryAdvice::Retry { retry_after: Some(wait), .. }) = &answer {
                    self.lane(endpoint).hold_for(*wait).await;
                }
                answer
            }
        })
        .await
    }

    /// Single-flight begin: returns true if this caller owns the flight for
    /// `key`; false if an identical flight is already in progress (skip it —
    /// the owner's result lands in the shared store).
    pub fn begin_flight(&self, key: &str) -> bool {
        self.in_flight.lock().unwrap().insert(key.to_string())
    }

    /// Single-flight end — call when the owning fetch completes (ok or not).
    pub fn end_flight(&self, key: &str) {
        self.in_flight.lock().unwrap().remove(key);
    }

    /// Counters for run-end observability.
    pub async fn snapshot(&self) -> GatewaySnapshot {
        GatewaySnapshot {
            arxiv_calls: self.arxiv.calls_made().await,
            arxiv_budget: self.arxiv.max_calls,
            ar5iv_calls: self.ar5iv.calls_made().await,
            ar5iv_budget: self.ar5iv.max_calls,
            s2_calls: self.s2.calls_made().await,
            s2_budget: self.s2.max_calls,
            pdf_calls: self.pdf.calls_made().await,
            pdf_budget: self.pdf.max_calls,
            backoffs: *self.backoffs.lock().unwrap(),
        }
    }
}

/// Retry guidance from a gateway-wrapped operation.
pub enum RetryAdvice {
    /// Retryable (429 / 5xx / transient network). Sleep and try again;
    /// `retry_after` carries a server-provided Retry-After when present.
    Retry {
        error: String,
        retry_after: Option<Duration>,
    },
    /// Not retryable — surface immediately.
    Fatal(String),
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Budget cap: calls beyond max return BudgetExhausted, never sleep.
    #[tokio::test]
    async fn budget_exhaustion_is_loud_and_immediate() {
        let gw = LitGateway::new(2, 2, 2, false);
        // Use ar5iv lane (1s spacing) — first call free, no prior interval.
        assert_eq!(gw.acquire(Endpoint::Ar5ivFetch).await, Acquire::Proceed);
        // Second call would wait 1s — acceptable in test.
        assert_eq!(gw.acquire(Endpoint::Ar5ivFetch).await, Acquire::Proceed);
        // Third call: budget gone — immediate, no sleep.
        let start = std::time::Instant::now();
        assert_eq!(
            gw.acquire(Endpoint::Ar5ivFetch).await,
            Acquire::BudgetExhausted
        );
        assert!(
            start.elapsed() < Duration::from_millis(100),
            "budget exhaustion must not sleep"
        );
        let snap = gw.snapshot().await;
        assert_eq!(snap.ar5iv_calls, 2);
    }

    /// PdfFetch budget exhaustion mirrors the ar5iv test — immediate, no sleep.
    #[tokio::test]
    async fn pdf_fetch_budget_exhaustion_is_loud_and_immediate() {
        let gw = LitGateway::new_with_pdf(40, 30, 40, 2, false);
        // Use pdf lane (1s spacing) — first call free.
        assert_eq!(gw.acquire(Endpoint::PdfFetch).await, Acquire::Proceed);
        assert_eq!(gw.acquire(Endpoint::PdfFetch).await, Acquire::Proceed);
        // Third call: budget gone — immediate, no sleep.
        let start = std::time::Instant::now();
        assert_eq!(
            gw.acquire(Endpoint::PdfFetch).await,
            Acquire::BudgetExhausted
        );
        assert!(
            start.elapsed() < Duration::from_millis(100),
            "pdf budget exhaustion must not sleep"
        );
        let snap = gw.snapshot().await;
        assert_eq!(snap.pdf_calls, 2, "pdf_calls must be 2 after budget exhausted");
        assert_eq!(snap.pdf_budget, 2);
    }

    /// Token bucket: two paced acquires are spaced by >= min_interval.
    #[tokio::test(start_paused = true)]
    async fn acquires_are_paced_by_min_interval() {
        let gw = Arc::new(LitGateway::new(10, 10, 10, false));
        let t0 = Instant::now();
        gw.acquire(Endpoint::S2).await; // unkeyed → 500ms spacing
        gw.acquire(Endpoint::S2).await;
        gw.acquire(Endpoint::S2).await;
        // With paused time, sleeps auto-advance the clock deterministically.
        let elapsed = t0.elapsed();
        assert!(
            elapsed >= Duration::from_millis(1000),
            "third S2 call must wait 2 × 500ms spacing; elapsed {elapsed:?}"
        );
    }

    /// Concurrent acquirers share ONE budget and ONE pace lane (the
    /// parallel-trajectories requirement).
    #[tokio::test(start_paused = true)]
    async fn concurrent_acquirers_share_budget_and_pacing() {
        let gw = Arc::new(LitGateway::new(10, 10, 3, false));
        let granted = Arc::new(AtomicUsize::new(0));
        let denied = Arc::new(AtomicUsize::new(0));

        let mut handles = vec![];
        for _ in 0..6 {
            let gw = Arc::clone(&gw);
            let granted = Arc::clone(&granted);
            let denied = Arc::clone(&denied);
            handles.push(tokio::spawn(async move {
                match gw.acquire(Endpoint::S2).await {
                    Acquire::Proceed => granted.fetch_add(1, Ordering::SeqCst),
                    Acquire::BudgetExhausted => denied.fetch_add(1, Ordering::SeqCst),
                };
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(granted.load(Ordering::SeqCst), 3, "budget 3 → 3 grants");
        assert_eq!(denied.load(Ordering::SeqCst), 3, "remaining 3 denied");
    }

    /// Backoff: retryable errors retry up to MAX_RETRIES with growing waits;
    /// success on a later attempt returns Ok.
    #[tokio::test(start_paused = true)]
    async fn backoff_retries_then_succeeds() {
        let gw = LitGateway::new(10, 10, 10, false);
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_c = Arc::clone(&attempts);

        let result = gw
            .with_backoff(Endpoint::S2, move || {
                let attempts = Arc::clone(&attempts_c);
                async move {
                    let n = attempts.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        Err(RetryAdvice::Retry {
                            error: "HTTP 429".into(),
                            retry_after: None,
                        })
                    } else {
                        Ok(42)
                    }
                }
            })
            .await;

        assert_eq!(result, Ok(42));
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        let snap = gw.snapshot().await;
        assert_eq!(snap.backoffs, 2, "two backoff sleeps before success");
    }

    /// Backoff: fatal errors surface immediately without retry.
    #[tokio::test]
    async fn backoff_fatal_is_immediate() {
        let gw = LitGateway::new(10, 10, 10, false);
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_c = Arc::clone(&attempts);

        let result: Result<i32, String> = gw
            .with_backoff(Endpoint::ArxivSearch, move || {
                let attempts = Arc::clone(&attempts_c);
                async move {
                    attempts.fetch_add(1, Ordering::SeqCst);
                    Err(RetryAdvice::Fatal("HTTP 400 bad query".into()))
                }
            })
            .await;

        assert_eq!(result, Err("HTTP 400 bad query".to_string()));
        assert_eq!(attempts.load(Ordering::SeqCst), 1, "no retries on fatal");
    }

    /// Single-flight: second caller for the same key is told to skip;
    /// after end_flight the key is fetchable again.
    #[test]
    fn single_flight_coalesces_identical_keys() {
        let gw = LitGateway::new(10, 10, 10, false);
        assert!(gw.begin_flight("arxiv:2105.14103"));
        assert!(
            !gw.begin_flight("arxiv:2105.14103"),
            "identical concurrent flight must coalesce"
        );
        assert!(gw.begin_flight("arxiv:9999.00001"), "different key proceeds");
        gw.end_flight("arxiv:2105.14103");
        assert!(gw.begin_flight("arxiv:2105.14103"), "released key re-fetchable");
    }

    /// Default budgets reflect F4 sizing — deliberate divergence from clawd's 20.
    ///
    /// Probe-11 exhausted 20/20 arxiv and 20/20 S2 ~2.5 min into the 6.6-min graph
    /// stage. The F4 resize raises both to 40 with documented arithmetic (see constant
    /// block doc comment). ar5iv raised 30 → 150 after probe 17 exhausted 30
    /// mid-graph-stage (operator sizing 2026-06-12). PDF default keeps the original
    /// promotion-hits sizing (F10: fetches fire only on s2:* promotion hits).
    #[test]
    fn env_defaults_are_f4_sized() {
        // No env vars set in test environment for these keys (best-effort).
        let gw = LitGateway::new_with_pdf(
            DEFAULT_ARXIV_BUDGET, DEFAULT_AR5IV_BUDGET,
            DEFAULT_S2_BUDGET, DEFAULT_PDF_BUDGET, false
        );
        // Constructed without panic; budget values exercised in other tests.
        drop(gw);
        assert_eq!(
            DEFAULT_S2_BUDGET, 40,
            "F4 divergence from clawd 20: probe-11 exhausted S2 budget at 2.5 min into 6.6-min stage"
        );
        assert_eq!(
            DEFAULT_ARXIV_BUDGET, 40,
            "F4 divergence from clawd 20: probe-11 exhausted arxiv budget at 2.5 min into 6.6-min stage"
        );
        assert_eq!(
            DEFAULT_AR5IV_BUDGET, 150,
            "probe-17 divergence from 30: stage-0 explore + canonical keying + \
             PDF lane multiplied promotion candidates; 30 exhausted mid-graph-stage"
        );
        assert_eq!(
            DEFAULT_PDF_BUDGET, 30,
            "pdf default matches ar5iv sizing — fetches fire only on promotion hits"
        );
    }

    /// Two callers with the same query, at once and later, cause one fetch. A
    /// failure is not kept.
    #[tokio::test]
    async fn search_memo_shares_repeats_but_not_failures() {
        let memo: SearchMemo<u32> = SearchMemo::default();
        let fetches = std::sync::atomic::AtomicUsize::new(0);
        let fetch = |reply: Result<Vec<u32>, String>| {
            fetches.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async move {
                tokio::task::yield_now().await;
                reply
            }
        };

        assert!(memo.get_or_fetch("bee dance", 5, || fetch(Err("429".into()))).await.is_err());
        let (a, b) = tokio::join!(
            memo.get_or_fetch("bee dance", 5, || fetch(Ok(vec![1]))),
            memo.get_or_fetch(" Bee  Dance", 5, || fetch(Ok(vec![2]))),
        );
        assert_eq!((a.unwrap(), b.unwrap()), (vec![1], vec![1]));
        assert_eq!(fetches.load(std::sync::atomic::Ordering::SeqCst), 2);
        // A bigger limit is another question.
        let more = memo.get_or_fetch("bee dance", 50, || fetch(Ok(vec![1, 2]))).await;
        assert_eq!(more.unwrap(), vec![1, 2]);
    }

    /// Two refusals and a success spend one budget slot, and each attempt still
    /// waits its turn.
    #[tokio::test(start_paused = true)]
    async fn retries_are_paced_but_spend_no_budget() {
        let gw = LitGateway::new(1, 1, 1, true);
        let started = Instant::now();
        let mut attempts = Vec::new();
        let got = gw
            .call(Endpoint::ArxivSearch, || {
                attempts.push(());
                let n = attempts.len();
                async move {
                    if n < 3 {
                        Err(RetryAdvice::Retry {
                            error: "HTTP 429".into(),
                            retry_after: Some(Duration::ZERO),
                        })
                    } else {
                        Ok(n)
                    }
                }
            })
            .await;
        assert_eq!(got, Ok(3));
        assert_eq!(gw.snapshot().await.arxiv_calls, 1);
        assert!(started.elapsed() >= 2 * ARXIV_DELAY, "{:?}", started.elapsed());

        let refused = gw.call(Endpoint::ArxivSearch, || async { Ok::<_, RetryAdvice>(1) }).await;
        assert!(refused.unwrap_err().contains("budget exhausted"));
    }

    fn refusal<T>(wait_secs: Option<u64>) -> Result<T, RetryAdvice> {
        Err(RetryAdvice::Retry {
            error: "HTTP 429".into(),
            retry_after: wait_secs.map(Duration::from_secs),
        })
    }

    /// A service that refuses everything gets at most one and a half times the
    /// budget in requests, not three times.
    #[tokio::test(start_paused = true)]
    async fn a_run_has_a_limited_number_of_retries() {
        let gw = LitGateway::new(40, 1, 1, true);
        let requests = std::sync::atomic::AtomicUsize::new(0);
        for _ in 0..50 {
            let answer = gw.call(Endpoint::ArxivSearch, || async {
                requests.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                refusal::<()>(None)
            });
            assert!(answer.await.is_err());
        }
        assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 60);
    }

    /// Other callers obey a wait too. A wait over the limit ends the call and
    /// keeps the next caller away.
    #[tokio::test(start_paused = true)]
    async fn a_named_wait_is_obeyed_up_to_the_limit() {
        let gw = LitGateway::new(9, 9, 9, true);
        let started = Instant::now();
        let mut first = true;
        let refused_once = gw.call(Endpoint::S2, || {
            let answer = if std::mem::take(&mut first) { refusal(Some(20)) } else { Ok(()) };
            async { answer }
        });
        let other = async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            gw.call(Endpoint::S2, || async { Ok::<_, RetryAdvice>(Instant::now()) }).await
        };
        let (refused_once, other) = tokio::join!(refused_once, other);
        assert_eq!(refused_once, Ok(()));
        assert!(other.unwrap() - started >= Duration::from_secs(20));

        let started = Instant::now();
        let long = gw.call(Endpoint::ArxivSearch, || async { refusal::<()>(Some(3600)) }).await;
        assert!(long.unwrap_err().contains("3600 s"));
        let next = gw.call(Endpoint::ArxivSearch, || async { Ok::<_, RetryAdvice>(()) }).await;
        assert!(next.unwrap_err().contains("not asked again"));
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
