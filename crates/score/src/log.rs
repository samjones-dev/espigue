//! Read what a run cost from its log.

use crate::{Reading, Readings, count, share};
use chrono::DateTime;
use regex::Regex;
use std::sync::LazyLock;

static COLOUR: LazyLock<Regex> = LazyLock::new(|| Regex::new("\x1b\\[[0-9;]*m").expect("valid"));

#[derive(Debug, Default)]
pub struct RunLog {
    pub run_id: Option<String>,
    pub question: Option<String>,
    /// How many times a run starts or resumes in this log.
    pub starts: usize,
    /// The run grew from a saved one, so the log covers only its later stages.
    pub resumed: bool,
    /// Whether the run says it was degraded. Unknown if the log has no end.
    pub degraded: Option<bool>,
    /// Verified quotes and pairs just before Stage 2 revises its output.
    quotes_before: Option<usize>,
    pairs_before: Option<usize>,
    span: Option<(Time, Time)>,
    pub readings: Readings,
}

type Time = DateTime<chrono::FixedOffset>;

impl RunLog {
    /// What the revision kept: the log says what went in, and the review says
    /// what came out. Each run is its own baseline.
    pub fn add_revision(&self, readings: &mut Readings) {
        for (before, after, name, kept) in [
            (self.quotes_before, "verified quotes", "verified quotes before revision", "quotes kept in revision %"),
            (self.pairs_before, "verified pairs", "verified pairs before revision", "pairs kept in revision %"),
        ] {
            let (Some(before), Some(after)) = (before, readings.get(after).map(|r| r.value as usize)) else {
                continue;
            };
            readings.insert(name, count(before));
            if let Some(share) = share(after, before) {
                readings.insert(kept, share);
            }
        }
    }

    /// Why this log cannot speak for a review, if it cannot. Runs resumed
    /// from one saved run share its id, so the time decides too.
    pub fn mismatch(&self, study_id: &str, generated_at: &str) -> Option<String> {
        let short = self.run_id.as_deref().and_then(|id| id.split('-').next()).unwrap_or("");
        let written = DateTime::parse_from_rfc3339(generated_at).ok();
        let inside = self.span.zip(written).is_some_and(|((first, last), t)| first <= t && t <= last);
        if self.starts != 1 {
            Some(format!("holds {} run starts, not one", self.starts))
        } else if self.degraded.is_none() {
            Some("does not reach the end of the run".into())
        } else if short.is_empty() || !study_id.ends_with(short) || !inside {
            Some("belongs to another run".into())
        } else {
            None
        }
    }
}

/// The text of `key=` in a log line: up to the closing quote, or to a space.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = &line[line.find(&format!(" {key}="))? + key.len() + 2..];
    match rest.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next(),
        None => rest.split_whitespace().next(),
    }
}

fn number(line: &str, key: &str) -> f64 {
    field(line, key).and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

pub fn parse(raw: &str) -> RunLog {
    let text = COLOUR.replace_all(raw, "");
    let mut log = RunLog::default();
    let (mut first, mut last) = (None, None);
    let (mut calls, mut failed, mut tokens, mut cost) = (0usize, 0usize, 0.0, 0.0);
    let (mut searches, mut lost) = (0usize, 0usize);
    let (mut last_check, mut check_before) = (None, None);

    for line in text.lines() {
        // The review itself is printed into the log. Only lines that open
        // with a time stamp are log lines.
        let Some(time) = line.split_whitespace().next().and_then(|t| DateTime::parse_from_rfc3339(t).ok()) else {
            continue;
        };
        first = first.or(Some(time));
        last = Some(time);

        if line.contains("resume: run restored") {
            log.starts += 1;
            log.resumed = true;
            log.run_id = field(line, "run_id").map(str::to_owned);
        } else if line.contains("synthesize: completed") {
            log.degraded = field(line, "degraded").map(|d| d == "true");
        } else if line.contains("synthesize: starting") {
            log.starts += 1;
            log.run_id = field(line, "run_id").map(str::to_owned);
            // The question has no quotes around it, so it runs to the next key.
            log.question = line
                .split_once("question_preview=")
                .and_then(|(_, rest)| rest.split_once(" top_k="))
                .map(|(question, _)| question.to_owned());
        } else if line.contains("stage-2 evidence count") && field(line, "step") == Some("before_revision") {
            log.quotes_before = field(line, "quotes_verified").and_then(|n| n.parse().ok());
            log.pairs_before = field(line, "pairs_verified").and_then(|n| n.parse().ok());
        } else if line.contains("synthesis quote verification") {
            last_check = field(line, "n_verified").and_then(|n| n.parse().ok());
        } else if line.contains("step 6 — coverage gate") {
            // This gate decides whether to revise. Logs from before the
            // evidence count lines give the quotes here, but not the pairs.
            check_before = last_check;
        } else if line.contains("ttd_perf: claude code call") {
            calls += 1;
            tokens += number(line, "input_tokens") + number(line, "output_tokens");
            cost += number(line, "list_cost_usd");
        } else if line.contains("Claude Code call failed")
            || (line.contains(" WARN ") && line.contains("openrouter::retry: OpenRouter "))
        {
            failed += 1;
        } else if line.contains("fusion S2 lane") || line.contains("fusion arxiv lane") {
            searches += 1;
            lost += usize::from(field(line, "degraded") == Some("true"));
        }
    }

    let (Some(first), Some(last)) = (first, last) else {
        return log;
    };
    log.span = Some((first, last));
    log.quotes_before = log.quotes_before.or(check_before);
    let mut put = |name, value, step| log.readings.insert(name, Reading { value, step });
    put("minutes", (last - first).num_seconds() as f64 / 60.0, 1.0);
    put("failed calls", failed as f64, 1.0);
    // Only the Claude Code backend logs each call. For other runs these stay
    // unknown: zero would read as free.
    if calls > 0 {
        put("model calls", calls as f64, 1.0);
        put("tokens (thousands)", tokens / 1000.0, 1.0);
        put("list cost (USD)", cost, 0.01);
    }
    if let Some(reading) = share(lost, searches) {
        log.readings.insert("lost searches %", reading);
    }
    log
}
