//! Counts on finished reviews, and a careful comparison of two groups of runs.
//!
//! The counts say how much of a review carries a checked quote. They do not
//! say whether the review is right. See `crates/score/README.md`.

pub mod compare;
pub mod log;
pub mod review;
pub mod store;

/// Every number the tool can print, in print order.
pub const MEASURES: &[&str] = &[
    "claims",
    "claim-paper pairs",
    "cited papers",
    "cited papers, abstract only",
    "cited papers, full text",
    "abstract-only pairs, verified quote",
    "abstract-only pairs, no verified quote",
    "full-text pairs, verified quote",
    "full-text pairs, no verified quote",
    "verified quotes",
    "off-topic quotes",
    "claims with on-topic quote %",
    "pairs with verified quote %",
    "verified pairs",
    "verified quotes before revision",
    "quotes kept in revision %",
    "verified pairs before revision",
    "pairs kept in revision %",
    "minutes",
    "model calls",
    "tokens (thousands)",
    "list cost (USD)",
    "failed calls",
    "lost searches %",
];

/// Sizes to read next to any result, because each way of gaming the shares
/// moves one of them: dropping or merging claims, dropping citations, or
/// adding quotes that have nothing to do with the claim.
pub const BESIDE: &[&str] = &["claims", "claim-paper pairs", "cited papers", "off-topic quotes"];

/// One value, and how far it moves when a single item changes. `step` stops
/// three equal runs from looking like a measurement with no noise at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub value: f64,
    pub step: f64,
}

pub type Readings = std::collections::BTreeMap<&'static str, Reading>;

pub(crate) fn count(n: usize) -> Reading {
    Reading { value: n as f64, step: 1.0 }
}

/// A share of nothing is unknown, not zero and not perfect.
pub(crate) fn share(part: usize, whole: usize) -> Option<Reading> {
    (whole > 0).then(|| Reading {
        value: 100.0 * part as f64 / whole as f64,
        step: 100.0 / whole as f64,
    })
}
