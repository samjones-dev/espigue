//! Free checks on finished reviews.
//!
//! Every number here answers one question: how much of what the review says
//! can a reader trace to words in a paper? See `crates/score/README.md` for
//! what each number means and what it cannot see.

pub mod compare;
pub mod log;
pub mod review;

/// Which way is good. `Neither` marks a size: it says what changed, not
/// whether that is an improvement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Better {
    Higher,
    Lower,
    Neither,
}

/// Measures are tested in families, so that adding a cost row does not make
/// the quality test stricter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Quality,
    Size,
    Cost,
}

#[derive(Clone, Copy, Debug)]
pub struct Measure {
    pub name: &'static str,
    pub family: Family,
    pub better: Better,
    /// The number that falls when someone games this one. A gain does not
    /// count while its guard is falling.
    pub guard: Option<&'static str>,
}

const fn m(name: &'static str, family: Family, better: Better, guard: Option<&'static str>) -> Measure {
    Measure { name, family, better, guard }
}

use Better::{Higher, Lower, Neither};
use Family::{Cost, Quality, Size};

pub const MEASURES: &[Measure] = &[
    m("backed claims %", Quality, Higher, Some("backed claims")),
    m("backed links %", Quality, Higher, Some("backed papers")),
    m("backed papers", Quality, Higher, Some("backed links %")),
    m("traced numbers %", Quality, Higher, Some("traced numbers")),
    m("backed prose %", Quality, Higher, Some("backed claims")),
    m("top paper %", Quality, Lower, Some("backed links %")),
    m("ambiguous labels", Quality, Lower, Some("backed papers")),
    m("leaked ids", Quality, Lower, Some("words")),
    m("claims", Size, Neither, None),
    m("backed claims", Size, Neither, None),
    m("traced numbers", Size, Neither, None),
    m("cited papers", Size, Neither, None),
    m("off-topic quotes", Size, Neither, None),
    m("words", Size, Neither, None),
    m("uncited sentences %", Size, Neither, None),
    m("absence sentences", Size, Neither, None),
    m("minutes", Cost, Lower, None),
    m("model calls", Cost, Lower, None),
    m("tokens (thousands)", Cost, Lower, None),
    m("list cost (USD)", Cost, Lower, None),
    m("failed calls", Cost, Lower, None),
    m("lost searches %", Cost, Lower, None),
];

/// One value, and how far it moves when a single item changes. `step` stops
/// three equal runs from looking like a measurement with no noise at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub value: f64,
    pub step: f64,
}

pub type Readings = std::collections::BTreeMap<&'static str, Reading>;

pub(crate) fn count(n: usize) -> Option<Reading> {
    Some(Reading { value: n as f64, step: 1.0 })
}

/// A share of nothing is unknown, not zero and not perfect.
pub(crate) fn share(part: usize, whole: usize) -> Option<Reading> {
    (whole > 0).then(|| Reading {
        value: 100.0 * part as f64 / whole as f64,
        step: 100.0 / whole as f64,
    })
}
