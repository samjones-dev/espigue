//! Decide whether two groups of runs differ by more than their own spread.
//!
//! The test is a pooled two-sample t-test. The error budget of 1 in 20 is
//! shared across all the measures in a family, because eight looks at pure
//! noise would otherwise find a "real" change in about one comparison in
//! three.

use crate::{Better, Family, MEASURES, Measure, Readings};

const ERROR_BUDGET: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Better,
    /// The measure improved, but its guard fell by more than the spread.
    Suspect,
    Worse,
    /// A size moved by more than the noise.
    Changed,
    /// The difference sits inside the noise.
    Noise,
    /// A run lacks this number, or neither group has a repeat.
    Unknown,
}

#[derive(Debug)]
pub struct Row {
    pub measure: &'static Measure,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    /// How far the means must differ before the difference counts.
    pub needs: Option<f64>,
    pub verdict: Verdict,
}

pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

struct Moved {
    a: Vec<f64>,
    b: Vec<f64>,
    diff: f64,
    spread: f64,
    needs: f64,
}

fn moved(name: &str, a: &[Readings], b: &[Readings], tests: usize) -> Option<Moved> {
    let all = |runs: &[Readings]| runs.iter().map(|r| r.get(name).copied()).collect::<Option<Vec<_>>>();
    let (ra, rb) = (all(a)?, all(b)?);
    let step = ra.iter().chain(&rb).map(|r| r.step).fold(0.0, f64::max);
    let (a, b): (Vec<f64>, Vec<f64>) =
        (ra.iter().map(|r| r.value).collect(), rb.iter().map(|r| r.value).collect());
    let freedom = (a.len() + b.len()).checked_sub(2).filter(|f| *f > 0 && !a.is_empty() && !b.is_empty())?;
    let squares = |xs: &[f64]| xs.iter().map(|x| (x - mean(xs)).powi(2)).sum::<f64>();
    // The spread is never taken as less than one item. Three equal small
    // counts do not prove that the count has no noise.
    let spread = ((squares(&a) + squares(&b)) / freedom as f64).sqrt().max(step);
    let needs = critical_t(freedom, ERROR_BUDGET / tests as f64)
        * spread
        * (1.0 / a.len() as f64 + 1.0 / b.len() as f64).sqrt();
    let diff = mean(&b) - mean(&a);
    Some(Moved { a, b, diff, spread, needs })
}

pub fn compare(a: &[Readings], b: &[Readings]) -> Vec<Row> {
    let row = |measure: &'static Measure| {
        let tests = MEASURES.iter().filter(|m| m.family == measure.family).count();
        let Some(m) = moved(measure.name, a, b, tests) else {
            let known = |runs: &[Readings]| runs.iter().filter_map(|r| r.get(measure.name)).map(|r| r.value).collect();
            return Row { measure, a: known(a), b: known(b), needs: None, verdict: Verdict::Unknown };
        };
        let guard_fell = measure.guard.is_some_and(|guard| match moved(guard, a, b, 1) {
            Some(g) => g.diff < -g.spread,
            None => true,
        });
        let verdict = if m.diff.abs() <= m.needs {
            Verdict::Noise
        } else {
            match (measure.better, m.diff > 0.0) {
                (Better::Neither, _) => Verdict::Changed,
                (Better::Higher, true) | (Better::Lower, false) if guard_fell => Verdict::Suspect,
                (Better::Higher, true) | (Better::Lower, false) => Verdict::Better,
                _ => Verdict::Worse,
            }
        };
        Row { measure, a: m.a, b: m.b, needs: Some(m.needs), verdict }
    };
    MEASURES.iter().map(row).collect()
}

/// One sentence for the whole comparison. Only quality measures vote.
pub fn summary(rows: &[Row]) -> &'static str {
    let any = |v| rows.iter().any(|r| r.measure.family == Family::Quality && r.verdict == v);
    if rows.iter().all(|r| r.needs.is_none()) {
        "CANNOT SAY. Neither group has a repeat run, so the noise is unknown."
    } else if any(Verdict::Worse) && any(Verdict::Better) {
        "MIXED. Some quality measures rose and some fell, both by more than the noise."
    } else if any(Verdict::Worse) {
        "WORSE. At least one quality measure fell by more than the noise."
    } else if any(Verdict::Suspect) {
        "NOT PROVEN. A quality measure rose, but the number that guards it fell."
    } else if any(Verdict::Better) {
        "BETTER. At least one quality measure improved by more than the noise, and none got worse."
    } else {
        "NO REAL DIFFERENCE FOUND. Every quality change sits inside the noise, or could not be compared."
    }
}

/// The two-sided critical value of Student's t.
///
/// With t = sqrt(f) * tan(x), the density becomes cos(x)^(f-1), which needs
/// no gamma function.
fn critical_t(freedom: usize, error: f64) -> f64 {
    let area = |to: f64| {
        const STEPS: usize = 100;
        let h = to / STEPS as f64;
        let f = |i: usize| (i as f64 * h).cos().powi(freedom as i32 - 1);
        let weight = |i: usize| if i == 0 || i == STEPS { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
        (0..=STEPS).map(|i| weight(i) * f(i)).sum::<f64>() * h / 3.0
    };
    let whole = area(std::f64::consts::FRAC_PI_2);
    let (mut low, mut high) = (0.0, std::f64::consts::FRAC_PI_2);
    for _ in 0..40 {
        let mid = (low + high) / 2.0;
        if area(mid) / whole < 1.0 - error { low = mid } else { high = mid }
    }
    (freedom as f64).sqrt() * low.tan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_t_matches_published_tables() {
        for (freedom, error, table) in [(1, 0.05, 12.706), (4, 0.05, 2.776), (4, 0.01, 4.604), (30, 0.05, 2.042)] {
            let t = critical_t(freedom, error);
            assert!((t - table).abs() < 0.001, "f={freedom} error={error}: {t} against {table}");
        }
    }
}
