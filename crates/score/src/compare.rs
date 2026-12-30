//! Test the one or two measures that the user named before the runs.
//!
//! The test is a pooled two-sample t-test. Two named measures share the error
//! budget of 1 in 20. Everything else is printed as it is, with no test.

use crate::Readings;

const ERROR_BUDGET: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Rose,
    Fell,
    /// The change sits inside the noise. This is not evidence of no change.
    InsideNoise,
    /// A run lacks this number.
    Missing,
    /// Neither group has a repeat run, so the noise is unknown.
    NoRepeat,
}

#[derive(Debug)]
pub struct Decision {
    pub outcome: Outcome,
    pub change: Option<f64>,
    /// The smallest change that would count.
    pub needs: Option<f64>,
}

pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// `named` is how many measures the user named, and so how many tests share
/// the error budget.
pub fn decide(measure: &str, a: &[Readings], b: &[Readings], named: usize) -> Decision {
    let all = |runs: &[Readings]| runs.iter().map(|r| r.get(measure).copied()).collect::<Option<Vec<_>>>();
    let (Some(a), Some(b)) = (all(a), all(b)) else {
        return Decision { outcome: Outcome::Missing, change: None, needs: None };
    };
    // The spread is never taken as less than one item. Three equal small
    // counts do not prove that the count has no noise.
    let step = a.iter().chain(&b).map(|r| r.step).fold(0.0, f64::max);
    let values = |rs: &[crate::Reading]| rs.iter().map(|r| r.value).collect::<Vec<_>>();
    let (a, b) = (values(&a), values(&b));
    let change = mean(&b) - mean(&a);
    let freedom = (a.len() + b.len()).saturating_sub(2);
    if freedom == 0 {
        return Decision { outcome: Outcome::NoRepeat, change: Some(change), needs: None };
    }
    let squares = |xs: &[f64]| xs.iter().map(|x| (x - mean(xs)).powi(2)).sum::<f64>();
    let spread = ((squares(&a) + squares(&b)) / freedom as f64).sqrt().max(step);
    let needs = critical_t(freedom, ERROR_BUDGET / named as f64)
        * spread
        * (1.0 / a.len() as f64 + 1.0 / b.len() as f64).sqrt();
    let outcome = match change {
        c if c > needs => Outcome::Rose,
        c if c < -needs => Outcome::Fell,
        _ => Outcome::InsideNoise,
    };
    Decision { outcome, change: Some(change), needs: Some(needs) }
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
