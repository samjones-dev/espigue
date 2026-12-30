//! The public samples may get better. They may not get worse unseen.
//!
//! If this fails, a sample or the way it is counted has changed. Read the
//! change first. Edit the table only if you accept it, and say why in the
//! commit.

use score::review::Review;

/// Sample, then the least it may score on backed claims % and backed links %,
/// then the most it may have of uncited sentences %, ambiguous labels and
/// leaked ids.
const LIMITS: &[(&str, [f64; 2], [f64; 3])] = &[
    ("communication-coordination", [40.0, 22.8], [82.3, 1.0, 23.0]),
    ("failure-robustness", [45.4, 20.0], [93.0, 0.0, 12.0]),
    ("negotiation-conflict", [80.0, 36.3], [90.2, 0.0, 0.0]),
    ("roles-specialization", [76.1, 59.2], [89.7, 1.0, 34.0]),
    ("shared-memory-state", [91.6, 58.3], [88.6, 0.0, 24.0]),
];

#[test]
fn no_public_sample_scores_worse_than_recorded() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/reviews");
    let samples = std::fs::read_dir(folder)
        .unwrap()
        .filter(|f| f.as_ref().unwrap().path().to_string_lossy().ends_with(".synthesis.yaml"))
        .count();
    assert_eq!(samples, LIMITS.len(), "every sample needs a row in LIMITS");

    let mut worse = Vec::new();
    for (name, least, most) in LIMITS {
        let yaml = std::fs::read_to_string(format!("{folder}/{name}.synthesis.yaml")).unwrap();
        let readings = Review::parse(&yaml).unwrap().readings();
        for (measure, limit) in ["backed claims %", "backed links %"].iter().zip(least) {
            if readings[measure].value < *limit {
                worse.push(format!("{name}: {measure} is {}, below {limit}", readings[measure].value));
            }
        }
        for (measure, limit) in ["uncited sentences %", "ambiguous labels", "leaked ids"].iter().zip(most) {
            if readings[measure].value > *limit {
                worse.push(format!("{name}: {measure} is {}, above {limit}", readings[measure].value));
            }
        }
    }
    assert!(worse.is_empty(), "{}", worse.join("\n"));
}
