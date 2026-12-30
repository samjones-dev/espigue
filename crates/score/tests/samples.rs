//! The public samples, counted. A change to a sample, or to the way it is
//! counted, must be seen.
//!
//! If this fails, read the change first. Edit the table only if you accept
//! it, and say why in the commit.

use score::review::Review;

const MEASURES: [&str; 7] = [
    "claims",
    "claim-paper pairs",
    "cited papers",
    "verified quotes",
    "off-topic quotes",
    "claims with on-topic quote %",
    "pairs with verified quote %",
];

/// Each sample with its counts, in the order above. Shares are cut to whole
/// numbers.
const SAMPLES: &[(&str, [u32; 7])] = &[
    ("communication-coordination", [20, 48, 23, 21, 10, 40, 41]),
    ("failure-robustness", [11, 25, 15, 9, 4, 45, 36]),
    ("negotiation-conflict", [15, 33, 19, 13, 1, 80, 39]),
    ("roles-specialization", [21, 27, 18, 17, 1, 76, 62]),
    ("shared-memory-state", [12, 24, 18, 16, 1, 91, 62]),
];

#[test]
fn the_public_samples_have_the_recorded_counts() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/reviews");
    let files = std::fs::read_dir(folder)
        .unwrap()
        .filter(|f| f.as_ref().unwrap().path().to_string_lossy().ends_with(".synthesis.yaml"))
        .count();
    assert_eq!(files, SAMPLES.len(), "every sample needs a row in SAMPLES");

    let counted: Vec<(&str, [u32; 7])> = SAMPLES
        .iter()
        .map(|(name, _)| {
            let yaml = std::fs::read_to_string(format!("{folder}/{name}.synthesis.yaml")).unwrap();
            let readings = Review::parse(&yaml).unwrap().readings();
            (*name, MEASURES.map(|m| readings[m].value as u32))
        })
        .collect();
    assert_eq!(counted, SAMPLES);
}
