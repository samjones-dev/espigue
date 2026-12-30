//! Constructed reviews and groups whose right answer is known in advance.

use rand::{Rng, SeedableRng, rngs::StdRng};
use score::compare::{Verdict, compare, summary};
use score::review::Review;
use score::{MEASURES, Reading, Readings, log};
use std::process::Command;

const REVIEW: &str = r#"
study_id: espigue-aaaa1111
claims:
- text: Shared memory reduces coordination overhead by 40% in planning tasks.
  sources: [paper:one, paper:two]
  citation: (Li et al., 2025; Yang et al., 2026)
  quotes:
  - {source: paper:one, status: verified, text: "shared memory cut coordination overhead by 40% on planning"}
- text: Poisoned records persist across sessions and reach 12% of later answers.
  sources: [paper:three]
  citation: (Yang et al., 2026)
  quotes:
  - {source: paper:three, status: verified, text: "We thank the reviewers for their helpful remarks"}
  - {source: paper:three, status: absent, text: "poisoned records persist across sessions, reaching 12%"}
  - {source: paper:nine, status: verified, text: "poisoned records persist across sessions, reaching 12%"}
- text: Validators stop conflicting writes.
  sources: [paper:one]
  citation: (Li et al., 2025)
  quotes: null
narrative: "Shared memory helps (Li et al., 2025; Yang et al., 2026). Records persist (Yang et al., 2026). See [C2]. No study compares the two."
narrative_statements:
- {text: "Shared memory helps (Li et al., 2025; Yang et al., 2026).", claim_refs: [C1]}
- {text: "Records persist (Yang et al., 2026).", claim_refs: [C2]}
"#;

fn value(r: &Readings, name: &str) -> f64 {
    r[name].value
}

#[test]
fn a_known_review_gets_the_known_score() {
    let r = Review::parse(REVIEW).unwrap().readings();
    let near = |name: &str, want: f64| assert!((value(&r, name) - want).abs() < 0.01, "{name}: {}", value(&r, name));
    // Only claim 1 has a verified quote, from its own paper, on its subject.
    near("backed claims %", 33.33);
    near("backed links %", 25.0);
    near("backed papers", 1.0);
    near("off-topic quotes", 1.0);
    // 40 is in the quote. 12 is only in quotes that do not count.
    near("traced numbers %", 50.0);
    near("backed prose %", 25.0);
    near("uncited sentences %", 50.0);
    near("top paper %", 66.67);
    // "Yang et al., 2026" is both paper two and paper three.
    near("ambiguous labels", 1.0);
    near("leaked ids", 1.0);
    near("absence sentences", 1.0);
}

#[test]
fn padding_a_claim_with_papers_lowers_its_score() {
    let padded = REVIEW.replace("[paper:one, paper:two]", "[paper:one, paper:two, paper:four, paper:five]");
    let (before, after) = (Review::parse(REVIEW).unwrap().readings(), Review::parse(&padded).unwrap().readings());
    assert!(value(&after, "cited papers") > value(&before, "cited papers"));
    assert!(value(&after, "backed links %") < value(&before, "backed links %"));
    assert_eq!(value(&after, "backed papers"), value(&before, "backed papers"));
}

fn runs(values: &[&[(&'static str, f64)]]) -> Vec<Readings> {
    values.iter().map(|run| run.iter().map(|(n, v)| (*n, Reading { value: *v, step: 1.0 })).collect()).collect()
}

fn verdict(a: &[Readings], b: &[Readings], name: &str) -> Verdict {
    compare(a, b).into_iter().find(|r| r.measure.name == name).unwrap().verdict
}

fn backed(shares: [f64; 3], counts: [f64; 3]) -> Vec<Readings> {
    (0..3).flat_map(|i| runs(&[&[("backed claims %", shares[i]), ("backed claims", counts[i])]])).collect()
}

#[test]
fn a_large_steady_gain_is_better_and_the_reverse_is_worse() {
    let (low, high) = (backed([40.0, 42.0, 44.0], [10.0, 11.0, 10.0]), backed([80.0, 82.0, 81.0], [20.0, 21.0, 20.0]));
    assert_eq!(verdict(&low, &high, "backed claims %"), Verdict::Better);
    assert!(summary(&compare(&low, &high)).starts_with("BETTER"));
    assert_eq!(verdict(&high, &low, "backed claims %"), Verdict::Worse);
}

#[test]
fn a_gain_inside_the_spread_is_noise() {
    let (a, b) = (backed([40.0, 60.0, 50.0], [10.0; 3]), backed([55.0, 75.0, 65.0], [10.0; 3]));
    assert_eq!(verdict(&a, &b, "backed claims %"), Verdict::Noise);
    assert!(summary(&compare(&a, &b)).starts_with("NO REAL DIFFERENCE"));
}

#[test]
fn a_share_that_rises_because_claims_were_dropped_does_not_count() {
    let (a, b) = (backed([40.0, 42.0, 44.0], [10.0, 11.0, 10.0]), backed([99.0, 100.0, 100.0], [3.0, 3.0, 4.0]));
    assert_eq!(verdict(&a, &b, "backed claims %"), Verdict::Suspect);
    assert!(summary(&compare(&a, &b)).starts_with("NOT PROVEN"));
}

#[test]
fn one_run_against_one_run_cannot_say() {
    let one = backed([40.0; 3], [10.0; 3]);
    let two = backed([90.0; 3], [20.0; 3]);
    assert!(summary(&compare(&one[..1], &two[..1])).starts_with("CANNOT SAY"));
}

#[test]
fn equal_repeats_do_not_make_a_change_of_one_item_real() {
    assert_eq!(verdict(&runs(&[&[("leaked ids", 0.0)][..]; 3]), &runs(&[&[("leaked ids", 1.0)][..]; 3]), "leaked ids"), Verdict::Noise);
}

/// Both groups come from the same source, so every finding is false. The
/// promise is that at most 1 comparison in 20 reports one.
#[test]
fn groups_from_one_source_rarely_look_different() {
    let mut rng = StdRng::seed_from_u64(16);
    let mut group = || -> Vec<Readings> {
        (0..3)
            .map(|_| {
                let draw = |rng: &mut StdRng| 50.0 + (0..12).map(|_| rng.gen_range(-5.0..5.0)).sum::<f64>();
                MEASURES.iter().map(|m| (m.name, Reading { value: draw(&mut rng), step: 1.0 })).collect()
            })
            .collect()
    };
    let false_alarms = (0..1000)
        .filter(|_| {
            let s = summary(&compare(&group(), &group()));
            !s.starts_with("NO REAL DIFFERENCE")
        })
        .count();
    assert!(false_alarms <= 65, "{false_alarms} false alarms in 1000");
    assert!(false_alarms >= 20, "{false_alarms} in 1000: the test is far stricter than it claims");
}

const LOG: &str = r#"2026-01-01T10:00:00Z  INFO espigue::pipeline: synthesize: starting three-lane fusion + TTD run run_id=aaaa1111-22 question_preview=shared memory in teams top_k=10 profile=V3
2026-01-01T10:01:00Z  INFO ttd_perf: ttd_perf: claude code call task="a b" model="m" input_tokens=1500 output_tokens=500 list_cost_usd=0.25 duration_ms=10 stop_reason="end_turn"
2026-01-01T10:02:00Z  WARN espigue::claude_code: Claude Code call failed; retrying task="a" attempt=1 error="x"
2026-01-01T10:03:00Z  WARN espigue::openrouter::retry: OpenRouter request failed (transport); retrying attempt=1
2026-01-01T10:04:00Z  INFO ttd_perf: ttd_perf: fusion S2 lane n_hits=0 degraded=true duration_ms=5
2026-01-01T10:05:00Z  INFO ttd_perf: ttd_perf: fusion arxiv lane (search + fetch + embed + persist) n_hits=9 degraded=false duration_ms=5
2026-01-01T10:30:00Z  INFO espigue::pipeline: synthesize: completed run_id=aaaa1111-22
The review prints here and mentions ttd_perf: claude code call and fusion S2 lane degraded=true.
"#;

#[test]
fn a_known_log_gives_the_known_cost() {
    let log = log::parse(&LOG.replace(" INFO", " \x1b[32mINFO\x1b[0m"));
    assert_eq!(log.question.as_deref(), Some("shared memory in teams"));
    for (name, want) in [
        ("minutes", 30.0),
        ("model calls", 1.0),
        ("tokens (thousands)", 2.0),
        ("list cost (USD)", 0.25),
        ("failed calls", 2.0),
        ("lost searches %", 50.0),
    ] {
        assert_eq!(value(&log.readings, name), want, "{name}");
    }
}

#[test]
fn a_log_without_call_lines_gives_no_cost_rather_than_a_cost_of_zero() {
    let without: String = LOG.lines().filter(|l| !l.contains("claude code call task")).map(|l| format!("{l}\n")).collect();
    assert!(!log::parse(&without).readings.contains_key("list cost (USD)"));
}

/// Write a run folder and return its path.
fn folder(root: &std::path::Path, id: &str, question: &str) -> String {
    let dir = root.join(id);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("synthesis.yaml"), REVIEW.replace("aaaa1111", id)).unwrap();
    std::fs::write(dir.join("plain.log"), LOG.replace("aaaa1111", id).replace("shared memory in teams", question)).unwrap();
    dir.to_str().unwrap().to_owned()
}

fn cli(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_score")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned())
}

#[test]
fn the_command_refuses_copies_and_mixed_questions() {
    let root = tempfile::tempdir().unwrap();
    let a = folder(root.path(), "aaaa0001", "q one");
    let b = folder(root.path(), "aaaa0002", "q one");
    let c = folder(root.path(), "aaaa0003", "q two");

    let (ok, text) = cli(&[&a, "--vs", &b]);
    assert!(ok && text.contains("CANNOT SAY"), "{text}");
    let (ok, text) = cli(&[&a, &a, "--vs", &b]);
    assert!(!ok && text.contains("appears twice"), "{text}");
    let (ok, text) = cli(&[&a, "--vs", &c]);
    assert!(!ok && text.contains("different questions"), "{text}");
}

#[test]
fn a_log_from_another_run_does_not_lend_its_cost() {
    let root = tempfile::tempdir().unwrap();
    let a = folder(root.path(), "aaaa0001", "q one");
    assert!(cli(&[&a]).1.contains("list cost"));
    std::fs::write(root.path().join("aaaa0001/plain.log"), LOG).unwrap();
    let (_, text) = cli(&[&a]);
    assert!(text.contains("belongs to another run") && !text.contains("list cost"), "{text}");
}
