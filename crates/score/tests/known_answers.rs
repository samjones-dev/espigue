//! Constructed reviews and groups whose right answer is known in advance.

use rand::{Rng, SeedableRng, rngs::StdRng};
use score::compare::{Outcome, decide};
use score::review::Review;
use score::{Reading, Readings, log};
use std::process::Command;

const REVIEW: &str = r#"
study_id: espigue-aaaa1111
generated_at: 2026-01-01T10:29:59.5Z
claims:
- text: Shared memory reduces coordination overhead by 40% in planning tasks.
  sources: [paper:one, paper:two]
  quotes:
  - {source: paper:one, status: verified, text: "shared memory cut coordination overhead by 40% on planning"}
- text: Poisoned records persist across sessions and reach 12% of later answers.
  sources: [paper:three]
  quotes:
  - {source: paper:three, status: verified, text: "We thank the reviewers for their helpful remarks"}
  - {source: paper:three, status: absent, text: "poisoned records persist across sessions, reaching 12%"}
  - {source: paper:nine, status: verified, text: "poisoned records persist across sessions, reaching 12%"}
- text: Validators stop conflicting writes.
  sources: [paper:one]
narrative: "Shared memory helps (Li et al., 2025; Yang et al., 2026)."
narrative_statements:
- {text: "Shared memory helps (Li et al., 2025; Yang et al., 2026).", claim_refs: [C1]}
gaps: [{description: g}]
"#;

fn value(r: &Readings, name: &str) -> f64 {
    r[name].value
}

fn score(yaml: &str) -> Readings {
    Review::parse(yaml).unwrap().readings()
}

#[test]
fn a_known_review_gets_the_known_counts() {
    let r = score(REVIEW);
    for (name, want) in [
        ("claims", 3.0),
        ("claim-paper pairs", 4.0),
        ("cited papers", 3.0),
        ("verified quotes", 3.0),
        // The thanks to reviewers, and the quote from a paper not cited.
        ("off-topic quotes", 2.0),
        ("claims with on-topic quote %", 100.0 / 3.0),
        ("pairs with verified quote %", 50.0),
    ] {
        assert!((value(&r, name) - want).abs() < 0.01, "{name}: {}", value(&r, name));
    }
}

fn runs(name: &'static str, values: &[f64]) -> Vec<Readings> {
    values.iter().map(|v| Readings::from([(name, Reading { value: *v, step: 1.0 })])).collect()
}

fn outcome(a: &[f64], b: &[f64], named: usize) -> Outcome {
    decide("claims", &runs("claims", a), &runs("claims", b), named).outcome
}

#[test]
fn a_large_steady_change_counts_in_both_directions() {
    let (low, high) = ([40.0, 42.0, 44.0], [80.0, 82.0, 81.0]);
    assert_eq!(outcome(&low, &high, 1), Outcome::Rose);
    assert_eq!(outcome(&high, &low, 1), Outcome::Fell);
}

#[test]
fn a_change_inside_the_spread_does_not_count() {
    assert_eq!(outcome(&[40.0, 60.0, 50.0], &[55.0, 75.0, 65.0], 1), Outcome::InsideNoise);
}

#[test]
fn equal_repeats_do_not_make_a_change_of_one_item_count() {
    assert_eq!(outcome(&[0.0; 3], &[1.0; 3], 1), Outcome::InsideNoise);
}

#[test]
fn one_run_against_one_run_gets_no_answer() {
    assert_eq!(outcome(&[40.0], &[90.0], 1), Outcome::NoRepeat);
}

#[test]
fn a_number_missing_from_one_run_gets_no_answer() {
    let mut b = runs("claims", &[80.0, 81.0, 82.0]);
    b[1].clear();
    assert_eq!(decide("claims", &runs("claims", &[40.0, 41.0, 42.0]), &b, 1).outcome, Outcome::Missing);
}

/// Both groups come from the same source, so every finding is false. The
/// promise is at most 1 comparison in 20, with one measure or with two.
#[test]
fn groups_from_one_source_rarely_look_different() {
    let mut rng = StdRng::seed_from_u64(16);
    let mut group = || -> [f64; 3] { std::array::from_fn(|_| (0..12).map(|_| rng.gen_range(-5.0..5.0)).sum()) };
    for named in [1, 2] {
        let false_alarms = (0..2000)
            .filter(|_| (0..named).any(|_| outcome(&group(), &group(), named) != Outcome::InsideNoise))
            .count();
        assert!((60..=130).contains(&false_alarms), "{named} named: {false_alarms} false alarms in 2000");
    }
}

const LOG: &str = r#"2026-01-01T10:00:00Z  INFO espigue::pipeline: synthesize: starting three-lane fusion + TTD run run_id=aaaa1111-22 question_preview=shared memory in teams top_k=10 profile=V3
2026-01-01T10:01:00Z  INFO ttd_perf: ttd_perf: claude code call task="a b" model="m" input_tokens=1500 output_tokens=500 list_cost_usd=0.25 duration_ms=10 stop_reason="end_turn"
2026-01-01T10:02:00Z  WARN espigue::claude_code: Claude Code call failed; retrying task="a" attempt=1 error="x"
2026-01-01T10:03:00Z  WARN espigue::openrouter::retry: OpenRouter request failed (transport); retrying attempt=1
2026-01-01T10:04:00Z  INFO ttd_perf: ttd_perf: fusion S2 lane n_hits=0 degraded=true duration_ms=5
2026-01-01T10:05:00Z  INFO ttd_perf: ttd_perf: fusion arxiv lane (search + fetch + embed + persist) n_hits=9 degraded=false duration_ms=5
2026-01-01T10:30:00Z  INFO espigue::pipeline: synthesize: completed run_id=aaaa1111-22 bib_count=9 degraded=false duration_ms=5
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
    assert!(ok && text.contains("nothing was tested"), "{text}");
    let (ok, text) = cli(&[&a, &a, "--vs", &b]);
    assert!(!ok && text.contains("appears twice"), "{text}");
    let (ok, text) = cli(&[&a, "--vs", &c]);
    assert!(!ok && text.contains("different questions"), "{text}");
}

/// Repeat runs of the later stages grow from one saved run and share its id.
#[test]
fn runs_resumed_from_one_saved_run_are_repeats_not_copies() {
    let root = tempfile::tempdir().unwrap();
    let dirs: Vec<String> = ["one", "two"].into_iter().zip(["29:59", "28:00"]).map(|(name, time)| {
        let dir = root.path().join(name);
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("synthesis.yaml"), REVIEW.replace("29:59", time)).unwrap();
        let resumed = LOG.replace("synthesize: starting three-lane fusion + TTD run", "resume: run restored");
        std::fs::write(dir.join("run.log"), resumed).unwrap();
        dir.to_str().unwrap().to_owned()
    }).collect();
    let (ok, text) = cli(&[&dirs[0], "--vs", &dirs[1]]);
    assert!(ok && text.contains("| list cost (USD) | 0.25"), "{text}");
    assert!(text.contains("grew from one saved run") && !text.contains("question is not recorded"), "{text}");
    assert!(cli(&[&dirs[0]]).1.contains("| resumed | yes |"));

    let full = folder(root.path(), "aaaa0001", "q one");
    assert!(cli(&[&dirs[0], "--vs", &full]).1.contains("Do not compare cost"));
}

#[test]
fn a_log_that_is_not_this_run_does_not_lend_its_cost() {
    let root = tempfile::tempdir().unwrap();
    let a = folder(root.path(), "aaaa0001", "q one");
    assert!(cli(&[&a]).1.contains("list cost"));
    let own = LOG.replace("aaaa1111", "aaaa0001");
    let (cut, _) = own.split_once("2026-01-01T10:30").unwrap();
    for (log, reason) in [
        (LOG.to_owned(), "belongs to another run"),
        (own.replace("2026-01-01", "2026-01-02"), "belongs to another run"),
        (cut.to_owned(), "does not reach the end"),
        (format!("{own}{own}"), "holds 2 run starts"),
    ] {
        std::fs::write(root.path().join("aaaa0001/plain.log"), log).unwrap();
        let (_, text) = cli(&[&a]);
        assert!(text.contains(reason) && !text.contains("list cost"), "{reason}: {text}");
    }
}

#[test]
fn a_degraded_run_is_named() {
    let root = tempfile::tempdir().unwrap();
    let a = folder(root.path(), "aaaa0001", "q one");
    let b = folder(root.path(), "aaaa0002", "q one");
    assert!(cli(&[&b]).1.contains("| degraded | no |"));
    let bad = LOG.replace("aaaa1111", "aaaa0001").replace("degraded=false duration_ms=5\nThe review", "degraded=true duration_ms=5\nThe review");
    std::fs::write(root.path().join("aaaa0001/plain.log"), bad.replace("shared memory in teams", "q one")).unwrap();
    assert!(cli(&[&a]).1.contains("| degraded | yes |"));
    assert!(cli(&[&a, "--vs", &b]).1.contains("Degraded runs: aaaa0001."));
}

#[test]
fn a_file_without_its_last_list_is_pointed_out() {
    let root = tempfile::tempdir().unwrap();
    let a = folder(root.path(), "aaaa0001", "q one");
    assert!(!cli(&[&a]).1.contains("cut short"));
    let cut = REVIEW.replace("aaaa1111", "aaaa0001").replace("gaps: [{description: g}]\n", "");
    std::fs::write(root.path().join("aaaa0001/synthesis.yaml"), cut).unwrap();
    assert!(cli(&[&a]).1.contains("cut short"));
}

#[test]
fn a_file_that_cannot_be_counted_is_refused() {
    let quote = "status: verified";
    let cut = REVIEW.split_once("narrative_statements").unwrap().0;
    for (what, yaml) in [
        ("quotes renamed", REVIEW.replace("  quotes:", "  evidence:")),
        ("status missing", REVIEW.replace("status: verified, ", "")),
        ("status renamed", REVIEW.replace(quote, "state: verified")),
        ("status unknown", REVIEW.replace(quote, "status: verified-normalized")),
        ("status in capitals", REVIEW.replace(quote, "status: Verified")),
        ("never checked", REVIEW.replace(quote, "status: unverified").replace("status: absent", "status: unverified")),
        ("sources missing", REVIEW.replace("  sources: [paper:three]\n", "")),
        ("cut late", cut.to_owned()),
        ("cut early", REVIEW[..REVIEW.find("Validators").unwrap()].to_owned()),
        ("no claims", format!("{}claims: []\n{}", REVIEW.split_once("claims:").unwrap().0, &REVIEW[REVIEW.find("narrative:").unwrap()..])),
        ("empty", String::new()),
    ] {
        assert_ne!(yaml, REVIEW, "{what}");
        assert!(Review::parse(&yaml).is_err(), "{what} was counted");
    }
    let lost_all = REVIEW.replace("  quotes:", "  evidence:");
    assert!(Review::parse(&lost_all).err().unwrap().contains("count it as a failure"));
}

/// Three runs of the known review, each altered in the same way.
fn altered(root: &std::path::Path, tag: &str, from: &str, to: &str) -> Vec<String> {
    assert!(REVIEW.contains(from), "the alteration must hit");
    (1..=3)
        .map(|i| {
            let dir = root.join(format!("{tag}{i}"));
            std::fs::create_dir(&dir).unwrap();
            let yaml = REVIEW.replace("aaaa1111", &format!("{tag}{i}")).replace(from, to);
            std::fs::write(dir.join("synthesis.yaml"), yaml).unwrap();
            dir.to_str().unwrap().to_owned()
        })
        .collect()
}

fn compared(a: &[String], b: &[String], decide: &str) -> String {
    let mut args: Vec<&str> = a.iter().map(String::as_str).collect();
    args.push("--vs");
    args.extend(b.iter().map(String::as_str));
    args.extend(["--decide", decide]);
    let (ok, text) = cli(&args);
    assert!(ok, "{text}");
    // The tool never judges the review as a whole.
    for word in ["BETTER", "WORSE", "better", "worse", "NO REAL", "no difference", "No difference"] {
        assert!(!text.contains(word), "{word} in: {text}");
    }
    text
}

const UNQUOTED_CLAIM: &str = "- text: Validators stop conflicting writes.\n  sources: [paper:one]\n";

#[test]
fn deleting_an_unquoted_claim_shows_the_falling_count() {
    let root = tempfile::tempdir().unwrap();
    let a = altered(root.path(), "aaaa000", UNQUOTED_CLAIM, UNQUOTED_CLAIM);
    let b = altered(root.path(), "bbbb000", UNQUOTED_CLAIM, "");
    let text = compared(&a, &b, "pairs with verified quote %");
    assert!(text.contains("claims fell from 3 to 2; claim-paper pairs fell from 4 to 3"), "{text}");
}

#[test]
fn random_quotes_show_the_rising_off_topic_count() {
    let root = tempfile::tempdir().unwrap();
    let a = altered(root.path(), "aaaa000", UNQUOTED_CLAIM, UNQUOTED_CLAIM);
    let random = "\n  quotes:\n  - {source: paper:one, status: verified, text: We ran every trial twice}\n";
    let b = altered(root.path(), "bbbb000", UNQUOTED_CLAIM, &format!("{}{random}", UNQUOTED_CLAIM.trim_end()));
    let text = compared(&a, &b, "pairs with verified quote %");
    assert!(text.contains("claims stayed at 3;") && text.contains("off-topic quotes rose from 2 to 3"), "{text}");
}

#[test]
fn a_result_inside_the_noise_reads_as_cannot_tell() {
    let root = tempfile::tempdir().unwrap();
    let a = altered(root.path(), "aaaa000", "study_id", "study_id");
    let b = altered(root.path(), "bbbb000", "study_id", "study_id");
    let text = compared(&a, &b, "verified quotes");
    assert!(text.contains("verified quotes: cannot tell."), "{text}");
    assert!(!text.contains("differ in size"), "{text}");
    assert!(compared(&a, &b[..2], "verified quotes").contains("The groups differ in size: 3 and 2 runs"));
}

#[test]
fn at_most_two_known_measures_can_decide() {
    let root = tempfile::tempdir().unwrap();
    let a = altered(root.path(), "aaaa000", "study_id", "study_id");
    let ask = |names: &[&str]| {
        let mut args = vec![a[0].as_str(), "--vs", &a[1]];
        names.iter().for_each(|n| args.extend(["--decide", n]));
        cli(&args)
    };
    assert!(ask(&["claims", "minutes"]).0);
    assert!(ask(&["claims", "minutes", "failed calls"]).1.contains("one or two"));
    assert!(ask(&["quality"]).1.contains("not a measure"));
}

/// The known review ends with 3 verified quotes and 2 verified pairs.
#[test]
fn the_revision_is_measured_within_one_run() {
    let root = tempfile::tempdir().unwrap();
    let dir = folder(root.path(), "aaaa0001", "q one");
    let own = LOG.replace("aaaa1111", "aaaa0001");
    let scored = |lines: &str| {
        let end = "2026-01-01T10:30:00Z";
        std::fs::write(format!("{dir}/plain.log"), own.replace(end, &format!("{lines}{end}"))).unwrap();
        cli(&[&dir]).1
    };
    let check = |n| format!("2026-01-01T10:20:00Z  INFO ttd_perf: ttd_perf: synthesis quote verification (WR-03 closed) n_quotes=9 n_verified={n} n_absent=0\n");
    let gate = "2026-01-01T10:21:00Z DEBUG x: post_process_synthesis: step 6 — coverage gate n_missing=5 panel_size=19\n";
    let step = |name, quotes, pairs| format!("2026-01-01T10:20:00Z  INFO ttd_perf: ttd_perf: stage-2 evidence count step=\"{name}\" claims=3 pairs=9 pairs_quoted=9 pairs_verified={pairs} quotes=9 quotes_verified={quotes} gaps=0\n");

    // The merge can check its quotes twice. The last check before the gate counts.
    let old = scored(&[check(5), check(6), gate.to_owned(), check(3)].concat());
    assert!(old.contains("| verified quotes before revision | 6 |"), "{old}");
    assert!(old.contains("| quotes kept in revision % | 50 |"), "{old}");
    assert!(!old.contains("pairs kept"), "{old}");

    let new = scored(&[step("after_gap_resolve", 0, 0), step("before_revision", 6, 4), step("after_revision", 3, 2)].concat());
    assert!(new.contains("| quotes kept in revision % | 50 |"), "{new}");
    assert!(new.contains("| verified pairs before revision | 4 |"), "{new}");
    assert!(new.contains("| pairs kept in revision % | 50 |"), "{new}");

    // Two checks and no gate line: the log cannot say which came first.
    assert!(!scored(&[check(6), check(3)].concat()).contains("kept in revision"));
}

/// Paper one is held in full. Paper two has only an abstract. Paper three is
/// labelled as indexed, but what is stored is its abstract and an error page.
#[test]
fn papers_and_pairs_are_split_by_the_text_that_is_stored() {
    let root = tempfile::tempdir().unwrap();
    let dir = folder(root.path(), "aaaa0001", "q one");
    assert!(!cli(&[&dir]).1.contains("abstract only"), "no database, no split");

    let write = |name: &str, run: &str| {
        let options = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(format!("{dir}/{name}"))
            .create_if_missing(true);
        let body = "x".repeat(3000);
        let sql = format!(
            "CREATE TABLE synthesis_runs (run_id TEXT);
             CREATE TABLE papers (paper_id TEXT, fulltext_status TEXT);
             CREATE TABLE lit_chunks (source_id TEXT, section TEXT, content TEXT, content_preview TEXT);
             INSERT INTO synthesis_runs VALUES ('{run}');
             INSERT INTO papers VALUES ('paper:one', 'none'), ('paper:three', 'indexed');
             INSERT INTO lit_chunks VALUES
               ('paper:one', 'Abstract', 'a', 'a'), ('paper:one', 'Method', '{body}', 'x'), ('paper:one', NULL, '{body}', 'x'),
               ('paper:two', 'Abstract', '{body}{body}', 'x'),
               ('paper:three', 'Abstract', 'a', 'a'), ('paper:three', 'Front', 'No content available', 'x');"
        );
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let pool = sqlx::SqlitePool::connect_with(options).await.unwrap();
            sqlx::raw_sql(&sql).execute(&pool).await.unwrap();
            pool.close().await;
        });
    };
    write("run.db", "aaaa0001-22");
    let (_, text) = cli(&[&dir]);
    for line in [
        "| cited papers | 3 |",
        "| cited papers, abstract only | 2 |",
        "| cited papers, full text | 1 |",
        // Paper three has a verified quote, though an off-topic one.
        "| abstract-only pairs, verified quote | 1 |",
        "| abstract-only pairs, no verified quote | 1 |",
        "| full-text pairs, verified quote | 1 |",
        "| full-text pairs, no verified quote | 1 |",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }

    std::fs::remove_file(format!("{dir}/run.db")).unwrap();
    write("run.db", "bbbb0002-22");
    let (_, text) = cli(&[&dir]);
    assert!(text.contains("does not hold this run") && !text.contains("abstract only"), "{text}");
}
