//! `score RUN...` prints the free checks. `score A... --vs B...` compares two
//! groups of runs.

use score::compare::{Row, Verdict, compare, mean, summary};
use score::review::Review;
use score::{Family, MEASURES, Readings, log};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: score RUN... [--vs RUN...]
RUN is a synthesis.yaml file, or a run folder that holds one next to its plain.log or run.log.";

struct Run {
    name: String,
    review: Review,
    question: Option<String>,
    readings: Readings,
}

fn load(arg: &str) -> Result<Run, String> {
    let given = Path::new(arg);
    let file = if given.is_dir() { given.join("synthesis.yaml") } else { given.to_path_buf() };
    let read = |p: &PathBuf| std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned());
    let yaml = read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let review = Review::parse(&yaml).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut readings = review.readings();

    let mut question = None;
    let log_file = ["plain.log", "run.log"].map(|n| file.with_file_name(n)).into_iter().find(|p| p.is_file());
    if let Some(path) = log_file.filter(|_| file.ends_with("synthesis.yaml")) {
        let log = log::parse(&read(&path).map_err(|e| format!("{}: {e}", path.display()))?);
        // study_id ends in the first part of the run id. A log left behind by
        // another run must not lend this review its cost.
        let short = log.run_id.as_deref().and_then(|id| id.split('-').next()).unwrap_or("");
        if !short.is_empty() && review.study_id.ends_with(short) {
            question = log.question;
            readings.extend(log.readings);
        } else {
            eprintln!("note: {} belongs to another run, so it is ignored", path.display());
        }
    }

    let stem = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let folder = file.parent().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned());
    let name = match stem.strip_suffix(".synthesis.yaml") {
        Some(name) => name.to_owned(),
        None => folder.unwrap_or(stem),
    };
    Ok(Run { name, review, question, readings })
}

fn table(runs: &[Run]) {
    println!("| measure |{}", runs.iter().map(|r| format!(" {} |", r.name)).collect::<String>());
    println!("| --- |{}", " ---: |".repeat(runs.len()));
    for m in MEASURES {
        if runs.iter().all(|r| !r.readings.contains_key(m.name)) {
            continue;
        }
        let cells: String =
            runs.iter().map(|r| r.readings.get(m.name).map_or(" ? |".into(), |v| format!(" {} |", show(v.value)))).collect();
        println!("| {} |{cells}", m.name);
    }
}

fn show(x: f64) -> String {
    if x.fract().abs() < 1e-9 { format!("{x:.0}") } else if x.abs() < 10.0 { format!("{x:.2}") } else { format!("{x:.1}") }
}

fn group(xs: &[f64]) -> String {
    if xs.is_empty() {
        return "?".into();
    }
    let low = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let high = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    format!("{} ({} to {})", show(mean(xs)), show(low), show(high))
}

fn comparison(rows: &[Row]) {
    println!("| measure | A mean (range) | B mean (range) | change | needs | reading |");
    println!("| --- | ---: | ---: | ---: | ---: | --- |");
    for r in rows.iter().filter(|r| !(r.a.is_empty() && r.b.is_empty())) {
        let change = if r.a.is_empty() || r.b.is_empty() { "?".into() } else { show(mean(&r.b) - mean(&r.a)) };
        let reading = match r.verdict {
            Verdict::Better => "better".into(),
            Verdict::Worse => "worse".into(),
            Verdict::Changed => "changed".into(),
            Verdict::Noise => "inside the noise".into(),
            Verdict::Unknown => "cannot compare".into(),
            Verdict::Suspect => format!("not proven: {} fell", r.measure.guard.unwrap_or("its guard")),
        };
        let needs = r.needs.map_or("?".into(), show);
        println!("| {} | {} | {} | {change} | {needs} | {reading} |", r.measure.name, group(&r.a), group(&r.b));
    }
}

/// Reasons to doubt a comparison that the numbers cannot show.
fn warnings(a: &[Run], b: &[Run]) -> Vec<String> {
    let mut out = Vec::new();
    let mut settings_changed = Vec::new();
    type Setting = fn(&Run) -> &str;
    let settings: [(&str, Setting); 3] = [
        ("model", |r| &r.review.model),
        ("prompt version", |r| &r.review.prompt_version),
        ("code version", |r| &r.review.code_version),
    ];
    for (name, get) in settings {
        let (in_a, in_b): (BTreeSet<_>, BTreeSet<_>) = (a.iter().map(get).collect(), b.iter().map(get).collect());
        if in_a.len() > 1 || in_b.len() > 1 {
            out.push(format!("One group mixes more than one {name}, so its spread is not pure noise."));
        }
        if in_a != in_b {
            settings_changed.push(name);
        }
        if in_a.iter().chain(&in_b).any(|v| v.is_empty() || *v == "unknown") {
            out.push(format!("The {name} is not recorded for every run. Check it by hand."));
        }
    }
    if settings_changed.len() > 1 {
        out.push(format!("More than one thing changed: {}. The cause is not known.", settings_changed.join(", ")));
    }
    if a.iter().chain(b).any(|r| r.question.is_none()) {
        out.push("The question is not recorded for every run. Check that both groups answer the same one.".into());
    }
    if a.len().min(b.len()) < 3 {
        out.push("A group has fewer than 3 runs. Only a very large change can pass.".into());
    }
    out
}

fn run(args: &[String]) -> Result<(), String> {
    let split = args.iter().position(|a| a == "--vs");
    let (left, right) = args.split_at(split.unwrap_or(args.len()));
    let right = right.get(1..).unwrap_or(&[]);
    if left.is_empty() || (split.is_some() && right.is_empty()) || args.iter().any(|a| a != "--vs" && a.starts_with('-')) {
        return Err(USAGE.into());
    }
    let load_all = |args: &[String]| args.iter().map(|a| load(a)).collect::<Result<Vec<_>, _>>();
    let (a, b) = (load_all(left)?, load_all(right)?);
    if split.is_none() {
        table(&a);
        return Ok(());
    }

    // A copy of a run looks like a repeat with no noise.
    let mut seen = BTreeSet::new();
    if let Some(twin) = a.iter().chain(&b).find(|r| !seen.insert(&r.review.study_id)) {
        return Err(format!("{} appears twice ({}). A copy is not a repeat run.", twin.name, twin.review.study_id));
    }
    let questions: BTreeSet<_> = a.iter().chain(&b).filter_map(|r| r.question.as_deref()).collect();
    if questions.len() > 1 {
        return Err("The runs answer different questions, so a difference says nothing about the change.".into());
    }

    let readings = |runs: &[Run]| runs.iter().map(|r| r.readings.clone()).collect::<Vec<_>>();
    let rows = compare(&readings(&a), &readings(&b));
    println!("A: {} runs. B: {} runs. `needs` is the smallest change that counts.\n", a.len(), b.len());
    comparison(&rows);
    println!("\n{}", summary(&rows));
    for w in warnings(&a, &b) {
        println!("- {w}");
    }
    if rows.iter().all(|r| r.measure.family != Family::Cost || r.verdict == Verdict::Unknown) {
        println!("- Cost was not compared: a run has no matching log, or there is no repeat.");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
