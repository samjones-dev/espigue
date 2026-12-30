//! `score RUN...` prints the counts. `score A... --vs B... --decide MEASURE`
//! compares two groups of runs on a measure named in advance.

use score::compare::{Outcome, decide, mean};
use score::review::Review;
use score::{BESIDE, MEASURES, Readings, log, store};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: score RUN... [--vs RUN... [--decide MEASURE]...]
RUN is a synthesis.yaml file, or a run folder that holds one next to its plain.log or run.log.
MEASURE is a name from the first column. Choose one or two before you make the runs.";

struct Run {
    name: String,
    yaml: String,
    review: Review,
    question: Option<String>,
    resumed: Option<bool>,
    degraded: Option<bool>,
    readings: Readings,
}

fn load(arg: &str) -> Result<Run, String> {
    let given = Path::new(arg);
    let file = if given.is_dir() { given.join("synthesis.yaml") } else { given.to_path_buf() };
    let read = |p: &PathBuf| std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned());
    let yaml = read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let review = Review::parse(&yaml).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut readings = review.readings();
    if review.gaps.is_empty() {
        eprintln!("note: {} has no gaps, its last list. The claims were counted, but the file may be cut short.", file.display());
    }

    let (mut question, mut resumed, mut degraded) = (None, None, None);
    let log_file = ["plain.log", "run.log"].map(|n| file.with_file_name(n)).into_iter().find(|p| p.is_file());
    if let Some(path) = log_file.filter(|_| file.ends_with("synthesis.yaml")) {
        let log = log::parse(&read(&path).map_err(|e| format!("{}: {e}", path.display()))?);
        if let Some(reason) = log.mismatch(&review.study_id, &review.generated_at) {
            eprintln!("note: {} is ignored, because it {reason}", path.display());
        } else {
            log.add_revision(&mut readings);
            (question, resumed, degraded) = (log.question, Some(log.resumed), log.degraded);
            readings.extend(log.readings);
        }
    }

    if file.ends_with("synthesis.yaml") {
        let folder = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let databases: Vec<PathBuf> = std::fs::read_dir(folder)
            .map_err(|e| format!("{}: {e}", folder.display()))?
            .filter_map(|f| f.ok().map(|f| f.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "db"))
            .collect();
        match databases.as_slice() {
            [] => {}
            [db] => match store::full_text_papers(db, &review.study_id) {
                Ok(full_text) => readings.extend(review.split_by_text(&full_text)),
                Err(reason) => eprintln!("note: {} is ignored: {reason}", db.display()),
            },
            _ => eprintln!("note: {} holds more than one database, so none was read", folder.display()),
        }
    }

    let stem = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let folder = file.parent().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned());
    let name = match stem.strip_suffix(".synthesis.yaml") {
        Some(name) => name.to_owned(),
        None => folder.unwrap_or(stem),
    };
    Ok(Run { name, yaml, review, question, resumed, degraded, readings })
}

fn table(runs: &[Run]) {
    println!("| measure |{}", runs.iter().map(|r| format!(" {} |", r.name)).collect::<String>());
    println!("| --- |{}", " ---: |".repeat(runs.len()));
    let yes_no = |label: &str, get: fn(&Run) -> Option<bool>| {
        let cell = |r| get(r).map_or(" ? |", |yes| if yes { " yes |" } else { " no |" });
        println!("| {label} |{}", runs.iter().map(cell).collect::<String>());
    };
    yes_no("degraded", |r| r.degraded);
    yes_no("resumed", |r| r.resumed);
    for m in MEASURES {
        if runs.iter().all(|r| !r.readings.contains_key(m)) {
            continue;
        }
        let cells: String =
            runs.iter().map(|r| r.readings.get(m).map_or(" ? |".into(), |v| format!(" {} |", show(v.value)))).collect();
        println!("| {m} |{cells}");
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

fn values(measure: &str, runs: &[Readings]) -> Vec<f64> {
    runs.iter().filter_map(|r| r.get(measure)).map(|r| r.value).collect()
}

fn description(a: &[Readings], b: &[Readings]) {
    println!("| measure | A mean (range) | B mean (range) |");
    println!("| --- | ---: | ---: |");
    for m in MEASURES {
        let (a, b) = (values(m, a), values(m, b));
        if !(a.is_empty() && b.is_empty()) {
            println!("| {m} | {} | {} |", group(&a), group(&b));
        }
    }
}

fn decision(measure: &str, a: &[Readings], b: &[Readings], named: usize) {
    let d = decide(measure, a, b, named);
    let change = d.change.map_or("?".into(), |c| format!("{}{}", if c > 0.0 { "+" } else { "" }, show(c)));
    let needs = d.needs.map_or("?".into(), show);
    let text = match d.outcome {
        Outcome::Rose => format!("rose by more than the noise ({change}, needed {needs})."),
        Outcome::Fell => format!("fell by more than the noise ({change}, needed {needs})."),
        Outcome::InsideNoise => {
            format!("cannot tell. It moved {change}, and only {needs} or more would count with these runs.")
        }
        Outcome::Missing => "cannot tell. At least one run lacks this number.".into(),
        Outcome::NoRepeat => format!("cannot tell. It moved {change}, but no group has a repeat run."),
    };
    println!("\n{measure}: {text}");
    let beside: Vec<String> = BESIDE
        .iter()
        .map(|m| {
            let (a, b) = (mean(&values(m, a)), mean(&values(m, b)));
            if a == b {
                return format!("{m} stayed at {}", show(a));
            }
            format!("{m} {} from {} to {}", if b > a { "rose" } else { "fell" }, show(a), show(b))
        })
        .collect();
    println!("Read it with: {}.", beside.join("; "));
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
    let runs = || a.iter().chain(b);
    let names = |wanted: fn(&Run) -> bool| runs().filter(|r| wanted(r)).map(|r| r.name.as_str()).collect::<Vec<_>>().join(", ");
    let degraded = names(|r| r.degraded == Some(true));
    if !degraded.is_empty() {
        out.push(format!("Degraded runs: {degraded}. A stage or a source failed there."));
    }
    let unknown = names(|r| r.degraded.is_none());
    if !unknown.is_empty() {
        out.push(format!("No usable log, so it is not known whether these runs were degraded: {unknown}."));
    }
    let resumed = runs().filter(|r| r.resumed == Some(true)).count();
    if resumed > 0 && resumed < runs().count() {
        out.push("Some runs were resumed, and their logs cover only the later stages. Do not compare cost.".into());
    }
    let ids: BTreeSet<_> = runs().map(|r| &r.review.study_id).collect();
    if ids.len() < runs().count() {
        out.push("Some runs grew from one saved run, so the spread leaves out the noise of its earlier stages.".into());
    }
    if ids.len() > 1 && runs().any(|r| r.question.is_none()) {
        out.push("The question is not recorded for every run. Check that both groups answer the same one.".into());
    }
    if a.len() != b.len() {
        out.push(format!("The groups differ in size: {} and {} runs. The test is less safe that way.", a.len(), b.len()));
    }
    out
}

struct Args {
    a: Vec<String>,
    b: Vec<String>,
    decide: Vec<String>,
}

fn parse_args(args: impl Iterator<Item = String>) -> Option<Args> {
    let mut out = Args { a: vec![], b: vec![], decide: vec![] };
    let (mut in_b, mut args) = (false, args);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--vs" if !in_b => in_b = true,
            "--decide" => out.decide.push(args.next()?),
            flag if flag.starts_with('-') => return None,
            _ if in_b => out.b.push(arg),
            _ => out.a.push(arg),
        }
    }
    let valid = !out.a.is_empty() && in_b != out.b.is_empty() && (in_b || out.decide.is_empty());
    valid.then_some(out)
}

fn run(args: Args) -> Result<(), String> {
    if let Some(unknown) = args.decide.iter().find(|d| !MEASURES.contains(&d.as_str())) {
        return Err(format!("'{unknown}' is not a measure. Choose from: {}.", MEASURES.join(", ")));
    }
    if args.decide.len() > 2 {
        return Err("Name one or two measures. With more, chance alone will move one of them.".into());
    }
    let load_all = |args: &[String]| args.iter().map(|a| load(a)).collect::<Result<Vec<_>, _>>();
    let (a, b) = (load_all(&args.a)?, load_all(&args.b)?);
    if b.is_empty() {
        table(&a);
        return Ok(());
    }

    // A copy of a run looks like a repeat with no noise.
    let mut seen = BTreeSet::new();
    if let Some(twin) = a.iter().chain(&b).find(|r| !seen.insert(&r.yaml)) {
        return Err(format!("{} appears twice. A copy is not a repeat run.", twin.name));
    }
    let questions: BTreeSet<_> = a.iter().chain(&b).filter_map(|r| r.question.as_deref()).collect();
    if questions.len() > 1 {
        return Err("The runs answer different questions, so a difference says nothing about the change.".into());
    }

    let readings = |runs: &[Run]| runs.iter().map(|r| r.readings.clone()).collect::<Vec<_>>();
    let (in_a, in_b) = (readings(&a), readings(&b));
    println!("A: {} runs. B: {} runs. This table describes. It tests nothing.\n", a.len(), b.len());
    description(&in_a, &in_b);
    for measure in &args.decide {
        decision(measure, &in_a, &in_b, args.decide.len());
    }
    if args.decide.is_empty() {
        println!("\nNo measure was named with --decide, so nothing was tested.");
    }
    println!();
    for w in warnings(&a, &b) {
        println!("- {w}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let result = parse_args(std::env::args().skip(1)).ok_or_else(|| USAGE.to_owned()).and_then(run);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
