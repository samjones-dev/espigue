//! Compares the finished prose with the papers it cites, and corrects it (#53).
//!
//! Every other check runs before the prose is written. In 270 cited sentences that
//! blind readers compared with the papers, about 1 in 9 said something the papers
//! do not, and as many again cited a paper that does not show the point. Half of
//! the wrong ones only repeated a finding that was wrong itself, so the check reads
//! the papers and not only the findings.
//!
//! One model call for each section. The model gives a verdict on each cited paper
//! and each sentence. The code then takes out the papers that do not show the
//! point, puts in the corrected sentence, or takes the sentence out. One last call
//! reads the whole text for sentences that no longer fit the corrections. A reply
//! that cannot be used leaves the text as it was, and is counted.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use base::error::AlzinaError;
use base::identity::AgentId;
use futures::future::join_all;
use serde::{Deserialize, Serialize};

use crate::adapter::ExpertResponse;
use crate::executor::AgentExecutor;
use crate::ttd::artifact::{Claim, SynthesisArtifact};
use crate::ttd::citations::{
    claim_papers, figures, is_internal, marker_ids, parse_claim_marker, pick, source_terms, tokens,
};
use crate::ttd::engine::{split_sentences, strip_list_mark};
use crate::ttd::prompts::lit_review::render_claim_with_papers;
use crate::ttd::prompts::prose_check::{render_prose_check, render_prose_follow_up};

impl ProseCheck {
    /// Why sentences that cite finding `n` were corrected.
    pub fn corrections_to(&self, n: usize) -> Vec<&str> {
        let names = |text: &str| {
            let mut found = false;
            map_markers(text, |inside| {
                found |= marker_ids(inside).any(|id| parse_claim_marker(id).is_some_and(|(c, _)| c == n));
                None
            });
            found
        };
        let mut why: Vec<&str> = Vec::new();
        for change in self.changes.iter().filter(|c| c.reworded && c.checked && names(&c.before)) {
            if !change.why.is_empty() && !why.contains(&change.why.as_str()) {
                why.push(&change.why);
            }
        }
        why
    }
}

/// What the check did, for the reader of the review.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProseCheck {
    /// Sentences with a citation, before the check.
    pub cited_sentences: usize,
    /// Sentences whose words were corrected.
    pub corrected: usize,
    /// Sentences taken out, because no paper shows them.
    pub taken_out: usize,
    /// Sentences that kept their words and lost a paper that does not show them.
    pub citations_narrowed: usize,
    /// Sentences changed or taken out because they no longer fit a correction.
    pub adjusted: usize,
    /// Sentences with no usable verdict. They stand as they were written.
    pub not_checked: usize,
    /// Sentences that failed and could not be corrected. They still stand.
    pub doubtful: Vec<String>,
    /// Every sentence that changed, in its words or in the papers it cites.
    pub changes: Vec<ProseChange>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProseChange {
    pub before: String,
    /// Empty when the sentence was taken out.
    pub after: String,
    /// What the paper says instead, in the model's words.
    pub why: String,
    /// False when only papers were taken out of the citation.
    pub reworded: bool,
    /// True when the sentence was compared with its papers. False when it was only
    /// fitted to another correction.
    pub checked: bool,
}

/// Papers longer than this are cut down to the passages that matter.
const WHOLE_PAPER_CHARS: usize = 6000;
const PASSAGE_CHARS: usize = 900;
/// Passages of a long paper shown for each sentence that cites it.
const PASSAGES_PER_SENTENCE: usize = 2;

/// Check `narrative`, which still has its raw `[C9b]` markers, against `papers`.
///
/// Returns the corrected text, what was done, and each part of the check that
/// failed. It never fails as a whole, not even when the account is refused: no
/// later step needs the model, and the text is worth having unchecked.
pub async fn check_prose(
    narrative: &str,
    synthesis: &SynthesisArtifact,
    papers: &[ExpertResponse],
    executor: &Arc<dyn AgentExecutor>,
    agent_id: &str,
    model: &str,
) -> (String, ProseCheck, Vec<String>) {
    let agent_id = AgentId::new(agent_id);
    let claims = &synthesis.claims[..];
    let texts: HashMap<&str, &ExpertResponse> =
        papers.iter().map(|p| (p.expert_id.as_str(), p)).collect();
    let findings: Vec<String> = synthesis
        .claims
        .iter()
        .enumerate()
        .map(|(i, claim)| render_claim_with_papers(i + 1, claim))
        .collect();
    let findings = findings.join("\n");
    let sections: Vec<Vec<Piece>> =
        sections(narrative).iter().map(|s| pieces(s, &synthesis.claims)).collect();

    let replies = join_all(sections.iter().map(|section| {
        let (agent_id, texts, findings) = (&agent_id, &texts, &findings);
        async move {
            let cited = section.iter().filter(|p| p.cited).count();
            if cited == 0 {
                return Some(BTreeMap::new());
            }
            let prompt = render_prose_check(
                &numbered(section, &synthesis.claims),
                findings,
                &evidence(section, &synthesis.claims, texts),
                cited,
            );
            // A reply can skip sentences. One more try then fills the gaps.
            let mut verdicts = BTreeMap::new();
            for _ in 0..2 {
                match executor.execute(agent_id, &prompt, model, "prose_check").await {
                    Ok(reply) => {
                        for (n, verdict) in parse_verdicts(&reply) {
                            verdicts.entry(n).or_insert(verdict);
                        }
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "prose check: call failed");
                        if matches!(e, AlzinaError::AccountRejected(_)) {
                            break;
                        }
                    }
                }
                if (1..=cited).all(|n| verdicts.contains_key(&n)) {
                    break;
                }
            }
            (!verdicts.is_empty()).then_some(verdicts)
        }
    }))
    .await;

    let known = Known {
        claims: &synthesis.claims,
        texts: &texts,
        terms: source_terms(synthesis, &BTreeMap::new()),
    };
    let mut done = ProseCheck::default();
    let mut failed = Vec::new();
    let mut out = Splice::default();
    for (section, verdicts) in sections.iter().zip(replies) {
        if verdicts.is_none() {
            failed.push(format!("the section \"{}\" was not checked against its papers", heading(section)));
        }
        apply(section, &verdicts.unwrap_or_default(), &known, &mut done, &mut out);
    }
    let mut out = out.text;
    if done.changes.iter().any(|c| c.reworded) {
        let prompt = render_prose_follow_up(&all_numbered(&out, claims), &corrections(&done.changes));
        match executor.execute(&agent_id, &prompt, model, "prose_follow_up").await {
            Ok(reply) => out = follow_up(&out, &parse_verdicts(&reply), claims, &mut done),
            Err(e) => {
                tracing::warn!(error = %e, "prose check: last read failed");
                failed.push("the text was not read again after its corrections".to_string());
            }
        }
    }
    (out, done, failed)
}

/// Every sentence with its number, cited or not.
fn all_numbered(text: &str, claims: &[Claim]) -> String {
    let mut out = String::new();
    let mut n = 0;
    for piece in pieces(text, claims) {
        if piece.sentence {
            n += 1;
            out.push_str(&format!("<s n=\"{n}\">{}</s>", piece.text));
        } else {
            out.push_str(&piece.text);
        }
    }
    out.trim().to_string()
}

fn corrections(changes: &[ProseChange]) -> String {
    let blocks: Vec<String> = changes
        .iter()
        .filter(|c| c.reworded)
        .map(|c| {
            let after = if c.after.is_empty() { "(taken out)" } else { &c.after };
            format!("- Before: {}\n  Now: {after}\n  Because: {}", c.before, c.why)
        })
        .collect();
    blocks.join("\n")
}

/// Carry out the last read. It may use only what the sentence or the corrections
/// already say, and it may not touch a corrected sentence.
fn follow_up(
    text: &str,
    verdicts: &BTreeMap<usize, Verdict>,
    claims: &[Claim],
    done: &mut ProseCheck,
) -> String {
    let corrected: Vec<&ProseChange> = done.changes.iter().filter(|c| c.reworded).collect();
    let ours: BTreeSet<&str> = corrected.iter().map(|c| c.after.as_str()).collect();
    let told: String = corrected.iter().map(|c| format!("{} {} ", c.after, c.why)).collect();
    let (known_figures, known_cites) = (figures(&no_markers(&told)), cited_papers(&told, claims));
    let mut adjusted = Vec::new();
    let mut out = Splice::default();
    let mut n = 0;
    for piece in pieces(text, claims) {
        if !piece.sentence {
            out.between(&piece.text);
            continue;
        }
        n += 1;
        let before = piece.text;
        let fix = verdicts.get(&n).and_then(|v| Some((clean(v.fix.as_ref()?, claims), &v.why)));
        let Some((after, why)) = fix.filter(|_| !ours.contains(before.as_str())) else {
            out.sentence(&before);
            continue;
        };
        let (had, has) = (cited_papers(&before, claims), cited_papers(&after, claims));
        let old_figures = figures(&no_markers(&before));
        let sound = after.is_empty()
            || (after != before
                && split_sentences(&after).len() <= 1
                && had.is_empty() == has.is_empty()
                && has.iter().all(|c| had.contains(c) || known_cites.contains(c))
                && figures(&no_markers(&after))
                    .iter()
                    .all(|f| old_figures.contains(f) || known_figures.contains(f)));
        if !sound {
            out.sentence(&before);
            continue;
        }
        out.sentence(&after);
        adjusted.push(ProseChange { before, after, why: why.clone(), reworded: true, checked: false });
    }
    done.adjusted = adjusted.len();
    done.changes.extend(adjusted);
    out.text
}

/// A stretch of the text. All pieces of a section joined give the section back.
struct Piece {
    text: String,
    sentence: bool,
    /// It is a sentence with at least one marker that names a finding.
    cited: bool,
}

/// Puts a text together again. Of the two gaps round a sentence that was taken
/// out, one stays.
#[derive(Default)]
struct Splice {
    text: String,
    just_cut: bool,
}

impl Splice {
    fn between(&mut self, mut gap: &str) {
        if self.just_cut {
            gap = gap.trim_start_matches(' ');
            if gap.starts_with('\n') {
                self.text.truncate(self.text.trim_end_matches(' ').len());
            }
        }
        self.just_cut = false;
        self.text.push_str(gap);
    }

    fn sentence(&mut self, text: &str) {
        self.just_cut = text.is_empty();
        self.text.push_str(text);
    }
}

/// Cut before each `## ` heading. Nothing is lost: the parts join to the whole.
fn sections(text: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    for line in text.split_inclusive('\n') {
        if line.starts_with("## ") && !parts.last().is_some_and(String::is_empty) {
            parts.push(String::new());
        }
        parts.last_mut().expect("never empty").push_str(line);
    }
    parts
}

fn heading(section: &[Piece]) -> String {
    let first = section.first().map_or("", |p| p.text.as_str());
    match first.trim_start().strip_prefix("## ") {
        Some(rest) => rest.lines().next().unwrap_or_default().trim().to_string(),
        None => "the opening".to_string(),
    }
}

fn pieces(section: &str, claims: &[Claim]) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let plain = |text: &str| Piece { text: text.to_string(), sentence: false, cited: false };
    for line in section.split_inclusive('\n') {
        if line.starts_with('#') {
            pieces.push(plain(line));
            continue;
        }
        let body = strip_list_mark(line).unwrap_or(line);
        pieces.push(plain(&line[..line.len() - body.len()]));
        let mut rest = body;
        for sentence in split_sentences(body) {
            let Some(at) = rest.find(&sentence) else { continue };
            pieces.push(plain(&rest[..at]));
            rest = &rest[at + sentence.len()..];
            let cited = !cited_papers(&sentence, claims).is_empty();
            pieces.push(Piece { text: sentence, sentence: true, cited });
        }
        pieces.push(plain(rest));
    }
    pieces.retain(|p| !p.text.is_empty());
    pieces
}

/// Call `f` with the inside of each `[..]` that holds only claim markers, and put
/// what it returns in place of the bracket.
fn map_markers(text: &str, mut f: impl FnMut(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find(']').map(|i| open + i) else { break };
        let inside = &rest[open + 1..close];
        let ours = marker_ids(inside).all(|id| parse_claim_marker(id).is_some());
        out.push_str(&rest[..open]);
        match if ours { f(inside) } else { None } {
            Some(new) => out.push_str(&new),
            None => out.push_str(&rest[open..=close]),
        }
        rest = &rest[close + 1..];
    }
    out + rest
}

fn no_markers(text: &str) -> String {
    map_markers(text, |_| Some(String::new()))
}

/// One paper behind one finding: the finding's place in the list, from 0, and the
/// paper's place among [`claim_papers`].
type Cite = (usize, usize);

/// The papers that the inside of one bracket names.
fn cites(inside: &str, claims: &[Claim]) -> Vec<Cite> {
    let mut found = Vec::new();
    for id in marker_ids(inside) {
        let Some((n, letters)) = parse_claim_marker(id) else { continue };
        let Some((i, claim)) = n.checked_sub(1).and_then(|i| Some((i, claims.get(i)?))) else {
            continue;
        };
        let all: Vec<usize> = (0..claim_papers(claim).len()).collect();
        for paper in pick(&all, letters) {
            if !found.contains(&(i, paper)) {
                found.push((i, paper));
            }
        }
    }
    found
}

fn cited_papers(sentence: &str, claims: &[Claim]) -> Vec<Cite> {
    let mut all = Vec::new();
    map_markers(sentence, |inside| {
        all.extend(cites(inside, claims));
        None
    });
    all
}

/// The marker for one paper: `C9` when finding 9 has one paper, else `C9b`.
fn marker((claim, paper): Cite, claims: &[Claim]) -> String {
    let alone = claim_papers(&claims[claim]).len() < 2;
    match u8::try_from(paper).ok().filter(|p| *p < 26) {
        Some(p) if !alone => format!("C{}{}", claim + 1, char::from(b'a' + p)),
        _ => format!("C{}", claim + 1),
    }
}

fn bracket(cites: &[Cite], claims: &[Claim]) -> String {
    let ids: Vec<String> = cites.iter().map(|c| marker(*c, claims)).collect();
    format!("[{}]", ids.join(", "))
}

/// The section with its cited sentences numbered and each paper named on its own.
fn numbered(section: &[Piece], claims: &[Claim]) -> String {
    let mut out = String::new();
    let mut n = 0;
    for piece in section {
        if piece.cited {
            n += 1;
            let text = map_markers(&piece.text, |inside| {
                let cites = cites(inside, claims);
                (!cites.is_empty()).then(|| bracket(&cites, claims))
            });
            out.push_str(&format!("<s n=\"{n}\">{text}</s>"));
        } else {
            out.push_str(&piece.text);
        }
    }
    out.trim().to_string()
}

/// The text of each paper the section cites, under the markers that name it.
fn evidence(section: &[Piece], claims: &[Claim], texts: &HashMap<&str, &ExpertResponse>) -> String {
    let mut order: Vec<&str> = Vec::new();
    let mut sentences: HashMap<&str, Vec<&str>> = HashMap::new();
    for piece in section.iter().filter(|p| p.cited) {
        for (claim, paper) in cited_papers(&piece.text, claims) {
            let id = claim_papers(&claims[claim])[paper];
            if !order.contains(&id) {
                order.push(id);
            }
            sentences.entry(id).or_default().push(&piece.text);
        }
    }
    let blocks: Vec<String> = order
        .into_iter()
        .map(|id| {
            let mut markers = Vec::new();
            let mut quotes = Vec::new();
            for (i, claim) in claims.iter().enumerate() {
                if let Some(p) = claim_papers(claim).iter().position(|s| *s == id) {
                    markers.push(format!("[{}]", marker((i, p), claims)));
                }
                let checked = claim.quotes.iter().filter(|q| q.source == id && q.is_verified());
                quotes.extend(checked.map(|q| q.text.split_whitespace().collect::<Vec<_>>().join(" ")));
            }
            let body = match texts.get(id) {
                Some(p) => {
                    let mut text = passages(&p.prose, &sentences[id]);
                    for quote in quotes.iter().filter(|q| p.prose.len() >= WHOLE_PAPER_CHARS && !text.contains(*q)).collect::<BTreeSet<_>>() {
                        text += &format!("\n[...] {quote} [...]");
                    }
                    format!("Title: {}\n{text}", p.provenance.title)
                }
                None => "The text of this paper is not at hand.".to_string(),
            };
            format!("### Paper cited as {}\n{body}", markers.join(", "))
        })
        .collect();
    blocks.join("\n\n")
}

/// A short paper whole. Of a long one, its opening and the passages that share
/// the most rare words with the sentences that cite it.
fn passages(text: &str, sentences: &[&str]) -> String {
    if text.len() < WHOLE_PAPER_CHARS {
        return text.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let mut parts: Vec<String> = Vec::new();
    for sentence in text.split("\n\n").flat_map(split_sentences) {
        let sentence = sentence.split_whitespace().collect::<Vec<_>>().join(" ");
        match parts.last_mut() {
            Some(last) if last.len() + sentence.len() <= PASSAGE_CHARS => {
                last.push(' ');
                last.push_str(&sentence);
            }
            _ => parts.push(sentence),
        }
    }
    let bags: Vec<BTreeSet<String>> = parts.iter().map(|p| words(p)).collect();
    let mut holders: HashMap<&str, usize> = HashMap::new();
    for word in bags.iter().flatten() {
        *holders.entry(word).or_default() += 1;
    }
    let mut keep: BTreeSet<usize> = [0, 1].into();
    for sentence in sentences {
        let wanted = words(&no_markers(sentence));
        let score = |bag: &BTreeSet<String>| {
            let rare: f64 = wanted
                .intersection(bag)
                .map(|w| (1.0 + parts.len() as f64 / holders[w.as_str()] as f64).ln())
                .sum();
            rare / (1.0 + (bag.len() as f64).sqrt())
        };
        let mut ranked: Vec<(f64, usize)> =
            bags.iter().enumerate().map(|(i, bag)| (score(bag), i)).collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        keep.extend(ranked.iter().take(PASSAGES_PER_SENTENCE).map(|(_, i)| *i));
    }
    let mut out: Vec<&str> = Vec::new();
    let mut next = 0;
    for i in keep.into_iter().filter(|i| *i < parts.len()) {
        if i != next {
            out.push("[...]");
        }
        out.push(&parts[i]);
        next = i + 1;
    }
    if next < parts.len() {
        out.push("[...]");
    }
    out.join(" ")
}

/// Words of four letters or more, and numbers, in lower case.
fn words(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '.' | ',')))
        .map(|w| w.trim_matches(['-', '.', ',']).to_lowercase())
        .filter(|w| w.starts_with(|c: char| c.is_ascii_digit()) || w.chars().count() >= 4)
        .collect()
}

/// The model's answer for one sentence.
#[derive(Debug, Default, PartialEq)]
struct Verdict {
    /// Markers of the cited papers that do not show the sentence.
    not: Vec<String>,
    why: String,
    /// The corrected sentence, or empty to take it out. `None` means it holds.
    fix: Option<String>,
}

/// Read the `<r n="..">` lines. Anything else in the reply is passed over.
fn parse_verdicts(reply: &str) -> BTreeMap<usize, Verdict> {
    let mut found = BTreeMap::new();
    for part in reply.split("<r ").skip(1) {
        let Some((tag, body)) = part.split_once('>') else { continue };
        let Some((body, _)) = body.split_once("</r>") else { continue };
        let Some(n) = attribute(tag, "n").and_then(|n| n.trim().parse().ok()) else { continue };
        let fix = element(body, "fix");
        // Neither "ok" nor a correction: there is no verdict in it.
        if fix.is_none() && !body.trim().eq_ignore_ascii_case("ok") {
            continue;
        }
        let not = attribute(tag, "not").unwrap_or_default();
        found.insert(
            n,
            Verdict {
                not: marker_ids(not).filter(|id| !id.is_empty()).map(str::to_string).collect(),
                why: element(body, "why").unwrap_or_default(),
                fix,
            },
        );
    }
    found
}

fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let from = if let Some(rest) = tag.strip_prefix(&format!("{name}=\"")) {
        rest
    } else {
        tag.split_once(&format!(" {name}=\""))?.1
    };
    from.split_once('"').map(|(value, _)| value)
}

/// The text of `<name>..</name>` on one line, or empty for `<name/>`.
fn element(body: &str, name: &str) -> Option<String> {
    if body.contains(&format!("<{name}/>")) || body.contains(&format!("<{name} />")) {
        return Some(String::new());
    }
    let (_, rest) = body.split_once(&format!("<{name}>"))?;
    let (inside, _) = rest.split_once(&format!("</{name}>"))?;
    Some(inside.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// What a correction is held against.
struct Known<'a> {
    claims: &'a [Claim],
    texts: &'a HashMap<&'a str, &'a ExpertResponse>,
    /// Words of the papers that look like our ids: see [`source_terms`].
    terms: BTreeSet<String>,
}

/// Write the section to `out` with its verdicts carried out, and count them.
fn apply(
    section: &[Piece],
    verdicts: &BTreeMap<usize, Verdict>,
    known: &Known,
    done: &mut ProseCheck,
    out: &mut Splice,
) {
    let mut n = 0;
    for piece in section {
        if !piece.cited {
            if piece.sentence {
                out.sentence(&piece.text);
            } else {
                out.between(&piece.text);
            }
            continue;
        }
        n += 1;
        done.cited_sentences += 1;
        let before = &piece.text;
        let shown = |c: &Cite| known.texts.contains_key(claim_papers(&known.claims[c.0])[c.1]);
        let any_shown = cited_papers(before, known.claims).iter().any(shown);
        let after = match verdicts.get(&n).filter(|_| any_shown) {
            None => {
                done.not_checked += 1;
                before.clone()
            }
            Some(verdict) => match settle(before, verdict, known) {
                Settled::Holds => before.clone(),
                Settled::Narrowed(text) => {
                    done.citations_narrowed += 1;
                    done.changes.push(ProseChange {
                        before: before.clone(),
                        after: text.clone(),
                        why: "The papers taken out do not show this.".to_string(),
                        reworded: false,
                        checked: true,
                    });
                    text
                }
                Settled::Doubtful => {
                    done.doubtful.push(before.clone());
                    before.clone()
                }
                Settled::Corrected(after) => {
                    if after.is_empty() {
                        done.taken_out += 1;
                    } else {
                        done.corrected += 1;
                    }
                    done.changes.push(ProseChange {
                        before: before.clone(),
                        after: after.clone(),
                        why: verdict.why.clone(),
                        reworded: true,
                        checked: true,
                    });
                    after
                }
            },
        };
        out.sentence(&after);
    }
}

#[derive(Debug, PartialEq)]
enum Settled {
    Holds,
    /// Same words, fewer papers.
    Narrowed(String),
    /// New words, or empty when the sentence goes.
    Corrected(String),
    /// It failed, and there is no correction that can be used.
    Doubtful,
}

fn settle(before: &str, verdict: &Verdict, known: &Known) -> Settled {
    let Known { claims, texts, terms } = known;
    let Some(fix) = &verdict.fix else {
        // A paper that the model was not shown cannot be judged.
        let shown = |c: &Cite| texts.contains_key(claim_papers(&claims[c.0])[c.1]);
        let not: Vec<Cite> =
            verdict.not.iter().flat_map(|id| cites(id, claims)).filter(shown).collect();
        if cited_papers(before, claims).iter().all(|c| not.contains(c)) {
            return Settled::Doubtful;
        }
        let after = narrow(before, &not, claims);
        return if after == before { Settled::Holds } else { Settled::Narrowed(after) };
    };
    let fix = clean(fix, claims);
    if fix == before {
        return Settled::Holds;
    }
    let cited = cited_papers(&fix, claims);
    // One sentence for one: a longer answer tends to repeat its neighbours.
    if split_sentences(&fix).len() > 1 {
        return Settled::Doubtful;
    }
    // With no paper left behind it, the sentence would escape every later check.
    if cited.is_empty() {
        return Settled::Corrected(String::new());
    }
    let held: Vec<&str> = cited
        .iter()
        .filter_map(|(claim, paper)| texts.get(claim_papers(&claims[*claim])[*paper]))
        .map(|p| p.prose.as_str())
        .collect();
    let (old_words, new_words) = (no_markers(before), no_markers(&fix));
    // "Messages (C2) leak": a term from the paper that would be read as our id.
    let from_paper = |t: &str| held.iter().any(|text| tokens(text).any(|o| o == t));
    let misread = |t: &str| {
        is_internal(t) && !terms.contains(t) && !tokens(&old_words).any(|o| o == t) && from_paper(t)
    };
    if tokens(&new_words).any(misread) {
        return Settled::Doubtful;
    }
    // A figure that is new must be in a paper the corrected sentence cites, and so
    // must every figure when the sentence now cites another paper.
    let had = cited_papers(before, claims);
    let old = if cited.iter().all(|c| had.contains(c)) { figures(&old_words) } else { BTreeSet::new() };
    let held: BTreeSet<String> = held.into_iter().flat_map(figures).collect();
    if figures(&new_words).iter().any(|f| !old.contains(f) && !held.contains(f)) {
        return Settled::Doubtful;
    }
    Settled::Corrected(fix)
}

/// Take the papers in `not` out of each bracket. A bracket never loses its last
/// one: the sentence then holds for another part, and the reader can still look.
fn narrow(text: &str, not: &[Cite], claims: &[Claim]) -> String {
    map_markers(text, |inside| {
        let all = cites(inside, claims);
        // Letters end at z, so a later paper has no marker of its own.
        if all.iter().any(|(_, paper)| *paper >= 26) {
            return None;
        }
        let kept: Vec<Cite> = all.iter().filter(|c| !not.contains(c)).copied().collect();
        (!kept.is_empty() && kept.len() < all.len()).then(|| bracket(&kept, claims))
    })
}

/// The corrected sentence without the tags and heading marks that a model may copy
/// from the prompt, and without markers that name no finding.
fn clean(fix: &str, claims: &[Claim]) -> String {
    let mut text = fix.replace("</s>", "");
    while let Some(open) = text.find("<s ") {
        let Some(close) = text[open..].find('>') else { break };
        text.replace_range(open..=open + close, "");
    }
    let valid: Vec<String> = (1..=claims.len()).map(|n| format!("C{n}")).collect();
    let kept = crate::ttd::stages::narrative::sanitise_cx_citations(&text, &valid);
    let kept = if kept == text { kept } else { kept.replace(" .", ".") };
    kept.trim_start_matches(['#', ' ']).trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::*;
    use crate::adapter::{ResponseProvenance, SourceId};

    /// Answers by section heading, and keeps the prompts.
    struct Checker {
        replies: Vec<(&'static str, Result<&'static str, fn() -> AlzinaError>)>,
        /// The answer to the last read of the whole text.
        last: &'static str,
        prompts: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl AgentExecutor for Checker {
        async fn execute(
            &self,
            _: &AgentId,
            prompt: &str,
            _: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            self.prompts.lock().unwrap().push(prompt.to_string());
            if task == "prose_follow_up" {
                return Ok(self.last.to_string());
            }
            let section = prompt.split("## The section\n\n").nth(1).unwrap();
            let (_, reply) = self.replies.iter().find(|(h, _)| section.starts_with(h)).unwrap();
            reply.map(str::to_string).map_err(|e| e())
        }
    }

    fn paper(id: &str, prose: &str) -> ExpertResponse {
        let source_id = SourceId::try_new(id.to_string()).unwrap();
        ExpertResponse {
            expert_id: source_id.clone(),
            prose: prose.to_string(),
            provenance: ResponseProvenance {
                source_id,
                title: format!("Title of {id}"),
                year: None,
                authors: vec![],
                credibility_tier: search::CredibilityTier::Unknown,
            },
        }
    }

    /// Finding 1 rests on p1, p2 and p3, finding 2 on p2 alone.
    fn synthesis() -> SynthesisArtifact {
        let claim = |text: &str, sources: &[&str]| {
            let xml: Vec<String> = sources.iter().map(|s| format!("{s:?}")).collect();
            let json = format!(
                r#"{{"text": {text:?}, "sources": [{}], "quotes": [{{"source": {:?}, "text": "messages leak at 68.8%", "status": "verified"}}]}}"#,
                xml.join(", "),
                sources[0],
            );
            serde_json::from_str::<Claim>(&json).unwrap()
        };
        let mut synthesis = SynthesisArtifact::new("s", "r", "q", "m", "p");
        synthesis.claims =
            vec![claim("Messages leak.", &["p1", "p2", "p3"]), claim("Memory is cheap.", &["p2"])];
        synthesis
    }

    fn papers() -> Vec<ExpertResponse> {
        vec![
            paper("p1", "Messages (C2) leak at 68.8%, outputs at 27.2%."),
            paper("p2", "Memory costs 45.3% less."),
            paper("p3", "Nothing on leaks."),
        ]
    }

    async fn run(
        text: &str,
        replies: Vec<(&'static str, Result<&'static str, fn() -> AlzinaError>)>,
    ) -> ((String, ProseCheck, Vec<String>), Vec<String>) {
        run_with(text, replies, "none").await
    }

    async fn run_with(
        text: &str,
        replies: Vec<(&'static str, Result<&'static str, fn() -> AlzinaError>)>,
        last: &'static str,
    ) -> ((String, ProseCheck, Vec<String>), Vec<String>) {
        let checker = Arc::new(Checker { replies, last, prompts: Mutex::default() });
        let executor: Arc<dyn AgentExecutor> = checker.clone();
        let out = check_prose(text, &synthesis(), &papers(), &executor, "a", "m").await;
        let prompts = checker.prompts.lock().unwrap().clone();
        (out, prompts)
    }

    async fn one(text: &str, reply: &'static str) -> (String, ProseCheck) {
        let (out, _) = run(text, vec![("", Ok(reply))]).await;
        let (text, done, failed) = out;
        assert!(failed.is_empty());
        (text, done)
    }

    #[tokio::test]
    async fn text_that_holds_comes_back_byte_for_byte() {
        let text = "Lead.\n\n## One\n\nMessages leak [C1a].  Two spaces [C2]\nand a line break. Plain.\n\n- An item [C1, C2].\n\n## Two\n\nNo citation here.\n";
        let reply = "<r n=\"1\" shows=\"C1a\" not=\"\">ok</r><r n=\"2\" shows=\"C2\" not=\"\">ok</r><r n=\"3\" shows=\"C1a\" not=\"\">ok</r>";
        let (out, prompts) = run(text, vec![("## One", Ok(reply))]).await;
        let (out, done, failed) = out;
        assert_eq!(out, text);
        assert_eq!((done.cited_sentences, done.not_checked, failed.len()), (3, 0, 0));
        assert_eq!(prompts.len(), 1, "a section with no citation costs no call");
    }

    #[tokio::test]
    async fn the_model_sees_each_paper_named_and_its_text() {
        let (_, prompts) = run("## One\n\nMessages leak [C1].", vec![("", Ok("<r n=\"1\">ok</r>"))]).await;
        let prompt = &prompts[0];
        assert!(prompt.contains("<s n=\"1\">Messages leak [C1a, C1b, C1c].</s>"), "{prompt}");
        assert!(prompt.contains("### Paper cited as [C1b], [C2]\nTitle: Title of p2\nMemory costs 45.3% less."));
        assert!(prompt.contains("[C2] (unknown) Memory is cheap."), "every finding is listed");
    }

    #[tokio::test]
    async fn a_paper_that_does_not_show_the_point_leaves_the_citation() {
        let reply = "<r n=\"1\" shows=\"C1a\" not=\"C1b, C1c\">ok</r>";
        let (text, done) = one("Messages leak [C1].", reply).await;
        assert_eq!(text, "Messages leak [C1a].");
        assert_eq!((done.citations_narrowed, done.corrected), (1, 0));
        assert_eq!((done.changes[0].reworded, done.changes[0].after.as_str()), (false, "Messages leak [C1a]."));
        assert!(done.corrections_to(1).is_empty(), "the finding was not at fault");
    }

    #[tokio::test]
    async fn a_bracket_keeps_a_paper_even_when_none_of_its_own_shows_it() {
        let reply = "<r n=\"1\" shows=\"C1a\" not=\"C2\">ok</r>";
        assert_eq!(one("It leaks [C1a] and is cheap [C2].", reply).await.0, "It leaks [C1a] and is cheap [C2].");
    }

    #[tokio::test]
    async fn a_pass_with_no_paper_behind_it_is_doubtful() {
        let (text, done) = one("Memory leaks [C1b].", "<r n=\"1\" shows=\"\" not=\"C1b\">ok</r>").await;
        assert_eq!(text, "Memory leaks [C1b].");
        assert_eq!(done.doubtful, ["Memory leaks [C1b]."]);
    }

    #[tokio::test]
    async fn a_wrong_sentence_is_corrected_and_the_change_is_kept() {
        let reply = "<r n=\"1\" shows=\"C1a\" not=\"\"><why>messages only</why><fix><s n=\"1\">Messages leak at 68.8% [C1a, C99].</s></fix></r>";
        let (text, done) = one("First. Messages and memory leak at 68.8% [C1]. Last.", reply).await;
        assert_eq!(text, "First. Messages leak at 68.8% [C1a]. Last.");
        assert_eq!(done.corrected, 1);
        assert_eq!(done.changes[0].before, "Messages and memory leak at 68.8% [C1].");
        assert_eq!(done.corrections_to(1), ["messages only"]);
        assert!(done.corrections_to(2).is_empty());
    }

    #[tokio::test]
    async fn a_sentence_that_no_paper_shows_goes() {
        for fix in ["<fix></fix>", "<fix/>", "<fix>The same, with no marker.</fix>"] {
            let reply: &'static str =
                Box::leak(format!("<r n=\"1\" shows=\"\" not=\"C2\"><why>x</why>{fix}</r>").into_boxed_str());
            let (text, done) = one("First. Memory flies [C2]. Last.\n\nNext.", reply).await;
            assert_eq!(text, "First. Last.\n\nNext.", "{fix}");
            assert_eq!((done.taken_out, done.corrected), (1, 0));
            assert_eq!(one("First. Memory flies [C2].\n\nNext.", reply).await.0, "First.\n\nNext.");
        }
    }

    #[tokio::test]
    async fn a_new_figure_must_be_in_a_paper_the_sentence_cites() {
        let from_paper = "<r n=\"1\"><fix>Memory costs 45.3% less [C2].</fix></r>";
        assert_eq!(one("Memory is free [C2].", from_paper).await.0, "Memory costs 45.3% less [C2].");
        // 27.2 is in p1, which the sentence does not cite.
        for made_up in [
            "<r n=\"1\"><fix>Memory costs 12.5% less [C2].</fix></r>",
            "<r n=\"1\"><fix>Memory costs 27.2% less [C2].</fix></r>",
        ] {
            let (text, done) = one("Memory is free [C2].", made_up).await;
            assert_eq!(text, "Memory is free [C2].");
            assert_eq!((done.doubtful.len(), done.corrected), (1, 0));
        }
    }

    #[tokio::test]
    async fn a_term_of_the_paper_that_looks_like_our_id_does_not_come_in() {
        let reply = "<r n=\"1\"><fix>Messages (C2) leak [C1a].</fix></r>";
        let (text, done) = one("Memory leaks [C1a].", reply).await;
        assert_eq!((text.as_str(), done.doubtful.len()), ("Memory leaks [C1a].", 1));
        // An id of ours that the model copied in becomes "finding 1" later on.
        let ours = "<r n=\"1\"><fix>As C1 says, messages leak [C1a].</fix></r>";
        assert_eq!(one("Memory leaks [C1a].", ours).await.1.corrected, 1);
        assert_eq!(one("Memory (C2) leaks [C1a].", reply).await.0, "Messages (C2) leak [C1a].");
    }

    #[tokio::test]
    async fn a_missing_answer_is_counted_and_changes_nothing() {
        let (text, done) = one("Memory is cheap [C2]. It leaks [C1a].", "<r n=\"1\">ok</r><r n=\"2\">maybe</r>").await;
        assert_eq!(text, "Memory is cheap [C2]. It leaks [C1a].");
        assert_eq!((done.cited_sentences, done.not_checked), (2, 1));
    }

    #[tokio::test]
    async fn a_skipped_sentence_is_asked_again_and_first_answers_stand() {
        struct Skips(Mutex<Vec<&'static str>>);
        #[async_trait]
        impl AgentExecutor for Skips {
            async fn execute(&self, _: &AgentId, _: &str, _: &str, _: &str) -> base::AlzinaResult<String> {
                Ok(self.0.lock().unwrap().remove(0).to_string())
            }
        }
        let executor: Arc<dyn AgentExecutor> = Arc::new(Skips(Mutex::new(vec![
            "<r n=\"1\" not=\"C1b\">ok</r>",
            "<r n=\"1\" not=\"C1c\">ok</r><r n=\"2\" not=\"C1a\">ok</r>",
        ])));
        let (text, done, _) =
            check_prose("One [C1]. Two [C1].", &synthesis(), &papers(), &executor, "a", "m").await;
        assert_eq!(text, "One [C1a, C1c]. Two [C1b, C1c].");
        assert_eq!(done.not_checked, 0);
    }

    #[tokio::test]
    async fn a_failed_section_is_named_and_the_others_are_checked() {
        let down: fn() -> AlzinaError = || AlzinaError::Config("down".into());
        let text = "## One\n\nIt leaks [C1].\n\n## Two\n\nIt leaks [C1].";
        let (out, prompts) =
            run(text, vec![("## One", Err(down)), ("## Two", Ok("<r n=\"1\" not=\"C1b\">ok</r>"))]).await;
        let (out, done, failed) = out;
        assert_eq!(out, "## One\n\nIt leaks [C1].\n\n## Two\n\nIt leaks [C1a, C1c].");
        assert_eq!(failed, ["the section \"One\" was not checked against its papers"]);
        assert_eq!(done.not_checked, 1);
        assert_eq!(prompts.len(), 3, "the failed one gets a second try");
    }

    /// Nothing after this step needs the model, so the text goes out unchecked.
    #[tokio::test]
    async fn a_refused_account_does_not_cost_the_text() {
        let refused: fn() -> AlzinaError = || AlzinaError::AccountRejected("no credit".into());
        let ((text, done, failed), prompts) = run("## One\n\nIt leaks [C1].", vec![("", Err(refused))]).await;
        assert_eq!((text.as_str(), done.not_checked, failed.len()), ("## One\n\nIt leaks [C1].", 1, 1));
        assert_eq!(prompts.len(), 1, "a second try would be refused too");
    }

    #[tokio::test]
    async fn a_correction_of_two_sentences_is_refused() {
        let reply = "<r n=\"1\"><fix>Messages leak [C1a]. Outputs leak less [C1a].</fix></r>";
        let (text, done) = one("Memory leaks [C1a]. Outputs leak less.", reply).await;
        assert_eq!((text.as_str(), done.doubtful.len()), ("Memory leaks [C1a]. Outputs leak less.", 1));
    }

    #[tokio::test]
    async fn a_figure_must_be_in_the_new_paper_too() {
        let reply = "<r n=\"1\"><fix>Messages leak at 68.8% [C2].</fix></r>";
        assert_eq!(one("Messages leak at 68.8% [C1a].", reply).await.1.doubtful.len(), 1);
    }

    #[tokio::test]
    async fn a_paper_that_was_not_shown_is_not_judged() {
        let mut synthesis = synthesis();
        synthesis.claims[1].sources = vec!["p2".into(), "gone".into()];
        let ask = |reply: &'static str| {
            let synthesis = synthesis.clone();
            async move {
                let executor: Arc<dyn AgentExecutor> =
                    Arc::new(Checker { replies: vec![("", Ok(reply))], last: "none", prompts: Mutex::default() });
                check_prose("Cheap [C2]. Fast [C2b].", &synthesis, &papers(), &executor, "a", "m").await
            }
        };
        let (text, done, _) = ask("<r n=\"1\" not=\"C2b\">ok</r><r n=\"2\"><fix></fix></r>").await;
        assert_eq!(text, "Cheap [C2]. Fast [C2b].");
        assert_eq!((done.citations_narrowed, done.taken_out, done.not_checked), (0, 0, 1));
    }

    const FIX: &str = "<r n=\"1\"><why>messages only</why><fix>Messages leak at 68.8% [C1a].</fix></r>";

    async fn last(text: &str, last: &'static str) -> (String, ProseCheck) {
        let ((text, done, failed), prompts) = run_with(text, vec![("", Ok(FIX))], last).await;
        assert!(failed.is_empty());
        assert_eq!(prompts.len(), 2);
        assert!(prompts[1].contains("- Before: Memory leaks [C1a].\n  Now: Messages leak at 68.8% [C1a].\n  Because: messages only"), "{}", prompts[1]);
        assert!(prompts[1].contains("<s n=\"2\">Memory is the risk.</s>"));
        (text, done)
    }

    #[tokio::test]
    async fn a_sentence_that_no_longer_fits_is_put_right() {
        let text = "Memory leaks [C1a]. Memory is the risk. It ends.";
        let (out, done) = last(text, "<r n=\"2\"><why>x</why><fix>Messages are the risk, at 68.8%.</fix></r>").await;
        assert_eq!(out, "Messages leak at 68.8% [C1a]. Messages are the risk, at 68.8%. It ends.");
        assert_eq!((done.corrected, done.adjusted, done.changes.len()), (1, 1, 2));
        assert_eq!(last(text, "<r n=\"2\"><why>x</why><fix></fix></r>").await.0, "Messages leak at 68.8% [C1a]. It ends.");
        assert_eq!(last(text, "none").await.1.adjusted, 0);
    }

    #[tokio::test]
    async fn the_last_read_may_not_undo_or_add() {
        let text = "Memory leaks [C1a]. Memory is the risk. It ends.";
        for (reply, why) in [
            ("<r n=\"1\"><fix>Memory leaks [C1a].</fix></r>", "a corrected sentence"),
            ("<r n=\"2\"><fix>Messages are 45.3% of the risk.</fix></r>", "a new figure"),
            ("<r n=\"2\"><fix>Messages are the risk [C2].</fix></r>", "a new citation"),
            ("<r n=\"2\"><fix>Messages are the risk. So is more.</fix></r>", "a new sentence"),
        ] {
            let (out, done) = last(text, reply).await;
            assert_eq!(out, "Messages leak at 68.8% [C1a]. Memory is the risk. It ends.", "{why}");
            assert_eq!(done.adjusted, 0, "{why}");
        }
    }

    #[test]
    fn a_long_paper_is_cut_to_the_passages_that_matter() {
        let filler = "Plain words about other matters fill this part of the paper. ".repeat(20);
        let text = format!("The abstract opens.\n\n{filler}\n\n{filler}\n\n{filler}\n\n{filler}\n\nEviction lowered latency by 75.4 percent.\n\n{filler}\n\n{filler}");
        let cut = passages(&text, &["Eviction lowered latency by 75.4 percent [C1a]."]);
        assert!(cut.starts_with("The abstract opens."), "{cut}");
        assert!(cut.contains("Eviction lowered latency") && cut.contains("[...]"), "{cut}");
        assert!(cut.len() < text.len() / 2, "{} of {}", cut.len(), text.len());
        assert_eq!(passages("Short.\n\nPaper.", &["x"]), "Short. Paper.");
    }
}
