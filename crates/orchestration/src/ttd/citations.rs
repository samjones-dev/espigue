//! F14 commit 5 — author-year citation rendering for v2/v3 lit-review output.
//!
//! The synthesis model cites sources by paper id (`Claim.sources`) and the
//! narrative carries inline `[Cx]` markers (claim-index references). This module
//! turns those machine ids into human author-year citations, e.g.
//! `(Smith et al., 2021; Jones, 2020)`, against paper metadata resolved from the
//! `papers` table at the daemon emit boundary.
//!
//! ## Design decisions (Sam-confirmed, 2026-06-14)
//!
//! - **Fork 1 — inline markers: REPLACE.** Each `[Cx]` in the narrative becomes
//!   the author-year citation for that claim's sources. `narrative_statements`
//!   are parsed from the original `[Cx]` markers inside the engine BEFORE this
//!   runs, so `claim_refs` (the machine link) survives; the rendered prose shows
//!   author-year only. Each statement's `.text` is transformed too, to keep it
//!   consistent with `narrative`. `[C7b]` names one paper of a claim and becomes
//!   the citation for that paper alone (see [`parse_claim_marker`]).
//! - **Fork 2 — References: APPEND.** A `## References` markdown block is
//!   appended to the narrative string, one entry per cited source.
//! - **Fork 3 — per-claim citation: NEW FIELD.** `Claim.citation` is set to the
//!   rendered author-year string for the claim's sources.
//!
//! ## Purity
//!
//! This module is pure: it takes the artifact + a resolved metadata map and
//! mutates the artifact. No DB, no async. The DB fetch (source id → metadata)
//! lives in the daemon handler where `lit_pool` is in scope. v1 byte-identity is
//! the caller's responsibility — `apply_author_year_citations` must only run for
//! `V2LitReview`/`V3LitReviewLong`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ttd::artifact::{Claim, ClaimQuote, SynthesisArtifact};
use crate::ttd::emit::Reference;
use crate::ttd::engine::{split_sentences, strip_list_mark};

/// Resolved metadata for one paper, parsed from the `papers` table row.
///
/// `authors` is the parsed author list (the table stores it as a JSON array
/// string; the daemon parses it before building the map). All fields are
/// best-effort — any may be missing for a sparsely-recorded source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaperMeta {
    /// Author full names, in author order (e.g. `["Alice Smith", "Bob Jones"]`).
    pub authors: Vec<String>,
    /// Publication year.
    pub year: Option<i64>,
    /// Paper title.
    pub title: Option<String>,
    /// Canonical URL (arxiv abstract link for arxiv sources).
    pub url: Option<String>,
    /// Whether the store holds the paper's full text (`false`: abstract only).
    pub full_text: Option<bool>,
}

/// What citation rendering hands back beside the changed artifact.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Citations {
    /// One entry per cited paper, in reference-list order.
    pub references: Vec<Reference>,
    /// Internal ids still in the prose, for the caller to report.
    pub leftover_ids: Vec<String>,
    /// Cited ids that match no stored paper, for the caller to report.
    pub unknown_papers: Vec<String>,
}

/// Extract a citation surname from a full author name.
///
/// Handles two common stored forms:
/// - `"Smith, Alice"` (comma — last name first) → `"Smith"`
/// - `"Alice Smith"` (space — first name first) → `"Smith"`
///
/// Falls back to the whole trimmed string when neither separator is present.
fn surname(full: &str) -> String {
    let full = full.trim();
    if let Some((before, _)) = full.split_once(',') {
        let before = before.trim();
        if !before.is_empty() {
            return before.to_string();
        }
    }
    full.rsplit(char::is_whitespace)
        .find(|s| !s.is_empty())
        .unwrap_or(full)
        .to_string()
}

/// Render one source's author-year citation, e.g. `"Smith et al., 2021"`.
///
/// Returns `None` when there are no authors (the caller falls back to the raw
/// source id so the citation stays traceable). A missing year renders `"n.d."`.
fn render_author_year(meta: &PaperMeta) -> Option<String> {
    if meta.authors.is_empty() {
        return None;
    }
    let year = meta
        .year
        .map(|y| y.to_string())
        .unwrap_or_else(|| "n.d.".to_string());
    let author_part = match meta.authors.len() {
        1 => surname(&meta.authors[0]),
        2 => format!("{} & {}", surname(&meta.authors[0]), surname(&meta.authors[1])),
        _ => format!("{} et al.", surname(&meta.authors[0])),
    };
    Some(format!("{author_part}, {year}"))
}

/// The papers a review cites: the union of `claim.sources` in first-seen order.
/// This is the order of the reference list.
fn cited_sources(synthesis: &SynthesisArtifact) -> Vec<String> {
    let mut cited: Vec<String> = Vec::new();
    for source in synthesis.claims.iter().flat_map(|c| &c.sources) {
        if !cited.contains(source) {
            cited.push(source.clone());
        }
    }
    cited
}

/// Give each cited paper one label for the whole review, keyed by paper id.
///
/// Papers that share an author-year label get "a", "b" and so on, in
/// reference-list order. A paper with no authors keeps its raw id, so the
/// citation stays traceable, and a file added from disk goes by its name.
fn assign_labels(
    cited: &[String],
    meta: &BTreeMap<String, PaperMeta>,
) -> BTreeMap<String, String> {
    let mut by_label: BTreeMap<String, Vec<&String>> = BTreeMap::new();
    let mut labels = BTreeMap::new();
    for sid in cited {
        match meta.get(sid).and_then(render_author_year) {
            Some(label) => by_label.entry(label).or_default().push(sid),
            None => {
                let label = sid.strip_prefix("local:").unwrap_or(sid);
                labels.insert(sid.clone(), label.to_string());
            }
        }
    }
    for (label, sids) in by_label {
        for (i, sid) in sids.iter().enumerate() {
            let label = match sids.len() {
                1 => label.clone(),
                _ => format!("{label}{}", letter_suffix(i)),
            };
            labels.insert((*sid).clone(), label);
        }
    }
    labels
}

/// 0 → "a", 25 → "z", 26 → "aa".
fn letter_suffix(i: usize) -> String {
    let last = char::from(b'a' + (i % 26) as u8);
    match i / 26 {
        0 => last.to_string(),
        n => format!("{}{last}", letter_suffix(n - 1)),
    }
}

/// Follows the label of a paper cited with no checked quote behind it.
pub const CITED_ONLY_MARK: &str = "†";

/// The fewest words a checked quote needs to count as a passage.
///
/// In six runs, 22 of 103 checked quotes had 8 words or fewer, such as "However,
/// no prior system combines", and most of those with 9 were cut off too.
pub const MIN_QUOTE_WORDS: usize = 10;

/// True when the quote was found in its paper and is long enough to be read on
/// its own.
pub(crate) fn is_passage(quote: &ClaimQuote) -> bool {
    quote.status.as_deref() == Some("verified")
        && quote.text.split_whitespace().count() >= MIN_QUOTE_WORDS
}

/// One claim resting on one paper.
#[derive(Debug, Clone, PartialEq)]
struct Pair {
    source: String,
    /// A quote from this paper, for this claim, was found in the paper's text.
    quoted: bool,
}

/// True when `claim` carries a checked passage from `source`.
pub(crate) fn is_quoted(claim: &Claim, source: &str) -> bool {
    claim.quotes.iter().any(|q| q.source == source && is_passage(q))
}

/// The papers behind one claim, without repeats. Their order gives them their
/// letters: the first is paper "a" of the claim.
pub(crate) fn claim_papers(claim: &Claim) -> Vec<&str> {
    let mut papers: Vec<&str> = Vec::new();
    for source in &claim.sources {
        if !papers.contains(&source.as_str()) {
            papers.push(source);
        }
    }
    papers
}

/// The items of `all` that `letters` name: "a" is the first, "bc" the second and
/// third. All of them when no letter names one, so a marker with a wrong letter
/// cites the whole claim, as it would with no letter.
pub(crate) fn pick<T: Clone>(all: &[T], letters: &str) -> Vec<T> {
    let named: Vec<T> = letters
        .bytes()
        .filter_map(|b| all.get(usize::from(b.checked_sub(b'a')?)).cloned())
        .collect();
    if named.is_empty() { all.to_vec() } else { named }
}

/// The papers one claim cites, in the order of [`claim_papers`].
fn pairs_of(claim: &Claim) -> Vec<Pair> {
    claim_papers(claim)
        .into_iter()
        .map(|source| Pair { source: source.to_string(), quoted: is_quoted(claim, source) })
        .collect()
}

/// How many claim and paper pairs have a checked quote, out of how many.
pub fn count_quoted(synthesis: &SynthesisArtifact) -> (usize, usize) {
    let pairs: Vec<Pair> = synthesis.claims.iter().flat_map(pairs_of).collect();
    (pairs.iter().filter(|p| p.quoted).count(), pairs.len())
}

/// Render a parenthesised citation group, e.g.
/// `"(Smith et al., 2021; Jones, 2020†)"`. Order follows `pairs`. A paper that
/// comes up for several claims appears once, and counts as quoted if any of
/// them quotes it. Returns `None` when `pairs` is empty.
fn cite_group(pairs: &[Pair], labels: &BTreeMap<String, String>) -> Option<String> {
    let mut papers: Vec<Pair> = Vec::new();
    for pair in pairs {
        match papers.iter_mut().find(|p| p.source == pair.source) {
            Some(seen) => seen.quoted |= pair.quoted,
            None => papers.push(pair.clone()),
        }
    }
    if papers.is_empty() {
        return None;
    }
    let parts: Vec<String> = papers
        .iter()
        .map(|p| {
            let label = labels.get(&p.source).unwrap_or(&p.source);
            format!("{label}{}", if p.quoted { "" } else { CITED_ONLY_MARK })
        })
        .collect();
    Some(format!("({})", parts.join("; ")))
}

/// Follows a citation when the sentence holds a figure that is in none of the
/// checked quotes that its findings have from the papers it cites.
pub const UNQUOTED_FIGURE_MARK: &str = "‡";

/// The figures in `text`, written one way: "2,071" as "2071", "45.70" as "45.7".
///
/// Years are left out, and so are digits that belong to a name, such as "Mem0",
/// "GPT-4" or "2WikiMultiHop".
pub(crate) fn figures(text: &str) -> BTreeSet<String> {
    let chars: Vec<char> = text.chars().collect();
    let digit = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    let letter = |i: usize| chars.get(i).is_some_and(|c| c.is_alphabetic());
    let mut found = BTreeSet::new();
    let mut i = 0;
    while i < chars.len() {
        if !digit(i) {
            i += 1;
            continue;
        }
        let start = i;
        let mut number = String::new();
        while digit(i) || (matches!(chars.get(i), Some('.' | ',')) && digit(i + 1)) {
            if chars[i] != ',' {
                number.push(chars[i]);
            }
            i += 1;
        }
        let in_name = (start > 0 && (letter(start - 1) || chars[start - 1] == '_'))
            || (start > 1 && chars[start - 1] == '-' && letter(start - 2))
            || (letter(i) && letter(i + 1) && letter(i + 2));
        let year = is_year(&chars, start, i);
        if in_name || year {
            continue;
        }
        if number.contains('.') {
            number.truncate(number.trim_end_matches('0').trim_end_matches('.').len());
        }
        found.insert(number);
    }
    found
}

/// True when `chars[start..end]` is a year: a whole number from 1950 to 2035 with
/// no unit joined to it, as in "2024%". 2000 is left out, because here it is far
/// more often a count.
fn is_year(chars: &[char], start: usize, end: usize) -> bool {
    let number: String = chars[start..end].iter().collect();
    let in_range = number.parse().is_ok_and(|n: u32| (1950..=2035).contains(&n) && n != 2000);
    in_range && !chars.get(end).is_some_and(|c| *c == '%' || c.is_alphanumeric())
}

/// Put [`UNQUOTED_FIGURE_MARK`] after the last claim marker of each sentence with
/// a figure that no checked quote of its claims holds, from the papers it cites.
/// A sentence with no marker gets it at its end, when its figure is in no claim and
/// no checked quote at all. `text` still has its raw `[Cx]` markers.
fn mark_unquoted_figures(text: &str, claims: &[Claim]) -> String {
    let quotes = claims.iter().flat_map(|c| &c.quotes);
    let known: BTreeSet<String> = claims
        .iter()
        .map(|c| c.text.as_str())
        .chain(quotes.filter(|q| q.status.as_deref() == Some("verified")).map(|q| q.text.as_str()))
        .flat_map(figures)
        .collect();
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.starts_with('#') {
            out.push_str(line);
            continue;
        }
        // The number of a list item is not a figure.
        let mut rest = strip_list_mark(line.trim_start()).unwrap_or(line);
        out.push_str(&line[..line.len() - rest.len()]);
        for sentence in split_sentences(rest) {
            let at = rest.find(&sentence).unwrap_or(0);
            out.push_str(&rest[..at]);
            rest = &rest[at + sentence.len()..];
            match unquoted_figure_position(&sentence, claims, &known) {
                Some(end) => {
                    out.push_str(&sentence[..end]);
                    out.push_str(UNQUOTED_FIGURE_MARK);
                    out.push_str(&sentence[end..]);
                }
                None => out.push_str(&sentence),
            }
        }
        out.push_str(rest);
    }
    out
}

/// Where the mark goes in one sentence, or `None` when it needs none.
fn unquoted_figure_position(
    sentence: &str,
    claims: &[Claim],
    known: &BTreeSet<String>,
) -> Option<usize> {
    let mut quotes: Vec<&ClaimQuote> = Vec::new();
    let mut prose = String::new();
    let mut end = None;
    let mut from = 0;
    while let Some(open) = sentence[from..].find('[').map(|i| from + i) {
        let Some(close) = sentence[open..].find(']').map(|i| open + i) else { break };
        prose.push_str(&sentence[from..open]);
        for id in marker_ids(&sentence[open + 1..close]) {
            if let Some((n, letters)) = parse_claim_marker(id)
                && let Some(claim) = n.checked_sub(1).and_then(|i| claims.get(i))
            {
                let papers = pick(&claim_papers(claim), letters);
                let from_them = |q: &&ClaimQuote| letters.is_empty() || papers.contains(&q.source.as_str());
                quotes.extend(claim.quotes.iter().filter(from_them));
                end = Some(close + 1);
            }
        }
        from = close + 1;
    }
    prose.push_str(&sentence[from..]);
    if end.is_none() {
        let unknown = !figures(&without_places(&prose)).is_subset(known);
        return unknown.then(|| sentence.trim_end_matches(['.', '!', '?', '"', '”', ')', '*', '_']).len());
    }
    let quoted: BTreeSet<String> = quotes
        .into_iter()
        .filter(|q| is_passage(q))
        .flat_map(|q| figures(&q.text))
        .collect();
    if figures(&prose).is_subset(&quoted) { None } else { end }
}

/// `text` without the numbers of its own parts, as in "Section 3" and "Sections 2 to 5".
fn without_places(text: &str) -> String {
    let mut in_place = false;
    let kept = text.split_whitespace().filter(|word| {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if matches!(word.as_str(), "section" | "sections" | "table" | "figure") {
            in_place = true;
            return true;
        }
        let number = word.starts_with(|c: char| c.is_ascii_digit());
        in_place = in_place && (number || matches!(word.as_str(), "to" | "and" | "through" | "or"));
        !(in_place && number)
    });
    kept.collect::<Vec<_>>().join(" ")
}

/// An id the pipeline uses inside itself and a reader never sees defined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InternalId {
    /// `C7`: a claim, by its place in the list (from 1).
    Claim(usize),
    /// `T2` or `PT1`: a tension or a thread in the narrative plan.
    Plan,
}

pub(crate) fn parse_internal_id(token: &str) -> Option<InternalId> {
    let number = |digits: &str| {
        let ascii = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
        ascii.then(|| digits.parse::<usize>().ok()).flatten()
    };
    if let Some(n) = token.strip_prefix('C').and_then(number) {
        return Some(InternalId::Claim(n));
    }
    let digits = token.strip_prefix("PT").or_else(|| token.strip_prefix('T'))?;
    number(digits).map(|_| InternalId::Plan)
}

/// The ids in one bracket. Every reader of markers splits it here, so that none of
/// them misses what another one renders.
pub(crate) fn marker_ids(bracket: &str) -> impl Iterator<Item = &str> {
    bracket.split([',', ';']).flat_map(|part| part.split(" and ")).map(str::trim)
}

/// Read a claim marker: the claim's number and the letters of the papers it names.
///
/// `C7` has no letters and stands for every paper behind claim 7. `C7b` is the
/// second of them and `C7ac` the first and third.
pub(crate) fn parse_claim_marker(token: &str) -> Option<(usize, &str)> {
    let (id, letters) = token.split_at(token.trim_end_matches(|c: char| c.is_ascii_lowercase()).len());
    match parse_internal_id(id)? {
        InternalId::Claim(n) => Some((n, letters)),
        InternalId::Plan => None,
    }
}

/// True for any id that a reader never sees defined: `C7`, `C7b`, `T2` or `PT1`.
pub(crate) fn is_internal(token: &str) -> bool {
    parse_internal_id(token).is_some() || parse_claim_marker(token).is_some()
}

/// The words of `text`, in order, for finding ids.
pub(crate) fn tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
}

/// Tokens that look like internal ids but come from the papers: "T1" is also a
/// kind of MRI scan and "C3" a protein. They are read from the claims, their
/// quotes and the titles.
pub(crate) fn source_terms(
    synthesis: &SynthesisArtifact,
    meta: &BTreeMap<String, PaperMeta>,
) -> BTreeSet<String> {
    let claims = synthesis.claims.iter().map(|c| c.text.as_str());
    let quotes = synthesis.claims.iter().flat_map(|c| &c.quotes).map(|q| q.text.as_str());
    let titles = meta.values().filter_map(|m| m.title.as_deref());
    claims
        .chain(quotes)
        .chain(titles)
        .flat_map(tokens)
        .filter(|t| is_internal(t))
        .map(str::to_string)
        .collect()
}

/// Resolve the inside of one bracket when it is purely a list of internal ids.
///
/// Claim ids become a citation group and plan ids are dropped, so the result is
/// empty when only plan ids were there. `None` means "leave the bracket as it
/// is": it holds other text, or a claim id that does not exist.
///
/// `[C1]` is the marker the writer is told to use. Round brackets are not, so
/// there a source term (see [`source_terms`]) also leaves the text alone, and so
/// does an id with a letter: "(C3a)" is a protein and "(C2f)" a network block.
fn render_marker(
    bracket: &str,
    round: bool,
    claim_pairs: &[Vec<Pair>],
    labels: &BTreeMap<String, String>,
    terms: &BTreeSet<String>,
) -> Option<String> {
    let mut pairs: Vec<Pair> = Vec::new();
    let mut plan_ids = false;
    for id in marker_ids(bracket) {
        let marker = parse_claim_marker(id);
        if round && (terms.contains(id) || marker.is_some_and(|(_, letters)| !letters.is_empty())) {
            return None;
        }
        if let Some((n, letters)) = marker {
            pairs.extend(pick(claim_pairs.get(n.checked_sub(1)?)?, letters));
        } else if labels.contains_key(id) {
            // The writer named the paper by its own id: "[C13, arxiv:2606.24322]".
            let quoted = claim_pairs.iter().flatten().any(|p| p.source == id && p.quoted);
            pairs.push(Pair { source: id.to_string(), quoted });
        } else {
            parse_internal_id(id)?;
            plan_ids = true;
        }
    }
    cite_group(&pairs, labels).or_else(|| plan_ids.then(String::new))
}

/// Replace every bracket of internal ids in `text`: `[C1, C3]` with its
/// author-year group, `[C7, T2]` with the group for C7, `(T1)` with nothing.
///
/// Any other bracket (e.g. `[note]`), and one that resolves to no sources, is
/// left verbatim — the transform never drops non-citation text.
fn replace_markers(
    text: &str,
    claim_pairs: &[Vec<Pair>],
    labels: &BTreeMap<String, String>,
    terms: &BTreeSet<String>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find(['[', '(']) {
        let round = rest[open..].starts_with('(');
        let inner = &rest[open + 1..];
        out.push_str(&rest[..open]);
        let resolved = inner.find(if round { ')' } else { ']' }).and_then(|close| {
            render_marker(&inner[..close], round, claim_pairs, labels, terms)
                .map(|citation| (citation, close))
        });
        // "is marked [T2]:" needs its id to make sense, so it stays and is reported.
        let named = |close: usize| inner[close + 1..].starts_with(':');
        match resolved.filter(|(citation, close)| !(citation.is_empty() && named(*close))) {
            Some((citation, close)) => {
                rest = &inner[close + 1..];
                if citation.is_empty() {
                    rest = close_gap(&mut out, rest);
                }
                out.push_str(&citation);
            }
            // Not a resolvable marker — emit the bracket literally and move on.
            None => {
                out.push(if round { '(' } else { '[' });
                rest = inner;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Join the text on either side of a removed bracket: one space between words,
/// and none before a stop or just after an opening mark.
fn close_gap<'a>(out: &mut String, rest: &'a str) -> &'a str {
    if out.ends_with(' ') {
        out.truncate(out.trim_end_matches(' ').len());
        if rest.starts_with(|c: char| c.is_alphanumeric() || c == '[' || c == '(') {
            out.push(' ');
        }
        return rest;
    }
    let before = out.trim_end_matches(['*', '_']);
    if before.is_empty() || before.ends_with([' ', '\n', '(']) {
        return rest.trim_start_matches(' ');
    }
    rest
}

/// Turn a claim id in running text into the number that the review gives the
/// finding: "In C14 the loss" becomes "In finding 14 the loss". A term from the
/// papers and an id that names no finding stay as they are.
fn name_findings(prose: &str, terms: &BTreeSet<String>, claim_pairs: &[Vec<Pair>]) -> String {
    let is_id_char = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(prose.len());
    let mut rest = prose;
    while let Some(start) = rest.find(is_id_char) {
        let (before, from) = rest.split_at(start);
        let end = from.find(|c| !is_id_char(c)).unwrap_or(from.len());
        let (token, after) = from.split_at(end);
        out.push_str(before);
        match parse_claim_marker(token) {
            Some((n, _)) if !terms.contains(token) && names_a_claim(token, claim_pairs) => {
                let lead = out.trim_end_matches([' ', '*', '_', '"', '“', '(']);
                let said = lead.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or("").to_lowercase();
                if matches!(said.as_str(), "claim" | "claims" | "finding" | "findings") {
                    out.push_str(&n.to_string());
                } else {
                    let starts = lead.is_empty() || lead.ends_with(['.', '!', '?', '\n', '‡']);
                    out.push_str(&format!("{} {n}", if starts { "Finding" } else { "finding" }));
                }
            }
            _ => out.push_str(token),
        }
        rest = after;
    }
    out + rest
}

/// True for the id of a claim that exists. An id with a letter counts only when
/// its claim has such a paper: "C2f" is also a term.
fn names_a_claim(token: &str, claim_pairs: &[Vec<Pair>]) -> bool {
    parse_claim_marker(token).is_some_and(|(n, letters)| {
        let papers = n.checked_sub(1).and_then(|i| claim_pairs.get(i)).map(Vec::len);
        papers.is_some_and(|papers| letters.bytes().all(|b| usize::from(b - b'a') < papers))
    })
}

/// Internal ids still in the prose after the brackets are resolved, sorted and
/// without repeats. They sit in running text ("this is T1"), where cutting them
/// would break the sentence, so they are reported and not removed.
fn leftover_ids(prose: &str, terms: &BTreeSet<String>, claim_pairs: &[Vec<Pair>]) -> Vec<String> {
    let is_ours = |token: &str| match parse_claim_marker(token) {
        Some((_, letters)) if !letters.is_empty() => names_a_claim(token, claim_pairs),
        _ => is_internal(token),
    };
    let found: BTreeSet<&str> = tokens(prose)
        .filter(|t| is_ours(t) && !terms.contains(*t))
        .collect();
    found.into_iter().map(str::to_string).collect()
}

/// Build one reference entry per cited paper, in the order given.
fn build_references(
    synthesis: &SynthesisArtifact,
    cited: &[String],
    labels: &BTreeMap<String, String>,
    meta: &BTreeMap<String, PaperMeta>,
) -> Vec<Reference> {
    let text = |t: &Option<String>| t.as_deref().map(str::trim).filter(|t| !t.is_empty()).map(str::to_string);
    cited
        .iter()
        .map(|id| {
            let m = meta.get(id).cloned().unwrap_or_default();
            Reference {
                id: id.clone(),
                label: labels.get(id).unwrap_or(id).clone(),
                title: text(&m.title),
                authors: m.authors,
                year: m.year,
                // A paper added from disk has its path here, which is nobody else's business.
                url: text(&m.url).filter(|u| u.starts_with("https://") || u.starts_with("http://")),
                full_text: m.full_text,
                quoted: synthesis.claims.iter().any(|c| is_quoted(c, id)),
            }
        })
        .collect()
}

/// Render the `## References` block body: the papers with a checked quote first,
/// then the rest. One markdown bullet per entry, `- {label}. {title}. {url}`,
/// with missing parts left out and a note when only the abstract was at hand.
fn render_references(references: &[Reference]) -> String {
    let (quoted, cited_only): (Vec<&Reference>, Vec<&Reference>) =
        references.iter().partition(|r| r.quoted);
    let mut blocks = vec![format!(
        "In the text, {CITED_ONLY_MARK} marks a paper with no checked quote for that finding. \
         {UNQUOTED_FIGURE_MARK} marks a sentence with a figure that is in none of the checked \
         quotes for its findings from the papers it cites or, with no citation, in no finding at \
         all. No mark does not mean checked: of a sentence with no citation only the figures \
         were looked up."
    )];
    for (heading, group) in [("Quoted", quoted), ("Cited, not quoted", cited_only)] {
        if group.is_empty() {
            continue;
        }
        let lines: Vec<String> = group
            .iter()
            .map(|r| {
                let title = r.title.as_ref().filter(|t| **t != r.label);
                let parts = [Some(&r.label), title, r.url.as_ref()];
                let parts: Vec<&str> = parts.into_iter().flatten().map(String::as_str).collect();
                let text = if r.full_text == Some(false) { " (abstract only)" } else { "" };
                format!("- {}{text}", parts.join(". "))
            })
            .collect();
        blocks.push(format!("### {heading}\n\n{}", lines.join("\n")));
    }
    blocks.join("\n\n")
}

/// Apply author-year citations to a v2/v3 synthesis artifact in place.
///
/// 1. Sets `Claim.citation` for every claim with sources (fork 3).
/// 2. Replaces `[Cx]` markers in `narrative` and each `narrative_statements[].text`
///    with author-year groups (fork 1).
/// 3. Appends a `## References` section to `narrative` (fork 2).
///
/// Returns the reference entries and the internal ids still left in the prose
/// (see [`leftover_ids`]).
///
/// Caller MUST gate this on `V2LitReview`/`V3LitReviewLong` — running it on v1
/// would mutate byte-identical output.
pub fn apply_author_year_citations(
    synthesis: &mut SynthesisArtifact,
    meta: &BTreeMap<String, PaperMeta>,
) -> Citations {
    // One label per paper, shared by claims, prose and references.
    let cited = cited_sources(synthesis);
    let labels = assign_labels(&cited, meta);

    // 1. Per-claim citation string (fork 3).
    for claim in &mut synthesis.claims {
        if let Some(citation) = cite_group(&pairs_of(claim), &labels) {
            claim.citation = Some(citation);
        }
    }

    // Snapshot each claim's papers by index for [Cx] resolution.
    let claim_pairs: Vec<Vec<Pair>> = synthesis.claims.iter().map(pairs_of).collect();

    let terms = source_terms(synthesis, meta);

    // 2. Replace inline markers in the narrative and its parsed statements (fork 1).
    let marked = mark_unquoted_figures(&synthesis.narrative, &synthesis.claims);
    let render = |marked: &str| {
        let prose = replace_markers(marked, &claim_pairs, &labels, &terms);
        name_findings(&prose, &terms, &claim_pairs)
    };
    synthesis.narrative = render(&marked);
    for stmt in &mut synthesis.narrative_statements {
        let marked = mark_unquoted_figures(&stmt.text, &synthesis.claims);
        stmt.text = render(&marked);
    }

    let leftover_ids = leftover_ids(&synthesis.narrative, &terms, &claim_pairs);

    // 3. Append a References section (fork 2).
    let references = build_references(synthesis, &cited, &labels, meta);
    if !references.is_empty() {
        if !synthesis.narrative.is_empty() {
            synthesis.narrative.push_str("\n\n");
        }
        synthesis.narrative.push_str("## References\n\n");
        synthesis.narrative.push_str(&render_references(&references));
    }
    let unknown_papers = cited.into_iter().filter(|id| !meta.contains_key(id)).collect();
    Citations { references, leftover_ids, unknown_papers }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ttd::artifact::NarrativeStatement;

    fn meta(authors: &[&str], year: Option<i64>) -> PaperMeta {
        PaperMeta {
            authors: authors.iter().map(|s| s.to_string()).collect(),
            year,
            title: Some("A Study of Things".to_string()),
            url: Some("https://arxiv.org/abs/2105.14103".to_string()),
            full_text: Some(true),
        }
    }

    fn claim(text: &str, sources: &[&str]) -> Claim {
        Claim {
            text: text.to_string(),
            agreement_level: None,
            sources: sources.iter().map(|s| s.to_string()).collect(),
            counterarguments: vec![],
            support_level: None,
            evidence_grade: None,
            method: None,
            year: None,
            lineage: None,
            quotes: sources.iter().map(|s| quote(s, "verified")).collect(),
            node_refs: vec![],
            citation: None,
        }
    }

    fn quote(source: &str, status: &str) -> ClaimQuote {
        serde_yaml::from_str(&format!("{{source: '{source}', text: one two three four five six seven eight nine ten, status: {status}}}"))
            .unwrap()
    }

    fn artifact_with(claims: Vec<Claim>, narrative: &str) -> SynthesisArtifact {
        let mut a = SynthesisArtifact::new("s", "r", "q", "model", "v2/lit-review");
        a.claims = claims;
        a.narrative = narrative.to_string();
        a
    }

    #[test]
    fn surname_handles_both_name_orders() {
        assert_eq!(surname("Alice Smith"), "Smith");
        assert_eq!(surname("Smith, Alice"), "Smith");
        assert_eq!(surname("Plato"), "Plato");
        assert_eq!(surname("  Bob  Q.  Jones  "), "Jones");
    }

    #[test]
    fn author_year_pluralisation() {
        assert_eq!(
            render_author_year(&meta(&["Alice Smith"], Some(2021))).as_deref(),
            Some("Smith, 2021")
        );
        assert_eq!(
            render_author_year(&meta(&["Alice Smith", "Bob Jones"], Some(2021))).as_deref(),
            Some("Smith & Jones, 2021")
        );
        assert_eq!(
            render_author_year(&meta(&["A S", "B J", "C K"], Some(2021))).as_deref(),
            Some("S et al., 2021")
        );
        // Missing year renders n.d.
        assert_eq!(
            render_author_year(&meta(&["Alice Smith"], None)).as_deref(),
            Some("Smith, n.d.")
        );
        // No authors → None (caller falls back to source id).
        assert_eq!(render_author_year(&meta(&[], Some(2021))), None);
    }

    /// Two papers with the same first author and year stay two papers, in one
    /// citation, across the prose and in the reference list.
    #[test]
    fn papers_that_share_a_label_get_letters() {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["A Wang", "B", "C"], Some(2026)));
        m.insert("arxiv:s2".to_string(), meta(&["D Wang", "E", "F"], Some(2026)));
        m.insert("arxiv:s3".to_string(), meta(&["Bob Jones"], Some(2020)));
        let mut art = artifact_with(
            // s2 comes first in the reference list, so it takes the "a".
            vec![claim("one", &["arxiv:s2", "arxiv:s1"]), claim("two", &["arxiv:s1", "arxiv:s3"])],
            "Both [C1]. One [C2].",
        );
        apply_author_year_citations(&mut art, &m);
        assert_eq!(
            art.claims[0].citation.as_deref(),
            Some("(Wang et al., 2026a; Wang et al., 2026b)")
        );
        let (prose, refs) = art.narrative.split_once("## References").unwrap();
        assert!(prose.contains("One (Wang et al., 2026b; Jones, 2020)."), "{prose}");
        assert_eq!(refs.matches("- Wang et al., 2026a.").count(), 1, "{refs}");
        assert_eq!(refs.matches("- Wang et al., 2026b.").count(), 1, "{refs}");
    }

    /// Only a quote that passed the check, from that paper and for that claim,
    /// clears the mark.
    #[test]
    fn papers_with_no_checked_quote_are_marked() {
        let mut m = BTreeMap::new();
        for (id, name) in [("p1", "A Smith"), ("p2", "B Jones"), ("p3", "C Brown")] {
            m.insert(id.to_string(), meta(&[name], Some(2020)));
        }
        m.get_mut("p2").unwrap().full_text = Some(false);
        let mut one = claim("one", &["p1", "p2"]);
        one.quotes = vec![quote("p1", "verified"), quote("p2", "absent")];
        let mut two = claim("two", &["p1", "p3"]);
        two.quotes.clear();
        let mut art = artifact_with(vec![one, two], "First [C1]. Second [C2]. Both [C2, C1].");
        let citations = apply_author_year_citations(&mut art, &m);

        let (prose, refs) = art.narrative.split_once("## References").unwrap();
        assert_eq!(
            prose.trim(),
            "First (Smith, 2020; Jones, 2020†). Second (Smith, 2020†; Brown, 2020†). \
             Both (Smith, 2020; Brown, 2020†; Jones, 2020†)."
        );
        assert_eq!(art.claims[0].citation.as_deref(), Some("(Smith, 2020; Jones, 2020†)"));
        let (quoted, cited_only) = refs.split_once("### Cited, not quoted").unwrap();
        assert!(quoted.contains("### Quoted\n\n- Smith, 2020."), "{refs}");
        assert!(cited_only.contains("- Jones") && cited_only.contains("- Brown"), "{refs}");
        assert_eq!(refs.matches("(abstract only)").count(), 1, "{refs}");
        assert_eq!(
            citations.references.iter().map(|r| r.quoted).collect::<Vec<_>>(),
            [true, false, false]
        );
        assert_eq!(count_quoted(&art), (1, 4));
    }

    /// A few checked words are not a passage.
    #[test]
    fn a_short_quote_does_not_count() {
        let mut one = claim("one", &["p1"]);
        assert!(is_quoted(&one, "p1"));
        one.quotes[0].text = "one two three four five six seven eight nine".into();
        assert!(!is_quoted(&one, "p1"));
    }

    #[test]
    fn figures_are_read_one_way_and_names_are_not_figures() {
        let list = |t: &str| figures(t).into_iter().collect::<Vec<_>>();
        assert_eq!(list("2,071 items, 45.70%, 6–12% and 2.91x."), ["12", "2.91", "2071", "45.7", "6"]);
        assert!(list("Mem0, GPT-4, WikiText-2 and 2WikiMultiHop in 2026.").is_empty());
    }

    #[test]
    fn only_a_bare_year_is_a_year() {
        let list = |t: &str| figures(t).into_iter().collect::<Vec<_>>();
        for (text, figure) in [("19.5% more", "19.5"), ("20.3 points", "20.3"), ("2048 tokens", "2048"),
            ("context of 2000 tokens", "2000"), ("to 2000 agents", "2000"), ("2024%", "2024"),
            ("2024x", "2024"), ("at 1,950", "1950"), ("1949 items", "1949"), ("2036 items", "2036")] {
            assert_eq!(list(text), [figure], "{text}");
        }
        for text in ["the 2024 survey", "a 2025 benchmark", "between 2023 and 2025", "during 2024",
            "In 2026 the field grew. Lee (2025) and 2019-era work"] {
            assert!(list(text).is_empty(), "{text}");
        }
    }

    /// A quote too short to count does not vouch for a figure either.
    #[test]
    fn a_short_quote_does_not_vouch_for_a_figure() {
        let mut one = claim("one", &["p1"]);
        one.quotes[0].text = "It rose by 45.7 percent".into();
        assert!(mark_unquoted_figures("It rose 45.7% [C1].", &[one]).contains(UNQUOTED_FIGURE_MARK));
    }

    /// The mark shows when no quote holds a figure, and only then.
    #[test]
    fn a_figure_in_no_quote_is_marked() {
        let mut m = BTreeMap::new();
        m.insert("p1".to_string(), meta(&["A Smith"], Some(2020)));
        m.insert("p2".to_string(), meta(&["B Jones"], Some(2020)));
        let mut one = claim("one", &["p1"]);
        one.quotes[0].text = "It rose by 45.7 percent in all of the ten tests".into();
        let mut two = claim("two", &["p2"]);
        two.quotes.clear();
        let raw = "It rose 45.70% [C1]. It worked in 252 of 270 tries [C1], they say.\n\n\
                   It rose [C1]. It fell 9% [C2].";
        let mut art = artifact_with(vec![one, two], raw);
        apply_author_year_citations(&mut art, &m);
        assert_eq!(
            art.narrative.split("\n\n## References").next().unwrap(),
            "It rose 45.70% (Smith, 2020). It worked in 252 of 270 tries (Smith, 2020)‡, they say.\n\n\
             It rose (Smith, 2020). It fell 9% (Jones, 2020†)‡."
        );
    }

    /// Smith is C1 and Jones is C2.
    fn render_prose(narrative: &str, claim_1: &str) -> (String, Vec<String>) {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["Alice Smith"], Some(2021)));
        m.insert("arxiv:s2".to_string(), meta(&["Bob Jones"], Some(2020)));
        let mut art = artifact_with(
            vec![claim(claim_1, &["arxiv:s1"]), claim("two", &["arxiv:s2"])],
            narrative,
        );
        let leftover = apply_author_year_citations(&mut art, &m).leftover_ids;
        let prose = art.narrative.split("\n\n## References").next().unwrap().to_string();
        (prose, leftover)
    }

    /// A claim id keeps its citation when a plan id shares the bracket.
    #[test]
    fn mixed_brackets_keep_the_citation_and_lose_the_plan_id() {
        for (raw, want) in [
            ("It is open [C1, T2].", "It is open (Smith, 2021)."),
            ("It is open (C1; PT1 and C2).", "It is open (Smith, 2021; Jones, 2020)."),
            ("One tension (T1) runs on [T2].", "One tension runs on."),
            ("It wins [T1][C1].", "It wins (Smith, 2021)."),
            ("So **(T1) whether it scales** is open.", "So **whether it scales** is open."),
            ("A **bold**[T1] word and (T1) [C1].", "A **bold** word and (Smith, 2021)."),
        ] {
            assert_eq!(render_prose(raw, "one"), (want.to_string(), vec![]));
        }
    }

    #[test]
    fn an_id_that_names_what_follows_stays() {
        let (prose, leftover) = render_prose("One is marked [T2]: who writes.", "one");
        assert_eq!((prose.as_str(), leftover), ("One is marked [T2]: who writes.", vec!["T2".to_string()]));
    }

    /// Ids in running text cannot be cut safely, so they are reported.
    #[test]
    fn bare_ids_are_reported_and_left() {
        let raw = "This is T1. T1 and (C2 shows more) stay, as does [C9, T2].";
        let (prose, leftover) = render_prose(raw, "one");
        assert_eq!(prose, raw.replace("(C2", "(finding 2"));
        assert_eq!(leftover, ["C9", "T1", "T2"]);
    }

    /// The review numbers its findings, so the number means something to a reader.
    #[test]
    fn a_claim_id_in_running_text_becomes_its_finding() {
        for (raw, want) in [
            ("In C2 it fails. C1 and C2 differ.", "In finding 2 it fails. Finding 1 and finding 2 differ."),
            ("What claim C2 says, and findings C1 and more.", "What claim 2 says, and findings 1 and more."),
            ("See C2's rate and C1a.", "See finding 2's rate and finding 1."),
            ("C1b and C2f and C0 stay.", "C1b and C2f and C0 stay."),
        ] {
            assert_eq!(render_prose(raw, "one").0, want);
        }
        assert_eq!(render_prose("The C2 protein.", "C2 is a protein").0, "The C2 protein.");
    }

    #[test]
    fn a_bracket_may_name_a_cited_paper_by_its_id() {
        assert_eq!(render_prose("It works [C1, arxiv:s2].", "one").0, "It works (Smith, 2021; Jones, 2020).");
        let unknown = "It works [C1, arxiv:s9].";
        assert_eq!(render_prose(unknown, "one").0, "It works [finding 1, arxiv:s9].");
    }

    /// Issue 53: "the remaining ~43%" was in no claim.
    #[test]
    fn a_figure_with_no_citation_is_marked_when_no_finding_has_it() {
        let claim = "Misalignment is 36.9% of failures.";
        for (raw, want) in [
            ("The remaining ~43% are other failures.", "The remaining ~43% are other failures‡."),
            ("So 36.9% is a lot.", "So 36.9% is a lot."),
            ("Section 3 and Sections 4 to 7 hold 12 cells.", "Section 3 and Sections 4 to 7 hold 12 cells‡."),
            ("Section 3 and Sections 4 to 7 hold it, says 2024.", "Section 3 and Sections 4 to 7 hold it, says 2024."),
            ("## 43 ways\n\nNone.", "## 43 ways\n\nNone."),
            ("3. **Do it?** Yes.\n4. No.", "3. **Do it?** Yes.\n4. No."),
            ("  3. It has 12 cells.", "  3. It has 12 cells‡."),
        ] {
            assert_eq!(render_prose(raw, claim).0, want);
        }
    }

    /// The same letters can be a term in the papers.
    #[test]
    fn terms_from_the_papers_are_not_internal_ids() {
        let raw = "Relaxation time (T1) is short, says T1 work [C1].";
        let (prose, leftover) = render_prose(raw, "T1 is short");
        assert_eq!(prose, "Relaxation time (T1) is short, says T1 work (Smith, 2021).");
        assert!(leftover.is_empty(), "{leftover:?}");
    }

    /// "The first system … " must not carry the papers of the other three.
    #[test]
    fn a_letter_cites_one_paper_of_a_claim() {
        let m: BTreeMap<String, PaperMeta> = ["Yang", "Kim", "Li", "Mao"]
            .iter()
            .map(|name| (format!("arxiv:{name}"), meta(&[name], Some(2025))))
            .collect();
        let sources = ["arxiv:Yang", "arxiv:Kim", "arxiv:Yang", "arxiv:Li", "arxiv:Mao"];
        for (marker, want) in [
            ("[C1a]", "(Yang, 2025)"),
            // A repeated source does not shift the letters.
            ("[C1c]", "(Li, 2025)"),
            ("[C1a, C1d]", "(Yang, 2025; Mao, 2025)"),
            ("[C1ad]", "(Yang, 2025; Mao, 2025)"),
            ("[C1]", "(Yang, 2025; Kim, 2025; Li, 2025; Mao, 2025)"),
            // No paper has this letter, so the claim is cited as a whole.
            ("[C1z]", "(Yang, 2025; Kim, 2025; Li, 2025; Mao, 2025)"),
            ("[C1b, T2]", "(Kim, 2025)"),
        ] {
            let mut art = artifact_with(vec![claim("one", &sources)], &format!("It holds {marker}."));
            let leftover = apply_author_year_citations(&mut art, &m).leftover_ids;
            let prose = art.narrative.split("\n\n## References").next().unwrap();
            assert_eq!(prose, format!("It holds {want}."), "{marker}");
            assert!(leftover.is_empty(), "{marker}: {leftover:?}");
        }
    }

    /// C3a is a protein and C2f a block of a neural network. Claims 1 and 2 exist.
    #[test]
    fn a_term_with_a_letter_is_not_a_citation() {
        for (raw, left) in [
            ("The bottleneck (C2f) helps.", vec![]),
            ("The peptide (C3a) and C2f blocks rise.", vec![]),
        ] {
            assert_eq!(render_prose(raw, "one"), (raw.to_string(), left));
        }
        // Claim 2 has a paper "a", so this is a marker that lost its bracket.
        assert_eq!(render_prose("As C2a shows, it rises.", "one").0, "As finding 2 shows, it rises.");
    }

    /// The quote of a paper that the sentence does not cite proves nothing about it.
    #[test]
    fn a_figure_is_looked_up_in_the_cited_paper_only() {
        let mut one = claim("one", &["p1", "p2"]);
        one.quotes[1].text = "It rose by 45.7 percent in all of the ten tests".into();
        for (marker, marked) in
            [("[C1]", false), ("[C1b]", false), ("[C1a]", true), ("[C1a; C1b]", false), ("[C1a and C1a]", true)]
        {
            let text = mark_unquoted_figures(&format!("It rose 45.7% {marker}."), &[one.clone()]);
            assert_eq!(text.contains(UNQUOTED_FIGURE_MARK), marked, "{text}");
        }
    }

    #[test]
    fn letter_suffixes_run_past_z() {
        assert_eq!([0, 25, 26, 27].map(letter_suffix), ["a", "z", "aa", "ab"]);
    }

    #[test]
    fn replaces_inline_markers_with_author_year() {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["Alice Smith"], Some(2021)));
        m.insert("arxiv:s2".to_string(), meta(&["Bob Jones"], Some(2020)));

        let mut art = artifact_with(
            vec![claim("c1", &["arxiv:s1"]), claim("c2", &["arxiv:s2"])],
            "First finding [C1]. Second finding [C2]. Both agree [C1, C2].",
        );
        apply_author_year_citations(&mut art, &m);

        // The narrative body (before the appended References block) has markers
        // replaced and no raw [Cx] left.
        let body = art.narrative.split("\n\n## References").next().unwrap();
        assert!(body.contains("(Smith, 2021)"), "body: {body}");
        assert!(body.contains("(Jones, 2020)"), "body: {body}");
        assert!(body.contains("(Smith, 2021; Jones, 2020)"), "body: {body}");
        assert!(!body.contains("[C1]"), "raw markers must be replaced: {body}");
        assert!(!body.contains("[C2]"), "raw markers must be replaced: {body}");
    }

    #[test]
    fn sets_per_claim_citation_and_appends_references() {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["Alice Smith"], Some(2021)));

        let mut art = artifact_with(vec![claim("c1", &["arxiv:s1"])], "A finding [C1].");
        apply_author_year_citations(&mut art, &m);

        assert_eq!(art.claims[0].citation.as_deref(), Some("(Smith, 2021)"));
        assert!(
            art.narrative.contains("## References"),
            "References section must be appended: {}",
            art.narrative
        );
        assert!(
            art.narrative.contains("Smith, 2021"),
            "reference entry must carry author-year: {}",
            art.narrative
        );
        assert!(
            art.narrative.contains("https://arxiv.org/abs/2105.14103"),
            "reference entry must carry the url/arxiv link: {}",
            art.narrative
        );
    }

    #[test]
    fn unknown_source_falls_back_to_raw_id_not_dropped() {
        let m: BTreeMap<String, PaperMeta> = BTreeMap::new(); // no metadata at all
        let mut art = artifact_with(vec![claim("c1", &["arxiv:s9"])], "Finding [C1].");
        apply_author_year_citations(&mut art, &m);

        // Citation still rendered with the raw id — traceable, never silently empty.
        assert_eq!(art.claims[0].citation.as_deref(), Some("(arxiv:s9)"));
        let body = art.narrative.split("\n\n## References").next().unwrap();
        assert!(body.contains("(arxiv:s9)"), "body: {body}");
    }

    #[test]
    fn non_citation_brackets_are_left_untouched() {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["Alice Smith"], Some(2021)));
        let mut art = artifact_with(
            vec![claim("c1", &["arxiv:s1"])],
            "A finding [C1] with an aside [see note] and an array index [0].",
        );
        apply_author_year_citations(&mut art, &m);
        let body = art.narrative.split("\n\n## References").next().unwrap();
        assert!(body.contains("[see note]"), "non-marker bracket kept: {body}");
        assert!(body.contains("[0]"), "non-marker bracket kept: {body}");
        assert!(body.contains("(Smith, 2021)"), "real marker replaced: {body}");
    }

    #[test]
    fn narrative_statements_text_transformed_consistently() {
        let mut m = BTreeMap::new();
        m.insert("arxiv:s1".to_string(), meta(&["Alice Smith"], Some(2021)));
        let mut art = artifact_with(vec![claim("c1", &["arxiv:s1"])], "A finding [C1].");
        art.narrative_statements = vec![NarrativeStatement {
            text: "A finding [C1].".to_string(),
            claim_refs: vec!["C1".to_string()],
            expert_refs: vec![],
        }];
        apply_author_year_citations(&mut art, &m);

        assert!(
            art.narrative_statements[0].text.contains("(Smith, 2021)"),
            "statement text must be transformed: {}",
            art.narrative_statements[0].text
        );
        assert!(
            !art.narrative_statements[0].text.contains("[C1]"),
            "statement marker must be replaced"
        );
        // claim_refs (machine link) survives the transform.
        assert_eq!(art.narrative_statements[0].claim_refs, vec!["C1".to_string()]);
    }
}
