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
//!   consistent with `narrative`.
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

use crate::ttd::artifact::SynthesisArtifact;
use crate::ttd::emit::Reference;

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
/// reference-list order. A paper with no usable metadata keeps its raw id, so
/// the citation stays traceable.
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
                labels.insert(sid.clone(), sid.clone());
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

/// Render a parenthesised citation group for a set of source ids, e.g.
/// `"(Smith et al., 2021; Jones, 2020)"`. Order follows `source_ids`; duplicate
/// ids are dropped. Returns `None` when `source_ids` is empty.
fn cite_group(source_ids: &[String], labels: &BTreeMap<String, String>) -> Option<String> {
    let mut seen: Vec<&String> = Vec::new();
    let mut parts: Vec<&str> = Vec::new();
    for sid in source_ids {
        if !seen.contains(&sid) {
            seen.push(sid);
            parts.push(labels.get(sid).unwrap_or(sid));
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(format!("({})", parts.join("; ")))
}

/// An id the pipeline uses inside itself and a reader never sees defined.
#[derive(Debug, Clone, Copy, PartialEq)]
enum InternalId {
    /// `C7`: a claim, by its place in the list (from 1).
    Claim(usize),
    /// `T2` or `PT1`: a tension or a thread in the narrative plan.
    Plan,
}

fn parse_internal_id(token: &str) -> Option<InternalId> {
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

/// The words of `text`, in order, for finding ids.
fn tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
}

/// Tokens that look like internal ids but come from the papers: "T1" is also a
/// kind of MRI scan and "C3" a protein. They are read from the claims, their
/// quotes and the titles.
fn source_terms(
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
        .filter(|t| parse_internal_id(t).is_some())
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
/// there a source term (see [`source_terms`]) also leaves the text alone.
fn render_marker(
    bracket: &str,
    round: bool,
    claim_sources: &[Vec<String>],
    labels: &BTreeMap<String, String>,
    terms: &BTreeSet<String>,
) -> Option<String> {
    let mut sources: Vec<String> = Vec::new();
    let mut plan_ids = false;
    for id in bracket.split([',', ';']).flat_map(|part| part.split(" and ")) {
        let id = id.trim();
        if round && terms.contains(id) {
            return None;
        }
        match parse_internal_id(id)? {
            InternalId::Claim(n) => {
                let cited = claim_sources.get(n.checked_sub(1)?)?;
                sources.extend(cited.iter().cloned());
            }
            InternalId::Plan => plan_ids = true,
        }
    }
    cite_group(&sources, labels).or_else(|| plan_ids.then(String::new))
}

/// Replace every bracket of internal ids in `text`: `[C1, C3]` with its
/// author-year group, `[C7, T2]` with the group for C7, `(T1)` with nothing.
///
/// Any other bracket (e.g. `[note]`), and one that resolves to no sources, is
/// left verbatim — the transform never drops non-citation text.
fn replace_markers(
    text: &str,
    claim_sources: &[Vec<String>],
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
            render_marker(&inner[..close], round, claim_sources, labels, terms)
                .map(|citation| (citation, close))
        });
        match resolved {
            Some((citation, close)) => {
                if citation.is_empty() {
                    out.truncate(out.trim_end_matches(' ').len());
                }
                out.push_str(&citation);
                rest = &inner[close + 1..];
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

/// Internal ids still in the prose after the brackets are resolved, sorted and
/// without repeats. They sit in running text ("this is T1"), where cutting them
/// would break the sentence, so they are reported and not removed.
fn leftover_ids(prose: &str, terms: &BTreeSet<String>) -> Vec<String> {
    let found: BTreeSet<&str> = tokens(prose)
        .filter(|t| parse_internal_id(t).is_some() && !terms.contains(*t))
        .collect();
    found.into_iter().map(str::to_string).collect()
}

/// Build one reference entry per cited paper, in the order given.
fn build_references(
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
                url: text(&m.url),
                full_text: m.full_text,
            }
        })
        .collect()
}

/// Render the `## References` block body, one markdown bullet per entry:
/// `- {label}. {title}. {url}`, with missing parts left out.
fn render_references(references: &[Reference]) -> String {
    let lines: Vec<String> = references
        .iter()
        .map(|r| {
            let parts = [Some(&r.label), r.title.as_ref(), r.url.as_ref()];
            let parts: Vec<&str> = parts.into_iter().flatten().map(String::as_str).collect();
            format!("- {}", parts.join(". "))
        })
        .collect();
    lines.join("\n")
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
        if let Some(citation) = cite_group(&claim.sources, &labels) {
            claim.citation = Some(citation);
        }
    }

    // Snapshot each claim's sources by index for [Cx] resolution.
    let claim_sources: Vec<Vec<String>> =
        synthesis.claims.iter().map(|c| c.sources.clone()).collect();

    let terms = source_terms(synthesis, meta);

    // 2. Replace inline markers in the narrative and its parsed statements (fork 1).
    synthesis.narrative = replace_markers(&synthesis.narrative, &claim_sources, &labels, &terms);
    for stmt in &mut synthesis.narrative_statements {
        stmt.text = replace_markers(&stmt.text, &claim_sources, &labels, &terms);
    }

    let leftover_ids = leftover_ids(&synthesis.narrative, &terms);

    // 3. Append a References section (fork 2).
    let references = build_references(&cited, &labels, meta);
    if !references.is_empty() {
        if !synthesis.narrative.is_empty() {
            synthesis.narrative.push_str("\n\n");
        }
        synthesis.narrative.push_str("## References\n\n");
        synthesis.narrative.push_str(&render_references(&references));
    }
    Citations { references, leftover_ids }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ttd::artifact::{Claim, NarrativeStatement, SynthesisArtifact};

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
            quotes: vec![],
            node_refs: vec![],
            citation: None,
        }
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
        ] {
            assert_eq!(render_prose(raw, "one"), (want.to_string(), vec![]));
        }
    }

    /// Ids in running text cannot be cut safely, so they are reported.
    #[test]
    fn bare_ids_are_reported_and_left() {
        let raw = "This is T1. T1 and (C2 shows more) stay, as does [C9, T2].";
        let (prose, leftover) = render_prose(raw, "one");
        assert_eq!(prose, raw);
        assert_eq!(leftover, ["C2", "C9", "T1", "T2"]);
    }

    /// The same letters can be a term in the papers.
    #[test]
    fn terms_from_the_papers_are_not_internal_ids() {
        let raw = "Relaxation time (T1) is short, says T1 work [C1].";
        let (prose, leftover) = render_prose(raw, "T1 is short");
        assert_eq!(prose, "Relaxation time (T1) is short, says T1 work (Smith, 2021).");
        assert!(leftover.is_empty(), "{leftover:?}");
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
