//! Renders `review.md`, the file a person reads.
//!
//! It is built in code from the finished artifact, with no model call. The text
//! comes first, under a few lines that say what was asked, who wrote it, what the
//! run lost and what the marks mean. How far to trust it, the findings and their
//! quotes come after it.

use crate::ttd::artifact::{Claim, SynthesisArtifact};
use crate::ttd::citations::{
    CITED_ONLY_MARK, InternalId, MIN_QUOTE_WORDS, UNQUOTED_FIGURE_MARK, count_quoted,
    claim_papers, is_passage, is_quoted, parse_claim_marker, parse_internal_id, pick,
};
use crate::ttd::emit::{Reference, ReviewHeader};
use crate::ttd::engine::count_sentences;
use crate::ttd::prose_check::ProseCheck;

/// Render the whole review.
///
/// `synthesis` must already carry its author-year citations, so that the
/// narrative ends with the reference list.
pub fn render_review(
    synthesis: &SynthesisArtifact,
    header: &ReviewHeader,
    references: &[Reference],
) -> String {
    let mut sections = vec![
        format!("# {}", one_line(&header.question)),
        format!(
            "AI wrote this literature review on {}. No person has checked it. {}. Run: `{}`.",
            synthesis.generated_at.format("%-d %B %Y"),
            if header.models.draft == header.models.merge {
                format!("Model: {}", header.models.draft)
            } else {
                format!("Drafts: {}. Final text: {}", header.models.draft, header.models.merge)
            },
            header.run.id,
        ),
    ];
    sections.extend(losses(&header.run.losses));
    sections.push(format!(
        "{CITED_ONLY_MARK} marks a paper with no checked quote for the point, and \
         {UNQUOTED_FIGURE_MARK} a figure to look up before you use it. \
         [How far to trust this review](#how-far-to-trust-this-review) comes after the text."
    ));
    // The narrative ends with the reference list, and everything else goes before that.
    let narrative = synthesis.narrative.trim();
    let split = narrative.rfind("## References").unwrap_or(narrative.len());
    let (prose, reference_list) = narrative.split_at(split);
    sections.push(prose.trim().to_string());
    sections.push(trust_section(synthesis, header, references));
    sections.extend(notes(&header.run.notes));
    sections.push(findings_table(synthesis));
    sections.extend(open_questions(synthesis, references));
    sections.push(findings_in_full(synthesis, references, header.run.prose_check.as_ref()));
    sections.push(reference_list.to_string());
    sections.retain(|s| !s.is_empty());
    sections.join("\n\n") + "\n"
}

/// One row per finding, in full: a later sentence can take back the first. The
/// number links to its quotes.
fn findings_table(synthesis: &SynthesisArtifact) -> String {
    if synthesis.claims.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "## Findings at a glance".to_string(),
        String::new(),
        "The number leads to the quotes for that finding. A model, not a person, rated the \
         support and the evidence."
            .to_string(),
        String::new(),
        "| | Finding | Support | Evidence | Papers with a checked quote |".to_string(),
        "| --- | --- | --- | --- | --- |".to_string(),
    ];
    for (i, claim) in synthesis.claims.iter().enumerate() {
        let quoted = claim.sources.iter().filter(|s| is_quoted(claim, s)).count();
        let n = i + 1;
        lines.push(format!(
            "| [{n}](#finding-{n}) | {} | {} | {} | {} of {} |",
            table_cell(&claim.text),
            table_cell(claim.support_level.as_deref().unwrap_or("not rated")),
            table_cell(claim.evidence_grade.as_deref().unwrap_or("not rated")),
            if quoted == 0 { "**none**".to_string() } else { quoted.to_string() },
            claim.sources.len(),
        ));
    }
    lines.join("\n")
}

/// Disagreements, minority views, uncertainties and gaps, as the run listed them.
fn open_questions(synthesis: &SynthesisArtifact, references: &[Reference]) -> Option<String> {
    let label = |id: &String| {
        references.iter().find(|r| r.id == *id).map_or(id.clone(), |r| r.label.clone())
    };
    let minority = synthesis.minority_reports.iter().map(|m| {
        let holders: Vec<String> = m.source_ids.iter().map(label).collect();
        format!("{} ({})", m.perspective, holders.join("; "))
    });
    let gaps = synthesis.gaps.iter().map(|g| g.description.clone());
    let groups: [(&str, Vec<String>); 4] = [
        ("Where the papers disagree", synthesis.areas_of_disagreement.clone()),
        ("Minority views", minority.collect()),
        ("What is uncertain", synthesis.uncertainties.clone()),
        ("Gaps in the papers this run read", gaps.collect()),
    ];
    let blocks: Vec<String> = groups
        .into_iter()
        .filter(|(_, items)| !items.is_empty())
        .map(|(heading, items)| {
            let items: Vec<String> = items
                .iter()
                .map(|item| format!("- {}", link_findings(&one_line(item), synthesis)))
                .collect();
            format!("### {heading}\n\n{}", items.join("\n"))
        })
        .collect();
    (!blocks.is_empty()).then(|| format!("## Disagreements and gaps\n\n{}", blocks.join("\n\n")))
}

/// Turn each claim id into a link to that finding: `(C5, C7)` becomes
/// "(finding 5, finding 7)". An id that is also a word in the findings or their
/// quotes, or that matches no finding, stays as it is.
fn link_findings(text: &str, synthesis: &SynthesisArtifact) -> String {
    let is_id_char = |c: char| c.is_alphanumeric() || c == '_';
    let in_papers = |token: &str| {
        let texts = synthesis
            .claims
            .iter()
            .flat_map(|c| std::iter::once(&c.text).chain(c.quotes.iter().map(|q| &q.text)));
        texts.into_iter().any(|t| t.split(|c| !is_id_char(c)).any(|word| word == token))
    };
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find(is_id_char) {
        let (before, from) = rest.split_at(start);
        let end = from.find(|c| !is_id_char(c)).unwrap_or(from.len());
        let (token, after) = from.split_at(end);
        out.push_str(before);
        match parse_internal_id(token) {
            Some(InternalId::Claim(n))
                if (1..=synthesis.claims.len()).contains(&n) && !in_papers(token) =>
            {
                out.push_str(&format!("[finding {n}](#finding-{n})"));
            }
            _ => out.push_str(token),
        }
        rest = after;
    }
    out + rest
}

/// Every finding in full, with its checked quotes and the papers that have none.
fn findings_in_full(
    synthesis: &SynthesisArtifact,
    references: &[Reference],
    check: Option<&ProseCheck>,
) -> String {
    if synthesis.claims.is_empty() {
        return String::new();
    }
    let findings = synthesis.claims.iter().enumerate();
    let blocks: Vec<String> =
        findings
            .map(|(i, claim)| {
                let mut block = finding_in_full(i + 1, claim, references);
                for why in check.map(|c| c.corrections_to(i + 1)).unwrap_or_default() {
                    block += &format!("\n\n**A sentence on this finding was corrected:** {}", name_papers(&one_line(why), i + 1, synthesis, references));
                }
                block
            })
            .collect();
    format!(
        "## Findings and their quotes\n\nFinding 1 is claim `C1` in `synthesis.yaml`, and so on.\n\n{}",
        blocks.join("\n\n")
    )
}

/// Put the paper's label in place of its marker: "C7d says" becomes "Yang et al.,
/// 2026 says". Without a letter it is read as ours only when it names `finding`
/// itself: papers call their own conditions "C1" and "C2".
fn name_papers(text: &str, finding: usize, synthesis: &SynthesisArtifact, references: &[Reference]) -> String {
    let is_id_char = |c: char| c.is_alphanumeric() || c == '_';
    let name = |token: &str| {
        let (n, letters) = parse_claim_marker(token)?;
        let papers = claim_papers(synthesis.claims.get(n.checked_sub(1)?)?);
        if letters.is_empty() {
            return (n == finding).then(|| format!("finding {n}"));
        }
        if letters.bytes().any(|b| usize::from(b - b'a') >= papers.len()) {
            return None;
        }
        let label = |id: &&str| references.iter().find(|r| r.id == *id).map(|r| r.label.clone());
        let labels: Option<Vec<String>> = pick(&papers, letters).iter().map(label).collect();
        labels.map(|l| l.join(" and "))
    };
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find(is_id_char) {
        let (before, from) = rest.split_at(start);
        let (token, after) = from.split_at(from.find(|c| !is_id_char(c)).unwrap_or(from.len()));
        out.push_str(before);
        out.push_str(&name(token).unwrap_or_else(|| token.to_string()));
        rest = after;
    }
    out + rest
}

fn finding_in_full(n: usize, claim: &Claim, references: &[Reference]) -> String {
    let paper = |id: &str| match references.iter().find(|r| r.id == id) {
        Some(Reference { label, url: Some(url), .. }) => format!("[{label}]({url})"),
        Some(r) => r.label.clone(),
        None => id.to_string(),
    };
    let mut parts = vec![format!("### Finding {n}"), one_line(&claim.text)];
    let checked = claim.quotes.iter().filter(|q| q.status.as_deref() == Some("verified"));
    for quote in checked {
        let mut note = String::new();
        if quote.snapped {
            note += " The tool chose this sentence: the model's own wording was not in the paper.";
        }
        if !is_passage(quote) {
            note += " Too short to count as a passage.";
        }
        parts.push(format!("> “{}” — {}.{note}", one_line(&quote.text), paper(&quote.source)));
    }
    let cited_only: Vec<String> = claim
        .sources
        .iter()
        .filter(|s| !is_quoted(claim, s))
        .map(|s| paper(s))
        .collect();
    if !cited_only.is_empty() {
        let lead = if cited_only.len() == claim.sources.len() {
            format!("**This finding has no checked quote of {MIN_QUOTE_WORDS} words or more.** It cites")
        } else {
            "No checked quote from".to_string()
        };
        parts.push(format!("{lead}: {}.", cited_only.join("; ")));
    }
    parts.join("\n\n")
}

/// How many losses the first screen spells out.
const LOSSES_SHOWN: usize = 3;

/// What the run lost, as a quoted block.
fn losses(losses: &[String]) -> Option<String> {
    let shown = losses[..losses.len().min(LOSSES_SHOWN)].join("; ");
    let more = match losses.len().saturating_sub(LOSSES_SHOWN) {
        0 => String::new(),
        n => format!("; and {n} more, listed under `run.losses` in `synthesis.yaml`"),
    };
    (!losses.is_empty())
        .then(|| format!("> ⚠ **Lost in this run ({}):** {}{more}.", losses.len(), one_line(&shown)))
}

/// What else a reader should know, as a quoted block.
fn notes(notes: &[String]) -> Option<String> {
    let (first, rest) = notes.split_first()?;
    let mut text = one_line(first);
    for note in rest {
        let note = one_line(note);
        let mut chars = note.chars();
        let start: String = chars.next().into_iter().flat_map(char::to_uppercase).collect();
        text += &format!(". {start}{}", chars.as_str());
    }
    Some(format!("> **Also note:** {text}."))
}

/// What the reader can and cannot rely on, in counts.
fn trust_section(
    synthesis: &SynthesisArtifact,
    header: &ReviewHeader,
    references: &[Reference],
) -> String {
    let total = synthesis.claims.len();
    let unquoted: Vec<String> = synthesis
        .claims
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.sources.iter().any(|s| is_quoted(c, s)))
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    let (quoted_pairs, pairs) = count_quoted(synthesis);
    let without = match unquoted.as_slice() {
        [] => String::new(),
        [one] => format!(" Finding {one} has none."),
        [rest @ .., last] => format!(" Findings {} and {last} have none.", rest.join(", ")),
    };
    // A cited id with no stored paper has no title and no text. The notes name it.
    let held = |full: Option<bool>| {
        references.iter().filter(|r| r.title.is_some() && r.full_text == full).count()
    };
    let (full, abstracts, unknown) = (held(Some(true)), held(Some(false)), held(None));
    let cited = full + abstracts + unknown;
    let unknown = match unknown {
        0 => String::new(),
        n => format!(" For {n} it is not known what the run had."),
    };
    let collected = match header.run.papers_collected {
        Some(n) => n.to_string(),
        None => "an unknown number".to_string(),
    };
    let prose = synthesis.narrative.split("\n## References").next().unwrap_or_default();
    let sentences = count_sentences(prose);
    let mut lines = vec![
        format!(
            "- A checked quote may not support its finding. The check shows only that a passage of \
             {MIN_QUOTE_WORDS} words or more is in the paper, word for word. It does not show that \
             the finding is right, or that the passage is about the same thing. Read the two side \
             by side under [Findings and their quotes](#findings-and-their-quotes)."
        ),
        format!(
            "- Findings with a checked quote: {} of {total}.{without}",
            total - unquoted.len(),
        ),
        format!(
            "- Citations with a checked quote: {quoted_pairs} of {pairs}. Many findings cite \
             several papers and quote one."
        ),
        format!(
            "- {CITED_ONLY_MARK} in the text: this paper has no checked quote for that finding."
        ),
        format!(
            "- {UNQUOTED_FIGURE_MARK} in the text: the sentence has a figure that is in none of \
             the checked quotes for its findings from the papers it cites or, with no citation, in \
             no finding at all. Look it up before you use it."
        ),
        format!(
            "- No mark in the text does not mean checked. {} of its {sentences} sentences name no \
             paper: they are the review's own words, and only their figures were looked up.",
            sentences.saturating_sub(synthesis.narrative_statements.len()),
        ),
        format!(
            "- Papers: {collected} found in all searches, {cited} of them cited. Of those {cited}, \
             the run had the full text of {full} and only the abstract of {abstracts}.{unknown}"
        ),
    ];
    lines.extend(header.run.prose_check.as_ref().map(prose_check_line));
    format!("## How far to trust this review\n\n{}", lines.join("\n"))
}

/// What the check of the prose did, and what it left.
fn prose_check_line(check: &ProseCheck) -> String {
    let mut line = format!(
        "- After the text was written, a model compared each of its {} cited sentences with the \
         papers they cite. It corrected {}, took out {}, and took papers that do not show the \
         point out of {} more. It can miss errors. It did not change the findings below, so \
         where a finding and the text differ, trust the text.",
        check.cited_sentences, check.corrected, check.taken_out, check.citations_narrowed,
    );
    if check.adjusted > 0 {
        line += &format!(" {} other sentences were changed to fit.", check.adjusted);
    }
    if !check.doubtful.is_empty() {
        line += &format!(
            " {} failed the check and could not be corrected, but stayed in the text.",
            check.doubtful.len()
        );
    }
    if check.not_checked > 0 {
        line += &format!(" {} got no answer.", check.not_checked);
    }
    if !(check.changes.is_empty() && check.doubtful.is_empty()) {
        line += " `run.prose_check` in `synthesis.yaml` lists them.";
    }
    line
}

/// One line, with nothing in it that ends a table cell.
fn table_cell(text: &str) -> String {
    one_line(text).replace('|', "\\|")
}

/// Collapse line breaks and runs of spaces.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::ttd::citations::{PaperMeta, apply_author_year_citations};
    use crate::ttd::prose_check::ProseChange;
    use crate::ttd::emit::{Models, RunInfo, RunSettings};

    /// Finding 1 quotes Lee and only cites Roy. Finding 2 has no checked quote.
    fn render() -> String {
        let mut synthesis = SynthesisArtifact::new("s", "r", "q", "small", "v3");
        synthesis.claims = serde_yaml::from_str(
            "- text: Sharing helps. It saves 6.5% | of tokens.
  sources: [p1, p2]
  support_level: \"contested |\\nstill\"
  evidence_grade: moderate
  quotes:
  - {source: p1, text: Sharing one memory saves tokens in each of the tests., status: verified, snapped: true}
  - {source: p2, text: Invented words., status: absent}
- text: Locks are rare.
  sources: [p2]
  quotes:
  - {source: p2, text: Locks are, status: verified}
",
        )
        .unwrap();
        synthesis.areas_of_disagreement = vec!["Whether it scales (C1, C2).".into()];
        synthesis.gaps = serde_yaml::from_str(
            "[{description: No test of latency (C2)., gap_type: empirical}]",
        )
        .unwrap();
        synthesis.narrative = "## Introduction\n\nIt helps [C1]. Locks are rare [C2].".into();
        let meta: BTreeMap<String, PaperMeta> = [("p1", "Ann Lee", true), ("p2", "Bo Roy", false)]
            .map(|(id, name, full)| {
                let paper = PaperMeta {
                    authors: vec![name.into()],
                    year: Some(2024),
                    title: Some(format!("Paper {id}")),
                    url: Some(format!("https://example.org/{id}")),
                    full_text: Some(full),
                };
                (id.to_string(), paper)
            })
            .into();
        let citations = apply_author_year_citations(&mut synthesis, &meta);
        let header = ReviewHeader {
            question: "Does sharing\nmemory help?".into(),
            run: RunInfo {
                id: "run-1".into(),
                degraded: true,
                notice: "⚠ Synthesis degraded: one source failed".into(),
                losses: ["one source failed", "draft 1 failed", "draft 2 failed", "draft 3 failed"]
                    .map(String::from)
                    .into(),
                notes: vec!["one thing".into(), "another thing".into()],
                espigue_version: "0.0.0".into(),
                papers_collected: Some(40),
                prose_check: Some(checked()),
                settings: RunSettings {
                    profile: "v3/lit-review-long".into(),
                    scope: "corpus+web".into(),
                    top_k: 10,
                    seed_papers: vec![],
                    embedding_model: "embedder".into(),
                },
            },
            models: Models { draft: "small".into(), merge: "large".into() },
        };
        render_review(&synthesis, &header, &citations.references)
    }

    fn checked() -> ProseCheck {
        let change = ProseChange {
            before: "All is well [C2].".into(),
            after: "Most is well [C2].".into(),
            why: "C2 says most, C1b less, C1 and C9 and C1z nothing".into(),
            reworded: true,
            checked: true,
        };
        let changes = vec![change];
        ProseCheck { cited_sentences: 80, corrected: 9, citations_narrowed: 6, changes, ..Default::default() }
    }

    #[test]
    fn a_finding_says_that_a_sentence_on_it_was_corrected() {
        let review = render();
        let note = "**A sentence on this finding was corrected:** finding 2 says most, Roy, 2024 less, C1 and C9 and C1z nothing";
        let (_, second) = review.split_once("### Finding 2\n").unwrap();
        assert!(second.contains(note) && review.matches(note).count() == 1, "{review}");
    }

    #[test]
    fn the_reader_learns_what_the_prose_check_did() {
        let review = render();
        assert!(review.contains("each of its 80 cited sentences"), "{review}");
        assert!(review.contains("It corrected 9, took out 0, and took papers that do not show the point out of 6 more."));
        assert!(!review.contains("got no answer") && !review.contains("could not be corrected"));
        let check = ProseCheck { not_checked: 2, doubtful: vec!["One.".into()], ..checked() };
        let line = prose_check_line(&check);
        assert!(line.contains(" 1 failed the check and could not be corrected"), "{line}");
        assert!(line.contains(" 2 got no answer.") && line.contains("`run.prose_check`"), "{line}");
    }

    #[test]
    fn review_opens_with_the_question_and_ends_with_the_last_reference() {
        let review = render();
        assert!(review.starts_with("# Does sharing memory help?\n"), "{review}");
        assert!(
            review.ends_with("- Roy, 2024. Paper p2. https://example.org/p2 (abstract only)\n"),
            "{review}"
        );
    }

    /// The text starts on the first screen, after who wrote it, what the run lost
    /// and what the marks mean.
    #[test]
    fn the_text_comes_first_and_the_reasons_to_doubt_it_after() {
        let review = render();
        let (top, rest) = review.split_once("## Introduction").unwrap();
        for want in [
            "Drafts: small. Final text: large. Run: `run-1`.",
            "> ⚠ **Lost in this run (4):** one source failed; draft 1 failed; draft 2 failed; and 1 \
             more, listed under `run.losses` in `synthesis.yaml`.\n\n",
            "† marks a paper with no checked quote for the point, and ‡ a figure to look up",
            "(#how-far-to-trust-this-review) comes after the text.",
        ] {
            assert!(top.contains(want), "missing {want:?} in {top}");
        }
        assert!(!top.contains("## "), "{top}");
        let (prose, after) = rest.split_once("## How far to trust this review\n").unwrap();
        for want in [
            "\n- A checked quote may not support its finding.",
            "\n\n> **Also note:** one thing. Another thing.\n\n## Findings at a glance\n",
            "Findings with a checked quote: 1 of 2.",
            "Finding 2 has none.",
            "sentences name no paper: they are the review's own words",
            "Citations with a checked quote: 1 of 3.",
            "Papers: 40 found in all searches, 2 of them cited. Of those 2, the run had the full text \
             of 1 and only the abstract of 1.",
        ] {
            assert!(after.contains(want), "missing {want:?} in {after}");
        }
        assert!(prose.contains("It helps (Lee, 2024; Roy, 2024†)."), "{prose}");
    }

    #[test]
    fn table_has_one_row_per_finding_and_flags_the_unquoted() {
        let review = render();
        let rows: Vec<&str> = review.lines().filter(|l| l.starts_with("| [")).collect();
        assert_eq!(
            rows,
            [
                "| [1](#finding-1) | Sharing helps. It saves 6.5% \\| of tokens. | contested \\| still | moderate | 1 of 2 |",
                "| [2](#finding-2) | Locks are rare. | not rated | not rated | **none** of 1 |",
            ]
        );
    }

    #[test]
    fn disagreements_and_gaps_point_to_findings() {
        let review = render();
        assert!(review.contains(
            "### Where the papers disagree\n\n- Whether it scales \
             ([finding 1](#finding-1), [finding 2](#finding-2)).\n"
        ));
        assert!(review.contains(
            "### Gaps in the papers this run read\n\n- No test of latency ([finding 2](#finding-2)).\n"
        ));
    }

    /// Only checked quotes are printed, each with a link to its paper.
    #[test]
    fn quotes_come_with_their_paper_and_the_rest_are_named() {
        let review = render();
        let (_, full) = review.split_once("### Finding 1\n").unwrap();
        let (first, second) = full.split_once("### Finding 2\n").unwrap();
        assert!(first.contains("It saves 6.5% | of tokens."), "{first}");
        assert!(
            first.contains(
                "> “Sharing one memory saves tokens in each of the tests.” — [Lee, 2024](https://example.org/p1). The tool chose"
            ),
            "{first}"
        );
        assert!(first.contains("No checked quote from: [Roy, 2024](https://example.org/p2)."));
        assert!(second.contains("“Locks are” — [Roy, 2024](https://example.org/p2). Too short"));
        assert!(!review.contains("Invented words"));
        assert!(second.split("## References").next().unwrap().contains(
            "**This finding has no checked quote of 10 words or more.** It cites: [Roy, 2024]"
        ));
    }

    /// "C1" can be a term in the papers, and "C9" matches no finding.
    #[test]
    fn only_real_finding_ids_become_links() {
        let mut synthesis = SynthesisArtifact::new("s", "r", "q", "m", "v3");
        synthesis.claims =
            serde_yaml::from_str("[{text: The C1 receptor.}, {text: two}]").unwrap();
        assert_eq!(
            link_findings("C1 and C2, not C9 or T1", &synthesis),
            "C1 and [finding 2](#finding-2), not C9 or T1"
        );
    }
}
