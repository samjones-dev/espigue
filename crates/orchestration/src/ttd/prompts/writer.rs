//! The prompt that writes the review.

use std::collections::HashMap;

use crate::ttd::artifact::SynthesisArtifact;
use crate::ttd::prompts::lit_review::render_claim_with_titles;
use crate::ttd::term_sheet::NarrativeShape;

/// Stamped on a review that was written with this prompt.
pub const WRITER_PROMPT_VERSION: &str = "v4/one-call";

/// Render the one call that writes the review from the findings.
///
/// It says who reads the review and what they should get from it, and leaves the
/// rest to the model. The prompts it replaces asked for an archetype, a focal
/// question, a term registry and planted threads, and the text then spoke of
/// those (#93). `titles` holds the title of each paper by its id: without them the
/// writer took the results of two systems for each other's. Think twice before adding a rule here: rules end up in the text.
pub fn render_review_writer(
    question: &str,
    synthesis: &SynthesisArtifact,
    titles: &HashMap<&str, &str>,
    shape: NarrativeShape,
) -> String {
    let task = match question.trim() {
        "" => "Write a literature review of the findings below.".to_string(),
        question => format!("Write a literature review on this question: {question}"),
    };
    let (form, start) = match shape {
        NarrativeShape::SectionedLongForm => (
            "Choose the structure, the `##` headings and the length that the material deserves, \
             and stop when you have said what it shows.",
            "in Markdown, starting with a `##` heading",
        ),
        NarrativeShape::Concise => {
            ("Write 300 to 500 words, in paragraphs with no headings.", "as plain paragraphs")
        }
    };
    let findings: Vec<String> = synthesis
        .claims
        .iter()
        .enumerate()
        .map(|(i, claim)| render_claim_with_titles(i + 1, claim, titles))
        .collect();
    let mut notes = format!("## Findings\n\n{}", findings.join("\n"));
    for (heading, items) in [
        ("Where the papers agree", &synthesis.areas_of_agreement),
        ("Where they disagree", &synthesis.areas_of_disagreement),
        ("What is uncertain", &synthesis.uncertainties),
    ] {
        if !items.is_empty() {
            let items: Vec<String> = items.iter().map(|item| format!("- {item}")).collect();
            notes += &format!("\n\n## {heading}\n\n{}", items.join("\n"));
        }
    }
    format!(
        "{task}\n\n\
Your reader is a researcher who knows language models but is new to this topic. When they finish, they should know \
what has been found, how firmly, where the papers disagree, and what is still open.\n\n\
Write it as a good human author would. Open with what matters most, not with an account of the review. Explain a \
term when the reader first needs it. Let each paragraph make one point and lead to the next. Use plain, exact words. \
{form}\n\n\
Everything you know about this topic is below. State nothing about the papers that is not there. Say that something \
is untested or unknown only where the notes say so.\n\n\
After each statement, cite the papers that show it, with the markers from the notes: [C9b] for one paper of finding \
9, [C9a, C9c] for two, [C9] when the finding has one paper or all its papers show the whole statement. Markers \
become author names and years for the reader, who never sees these notes, so do not mention finding numbers or the \
notes in your sentences.\n\n\
{notes}\n\n\
Return only the review, {start}."
    )
}
