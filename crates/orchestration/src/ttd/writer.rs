//! Writes the review in one model call (#93).
//!
//! It replaced a plan contest, five drafts, judges and a section merge. Blind
//! tests on six sets of findings favoured its text.

use std::collections::HashMap;
use std::sync::Arc;

use base::identity::AgentId;

use crate::adapter::ExpertResponse;
use crate::executor::AgentExecutor;
use crate::ttd::artifact::SynthesisArtifact;
use crate::ttd::citations::{marker_ids, parse_claim_marker};
use crate::ttd::mod_types::TtdError;
use crate::ttd::prompts::writer::render_review_writer;
use crate::ttd::term_sheet::NarrativeShape;

/// A text with no citation is of no use, so the call is made once more.
const ATTEMPTS: usize = 2;

/// Write the review of `synthesis`, whose cited papers are in `papers`. The text keeps its raw `[C9b]` markers.
pub async fn write_review(
    question: &str,
    synthesis: &SynthesisArtifact,
    papers: &[ExpertResponse],
    shape: NarrativeShape,
    executor: &Arc<dyn AgentExecutor>,
    agent_id: &str,
    model: &str,
) -> Result<String, TtdError> {
    let agent_id = AgentId::new(agent_id);
    let titles: HashMap<&str, &str> = papers
        .iter()
        .map(|p| (p.expert_id.as_str(), p.provenance.title.trim()))
        .filter(|(_, title)| !title.is_empty())
        .collect();
    let prompt = render_review_writer(question, synthesis, &titles, shape);
    let ids: Vec<String> = (1..=synthesis.claims.len()).map(|n| format!("C{n}")).collect();
    for attempt in 1..=ATTEMPTS {
        let reply = executor.execute(&agent_id, &prompt, model, "write_review").await?;
        let text = sanitise_cx_citations(reply.trim(), &ids);
        if !text.is_empty() && (ids.is_empty() || cites(&text)) {
            return Ok(text);
        }
        tracing::warn!(attempt, chars = text.len(), "the review came back without a citation");
    }
    Err(TtdError::ParseFailed("the writer returned no text with a citation".into()))
}

/// True when `text` has at least one marker such as `[C9b]`.
fn cites(text: &str) -> bool {
    text.split('[').skip(1).filter_map(|part| part.split_once(']')).any(|(inside, _)| {
        marker_ids(inside).any(|id| parse_claim_marker(id).is_some())
    })
}

/// Strip hallucinated `[Cx]` citation markers from narrative text.
///
/// Keeps markers whose index exists in `valid_claim_ids` (e.g. `["C1", "C2"]`),
/// with the letters of the papers they name (`[C2b]`).
/// Removes markers that reference claim indices not present in the synthesis.
///
/// T-23-10 mitigation: a fake injected `[C99]` is stripped rather than emitted.
///
/// ## Example
///
/// ```ignore
/// let valid = vec!["C1".to_string(), "C2".to_string()];
/// let text = "Some statement [C1, C3] and another [C2].";
/// let result = sanitise_cx_citations(text, &valid);
/// // "[C3]" is stripped; "[C1]" and "[C2]" are kept.
/// assert!(result.contains("[C1]") || result.contains("[C2]") || !result.contains("[C3]"));
/// ```
pub fn sanitise_cx_citations(text: &str, valid_claim_ids: &[String]) -> String {
    // Pattern: `[C1]`, `[C1, C2]`, `[C1, C3, C5]` etc.
    // Strategy: find all [Cx...] groups and filter out invalid IDs.
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '[' {
            // Collect until ']' or end of string
            let mut bracket_content = String::new();
            let mut found_close = false;

            while let Some(&next) = chars.peek() {
                chars.next();
                if next == ']' {
                    found_close = true;
                    break;
                }
                bracket_content.push(next);
            }

            if found_close {
                let ids: Vec<&str> = marker_ids(&bracket_content).collect();

                // Determine which look like Cx markers
                let all_cx = ids.iter().all(|id| parse_claim_marker(id).is_some());

                if all_cx {
                    // Keep only valid IDs
                    let valid_ids: Vec<&str> = ids
                        .iter()
                        .filter(|id| {
                            let claim = parse_claim_marker(id).map(|(n, _)| format!("C{n}"));
                            claim.is_some_and(|c| valid_claim_ids.contains(&c))
                        })
                        .copied()
                        .collect();

                    if !valid_ids.is_empty() {
                        result.push('[');
                        result.push_str(&valid_ids.join(", "));
                        result.push(']');
                    }
                    // else: all IDs were hallucinated — drop the entire bracket
                } else {
                    // Not a Cx citation marker — preserve as-is
                    result.push('[');
                    result.push_str(&bracket_content);
                    result.push(']');
                }
            } else {
                // Unclosed bracket — preserve as-is
                result.push('[');
                result.push_str(&bracket_content);
            }
        } else {
            result.push(c);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::adapter::{ResponseProvenance, SourceId};

    /// Gives the replies in turn and keeps every prompt.
    struct Replies(Mutex<Vec<&'static str>>, Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl AgentExecutor for Replies {
        async fn execute(
            &self,
            _: &AgentId,
            prompt: &str,
            model: &str,
            task: &str,
        ) -> base::AlzinaResult<String> {
            assert_eq!((model, task), ("large", "write_review"));
            self.1.lock().unwrap().push(prompt.to_string());
            Ok(self.0.lock().unwrap().remove(0).to_string())
        }
    }

    fn synthesis() -> SynthesisArtifact {
        let mut s = SynthesisArtifact::new("s", "r", "q", "small", "v3");
        s.claims = serde_yaml::from_str(
            "- text: Bees dance.
  sources: [p1, p2]
  support_level: contested
  quotes: [{source: p2, text: The bees danced., status: verified}]
- {text: Wasps do not., sources: [p3]}
",
        )
        .unwrap();
        s.uncertainties = vec!["Whether ants dance.".into()];
        s
    }

    fn paper(id: &str, title: &str) -> ExpertResponse {
        ExpertResponse {
            expert_id: SourceId::new(id),
            prose: String::new(),
            provenance: ResponseProvenance {
                source_id: SourceId::new(id),
                title: title.into(),
                year: None,
                authors: vec![],
                credibility_tier: search::CredibilityTier::Unknown,
            },
        }
    }

    async fn write(replies: Vec<&'static str>) -> (Result<String, TtdError>, Vec<String>) {
        let replies = Arc::new(Replies(Mutex::new(replies), Mutex::default()));
        let executor: Arc<dyn AgentExecutor> = replies.clone();
        let shape = NarrativeShape::SectionedLongForm;
        let papers = [paper("p2", "The Bee Book"), paper("p3", "Wasps"), paper("p1", " ")];
        let text =
            write_review("Do bees dance?", &synthesis(), &papers, shape, &executor, "a", "large").await;
        let prompts = replies.1.lock().unwrap().clone();
        (text, prompts)
    }

    #[tokio::test]
    async fn one_call_sees_the_question_the_findings_and_the_doubts() {
        let (text, prompts) = write(vec!["\n## Bees\n\nThey dance [C1b, C9].\n"]).await;
        // C9 matches no finding, so it goes.
        assert_eq!(text.unwrap(), "## Bees\n\nThey dance [C1b].");
        assert_eq!(prompts.len(), 1);
        for want in [
            "on this question: Do bees dance?\n",
            "[C1] (contested) Bees dance.\n",
            "  - [C1a]: no quote at hand\n",
            "  - [C1b] The Bee Book: \"The bees danced.\"\n",
            "[C2] (unknown) Wasps do not.\n  - [C2] Wasps\n",
            "## What is uncertain\n\n- Whether ants dance.\n",
        ] {
            assert!(prompts[0].contains(want), "missing {want:?} in {}", prompts[0]);
        }
        // An empty list gets no heading.
        assert!(!prompts[0].contains("## Where they disagree"));
    }

    /// The words of the old plan are what made the text hard to read.
    #[test]
    fn the_prompt_has_no_plan_vocabulary() {
        let shape = NarrativeShape::SectionedLongForm;
        let prompt = render_review_writer("Q?", &synthesis(), &HashMap::new(), shape);
        for word in ["archetype", "lattice", "thread", "focal", "registry", "tension", "dissent"] {
            assert!(!prompt.to_lowercase().contains(word), "{word}");
        }
    }

    #[test]
    fn the_short_profile_asks_for_a_short_text() {
        let shape = NarrativeShape::Concise;
        let prompt = render_review_writer("Q?", &synthesis(), &HashMap::new(), shape);
        assert!(prompt.contains("300 to 500 words") && !prompt.contains("`##`"), "{prompt}");
    }

    #[tokio::test]
    async fn a_text_without_citations_is_asked_for_again_and_then_fails() {
        let (text, prompts) = write(vec!["I cannot do that.", "Bees dance [C1]."]).await;
        assert_eq!((text.unwrap().as_str(), prompts.len()), ("Bees dance [C1].", 2));
        let (text, _) = write(vec!["", "Only an unknown one [C9]."]).await;
        assert!(matches!(text, Err(TtdError::ParseFailed(_))));
    }

    /// The clean-up keeps inline `[Cx]` citation markers intact.
    ///
    /// - Valid markers (claim IDs present in synthesis) are preserved.
    /// - Hallucinated markers (claim IDs not in synthesis) are stripped.
    #[test]
    fn sanitising_keeps_known_cx_markers() {
        let valid_ids = vec!["C1".to_string(), "C2".to_string()];

        // Valid citation: must be preserved
        let text = "Climate change is accelerating [C1] with uncertain feedback [C2].";
        let result = sanitise_cx_citations(text, &valid_ids);
        assert!(
            result.contains("[C1]"),
            "valid citation [C1] must be preserved: {result}"
        );
        assert!(
            result.contains("[C2]"),
            "valid citation [C2] must be preserved: {result}"
        );

        // Hallucinated citation: must be stripped (T-23-10)
        let text_with_hallucination = "Some claim [C1, C99] with invented reference.";
        let result = sanitise_cx_citations(text_with_hallucination, &valid_ids);
        assert!(
            !result.contains("C99"),
            "hallucinated citation [C99] must be stripped: {result}"
        );
        assert!(
            result.contains("C1"),
            "valid citation [C1] must be preserved when mixed with hallucinated: {result}"
        );

        // The letters of the cited papers stay, and an invented claim goes with its letter.
        let result = sanitise_cx_citations("Two of them agree [C1a, C99b, C2bd].", &valid_ids);
        assert_eq!(result, "Two of them agree [C1a, C2bd].");
        let result = sanitise_cx_citations("Two agree [C1a; C99b] and [C2 and C98].", &valid_ids);
        assert_eq!(result, "Two agree [C1a] and [C2].");

        // All-hallucinated citation: entire bracket must be dropped
        let all_fake = "A statement [C50, C99] follows.";
        let result = sanitise_cx_citations(all_fake, &valid_ids);
        assert!(
            !result.contains('['),
            "all-hallucinated citation bracket must be fully removed: {result}"
        );

        // Non-Cx bracket: must be preserved as-is
        let non_cx = "See [Table 1] and [Figure 2].";
        let result = sanitise_cx_citations(non_cx, &valid_ids);
        assert!(
            result.contains("[Table 1]"),
            "non-Cx bracket [Table 1] must be preserved: {result}"
        );
    }
}
