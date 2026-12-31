//! Writes the review in one model call (#93).
//!
//! It takes the place of the plan contest, the five drafts, the judges and the
//! section merge. In a blind test on three sets of findings, every reader put its
//! text before theirs in every set, and it was as well supported by the papers.

use std::collections::HashMap;
use std::sync::Arc;

use base::identity::AgentId;

use crate::adapter::ExpertResponse;
use crate::executor::AgentExecutor;
use crate::ttd::artifact::SynthesisArtifact;
use crate::ttd::citations::{marker_ids, parse_claim_marker};
use crate::ttd::mod_types::TtdError;
use crate::ttd::prompts::writer::render_review_writer;
use crate::ttd::stages::narrative::sanitise_cx_citations;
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
}
