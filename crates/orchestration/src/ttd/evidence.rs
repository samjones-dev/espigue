//! Evidence counts for a synthesis, one log line per Stage-2 step.
//!
//! Stage 2 passes the synthesis through several model rewrites. These counts
//! show at which of them claims, quotes or caveats are lost. They change
//! nothing in the output.

use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;

use crate::executor::AgentExecutor;
use crate::ttd::artifact::SynthesisArtifact;
use crate::ttd::config::TtdConfig;
use crate::ttd::fitness::FitnessEval;
use crate::ttd::mod_types::TtdError;
use crate::ttd::stages::{GapResolve, RetrievedContext};
use crate::ttd::state::IdentifiedGap;

/// What a synthesis holds. A "pair" is one claim and one paper that it cites.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EvidenceCounts {
    pub claims: usize,
    pub pairs: usize,
    /// Pairs where the claim has at least one quote from that paper.
    pub pairs_quoted: usize,
    /// Pairs where at least one of those quotes is verified.
    pub pairs_verified: usize,
    pub quotes: usize,
    pub quotes_verified: usize,
    pub distinct_sources: usize,
    pub node_refs: usize,
    pub counterarguments: usize,
    pub lineage: usize,
    pub gaps: usize,
}

impl EvidenceCounts {
    pub(crate) fn of(synthesis: &SynthesisArtifact) -> Self {
        let mut n = Self {
            claims: synthesis.claims.len(),
            gaps: synthesis.gaps.len(),
            ..Self::default()
        };
        let mut all_sources: BTreeSet<&str> = BTreeSet::new();
        for claim in &synthesis.claims {
            let sources: BTreeSet<&str> = claim.sources.iter().map(String::as_str).collect();
            for source in &sources {
                let mut quotes = claim.quotes.iter().filter(|q| q.source == *source).peekable();
                n.pairs_quoted += usize::from(quotes.peek().is_some());
                n.pairs_verified += usize::from(quotes.any(|q| q.is_verified()));
            }
            n.pairs += sources.len();
            all_sources.extend(sources);
            n.quotes += claim.quotes.len();
            n.quotes_verified += claim.quotes.iter().filter(|q| q.is_verified()).count();
            n.node_refs += claim.node_refs.len();
            n.counterarguments += claim.counterarguments.len();
            n.lineage += usize::from(claim.lineage.is_some());
        }
        n.distinct_sources = all_sources.len();
        n
    }
}

#[cfg(test)]
thread_local! {
    /// The steps logged on this thread, with their number of claims. A test cannot read them from a tracing
    /// subscriber: with parallel tests, tracing may cache a log call as unused.
    pub(crate) static LOGGED_STEPS: std::cell::RefCell<Vec<(String, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Stands in for `TTD_MERGE_DUMP_DIR`, which all tests of a process share.
    pub(crate) static TEST_DUMP_DIR: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Log the counts for `synthesis` under a step name.
///
/// Quotes are checked only after the merge, so the `verified` counts are 0 for
/// every step before that.
pub(crate) fn log_evidence(step: &str, synthesis: &SynthesisArtifact) {
    #[cfg(test)]
    LOGGED_STEPS.with_borrow_mut(|steps| steps.push((step.to_string(), synthesis.claims.len())));

    let n = EvidenceCounts::of(synthesis);
    tracing::info!(
        target: "ttd_perf",
        step,
        claims = n.claims,
        pairs = n.pairs,
        pairs_quoted = n.pairs_quoted,
        pairs_verified = n.pairs_verified,
        quotes = n.quotes,
        quotes_verified = n.quotes_verified,
        distinct_sources = n.distinct_sources,
        node_refs = n.node_refs,
        counterarguments = n.counterarguments,
        lineage = n.lineage,
        gaps = n.gaps,
        "ttd_perf: stage-2 evidence count"
    );
}

/// The folder for saved merge inputs and outputs, when `TTD_MERGE_DUMP_DIR` is set.
pub(crate) fn dump_dir() -> Option<String> {
    #[cfg(test)]
    if let Some(dir) = TEST_DUMP_DIR.with_borrow(Clone::clone) {
        return Some(dir);
    }
    std::env::var("TTD_MERGE_DUMP_DIR").ok().map(|d| d.trim().to_string()).filter(|d| !d.is_empty())
}

/// Write `synthesis` to `<dir>/<run8>-synthesis-<name>.yaml`, next to the
/// merge-input files. A failure is a warning: a dump must not end a run.
pub(crate) fn dump_synthesis(dir: &str, run_id: &str, name: &str, synthesis: &SynthesisArtifact) {
    match synthesis.to_yaml() {
        Ok(yaml) => dump_text(dir, run_id, &format!("synthesis-{name}.yaml"), &yaml),
        Err(e) => tracing::warn!(name, error = %e, "synthesis dump failed"),
    }
}

/// Write `text` to `<dir>/<run8>-<name>`. A failure is only logged.
pub(crate) fn dump_text(dir: &str, run_id: &str, name: &str, text: &str) {
    let base = std::path::Path::new(dir);
    let run8: String = run_id.chars().take(8).collect();
    let path = base.join(format!("{run8}-{name}"));
    if let Err(e) = std::fs::create_dir_all(base).and_then(|()| std::fs::write(&path, text)) {
        tracing::warn!(path = %path.display(), error = %e, "dump failed");
    }
}

/// Logs the counts before and after each gap-resolve rewrite. Both lines come
/// after the reply, so lines from parallel drafts do not mix.
pub(crate) struct CountedGapResolve<R>(pub R);

#[async_trait]
impl<R: GapResolve<SynthesisArtifact>> GapResolve<SynthesisArtifact> for CountedGapResolve<R> {
    async fn resolve(
        &self,
        draft: &SynthesisArtifact,
        fitness: &FitnessEval,
        gaps: &[IdentifiedGap],
        retrieved: &[RetrievedContext],
        executor: &Arc<dyn AgentExecutor>,
        config: &TtdConfig,
    ) -> Result<SynthesisArtifact, TtdError> {
        let refined = self.0.resolve(draft, fitness, gaps, retrieved, executor, config).await?;
        log_evidence("before_gap_resolve", draft);
        log_evidence("after_gap_resolve", &refined);
        Ok(refined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ttd::artifact::{ClaimQuote, Gap};
    use crate::ttd::stages::synthesis::parse_synthesis_xml;
    use crate::ttd::term_sheet::PromptProfile;

    fn fixture() -> SynthesisArtifact {
        let mut s = parse_synthesis_xml(
            r#"<synthesis><claims>
              <claim id="C1"><text>One.</text><lineage>L</lineage>
                <sources><source id="arxiv:1"/><source id="arxiv:2"/><source id="arxiv:2"/></sources>
                <node_refs><ref>arxiv:1_C1</ref></node_refs>
                <quotes><quote source="arxiv:1">a</quote><quote source="arxiv:1">b</quote><quote source="arxiv:2">c</quote></quotes>
                <counterarguments><counterargument>x</counterargument><counterargument>y</counterargument></counterarguments></claim>
              <claim id="C2"><text>Two.</text>
                <sources><source id="arxiv:2"/><source id="arxiv:3"/></sources></claim>
            </claims></synthesis>"#,
            "m", "v", PromptProfile::V2LitReview,
        )
        .unwrap();
        s.claims[0].quotes[1].status = Some("verified".into());
        s.claims[0].quotes[2].status = Some("absent".into());
        s.gaps.push(Gap { description: "g".into(), gap_type: None });
        s
    }

    #[test]
    fn counts_are_exact_for_a_fixed_synthesis() {
        assert_eq!(
            EvidenceCounts::of(&fixture()),
            EvidenceCounts {
                claims: 2,
                pairs: 4,
                pairs_quoted: 2,
                pairs_verified: 1,
                quotes: 3,
                quotes_verified: 1,
                distinct_sources: 3,
                node_refs: 1,
                counterarguments: 2,
                lineage: 1,
                gaps: 1,
            }
        );
    }

    /// A quote from a paper that the claim does not cite covers no pair.
    #[test]
    fn a_quote_from_an_uncited_paper_covers_no_pair() {
        let mut s = fixture();
        s.claims[1].quotes.push(ClaimQuote {
            source: "arxiv:9".into(),
            text: "z".into(),
            status: Some("verified".into()),
            snapped: false,
            inherited: false,
            node_id: None,
        });
        let n = EvidenceCounts::of(&s);
        assert_eq!((n.quotes_verified, n.pairs_verified), (2, 1));
    }

    /// The draft is "before" and the reply is "after", not the other way round.
    #[tokio::test]
    async fn gap_resolve_logs_the_draft_first() {
        struct DropsAClaim;
        #[async_trait]
        impl GapResolve<SynthesisArtifact> for DropsAClaim {
            async fn resolve(
                &self,
                draft: &SynthesisArtifact,
                _: &FitnessEval,
                _: &[IdentifiedGap],
                _: &[RetrievedContext],
                _: &Arc<dyn AgentExecutor>,
                _: &TtdConfig,
            ) -> Result<SynthesisArtifact, TtdError> {
                let mut refined = draft.clone();
                refined.claims.pop();
                Ok(refined)
            }
        }
        struct NoCalls;
        #[async_trait]
        impl AgentExecutor for NoCalls {
            async fn execute(&self, _: &base::identity::AgentId, _: &str, _: &str, _: &str) -> base::AlzinaResult<String> {
                unreachable!("the stub makes no call")
            }
        }
        let executor: Arc<dyn AgentExecutor> = Arc::new(NoCalls);
        CountedGapResolve(DropsAClaim)
            .resolve(&fixture(), &FitnessEval::new(vec![]), &[], &[], &executor, &TtdConfig::default())
            .await
            .unwrap();
        assert_eq!(
            LOGGED_STEPS.take(),
            [("before_gap_resolve".to_string(), 2), ("after_gap_resolve".to_string(), 1)]
        );
    }

    #[test]
    fn dump_writes_a_file_that_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let s = fixture();
        dump_synthesis(dir.path().to_str().unwrap(), "0123456789", "merged", &s);
        let yaml = std::fs::read_to_string(dir.path().join("01234567-synthesis-merged.yaml")).unwrap();
        assert_eq!(SynthesisArtifact::from_yaml(&yaml).unwrap(), s);
    }
}
