//! Read one `synthesis.yaml` and count what stands behind its statements.

use crate::{Readings, count, share};
use regex::Regex;
use serde::{Deserialize, Deserializer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// A quote must share this many long words with a claim, or one number of two
/// digits or more, to count as support. This catches a quote about something
/// else. It cannot tell support from contradiction.
const SHARED_WORDS: usize = 3;

fn null_as_empty<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    Ok(Option::deserialize(d)?.unwrap_or_default())
}

#[derive(Deserialize)]
pub struct Review {
    pub study_id: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub model: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub prompt_version: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub code_version: String,
    pub claims: Vec<Claim>,
    pub narrative: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub narrative_statements: Vec<Statement>,
}

#[derive(Deserialize)]
pub struct Claim {
    pub text: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub sources: Vec<String>,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub quotes: Vec<Quote>,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub citation: String,
}

#[derive(Deserialize)]
pub struct Quote {
    pub source: String,
    pub text: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub status: String,
}

#[derive(Deserialize)]
pub struct Statement {
    pub text: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub claim_refs: Vec<String>,
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("pattern is valid")
}

static LONG_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]{5,}"));
static ARXIV_ID: LazyLock<Regex> = LazyLock::new(|| re(r"\b\d{4}\.\d{4,5}\b"));
static NUMBER: LazyLock<Regex> = LazyLock::new(|| re(r"^\d+(?:[.,]\d+)*"));
static YEAR: LazyLock<Regex> = LazyLock::new(|| re(r"^(?:19|20)\d\d$"));
static LEAKED_ID: LazyLock<Regex> = LazyLock::new(|| re(r"\b(?:C|T|PT)\d{1,2}\b"));
static SENTENCE_END: LazyLock<Regex> = LazyLock::new(|| re(r#"[.!?]["')\]*]*\s+"#));
static ABBREVIATION: LazyLock<Regex> = LazyLock::new(|| re(r"(?:\bal|\be\.g|\bi\.e|\bvs|\bcf|\bFig|\bEq)\.\s+$"));
static ABSENCE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)\b(?:no|none of the|neither) (?:\w+[ -]){0,4}?(?:study|studies|paper|papers|work|works|benchmark|benchmarks|evidence|evaluation|experiment|experiments|comparison|system|systems|measurement|method|re-run)\b|\bnone (?:\w+ )?(?:measures?|tests?|reports?|compares?|evaluates?)\b|\b(?:remains?|is|are|has been|have been) (?:\w+ )?(?:untested|unmeasured|unstudied|unexplored|not retrieved)\b|\bhas (?:never|not) been (?:tested|measured|studied|compared)\b")
});

fn long_words(text: &str) -> BTreeSet<String> {
    // Seven letters is a crude stem: "coordinate" meets "coordination".
    LONG_WORD.find_iter(text).map(|w| w.as_str().to_lowercase().chars().take(7).collect()).collect()
}

/// Numbers in the text, without years, arXiv ids and version names such as
/// GPT-5.6 or Qwen3.
fn numbers(text: &str) -> BTreeSet<String> {
    let text = ARXIV_ID.replace_all(text, " ");
    text.split_whitespace()
        .map(|word| word.trim_start_matches(|c: char| !c.is_alphanumeric()))
        .filter(|word| word.starts_with(|c: char| c.is_ascii_digit()))
        .flat_map(|word| word.split(['-', '–', '—', '/']))
        .filter_map(|part| NUMBER.find(part))
        .map(|n| n.as_str())
        .filter(|n| !YEAR.is_match(n))
        .map(|n| n.replace(',', ""))
        .collect()
}

fn sentences(narrative: &str) -> Vec<String> {
    let mut out = Vec::new();
    for paragraph in narrative.split("\n\n") {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() || paragraph.starts_with('#') {
            continue;
        }
        let mut start = 0;
        for end in SENTENCE_END.find_iter(paragraph) {
            if !ABBREVIATION.is_match(&paragraph[start..end.end()]) {
                out.push(flat(&paragraph[start..end.end()]));
                start = end.end();
            }
        }
        if start < paragraph.len() {
            out.push(flat(&paragraph[start..]));
        }
    }
    out
}

fn flat(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Claim {
    fn quotes_from_own_sources(&self) -> impl Iterator<Item = &Quote> {
        self.quotes.iter().filter(|q| q.status == "verified" && self.sources.contains(&q.source))
    }

    fn supports(&self, quote: &Quote) -> bool {
        long_words(&self.text).intersection(&long_words(&quote.text)).count() >= SHARED_WORDS
            || numbers(&self.text).intersection(&numbers(&quote.text)).any(|n| n.len() > 1)
    }

    /// Papers this claim cites that also give it a verified quote about the
    /// same thing.
    fn backing(&self) -> BTreeSet<&str> {
        self.quotes_from_own_sources().filter(|q| self.supports(q)).map(|q| q.source.as_str()).collect()
    }
}

impl Review {
    pub fn parse(yaml: &str) -> Result<Self, String> {
        serde_yaml::from_str(yaml).map_err(|e| e.to_string())
    }

    pub fn readings(&self) -> Readings {
        let claims = &self.claims;
        let backing: Vec<BTreeSet<&str>> = claims.iter().map(Claim::backing).collect();
        let backed = backing.iter().filter(|b| !b.is_empty()).count();

        // Links are counted once per claim and paper, so a repeated id is not
        // a second link.
        let cited: Vec<BTreeSet<&str>> =
            claims.iter().map(|c| c.sources.iter().map(String::as_str).collect()).collect();
        let links = cited.iter().map(BTreeSet::len).sum();
        let backed_links = backing.iter().map(BTreeSet::len).sum();
        let mut claims_per_paper: BTreeMap<&str, usize> = BTreeMap::new();
        for paper in cited.iter().flatten() {
            *claims_per_paper.entry(paper).or_default() += 1;
        }
        let backed_papers = backing.iter().flatten().collect::<BTreeSet<_>>().len();

        let (mut stated, mut traced, mut off_topic) = (0, 0, 0);
        for claim in claims {
            let quoted: BTreeSet<String> =
                claim.quotes_from_own_sources().flat_map(|q| numbers(&q.text)).collect();
            let in_claim = numbers(&claim.text);
            stated += in_claim.len();
            traced += in_claim.intersection(&quoted).count();
            off_topic += claim.quotes_from_own_sources().filter(|q| !claim.supports(q)).count();
        }

        let sentences = sentences(&self.narrative);
        let statements: Vec<(String, &Statement)> =
            self.narrative_statements.iter().map(|s| (flat(&s.text), s)).collect();
        let (mut uncited, mut backed_prose) = (0, 0);
        for sentence in &sentences {
            let mut refs = statements
                .iter()
                .filter(|(text, _)| !text.is_empty() && sentence.contains(text.as_str()))
                .flat_map(|(_, s)| &s.claim_refs)
                .peekable();
            if refs.peek().is_none() {
                uncited += 1;
            } else if refs.any(|r| claim_index(r).and_then(|i| backing.get(i)).is_some_and(|b| !b.is_empty())) {
                backed_prose += 1;
            }
        }

        [
            ("backed claims %", share(backed, claims.len())),
            ("backed links %", share(backed_links, links)),
            ("backed papers", count(backed_papers)),
            ("traced numbers %", share(traced, stated)),
            ("backed prose %", share(backed_prose, sentences.len())),
            ("top paper %", share(claims_per_paper.values().copied().max().unwrap_or(0), claims.len())),
            ("ambiguous labels", count(self.ambiguous_labels())),
            ("leaked ids", count(LEAKED_ID.find_iter(&self.narrative).count())),
            ("claims", count(claims.len())),
            ("backed claims", count(backed)),
            ("traced numbers", count(traced)),
            ("cited papers", count(claims_per_paper.len())),
            ("off-topic quotes", count(off_topic)),
            ("words", count(self.narrative.split_whitespace().count())),
            ("uncited sentences %", share(uncited, sentences.len())),
            ("absence sentences", count(sentences.iter().filter(|s| ABSENCE.is_match(s)).count())),
        ]
        .into_iter()
        .filter_map(|(name, reading)| Some((name, reading?)))
        .collect()
    }

    /// Labels such as "Yang et al., 2026" that stand for more than one paper.
    /// A claim lists its labels and its sources in the same order; a claim
    /// where the two lists differ in length is skipped.
    fn ambiguous_labels(&self) -> usize {
        let mut papers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for claim in &self.claims {
            let citation = claim.citation.trim().trim_start_matches('(').trim_end_matches(')');
            let labels: Vec<&str> = citation.split(';').map(str::trim).collect();
            if labels.len() == claim.sources.len() {
                for (label, source) in labels.into_iter().zip(&claim.sources) {
                    papers.entry(label).or_default().insert(source);
                }
            }
        }
        papers.values().filter(|p| p.len() > 1).count()
    }
}

/// "C7" is the seventh claim.
fn claim_index(reference: &str) -> Option<usize> {
    reference.strip_prefix('C')?.parse::<usize>().ok()?.checked_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_skip_years_ids_and_version_names() {
        let found = numbers("In 2026, 6–12% of 1,851 GPT-5.6 runs (2604.16548) and Qwen3 took 0.97 s, 7.");
        assert_eq!(found.into_iter().collect::<Vec<_>>(), ["0.97", "12", "1851", "6", "7"]);
    }

    #[test]
    fn sentences_survive_decimals_and_et_al() {
        let s = sentences("## Head. Line\n\nGain is 0.97 (Li et al., 2025). As Li et al. (2025) show, it holds! Yes.");
        assert_eq!(s, ["Gain is 0.97 (Li et al., 2025).", "As Li et al. (2025) show, it holds!", "Yes."]);
    }
}
