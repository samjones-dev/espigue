//! Read one `synthesis.yaml` and count its checked quotes.

use crate::{Readings, count, share};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeSet;

/// A quote is on topic when it shares this many long words with its claim.
/// That says the two are about the same thing, not that one supports the
/// other.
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
    pub generated_at: String,
    pub claims: Vec<Claim>,
    // Not scored. They come after the claims, so a file cut short lacks them.
    pub narrative: String,
    pub narrative_statements: Vec<serde::de::IgnoredAny>,
    /// The last field in the file. The writer leaves it out when it is empty.
    #[serde(default)]
    pub gaps: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
pub struct Claim {
    pub text: String,
    pub sources: BTreeSet<String>,
    // The writer leaves the field out when a claim has no quote.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub quotes: Vec<Quote>,
}

#[derive(Deserialize)]
pub struct Quote {
    pub source: String,
    pub text: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    pub status: String,
}

fn long_words(text: &str) -> BTreeSet<String> {
    // Seven letters is a crude stem: "coordinate" meets "coordination".
    text.split(|c: char| !c.is_alphabetic())
        .filter(|word| word.chars().count() >= 5)
        .map(|word| word.to_lowercase().chars().take(7).collect())
        .collect()
}

impl Claim {
    fn verified(&self) -> impl Iterator<Item = &Quote> {
        self.quotes.iter().filter(|q| q.status == "verified")
    }

    fn on_topic(&self, quote: &Quote) -> bool {
        self.sources.contains(&quote.source)
            && long_words(&self.text).intersection(&long_words(&quote.text)).count() >= SHARED_WORDS
    }

    fn has_verified(&self, source: &str) -> bool {
        self.verified().any(|q| q.source == source)
    }

    fn pairs_verified(&self) -> usize {
        self.sources.iter().filter(|s| self.has_verified(s)).count()
    }
}

impl Review {
    /// Read a review, or say why it cannot be counted. A field that was
    /// renamed or cut off must not turn into a zero.
    pub fn parse(yaml: &str) -> Result<Self, String> {
        let review: Self = serde_yaml::from_str(yaml).map_err(|e| e.to_string())?;
        if review.claims.is_empty() {
            return Err("it holds no claims".into());
        }
        if review.narrative.trim().is_empty() || review.narrative_statements.is_empty() {
            return Err("the narrative or its statements are empty, so the file may be cut short".into());
        }
        let mut statuses = review.claims.iter().flat_map(|c| &c.quotes).map(|q| q.status.as_str());
        let known = ["verified", "paraphrased", "absent", "unverified"];
        if let Some(status) = statuses.find(|s| !known.contains(s)) {
            return Err(format!("a quote has the status '{status}', which this tool does not know"));
        }
        if review.claims.iter().flat_map(|c| &c.quotes).all(|q| q.status == "unverified") {
            return Err("it holds no checked quote. If the field was not renamed, the run lost every quote: \
                        count it as a failure, and do not leave it out of the comparison"
                .into());
        }
        Ok(review)
    }

    fn cited_papers(&self) -> BTreeSet<&String> {
        self.claims.iter().flat_map(|c| &c.sources).collect()
    }

    /// Papers and pairs, split by whether the run held the full text.
    pub fn split_by_text(&self, full_text: &BTreeSet<String>) -> Readings {
        let papers = |full: bool| self.cited_papers().iter().filter(|s| full_text.contains(**s) == full).count();
        let pairs = |full: bool, verified: bool| {
            let of_claim = |c: &Claim| {
                c.sources.iter().filter(|s| full_text.contains(*s) == full && c.has_verified(s) == verified).count()
            };
            self.claims.iter().map(of_claim).sum()
        };
        Readings::from([
            ("cited papers, abstract only", count(papers(false))),
            ("cited papers, full text", count(papers(true))),
            ("abstract-only pairs, verified quote", count(pairs(false, true))),
            ("abstract-only pairs, no verified quote", count(pairs(false, false))),
            ("full-text pairs, verified quote", count(pairs(true, true))),
            ("full-text pairs, no verified quote", count(pairs(true, false))),
        ])
    }

    pub fn readings(&self) -> Readings {
        let claims = &self.claims;
        let quotes = || claims.iter().flat_map(|c| c.verified().map(move |q| (c, q)));
        let pairs = claims.iter().map(|c| c.sources.len()).sum();
        let pairs_verified = claims.iter().map(Claim::pairs_verified).sum();
        let with_quote = claims.iter().filter(|c| c.verified().any(|q| c.on_topic(q))).count();

        let mut readings = Readings::from([
            ("claims", count(claims.len())),
            ("claim-paper pairs", count(pairs)),
            ("cited papers", count(self.cited_papers().len())),
            ("verified quotes", count(quotes().count())),
            ("verified pairs", count(pairs_verified)),
            ("off-topic quotes", count(quotes().filter(|(c, q)| !c.on_topic(q)).count())),
        ]);
        let shares = [
            ("claims with on-topic quote %", share(with_quote, claims.len())),
            ("pairs with verified quote %", share(pairs_verified, pairs)),
        ];
        readings.extend(shares.into_iter().filter_map(|(name, r)| Some((name, r?))));
        readings
    }
}
