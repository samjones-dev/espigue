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
    pub claims: Vec<Claim>,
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

    fn pairs_verified(&self) -> usize {
        self.sources.iter().filter(|s| self.verified().any(|q| q.source == **s)).count()
    }
}

impl Review {
    pub fn parse(yaml: &str) -> Result<Self, String> {
        serde_yaml::from_str(yaml).map_err(|e| e.to_string())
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
            ("verified quotes", count(quotes().count())),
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
