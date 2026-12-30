//! The Stage-2 merge as groups of draft claims (#32).
//!
//! The merger says which draft claims state the same finding, which ones belong
//! side by side, which ones disagree and which ones to drop. Code builds the merged claims from the draft
//! claims, so no source, quote or node ref can be lost by not being written
//! again. A draft claim that the reply does not name stays as it is.

use std::collections::{HashMap, HashSet};

use crate::ttd::artifact::{Claim, Gap, SynthesisArtifact};
use crate::ttd::post_process::{clear_stale_single_source, extend_unique};

/// The merger's reply, with draft claims named as in the prompt ("D2.5").
#[derive(Debug, Default)]
pub(crate) struct MergeReply {
    groups: Vec<Group>,
    /// Claims that belong side by side, and stay apart.
    related: Vec<Vec<String>>,
    /// Two claims, and what they disagree on.
    conflicts: Vec<(Vec<String>, String)>,
    /// A claim, and the reason.
    drops: Vec<(String, String)>,
    agreement: Vec<String>,
    disagreement: Vec<String>,
    uncertainties: Vec<String>,
    gaps: Vec<Gap>,
}

#[derive(Debug)]
struct Group {
    from: Vec<String>,
    support_level: Option<String>,
}

/// How the draft claims were used.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct MergeCounts {
    pub draft_claims: usize,
    pub grouped: usize,
    pub dropped: usize,
    pub kept_alone: usize,
    /// Claims that stand beside a related one.
    pub related: usize,
    pub conflicts: usize,
    pub refused: usize,
}

/// Each `<tag ...>body</tag>` in `xml`, as its attributes and its body.
///
/// Not a full XML reader: the bodies here are plain text, in which a paper's
/// "< 0.1" or a wrong closing tag further on must do no harm.
fn elements<'a>(xml: &'a str, tag: &str) -> Vec<(&'a str, &'a str)> {
    let (open, close) = (format!("<{tag}"), format!("</{tag}>"));
    let mut found = Vec::new();
    let mut rest = xml;
    while let Some(at) = rest.find(&open) {
        rest = &rest[at + open.len()..];
        // "<claims" is no "<claim".
        if !rest.starts_with(|c: char| c.is_whitespace() || c == '>' || c == '/') {
            continue;
        }
        let Some((attributes, after)) = rest.split_once('>') else {
            break;
        };
        rest = after;
        if attributes.ends_with('/') {
            found.push((attributes, ""));
        } else {
            let next = after.find(&open).unwrap_or(after.len());
            let end = after.find(&close).unwrap_or(next).min(next);
            found.push((attributes, &after[..end]));
        }
    }
    found
}

fn plain(text: &str) -> String {
    quick_xml::escape::unescape(text).map_or_else(|_| text.to_string(), |t| t.into_owned()).trim().to_string()
}

fn attribute(attributes: &str, name: &str) -> String {
    let value = attributes.split_once(&format!("{name}=\"")).and_then(|(_, rest)| rest.split_once('"'));
    value.map(|(value, _)| value.trim().to_string()).unwrap_or_default()
}

fn ids(list: &str) -> Vec<String> {
    let split = list.split(|c: char| c.is_whitespace() || c == ',');
    split.filter(|id| !id.is_empty()).map(str::to_string).collect()
}

/// Read the `<merge>` block. `None` when the reply has none. The flag is false
/// when the block has no end: what stands before the cut is still used.
pub(crate) fn parse_merge_reply(output: &str) -> Option<(MergeReply, bool)> {
    let start = output.find("<merge>")?;
    let end = output.rfind("</merge>").filter(|end| *end > start);
    let block = &output[start..end.unwrap_or(output.len())];
    let texts = |section: &str, item: &str| -> Vec<String> {
        let found = elements(block, section).into_iter().flat_map(|(_, body)| {
            // With a wrong closing tag, the section ends where the next one starts.
            let next = ["<areas_of_", "<uncertainties", "<gaps"].iter().filter_map(|s| body.find(s)).min();
            elements(&body[..next.unwrap_or(body.len())], item)
        });
        found.map(|(_, text)| plain(text)).filter(|text| !text.is_empty()).collect()
    };
    let first = |body: &str, tag: &str| {
        elements(body, tag).first().map(|(_, text)| plain(text)).filter(|text| !text.is_empty())
    };
    let reply = MergeReply {
        groups: elements(block, "claim")
            .into_iter()
            .map(|(attributes, body)| Group {
                from: ids(&attribute(attributes, "from")),
                support_level: first(body, "support_level"),
            })
            .collect(),
        related: elements(block, "related")
            .into_iter()
            .map(|(attributes, _)| ids(&attribute(attributes, "ids")))
            .collect(),
        conflicts: elements(block, "conflict")
            .into_iter()
            .map(|(attributes, body)| (ids(&attribute(attributes, "between")), plain(body)))
            .collect(),
        drops: elements(block, "drop")
            .into_iter()
            .map(|(attributes, body)| (attribute(attributes, "id"), plain(body)))
            .collect(),
        agreement: texts("areas_of_agreement", "area"),
        disagreement: texts("areas_of_disagreement", "area"),
        uncertainties: texts("uncertainties", "uncertainty"),
        gaps: elements(block, "gap")
            .into_iter()
            .map(|(attributes, body)| Gap {
                description: plain(body),
                gap_type: Some(attribute(attributes, "type")).filter(|t| !t.is_empty()),
            })
            .filter(|gap| !gap.description.is_empty())
            .collect(),
    };
    Some((reply, end.is_some()))
}

/// Build the merged synthesis from the draft claims, as `reply` groups them.
///
/// A group takes the text, method, year and grade of its first member, exactly: a
/// new text could say more than the quotes show. It holds the papers, quotes,
/// node refs and counterarguments of all members. Claims stand in the order of
/// their first draft claim, so that two merges can be compared, and related
/// claims stand together where the first of them stands.
///
/// Refused, and logged: a group with an id that does not exist or that another
/// group has, whose members then stand alone; a drop without a reason; a relation
/// or conflict without two claims that are kept. A group of more than two claims
/// is not joined either: its claims are treated as related.
pub(crate) fn fold_merge(
    drafts: &[SynthesisArtifact],
    mut reply: MergeReply,
    mut merged: SynthesisArtifact,
) -> (SynthesisArtifact, MergeCounts) {
    let draft_claims: Vec<(String, &Claim)> = drafts
        .iter()
        .enumerate()
        .flat_map(|(d, draft)| {
            draft.claims.iter().enumerate().map(move |(c, claim)| (draft_claim_id(d, c), claim))
        })
        .collect();
    let place: HashMap<&str, usize> =
        draft_claims.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i)).collect();
    let mut n = MergeCounts { draft_claims: draft_claims.len(), ..MergeCounts::default() };

    // Merged claims under construction: the place of the first draft claim.
    let mut built: Vec<(usize, Claim)> = Vec::new();
    // Where each used draft claim went: a place in `built`, or `None` if dropped.
    let mut used: HashMap<usize, Option<usize>> = HashMap::new();

    for group in reply.groups {
        let mut seen = HashSet::new();
        let members: Option<Vec<usize>> =
            group.from.iter().filter(|id| seen.insert(*id)).map(|id| place.get(id.as_str()).copied()).collect();
        let members = members.filter(|m| !m.is_empty() && m.iter().all(|i| !used.contains_key(i)));
        let Some(members) = members else {
            tracing::warn!(from = ?group.from, "merge group refused: an id is unknown or already used");
            n.refused += 1;
            continue;
        };

        // A reply written in haste joins whole topics. Of 32 groups of three or
        // more that readers judged, none stated one finding.
        if members.len() > 2 {
            tracing::warn!(from = ?group.from, "merge group of more than two claims: put side by side, not joined");
            n.refused += 1;
            reply.related.push(group.from);
            continue;
        }

        let mut claim = draft_claims[members[0]].1.clone();
        for other in members[1..].iter().map(|i| draft_claims[*i].1) {
            for quote in &other.quotes {
                let held = |q: &crate::ttd::artifact::ClaimQuote| {
                    q.source == quote.source && q.text.contains(&quote.text)
                };
                if !claim.quotes.iter().any(held) {
                    claim.quotes.push(quote.clone());
                }
            }
            extend_unique(&mut claim.sources, other.sources.clone());
            extend_unique(&mut claim.node_refs, other.node_refs.clone());
            extend_unique(&mut claim.counterarguments, other.counterarguments.clone());
        }
        claim.support_level = group.support_level.or(claim.support_level.take());
        clear_stale_single_source(&mut claim);

        // A reader can judge the group from this line alone.
        let texts: Vec<&str> = members.iter().map(|i| draft_claims[*i].1.text.as_str()).collect();
        tracing::info!(from = ?group.from, members = ?texts, text = %claim.text, "merge group");
        n.grouped += members.len();
        used.extend(members.iter().map(|i| (*i, Some(built.len()))));
        built.push((*members.iter().min().unwrap_or(&members[0]), claim));
    }

    for (id, reason) in reply.drops {
        match place.get(id.as_str()).filter(|i| !used.contains_key(i) && !reason.is_empty()) {
            Some(&i) => {
                tracing::info!(id, reason, text = %draft_claims[i].1.text, "the merge drops a draft claim");
                used.insert(i, None);
                n.dropped += 1;
            }
            None => {
                tracing::warn!(id, reason, "drop refused: unknown id, claim in use or no reason");
                n.refused += 1;
            }
        }
    }

    for (i, (_, claim)) in draft_claims.iter().enumerate() {
        if let std::collections::hash_map::Entry::Vacant(free) = used.entry(i) {
            free.insert(Some(built.len()));
            built.push((i, (*claim).clone()));
            n.kept_alone += 1;
        }
    }

    for (between, about) in reply.conflicts {
        let sides: Vec<usize> =
            between.iter().filter_map(|id| *used.get(place.get(id.as_str())?)?).collect();
        let [a, b] = sides[..] else {
            tracing::warn!(?between, "conflict refused: it needs two claims that are kept");
            n.refused += 1;
            continue;
        };
        if a == b {
            tracing::warn!(?between, "conflict refused: both claims are in one group");
            n.refused += 1;
            continue;
        }
        let side = |i: usize| format!("{} ({})", built[i].1.text, built[i].1.sources.join(", "));
        let (text_a, text_b) = (side(a), side(b));
        extend_unique(&mut built[a].1.counterarguments, vec![text_b]);
        extend_unique(&mut built[b].1.counterarguments, vec![text_a]);
        for i in [a, b] {
            built[i].1.support_level = Some("contested".into());
        }
        tracing::info!(?between, about, "the merge records a conflict");
        n.conflicts += 1;
    }

    // Where each related claim stands. The first relation that names a claim counts,
    // and one that shares a claim with it stands in the same place.
    let mut beside: HashMap<usize, usize> = HashMap::new();
    for list in reply.related {
        let mut sides: Vec<usize> =
            list.iter().filter_map(|id| *used.get(place.get(id.as_str())?)?).collect();
        sides.sort_unstable();
        sides.dedup();
        if sides.len() < 2 {
            tracing::warn!(?list, "relation refused: it needs two claims that are kept");
            n.refused += 1;
            continue;
        }
        let stand = |i: &usize| beside.get(i).copied().unwrap_or(built[*i].0);
        let first = sides.iter().map(stand).min().unwrap_or_default();
        let texts: Vec<&str> = sides.iter().map(|i| built[*i].1.text.as_str()).collect();
        tracing::info!(?list, ?texts, "the merge puts related claims side by side");
        for i in sides {
            beside.entry(i).or_insert(first);
        }
    }
    n.related = beside.len();

    let mut built: Vec<(usize, usize, Claim)> = built
        .into_iter()
        .enumerate()
        .map(|(i, (own, claim))| (beside.get(&i).copied().unwrap_or(own), own, claim))
        .collect();
    built.sort_by_key(|(stand, own, _)| (*stand, *own));
    merged.claims = built.into_iter().map(|(_, _, claim)| claim).collect();
    merged.areas_of_agreement = reply.agreement;
    merged.areas_of_disagreement = reply.disagreement;
    merged.uncertainties = reply.uncertainties;
    merged.gaps = reply.gaps;
    (merged, n)
}

/// The name of a draft claim in the prompt and in the reply, counted from 1.
pub(crate) fn draft_claim_id(draft: usize, claim: usize) -> String {
    format!("D{}.{}", draft + 1, claim + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ttd::stages::synthesis::parse_synthesis_xml;
    use crate::ttd::term_sheet::PromptProfile;

    fn draft(claims: &str) -> SynthesisArtifact {
        let xml = format!("<synthesis><claims>{claims}</claims></synthesis>");
        let mut draft = parse_synthesis_xml(&xml, "m", "v", PromptProfile::V2LitReview).unwrap();
        for q in draft.claims.iter_mut().flat_map(|c| &mut c.quotes) {
            q.status = Some(if q.text.contains("made up") { "absent" } else { "verified" }.into());
        }
        draft
    }

    fn claim(text: &str, paper: &str, rest: &str) -> String {
        format!(
            r#"<claim id="C"><text>{text}</text><support_level>single-source</support_level><year>{paper}</year><sources><source id="{paper}"/></sources><node_refs><ref>{paper}_n</ref></node_refs><quotes><quote source="{paper}">{paper} shows 7 lakes</quote></quotes>{rest}</claim>"#
        )
    }

    fn drafts() -> Vec<SynthesisArtifact> {
        let dissent = "<counterarguments><counterargument>one lake froze</counterargument></counterarguments>";
        vec![
            draft(&[claim("Moss dries.", "p1", ""), claim("Lakes drain fast.", "p2", "")].concat()),
            draft(&[claim("Lakes empty quickly.", "p3", dissent), claim("Lakes never drain.", "p4", ""), claim("Birds sing.", "p5", "")].concat()),
        ]
    }

    fn merge(reply: &str) -> (Vec<Claim>, MergeCounts) {
        let (reply, whole) = parse_merge_reply(&format!("Here it is: <merge>{reply}</merge> Done.")).unwrap();
        assert!(whole);
        let (merged, n) = fold_merge(&drafts(), reply, SynthesisArtifact::new("", "", "", "m", "v"));
        (merged.claims, n)
    }

    fn texts(claims: &[Claim]) -> Vec<&str> {
        claims.iter().map(|c| c.text.as_str()).collect()
    }

    /// Nothing in the reply, nothing lost: each draft claim stays as it is.
    #[test]
    fn claims_that_the_reply_does_not_name_stay_as_they_are() {
        let (claims, n) = merge("");
        let all: Vec<Claim> = drafts().into_iter().flat_map(|d| d.claims).collect();
        assert_eq!(claims, all);
        assert_eq!(n, MergeCounts { draft_claims: 5, kept_alone: 5, ..Default::default() });
    }

    /// A group holds all evidence of its members and the exact text of the first
    /// one that it names. It stands where its earliest member stood.
    #[test]
    fn a_group_holds_the_evidence_of_all_its_members() {
        let (claims, n) = merge(r#"<claim from="D2.1, D1.2"><support_level>converging</support_level></claim>"#);
        assert_eq!(texts(&claims), ["Moss dries.", "Lakes empty quickly.", "Lakes never drain.", "Birds sing."]);
        let group = &claims[1];
        assert_eq!(group.sources, ["p3", "p2"]);
        assert_eq!(group.node_refs, ["p3_n", "p2_n"]);
        assert_eq!(group.quotes.iter().map(|q| q.source.as_str()).collect::<Vec<_>>(), ["p3", "p2"]);
        assert_eq!(group.counterarguments, ["one lake froze"]);
        assert_eq!((group.support_level.as_deref(), group.year.as_deref()), (Some("converging"), Some("p3")));
        assert_eq!((n.grouped, n.kept_alone, n.refused), (2, 3, 0));

        // Also when the reply names a later member first.
        let (claims, _) = merge(r#"<claim from="D2.2 D1.1"/>"#);
        assert_eq!(texts(&claims), ["Lakes never drain.", "Lakes drain fast.", "Lakes empty quickly.", "Birds sing."]);

        // A wrapper with a longer name is no claim.
        let (_, n) = merge(r#"<claims><claim from="D1.2 D2.1"/></claims>"#);
        assert_eq!((n.grouped, n.refused), (2, 0));

        // Without a level in the reply, "single-source" is false for two papers.
        let (claims, _) = merge(r#"<claim from="D1.2 D2.1"/>"#);
        assert_eq!((claims[1].text.as_str(), claims[1].support_level.as_deref()), ("Lakes drain fast.", None));
    }

    /// The text of a member stands exactly as it was, whatever the reply writes.
    #[test]
    fn a_group_takes_no_new_text() {
        let (claims, n) = merge(r#"<claim from="D1.2 D2.1"><text>All lakes drain fast.</text></claim>"#);
        assert_eq!((claims[1].text.as_str(), n.refused), ("Lakes drain fast.", 0));
    }

    /// Three claims are never joined. They stay whole, side by side.
    #[test]
    fn a_group_of_three_is_only_related() {
        let (claims, n) = merge(r#"<claim from="D2.3 D1.1 D2.1"/>"#);
        assert_eq!(texts(&claims), ["Moss dries.", "Lakes empty quickly.", "Birds sing.", "Lakes drain fast.", "Lakes never drain."]);
        assert!(claims.iter().all(|c| c.sources.len() == 1 && c.quotes.len() == 1));
        assert_eq!((n.grouped, n.related, n.refused, n.kept_alone), (0, 3, 1, 5));
        // An id that is given twice does not make a pair larger.
        assert_eq!(merge(r#"<claim from="D1.2 D2.1 D1.2"/>"#).1.grouped, 2);
    }

    /// Related claims keep their own text and quotes, and only move together.
    #[test]
    fn related_claims_stand_side_by_side_and_stay_apart() {
        let sorted = |claims: &[Claim]| {
            let mut all: Vec<String> = claims.iter().map(|c| format!("{c:?}")).collect();
            all.sort();
            all
        };
        let all: Vec<Claim> = drafts().into_iter().flat_map(|d| d.claims).collect();
        let (claims, n) = merge(r#"<related ids="D2.3 D1.1"/>"#);
        assert_eq!(texts(&claims), ["Moss dries.", "Birds sing.", "Lakes drain fast.", "Lakes empty quickly.", "Lakes never drain."]);
        assert_eq!((sorted(&claims), n.related, n.refused), (sorted(&all), 2, 0));

        // Relations that share a claim stand together; a group can be related.
        let reply = r#"<claim from="D1.2 D2.1"/><related ids="D1.2, D2.3">birds at lakes</related><related ids="D2.3 D2.2 D9.9"/>"#;
        let (claims, n) = merge(reply);
        assert_eq!(texts(&claims), ["Moss dries.", "Lakes drain fast.", "Lakes never drain.", "Birds sing."]);
        assert_eq!((n.related, n.refused), (3, 0));

        for bad in [r#"<related ids="D1.1"/>"#, r#"<claim from="D1.2 D2.1"/><related ids="D1.2 D2.1"/>"#, r#"<drop id="D2.3">r</drop><related ids="D1.1 D2.3"/>"#] {
            let (_, n) = merge(bad);
            assert_eq!((n.related, n.refused), (0, 1), "{bad}");
        }
    }

    /// A bad group changes nothing: its members stand alone.
    #[test]
    fn a_group_with_a_wrong_id_is_refused() {
        for (reply, refused) in [
            (r#"<claim from="D1.2 D9.1"/>"#, 1),
            (r#"<claim from="C1 C2"/>"#, 1),
            (r#"<claim from=""/>"#, 1),
            ("<claim>Lakes drain.</claim>", 1),
        ] {
            let (claims, n) = merge(reply);
            assert_eq!((claims.len(), n.refused, n.kept_alone), (5, refused, 5), "{reply}");
        }
        // The first group that names a claim has it.
        let (claims, n) = merge(r#"<claim from="D1.2 D2.1"/><claim from="D2.1 D2.2"/>"#);
        assert_eq!((claims.len(), n.refused), (4, 1));
        assert_eq!(texts(&claims), ["Moss dries.", "Lakes drain fast.", "Lakes never drain.", "Birds sing."]);
    }

    /// Only a drop with a reason takes a claim out.
    #[test]
    fn a_drop_needs_a_reason() {
        let (claims, n) = merge(r#"<drop id="D2.3">not about thaw</drop><drop id="D1.1"/><drop id="D7.7">x</drop>"#);
        assert_eq!(texts(&claims), ["Moss dries.", "Lakes drain fast.", "Lakes empty quickly.", "Lakes never drain."]);
        assert_eq!((n.dropped, n.refused), (1, 2));
        let (claims, n) = merge(r#"<claim from="D1.2 D2.1"/><drop id="D2.1">repeats D1.2</drop>"#);
        assert_eq!((claims.len(), n.dropped, n.refused), (4, 0, 1), "a group keeps its members");
    }

    /// Both sides of a conflict stay, each with the other as counterargument.
    #[test]
    fn a_conflict_keeps_both_sides() {
        let (claims, n) = merge(r#"<claim from="D1.2 D2.1"/><conflict between="D2.1 D2.2">whether lakes drain</conflict>"#);
        assert_eq!(n.conflicts, 1);
        assert_eq!(claims[1].counterarguments, ["one lake froze", "Lakes never drain. (p4)"]);
        assert_eq!(claims[2].counterarguments, ["Lakes drain fast. (p2, p3)"]);
        assert!(claims[1..3].iter().all(|c| c.support_level.as_deref() == Some("contested")));
        for bad in [
            r#"<claim from="D1.2 D2.1"/><conflict between="D1.2 D2.1">x</conflict>"#,
            r#"<conflict between="D1.2">x</conflict>"#,
            r#"<drop id="D2.2">r</drop><conflict between="D1.2 D2.2">x</conflict>"#,
        ] {
            let (claims, n) = merge(bad);
            assert_eq!((n.conflicts, n.refused), (0, 1), "{bad}");
            assert!(claims.iter().all(|c| c.support_level.as_deref() != Some("contested")));
        }
    }

    /// The other sections are read, also behind a wrong closing tag. A reply that
    /// is cut off is used up to the cut.
    #[test]
    fn sections_are_read_and_a_cut_is_noticed() {
        let xml = r#"<merge><claim from="D1.1"/><areas_of_agreement><area>A < B</area></claims>
            <areas_of_disagreement><area>D</area></areas_of_disagreement><uncertainties><uncertainty>U</uncertainty></uncertainties>
            <gaps><gap type="empirical">G</gap></gaps>"#;
        let (reply, whole) = parse_merge_reply(&format!("{xml}</merge>")).unwrap();
        assert!(whole);
        let (merged, _) = fold_merge(&drafts(), reply, SynthesisArtifact::new("", "", "", "m", "v"));
        assert_eq!((&merged.areas_of_agreement[..], &merged.areas_of_disagreement[..]), (&["A < B".to_string()][..], &["D".to_string()][..]));
        assert_eq!(merged.uncertainties, ["U"]);
        assert_eq!((merged.gaps[0].description.as_str(), merged.gaps[0].gap_type.as_deref()), ("G", Some("empirical")));

        assert!(!parse_merge_reply(xml).unwrap().1);
        assert!(parse_merge_reply("<synthesis></synthesis>").is_none());
    }
}
