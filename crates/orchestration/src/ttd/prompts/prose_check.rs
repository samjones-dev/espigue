//! The prompt that compares the cited sentences of one section with their papers.

/// Render the check of one section.
///
/// `section` holds its `n` cited sentences as `<s n="1">..</s>`. `findings` lists
/// every finding with its papers, so that a sentence with the wrong paper can get
/// the right one. `papers` is the text of the papers that the section cites.
///
/// The wording was tried on 270 sentences that blind readers had labelled. Asking
/// for a verdict on each cited paper is what makes the model see a paper that does
/// not belong: without it, it caught 1 of 12, with it 9 of 12.
pub fn render_prose_check(section: &str, findings: &str, papers: &str, n: usize) -> String {
    format!(
        "You are checking one section of a literature review against the papers it cites, before it goes out. \
Readers open the cited paper and expect to find the statement there.\n\n\
Each sentence with a citation is inside <s n=\"...\">. A marker such as [C9b] names one paper behind finding 9. \
The findings were written by a model from the papers, so a finding can itself be wrong. Where a finding and a \
paper differ, the paper is right.\n\n\
## All findings\n\n\
{findings}\n\n\
## What the cited papers say\n\n\
Text from the papers. \"[...]\" means that text is left out, so a thing you do not see there may still be in the \
paper.\n\n\
{papers}\n\n\
## The section\n\n\
{section}\n\n\
## What to do\n\n\
Take the {n} numbered sentences one at a time.\n\n\
First, go through every paper in the sentence's markers. Find the words in that paper that show the part of the \
sentence the marker stands behind. A paper on the same topic that does not show it does not count. List each paper \
under \"shows\" or \"not\".\n\n\
Then compare the sentence with those words. Look for:\n\
- a scope, a condition or a baseline that differs from the paper: what was measured, on what, against what;\n\
- a result the paper calls estimated, simulated or proposed that the sentence calls measured, or the other way \
round;\n\
- a sentence that says a paper, or the literature, does not do or report something that a paper here does;\n\
- a figure or a result that comes from another paper than the one cited.\n\n\
Advice, opinions and plans are the review's own. For such a sentence, a paper shows it when the sentence is right \
about what that paper did or found.\n\n\
If the words hold, answer ok, even when some papers are under \"not\": those markers are taken out for you. When \
every paper of a sentence is under \"not\", ok is not an answer: look in the findings for the paper that does show \
it, and if there is none, the sentence cannot stand as it is. If the words do not hold, or no cited paper shows \
them, write the sentence again with the smallest change that makes it true. Change only the wrong words, or use the \
marker of the paper that does show it. Keep everything that was right, keep the length and the style, and add no \
new material. Use only markers that appear in the findings. If nothing true is left to say, leave <fix> empty and \
the sentence is taken out.\n\n\
Do not change a sentence only because you would put it another way, or because the text you see is cut short.\n\n\
Answer with one line for every number from 1 to {n}, in order, and nothing else:\n\
<r n=\"1\" shows=\"C4a\" not=\"C4b, C4c\">ok</r>\n\
<r n=\"2\" shows=\"C7a\" not=\"\"><why>what the paper says instead, in a few of its own words</why><fix>the whole \
corrected sentence, with its markers</fix></r>"
    )
}

/// Render the last read of the whole text, after `corrections` were made in it.
///
/// Each section was checked alone, so a neighbour can still speak of words that
/// are gone, and the introduction can still say what a section no longer says.
pub fn render_prose_follow_up(text: &str, corrections: &str) -> String {
    format!(
        "Some sentences of this literature review were corrected after a check against the papers. The rest of the \
text was written for the old wording. Find the sentences that no longer fit, and put them right.\n\n\
## The corrections\n\n\
{corrections}\n\n\
## The review as it is now\n\n\
Every sentence is inside <s n=\"...\">. A marker such as [C9b] names a paper.\n\n\
{text}\n\n\
## What to do\n\n\
Go through the corrections one at a time. For each, read the sentences around it, and look in the rest of the \
review, the opening and the conclusion too, for a sentence that:\n\
- still says what the correction took back;\n\
- speaks of words, a result or a system that the correction took out, or now points at the wrong one with \"it\", \
\"this\", \"these\" or \"such\";\n\
- says the same as the corrected sentence beside it.\n\n\
Write such a sentence again with the smallest change that makes it fit. Use only what the corrections and the \
sentence itself say: no new facts, no new figures. Keep its markers. When nothing is left for it to say, leave \
<fix> empty and it is taken out.\n\n\
Leave every other sentence alone, and leave the corrected sentences as they are. Most corrections need no change \
elsewhere.\n\n\
Answer with one line for each sentence to change, and nothing else. If there is none, answer: none\n\
<r n=\"12\"><why>which correction it no longer fits, and how</why><fix>the whole sentence as it should be</fix></r>"
    )
}
