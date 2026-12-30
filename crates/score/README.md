# Score: did the reviews get better?

`score` reads finished reviews and counts how much of what they say a reader can trace to words in a paper. It makes no model calls and needs no network.

```bash
# Print the checks for the public samples.
cargo run -p score -- examples/reviews/*.yaml

# Compare two groups of runs.
cargo run -p score -- old1 old2 old3 --vs new1 new2 new3
```

A run is a `synthesis.yaml` file, or a folder that holds one. If `plain.log` or `run.log` sits next to `synthesis.yaml`, the cost comes from there.

## Quality

A claim is backed when a verified quote comes from a paper that the claim cites, and the quote is about the same thing. The quote must share three long words with the claim, or one number of two digits or more.

Each number has a guard, because each can be raised by a change that makes reviews worse. A gain does not count while its guard falls by more than its spread.

| Measure | Good | How to cheat | Guard |
| --- | --- | --- | --- |
| backed claims %: claims with a backing quote | up | drop the hard claims | backed claims |
| backed links %: claim-to-paper links with a backing quote | up | cite one paper each time | backed papers |
| backed papers: papers that back at least one claim | up | pad each claim with papers | backed links % |
| traced numbers %: numbers in claims that appear in the claim's own verified quotes | up | leave numbers out | traced numbers |
| backed prose %: sentences that cite a backed claim | up | cite the same few claims | backed claims |
| top paper %: claims that cite the most-cited paper | down | pad each claim with papers | backed links % |
| ambiguous labels: labels such as 'Yang et al., 2026' that mean two papers | down | cite fewer papers | backed papers |
| leaked ids: marks such as `C7` or `T2` left in the text | down | write less | words |

## Size

These numbers have no good direction. They show what else moved: claims, backed claims, traced numbers, cited papers, off-topic quotes, words, uncited sentences and absence sentences.

An absence sentence says that nobody has done something. The count comes from a word pattern and is rough.

## Cost

Minutes, model calls, tokens, list cost, failed calls and lost searches. A lost search is an arXiv or Semantic Scholar search that failed or ran out of budget.

Only the Claude Code backend logs each call. For other runs, calls, tokens and cost show `?`, not zero. A Claude Code call that fails for good is not logged as a failed call, so that count can be low.

## When a difference counts

- The test is a pooled t-test. It shares a 1 in 20 chance of a false alarm across all the quality measures.
- `needs` is the smallest change that counts. Look at it before you plan a comparison.
- With 3 runs in each group, a quality change must be 4.3 times the spread (one standard deviation) to count. With 5 runs it is 2.3 times, and with 8 runs 1.6 times.
- One run against one run gets no answer. Use three or more in each group.
- The spread is never taken as less than one item, even when the runs agree exactly.
- The command refuses a copied run, and refuses runs that its logs show to answer different questions.
- It warns when more than one setting changed, or when it cannot tell.

'No real difference found' does not mean that the groups are equal. It means that these runs cannot show one.

## What it cannot see

- Whether a quote supports the claim or contradicts it.
- Whether the review found the right papers, or answers the question.
- Whether `verified` is true. It trusts the label in the file, so a change that loosens quote checking will look like a gain.

A person has to check those. Do not merge a change on this score alone.
