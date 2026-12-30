# Score: count the checked quotes in finished reviews

`score` counts how much of a review carries a checked quote, and compares two groups of runs. It makes no model calls and needs no network. It does not say whether a review is good.

```bash
# Print the counts for the public samples.
cargo run -p score -- examples/reviews/*.yaml

# Compare two groups on a measure that you chose before the runs.
cargo run -p score -- old1 old2 old3 --vs new1 new2 new3 --decide "claims with on-topic quote %"
```

A run is a `synthesis.yaml` file, or a folder that holds one. If `plain.log` or `run.log` sits next to `synthesis.yaml`, the cost comes from there. The log must be complete, hold one run, and match the review by run id and time. Otherwise the tool says so and ignores it.

Runs resumed from one saved run share its id. They count as repeats, but their spread leaves out the noise of the stages that they share.

The tool refuses a file that it cannot count: without claims, quotes or a narrative, or with a quote status that it does not know. If the run itself wrote such a file, count that run as a failure. Do not leave it out of a comparison, or the worst result drops out unseen.

The tool points out a file without gaps, its last list, because that file may be cut short. It prints whether each run was degraded, or `?` when no log says so.

## Counts

| Measure | What it counts |
| --- | --- |
| claims | claims in the review |
| claim-paper pairs | one claim and one paper that it cites |
| cited papers | distinct papers cited |
| cited papers, abstract only and full text | the same papers, by how much of each the run held |
| abstract-only pairs and full-text pairs | pairs of each kind, with and without a verified quote |
| verified quotes | quotes that the file marks `verified` |
| off-topic quotes | verified quotes that share fewer than 3 long words with their claim, or come from a paper that the claim does not cite |
| claims with on-topic quote % | claims with at least one verified quote that is not off topic |
| pairs with verified quote % | pairs where the claim has a verified quote from that paper |
| verified pairs | the number of pairs behind that share |
| verified quotes before revision, verified pairs before revision | the same counts just before Stage 2 revises its merged output |
| quotes kept in revision %, pairs kept in revision % | what is in the finished review, as a share of what went into the revision |

The split by text needs the run's database, the only `.db` file next to `synthesis.yaml`. A paper counts as full text when at least 4,000 characters are stored outside its abstract. The tool reads the text and not `fulltext_status`, which can be wrong. A paper with nothing stored counts as abstract only. Without a database that holds the run, the split is left out.

'Quotes kept in revision %' shows whether the revision loses quotes. It can vary from run to run more than the final counts do. Once the revision only adds to the merged output (issue #31), any run under 100% points to a bug. A run at 100% does not show a better review. The shares are net: a quote that the revision adds makes up for one that it loses. So they can hide a full swap. In one replay the count went from 10 to 9, which reads as 90% kept, but all 10 of the old quotes had left their claims.

The numbers from before the revision come from the log. Older logs give the quotes only when they hold debug lines, and never the pairs.

On topic does not mean supported. One reader checked the 85 claims with an on-topic quote in eight reviews. The quote supported the main point of 49, only a part of 31, and nothing in 5.

Cost is minutes, model calls, tokens, list cost, failed calls and lost searches. A lost search is an arXiv or Semantic Scholar search that failed or ran out of budget. Only the Claude Code backend logs each call. For other runs, calls, tokens and cost show `?`, not zero. A Claude Code call that fails for good is not logged as a failed call, so that count can be low.

## Compare two groups

Choose one or two measures before you make the runs, and name them with `--decide`. The tool tests only those. It prints the rest as they are, and gives no verdict on the review as a whole.

Read each result with the four sizes printed under it. The shares rise when claims are dropped, merged or given fewer papers. They also rise when random sentences are added as quotes.

'Cannot tell' means that these runs cannot show a change. It does not mean that there was none.

The test is a pooled t-test with a 1 in 20 chance of a false alarm, shared between the measures that you name. To count, a change must beat this many times the spread:

| Runs in each group | One measure named | Two named |
| --- | ---: | ---: |
| 3 | 2.3 | 2.9 |
| 5 | 1.5 | 1.7 |
| 8 | 1.1 | 1.3 |

- The spread is one standard deviation, and never less than one item. With 15 claims, one item is 6.7 points. So with 3 runs in each group and one measure named, a share of claims must move at least 15.1 points.
- A spread from 3 runs is only a rough guess. The true one can be half as large or 6 times as large.
- One run against one run gets no answer.
- The command refuses a copied run, and refuses runs that their logs show to answer different questions.
- It warns when the groups differ in size, when more than one setting changed, or when it cannot tell.

## What it cannot see

- Whether a quote supports the claim or contradicts it.
- Whether the review found the right papers, or answers the question.
- Whether `verified` is true. It trusts the label in the file, so looser quote checking will raise the counts.

A person has to check those. Do not merge a change on these counts alone.
