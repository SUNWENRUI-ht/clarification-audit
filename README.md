# Clarification audit

**When a search system can ask only some users a follow-up question, whose answer does a change of wording displace?**

This repository provides aggregate results and a Python checker for an offline study of budgeted conversational search. The comparison uses six scoring rules on three collections. For each proposed question, two edits are considered separately. The original queue is restored between edits.

## Check the numbers

From the repository root, run the following command with Python 3.10 or newer. No packages, model downloads or API keys are needed.

```sh
python3 verify.py
```

The script checks the aggregate arithmetic and reports how often selective rescoring changes fewer selections while increasing cumulative downside. It also compares two quota rules after deleting the competitor bearing the most loss.

| Collection | Requests | Edits per scorer | Reversals / scoring rules |
|---|---:|---:|---:|
| SGD | 1,266 | 2,532 | 2 / 6 |
| DSTC2 | 660 | 1,320 | 2 / 6 |
| Sim-M | 163 | 326 | 1 / 6 |

Selective rescoring reduced the number of changed selections in 17 of 18 comparisons. Five of those 17 had greater cumulative downside. All five had a lower signed sum of edit effects, although three had a higher mean gain before any edit. Comparisons share queues and outcomes, so these fractions do not estimate prevalence in deployed systems.

## Result files

- [Full queues](results/full.csv) contains 18 comparisons. The prefixes `raw` and `win` denote original scoring and selective rescoring near the cutoff. Each field has a 20% quota rounded to the nearest integer.
- [Targeted deletions](results/deletions.csv) contains the five reversal cases under two budget rules. The rate rule recalculates quotas after deletion. The count rule preserves the original quotas. The columns `survive_rate` and `all_rate` give counts from the separate enumeration of all single deletions at a fixed rate, repeated on both rows for convenience.
- [Subqueue sampling](results/sampling.csv) contains 2,000 draws per collection and scheme, shared across scorers. The field scheme samples 80% within each field. The cluster scheme samples 80% of normalized query groups or callers. The columns `fewer`, `higher` and `both` count fewer changed sets, higher loss and their intersection. The frequency uses all draws as its denominator.

## Metrics

Each edit has a signed change in total retrieval gain relative to its own unedited policy. Retrieval gain is measured by the change in nDCG@3 when the recorded reply is appended to the query.

| Field | Meaning |
|---|---|
| n, asked | Number of eligible requests and total selected requests |
| G | Mean gain per eligible request on the unedited queue |
| C | Edits changing the selected set |
| bad | Edits decreasing total gain |
| L | Sum of the magnitudes of decreases |
| positive | Sum of increases |
| D | Signed sum across isolated edits, equal to positive minus L |
| reversal | 1 if C decreases and L increases under selective rescoring |

## Scope

The checker verifies relationships among published summaries. Recomputing model predictions and replaying individual requests require separate research materials. This release excludes training and scoring implementations, per-request scores and outcomes, dialogue text and model weights. The Sim-M evaluation uses a closed catalog constructed from booking states, including evaluation profiles. The study measures offline retrieval outcomes.

Source collections include [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), [DSTC2](https://github.com/matthen/dstc/releases/tag/v1) and [Sim-M](https://github.com/google-research-datasets/simulated-dialogue/tree/9c5752ffa60d00c58efe52ce2ec6a29f2c2bb47b/sim-M).

## Additional checks

[Band comparisons](results/band.csv) report three rules at the same scoring budget. The rule called `window` uses the mean minus the population standard deviation in the candidate band. The `mean` rule averages scores in that same band. The `minimax` rule minimizes the largest score deficit under at most one wording change within a fixed band. R sums the worst deficits of the individual service fields. Only compare this quantity within a given collection and scorer. In the retrieval evaluation the band and its scores are recomputed after each edit. The score guarantee does not bound the change in observed retrieval quality. Printed results use nine decimal places.

[Model screen](results/screen.csv) counts the outcomes of a separate automated check. Both directions of an English question pair must receive the entailment label from XLM-R large XNLI for the pair to pass. The screen accepted every original pair, even those initially marked uncertain. Its 98.69% observed agreement with the original automated labels equals chance agreement given the marginals. There is no independent human ground truth. Sixteen deliberately mismatched questions were tested separately after observing this result. They do not enter the agreement statistic.
