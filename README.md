# Clarification audit

**When a search system can ask only some users a follow-up question, whose answer does a change of wording displace?**

This repository provides an executable minimax solver, aggregate results and a Python checker for an offline study of budgeted conversational search. The comparison uses six scoring rules on three collections. For each proposed question, two edits are considered separately. The original queue is restored between edits.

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

## Minimax selection

The [solver](minimax.py) uses only Python's standard library. Run its [tests](test_minimax.py) with `python3 -B -m unittest -v`. They enumerate all feasible sets and all single edits on 500 small synthetic instances, including ties.

```python
from minimax import solve
chosen, regret = solve([[6, 5], [0, 5], [6, 9]], [6, 5])
assert chosen == (1,) and regret == 1.0
```

Each row supplies a wording score for each of the 2w candidates, with one column per candidate. The second argument gives the current scores. A scenario changes at most one column. In the example, selecting candidate 0 could cost 5 if its score fell to 0. Selecting candidate 1 costs at most 1. The solver returns w zero-based indices and the largest shortfall against the scenario's best w scores. An optional third argument gives distinct tie keys, with smaller keys first.

For candidate i, let t be the w-th highest score among the other candidates. Omitting i can increase the shortfall by A = max(high, t) − max(current, t). Taking i can increase it by B = max(t − low, 0) − max(t − current, 0). For each threshold among zero and all such penalties, require candidates whose A exceeds it, exclude those whose B exceeds it, then fill in descending current score. The objective adds the threshold to the shortfall on current scores. Ties favor a larger current sum, then the earliest keys. The solver rescales finite binary64 inputs to exact integers for these comparisons. It scans O(w²) entries for three wordings.

The finite threshold approach follows the budgeted robust optimization framework of [Bertsimas and Sim](https://doi.org/10.1007/s10107-003-0396-4). The problem here permits either an increase or a decrease in one coordinate. See also [Goerigk and Hartisch](https://doi.org/10.1016/j.dam.2022.11.013) on one-sided budgeted selection. The implementation targets a fixed band, before any reply gains are observed.

## Which answers become exposed?

- [Table 5 differences](results/table5.csv) give minimax minus the spread penalty. Exactly 17 rows have a lower score deficit. Ten of those have greater retrieval loss. The Sim-M LightGBM row has equal score deficit, so it contributes to neither count. This comparison differs from the original versus selective comparison above.
- [Paired ablation](results/ablation.csv) covers all 54 collection, scorer and rule combinations. The fixed arm keeps the original mandatory set and the candidates near the cutoff. The dynamic arm rebuilds both sets after each edit. Both re-solve around the current score and compare retrieval against the same original selection for that rule. The mean and spread penalty do not depend on the current wording once membership is fixed. For minimax, dynamic loss is higher in 16 of 18 comparisons and unchanged in two. These shared queues do not estimate prevalence.
- [Area questions](results/area.csv) isolate one DSTC2 field for the cross-encoder. Among edits where minimax loses retrieval gain, 25 hurt in both arms, 91 only after rebuilding, and none only in the fixed arm. Each harmful edit displaced the same request at original rank 55. The other fields are included in the collection totals.

In these files H counts harmful edits. The net columns subtract fixed from dynamic results. Membership changes refer to the mandatory set or the candidate set. The two arms can still select the same requests. The worse_L and better_L columns sum the positive and negative parts of paired changes in downside as positive magnitudes. Rounding to nine decimal places follows the full-precision calculations. Run `python3 verify.py` to check the intersections and paired arithmetic. The solver works on user-supplied scores. The release contains no per-request scores or dialogue text.
