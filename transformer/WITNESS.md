# Retaining contradictory reports in a small CPU model

**Decision.** Preserve the two signs separately, aggregate duplicate reports by maximum for the presence question, and retain an exact witness index outside the language model. The [Emperor implementation](../integrations/emperor/evidence/) is the reference for well-formed files. This experiment supplies no evidence that the deployed language model can extract these records from prose.

## Observation and scope

An ordered key consists of two six-bit identifiers. A report asserts or opposes one key. For a query *q*, return two indicators of existence, one for each sign. Neither, support, opposition and both have distinct meanings. This use of independent positive and negative information follows the [four-valued tradition of Dunn and Belnap](https://plato.stanford.edu/archives/sum2026/entries/truth-values/). No inference rules of that logic or stages of the ACR protocol are claimed here. The motivating review question is whether a claim has contrary evidence **in the supplied records**. The number of duplicates cannot settle its truth.

For a file of reports, the reference can answer a second question. Which records should a reviewer inspect first? The adapter keeps the first witness on each side. The learned model predicts presence alone and discards provenance. Its sign routing, query extraction and permutation-invariant pooling are supplied. [Deep Sets](https://arxiv.org/abs/1703.06114) is relevant precedent for invariant functions.

## Two row classifiers and two aggregations

A deterministic teacher labels a row by equality of its ordered key and the query. For each of 2,048 training queries drawn with replacement, the training set includes one hit and a single-bit miss. Training identifiers span 0–47. Keys whose components sum to a multiple of five are excluded. Both learners receive 800 Adam steps on 128 sampled rows per step with the same supervision. Random batches differ. This is one fit per architecture.

* The unstructured control passes the 24 raw bits through 16 ReLU units and a scalar readout.
* The tied classifier receives 12 aligned query and report bit pairs. Each pair selects one of four shared trainable scalars. A sum and one learned bias give the row logit. This is a strong bias toward comparison. There is no hand-entered equality table.

For each sign separately, take either the sum or maximum of the sigmoid scores on its rows. An empty group has score zero. Report presence above 0.5. The [record](evidence/links/witness.json) includes all weights.

Each test cell contains 128 queries. The same query is tested on all four statuses, each in two orders. To receive credit for a group, all eight classifications must be right. Each sign has the same counts and marginal distributions of both fields across the quartet. Within pairs of rows the second field changes partners to turn a witness on or off. The new-pair test withholds the query combination. Distractor keys may be familiar. The new-ID test uses only values 48–63.

| Queries | Rows | Unstructured sum | Unstructured max | Tied sum | Tied max |
| --- | ---: | ---: | ---: | ---: | ---: |
| New pairs | 12 | 0 | 4 | 128 | 128 |
| New pairs | 120 | 0 | 1 | 128 | 128 |
| New pairs | 512 | 0 | 2 | 0 | 128 |
| New IDs | 12 | 0 | 0 | 128 | 128 |
| New IDs | 120 | 0 | 1 | 128 | 128 |
| New IDs | 512 | 0 | 0 | 0 | 128 |

Only tied max met the [95% requirement](LINK_PLAN.md) in all cells. Lengths are measured in structured reports, independent of the transformer's 256-token limit. Sign counts, fields and queries were designed here. No natural-language ability follows.

## An adverse case and a bound

The matched quartet has an unintended shortcut. When the query (a,b) is present, its diagonal counterpart (c,d) is also present with the same sign. A classifier detecting a two-bit mismatch could look perfect. We checked the actual tied score on all 4,096 candidate keys for each of four fixed queries, including keys outside the construction. We also examined the complete algebraic domain.

Write the stored table in bit-pair order 00, 01, 10, 11 as A, B, C, D, and the bias as β. Inspection of the stored weights gives

~~~text
0.65 < A,D < 0.67       B,C < −9.37       −2.8 < β < −2.79
~~~

Every matching row therefore has logit greater than 12 × 0.65 − 2.8 = 5. A nonmatch has at least one mismatch and has logit below 11 × 0.67 − 9.37 − 2.79 = −4.79. Thus thresholded maximum gives the two existential indicators for any finite list of valid keys in real arithmetic with these weights. This is a property of the fitted table and the supplied pooling rule. The runtime and floating-point implementation have no formal proof here.

By contrast, query (63,63) and 69 positive copies of (63,31) give a false witness with sum pooling. The maximum mismatch logit is 11D + C + β ≈ −4.911350, giving per-row mass about 0.007309. At 68 copies the sum is below 0.5. At 69 it is above. A sign-specific sum of positive errors cannot support an unrestricted duplicate count.

The six-bit limit is material. A naïve bit extractor maps 64 to 0 when it discards high bits. The reader now rejects the invalid key. The Emperor scripts reject malformed IDs and signs, verify framing through the host, and can reject a file after an earlier batch contains a valid match. A success condition requires a complete result.

## Reproduction

From this directory run `python -O witness.py` with the [training dependencies](LINKS.md). To exercise both implementations supply `--empfold PATH` pointing to a trusted build of the [native adapter](../integrations/emperor/evidence/). The latter compares 48 complete permuted files, including positions of witnesses. The separate native test makes 308 invocations. Neither test establishes equivalence over arbitrary binary inputs. Results go to `out/direct/links/witness.json` under the root.
