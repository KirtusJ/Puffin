# Reciprocal continuation and transfer at fixed parameter count

**Decision.** Retain Span. Training to distinguish a true story from one with a substituted opening increased the average margin assigned to the true opening. The [predeclared requirements](PAIR_PLAN.md) for better two-way accuracy, transfer, ordinary loss and writing quality were not met.

| Evaluation | Span | Ordinary continuation | Reciprocal continuation |
|---|---:|---:|---:|
| Both stories preferred their own opening, 64 tokens intervening | 56.25% | 57.29% | 58.72% |
| Same test, overlap counts tied | 41.59% | 45.72% | 46.90% |
| Both stories, 16 tokens intervening | 75.78% | 76.82% | 77.34% |
| Mean opening advantage at 64, bits per target | 0.06648 | 0.06535 | 0.07748 |
| Both ownership assignments correct | 1.33% | 3.56% | 3.67% |
| Individual ownership answers correct | 50.17% | 51.22% | 51.28% |
| Story loss, bits per target | 2.80556 | 2.80897 | 2.80986 |
| Bacon essay loss | 7.77206 | 7.82407 | 7.82685 |
| Spectator essay loss | 8.15686 | 8.19141 | 8.19423 |

Each training column averages three matched orders. On 256 pairs, Ordinary got 146, 145 and 149 complete wins. Reciprocal got 150, 150 and 151. The gain was **1.43 percentage points**, with a paired 95% resampling interval from −0.26 to +3.26 points. For the 113 overlap ties the gain was 1.18 points [−1.18, +3.83]. The margin rose by 0.01213 bits [0.01055, 0.01371]. Ranking pressure can change confidence without changing the winner.

## Design and controls

The [plan and training code](https://github.com/KirtusJ/Puffin/tree/227d54d/transformer) fixed the comparison before optimization. Both arms begin at the same pretrained [Span](checkpoints/span/manifest.json), with 853,120 parameters, context 256, four blocks, four heads, width 128 and a tied 1,280-token vocabulary. An update sees four pairs. Each arm takes 192 AdamW updates and 315,457 nonpadding next-token targets under each order, 31, 73 and 119. The second objective adds an extra pass over switched openings. This matches examples and updates only. Accumulated update time on one shared CPU host was about 139 s versus 215 s. Shared load varied.

For each direction let d equal the shifted-opening loss minus the true-opening loss, averaged over 48 tokens in natural log units, following 64 unchanged tokens. Ordinary minimizes next-token loss. Reciprocal adds 0.08 times the mean of softplus(−6d) over directions. A complete win requires d strictly positive on both halves. Reversing which opening is correct controls for a globally attractive introduction. The [coherence modeling literature](https://aclanthology.org/2022.acl-long.418/) motivates testing transfer across tasks. [Evaluation work](https://aclanthology.org/2021.tacl-1.38/) cautions against relying on synthetic discrimination to assess generated prose.

* The [data reader](pair_data.py) uses the [pinned TinyStories V2 source](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). The training range is [192, 208) million bytes and evaluation [208, 224). Partial documents and repeated normalized document keys are excluded. Each opening ends at a sentence boundary, has 24–72 tokens, and contains one distinct name from a list of 15. Others outside the list can occur.
* Both members have equal opening lengths and the same recognized name. Greedy pairing favors equal counts of distinct ASCII letter sequences of length at least four shared with the scored window. This uses reference text to design a challenge. It does not expose future tokens to the causal prediction. The 16-token probe changes the target window as well as its distance.
* The [post hoc audit](evidence/pair/audit.json) found two shared opening strings across training and test, in pairs 57 and 148, despite disjoint documents. Removing both gives +1.57 points [−0.13, +3.28]. Only 21 tied pairs also match overlap counts with the **intervening** text. On those, +1.59 points [−3.17, +7.94] is inconclusive. Other lexical cues remain.
* The remaining 512 stories are unpaired documents of at least 128 tokens reserved before matching. They contribute 107,597 targets, up to 256 each, including end tokens when they fit. Report the mean of document losses. Reciprocal increased loss against Span by 0.00429 bits [0.00107, 0.00734]. The [essay regression](LONGFORM.md) covers all tokens of 57 Bacon and 155 Spectator documents with successive windows of 256 targets and one boundary token. The essays were used previously. This cannot measure sustained essay generation.
* The [transfer challenge](pair_eval.py) crosses three pauses, ten name pairs and ten object pairs. Swap who takes which object, preserve the token multiset and ask about the same person. Score the two object tokens directly. The 300 pairs produced 32 and 33 complete wins across three orders. Reciprocal picked the same object under both assignments in 857 of 900 observations. Removing the assignments leaves identical queries. Span achieved zero paired wins on this deletion check. The gain was 0.11 points [−1.56, +1.78], below the five-point requirement.
* The [summary](evidence/pair/summary.json) uses 5,000 resamples of matched item differences averaged across orders before resampling. These descriptive intervals condition on the trained models. Shared templates, documents from the same corpus and reuse of the same items across orders preclude treating each answer as independent. No population or multiple-testing guarantee is assumed.

## Writing and network observations

OpenAI suggested reciprocal comparisons. Fable flagged lexical shortcuts. Neither supplied training targets. Both evaluated [24 raw continuations](evidence/pair/samples.json) with shuffled identities from the first order, six story prefixes and two essay prefixes. Each judged the same anonymous sets without seeing the other's response. The [ballots](evidence/pair/judges.json) record a preference separately from passing. Both accepted **0 of 24**. Issues included losing track of Tim, abandoning a gift after introducing it and replacing a formal argument with unrelated dialogue. This is a strict, small, automated assessment. No human calibration or independent model-family sampling is implied.

In the [network map](../gui/NETWORK.md), compare Pair · ordinary and Pair · reciprocal. The [first 16 test pairs](evidence/pair/network.json) use the first story and the query immediately before the scoring window. Average last-block attention to the original opening, excluding the start token, moved from 11.18% to 11.80%. For substituted openings it moved from 10.56% to 11.21%. The mean between-model Jensen–Shannon divergence of next-token probabilities was 0.000132 bits for intact inputs and 0.000685 for switches. Attention movement on both conditions does not identify the cause of a prediction.

## Reproduction and handoff

See [training inventory](evidence/pair/index.json) for code, model and cohort digests. The inventory separates earlier distillation records, training and evaluation. The [source terms and software license](../README.md#credits-and-licensing) have separate scopes. The corpus is excluded. The delivered checkpoints are order 31 as planned. The other orders have [loss traces, timing and hashes](evidence/pair/fit.json) and [per-item results](evidence/pair/scores.json). A second CPU run from a fresh export of the planned training code, initial checkpoint, saved training array and cohort manifest reproduced all six weight files byte for byte on this machine. It did not independently download the corpus or vary the numerical stack.

Run from the project root with the [training dependencies](README.md). The first two commands use local files. Regeneration needs the pinned source bytes. The last line checks the stored inventory, without rewriting it.

~~~sh
python -O transformer/check_pair.py --draws
python transformer/pretraining_index.py
python transformer/long_data.py
python transformer/pair_data.py
python transformer/pair_fit.py
python transformer/pair_eval.py
python transformer/pair_samples.py
python transformer/pair_map.py
python transformer/pair_audit.py
python transformer/pretraining_index.py
~~~

Fresh outputs go to `out/direct/pair`. The network observation reads the shipped first order. Compare corresponding scores and weight hashes with the stored evidence. Teacher requests are regenerated locally without contacting a service. The checker validates recorded ballots and reruns the draws, not the remote judgments. The same negative result leaves open whether different data or training schedules can improve binding.
