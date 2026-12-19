# Local distillation trial

## Decisions before running

Use the frozen Span four-block teacher for next-token probabilities at temperature one on real training prefixes. Students start from its first and last blocks and all its non-block parameters. No remote teacher, authored answer, filtered generation or evaluation prompt enters fitting. Compare hard next-token cross entropy, an equal mixture with soft cross entropy, and the same mixture with the probability rows shuffled within each batch over valid targets only. The last arm is a destructive control. Shuffling can occasionally preserve a row by chance.

Take eligible training documents 6,144 through 8,191 in the [existing shuffled pool](recall_fit.py), zero based, excluding the preceding experiments. One seeded window per document, at most 256 targets. Run one pass in batches of four with two orders, seeds 802 and 803. Use the same batches, initialization and AdamW schedule in all three arms of each run. Record identities and offsets. Test masking, target alignment and immutability. Use only final states. Run CPU float32. Do not save a matrix of training logits.

Primary outcome is cross entropy in bits per token over the next 512 eligible validation documents of length at least 256, skipping the 512 used in [the first trial](TRIAL.md). Report perplexity, teacher gap and paired 4,000-draw document bootstrap intervals. For a positive pilot require reductions against hard targets and shuffled supervision with both intervals above zero in each order. Same documents, two orderings, no independent pretraining replicates. No default change. Record any failure before changing the design.

The objective follows [Hinton, Vinyals and Dean](https://arxiv.org/abs/1503.02531). At temperature one, soft cross entropy and forward KL differ by a teacher-only term. This pilot does not cover free-running student contexts or sequence-level behavior, issues motivating methods such as [MiniLLM](https://arxiv.org/abs/2306.08543).
## Data sufficiency correction before fitting

The first preparation stopped on the test-size check before any weights changed. The original validation slice did not have 1,024 eligible long documents. Continue the same list with previously unused complete validation documents in file order from byte 21,000,000 through EOF (22,502,601 exclusive), after removing normalized matches to all preceding ranges. Preserve the 512-document target and all other decisions.
## Probability arithmetic correction

The initial float32 normalization check stopped the pilot on a row sum outside 1 ± 0.000001. Keep the tolerance, log the maximum original deviation, compute softmax in float64, cast probabilities to float32 and sum them in float64 for the check. Reject nonfinite teacher logits. Restart both orders from the same original weights. No incomplete fit is used.
## Pilot outcome

Both orders met the prediction criterion. **The first two-block model remains experimental.** Each run started with 524,928 inherited weights, a 38.47% reduction from 853,120. All three arms shared one set of 430,866 natural labels and their order within each run. Scores below are bits per token across 131,072 test tokens. Lower is better.

| Training order | Hard | Mixed | Shuffled | Hard minus mixed | 95% document interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 802 | 3.99143 | 3.92116 | 5.04724 | 0.07027 | 0.06818 to 0.07246 |
| 803 | 3.98801 | 3.91798 | 5.02063 | 0.07003 | 0.06792 to 0.07225 |

The frozen teacher scored 3.25514 and the untrained pruned decoder scored 6.03162. Mixed perplexity was 15.15 and 15.12 versus 15.91 and 15.87 for hard training. The teacher achieved 9.55. Order-to-order spread in the gain was 0.00024 bits. The two orders share documents and starting weights. The intervals are paired bootstraps over documents, not over training runs. The randomized target control strongly damages learning. This comparison does not distinguish all forms of smoothing from learning specific teacher associations.

On an Intel Core i5-10210U with three training threads the mixed steps took approximately 50 and 43 seconds, excluding 33 and 28 seconds of shared teacher work and excluding data preparation and evaluation. The clock includes other machine activity. These measurements are indicative only. The largest raw float32 sum deviation on replay was 0.000002146. See [numerical accuracy in PyTorch](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

### Data and independent checks

Training and evaluation used [pinned byte ranges](sources.py) of TinyStories V2 GPT-4, revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The training manifest records SHA-256 of whitespace-normalized document bytes, token offset, number of labels and SHA-256 of the padded 257-element little-endian u16 row. The test stream contains a start token and 256 tokens per document. The batch stream hashes include padding. A [post hoc comparison](evidence/recall/distillation/exposure.json) checked the 512 documents against 156,147 complete source records in the four prior training ranges, including the teacher's sources. No duplicate under case folding, whitespace and apostrophe normalization or exact normalized 50-word passage was found. This does not exclude paraphrases, shorter matches or exposure outside the recorded sources.

[New ownership tests](evidence/recall/distillation/ownership.json) also gave zero complete two-owner reversals in all six groups for both first-order students. Neither has demonstrated entity tracking. The probe checks compare NumPy with Torch on 32 sampled ownership prefixes per model. The largest absolute discrepancy among those logits was below 0.000021. No free-running quality claim follows from teacher-forced log loss.

[Results and training identities](evidence/recall/distillation/result.json) · [Order 802 costs](evidence/recall/distillation/costs-802.json) · [Order 803 costs](evidence/recall/distillation/costs-803.json) · [Data manifest](evidence/recall/distillation/manifest.json) · [Emperor window census](../integrations/emperor/)

### Replay

Run these from this directory with NumPy. The first order is supplied for both treatments by design. The [student reader](student.py) accepts only these two research streams. Each file is the concatenation of two blocks and the final gain, position array and tied token table in [the usual array order](FORMAT.md), without a header. Verify the SHA-256 values against trusted results. No changes to the default model format are required.

~~~sh
python -O student.py mixed "The bird landed beside" --seed 1001 --tokens 96
python -O student.py hard "The bird landed beside" --seed 1001 --tokens 96
python -O check_recall.py
~~~

With the [training dependencies and source ranges](RECALL.md), run `python distill.py` to produce all six final streams, then `python student_probe.py` to reconstruct probe vectors for order 802. Outputs go to `out/direct/recall/distillation`. [distill_eval.py](distill_eval.py) evaluates the shipped students and test fingerprint, and writes the exposure and ownership diagnostics there. It never updates the weights. The experiments share a tokenizer and an evaluation procedure. No external model output was used as a target.
