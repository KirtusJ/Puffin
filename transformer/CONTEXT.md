# A paired test of predictive context

The subject is a byte-pair causal decoder. The workshop, scene tables, grammar, retrieval and output editing are excluded. A reader should be able to falsify the claim that an improvement in likelihood demonstrates sustained coherence.

## Design fixed before measuring the new models

Start both arms at the same [128-position checkpoint](experimental/openings/manifest.json). Use 28,672 shuffled new documents from bytes [48,000,000, 80,000,000) of the pinned training file, excluding normalized duplicates of the first 48 MB. Keep complete documents when possible. For longer documents choose the first or last window with probability 1/4 each, or draw a uniformly located window with probability 1/2. Keep the byte vocabulary and original punctuation. There are 6,007,313 targets including 23,623 real endings. No cross-document attention. For the control, split each row after target 128 and carry that last token as input to the next half. Both arms have identical labels, document batches, update count and optimizer schedule. The longer model has 16,384 extra positional parameters. The control also resets positions. This is one paired training run, without a multi-seed estimate.

The new positions start near the mean of positions 96–127 with independent noise scaled by half their sample standard deviation. Preserve the first 128 rows. Reset AdamW and train all tensors by ordinary causal cross-entropy. Use the final update without selection on test loss. Measure warm CPU training with and without removal of trailing padding. Wall times include contention and are local observations.

## Checks

* Use held-out validation bytes [8,000,000, 11,000,000). Exclude normalized duplicates of all training ranges and earlier evaluation ranges. Shuffle with seed 63019. Use the first 512 eligible documents with at least 256 text tokens. Report opening and final-window text loss per byte. Compare both arms and the initial checkpoint on the same target bytes. Also measure loss across the position boundary.
* Primary intervention on the 256-position model. Score text tokens 241–256 (one-based), preserving the most recent 128 tokens before the block. Replace text tokens 1–112 with a different document's corresponding tokens. Preserve the beginning symbol, sequence length, scoring locations and target. Use two fixed circular donor shifts, 1 and 113. Report the paired change in bits per byte, its document bootstrap interval and the fraction of documents helped. Break out targets with a token ID absent from the original 112. Also disrupt distant order while preserving token counts. A lower 95% bootstrap endpoint above zero for the donor change supports sensitivity on this sample. A nonpositive endpoint on absent-token targets leaves benefit beyond direct token recurrence unresolved. Discontinuities, topics and tokenization remain competing explanations.
* Compare the long model with its own final 128-position window and the matched control. Keep the latter comparison separate from the intervention since absolute positions differ. Report repeat rates and stops on 32 unedited generations at matched budgets, plus the longer samples. Use an independent, unfiltered length cohort for generation. Do not count censoring as successful resolution. Treat any masked reader scores as secondary. A strong loss result does not substitute for readable text.
* Compare the same models on an independent prose source as a transfer stress test. Evidence on English fiction alone cannot validate general-purpose or multilingual competence.

The [context manipulation study by O'Connor and Andreas](https://aclanthology.org/2021.acl-long.70/) motivates the content and order controls. The [TinyStories study](https://arxiv.org/abs/2305.07759) motivates checking free generation separately from loss. No cross-study ranking is assumed.

## Implementation checks before reading paired losses

For a 128-position decoder, 16 labels fit with 113 prior tokens, since the first label is predicted from the last prior token. This corrects an off-by-one in a preliminary scoring script. The final block therefore starts with token 128 as input. A separate deletion control keeps BOS and text tokens 113–240 at the same absolute positions as in the intact long run. Also report a rotation by 56 and a complete seeded shuffle of the first 112 tokens. The primary donor comparison is unchanged.

Individually score the first 16 long-budget samples on readability, continuity and development with two automated readers. These ratings are descriptive. They concern the long model only and were collected before the matched control completed. They cannot estimate a change relative to the short model. The two samples of documents may overlap.
