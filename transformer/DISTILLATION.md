# Local distillation trial

## Decisions before running

Use the frozen Span four-block teacher for next-token probabilities at temperature one on real training prefixes. Students start from its first and last blocks and all its non-block parameters. No remote teacher, authored answer, filtered generation or evaluation prompt enters fitting. Compare hard next-token cross entropy, an equal mixture with soft cross entropy, and the same mixture with the probability rows shuffled within each batch over valid targets only. The last arm is a destructive control. Shuffling can occasionally preserve a row by chance.

Take eligible training documents 6,144 through 8,191 in the [existing shuffled pool](recall_fit.py), zero based, excluding the preceding experiments. One seeded window per document, at most 256 targets. Run one pass in batches of four with two orders, seeds 802 and 803. Use the same batches, initialization and AdamW schedule in all three arms of each run. Record identities and offsets. Test masking, target alignment and immutability. Use only final states. Run CPU float32. Do not save a matrix of training logits.

Primary outcome is cross entropy in bits per token over the next 512 eligible validation documents of length at least 256, skipping the 512 used in [the first trial](TRIAL.md). Report perplexity, teacher gap and paired 4,000-draw document bootstrap intervals. For a positive pilot require reductions against hard targets and shuffled supervision with both intervals above zero in each order. Same documents, two orderings, no independent pretraining replicates. No default change. Record any failure before changing the design.

The objective follows [Hinton, Vinyals and Dean](https://arxiv.org/abs/1503.02531). At temperature one, soft cross entropy and forward KL differ by a teacher-only term. This pilot does not cover free-running student contexts or sequence-level behavior, issues motivating methods such as [MiniLLM](https://arxiv.org/abs/2306.08543).
## Data sufficiency correction before fitting

The first preparation stopped on the test-size check before any weights changed. The original validation slice did not have 1,024 eligible long documents. Continue the same list with previously unused complete validation documents in file order from byte 21,000,000 through EOF (22,502,601 exclusive), after removing normalized matches to all preceding ranges. Preserve the 512-document target and all other decisions.
