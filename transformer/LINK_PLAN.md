# Language and evidence experiment

## Decisions before scoring

Keep the published Span model and deployment contract unchanged. Use a focused ACR to test three separate decisions. One concerns conditioning on a prior name. One concerns the observation status of an explicit claim. One concerns the release of a comparison tool. A gain on one does not promote another.

### Natural continuation and an external teacher

Start each arm at the same two-block distilled student (802). Use identical training windows taken from 512 documents containing two names and a further observed mention of one of them. Choose the last eligible mention with both candidates in the most recent 152 input tokens. Take natural windows ending at that mention, including ordinary next-token supervision throughout. Use the next unused 32 MB of the TinyStories training file. Validate separately on the following 16 MB. Eliminate normalized whole-document overlap with all earlier ranges. Shared shorter passages and the independent teacher's training exposure remain possible.

Compare ordinary pretraining alone, plus a two-name auxiliary loss from the observed continuation, and plus the same loss with an equal mixture of observed labels and probabilities from a frozen, separately trained SmolLM2-135M decoder. Include a permutation of the external teacher labels as an alignment control. No sampling of external prose. The teacher receives no target bytes. Both alternatives must be single tokens with the same leading space in each tokenizer. Four passes, AdamW, batch eight. Keep final states. Distinguish vocabulary-wide prediction from two-choice performance.

On new natural cases compare mean two-choice log loss (primary), accuracy, full-vocabulary rank one, name-exchange reversals and late mentions with older antecedents. Compare paired document uncertainty by resampling 4,000 times. Compare full-context and truncated histories on exactly the same continuation. Shortening can change positions. The second evaluation uses untargeted full windows from separate documents. Publish unfiltered continuation samples. Require strictly positive lower endpoints on the primary improvement against both hard and shuffled auxiliary controls for alignment evidence. Do not infer general writing ability or adopt new weights from these tests alone.

### Explicit reports

Teach a separate lightweight model to predict two bits, positive and negative evidence for a specific ordered key. The exact symbolic rule supplies labels. Measure generalization to new key combinations, identifiers, longer sequences, permutations, duplicates and matched sign swaps. Test a learned mapping with and without structural help. Require at least 95% complete matched sets in each claimed regime. Compare the Emperor script against independent truth values. The script is a separate reference, never an inference dependency. A conflict is not a verdict about the underlying world.

### Inspection

The network view must use raw logits before sampling, a common byte input and tokenizer, actual final-query attention and comparable probability changes. Compare the observed path with a normal forward pass. A high attention weight cannot alone establish a causal explanation.
