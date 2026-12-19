# Associative recall and language transfer

## Decisions before fitting or measuring new probes

This is a focused adversarial review of a proposed extension of the Span checkpoint at c040787. A user supplied an ownership study for checking. Its familiar prompts are diagnostic only. The primary software decision is whether the CPU CLI and GUI use the same model safely and reproducibly under bounded input, cancellation and damaged or missing components. CUDA support requires explicit selection and separate hardware checks. Unavailable acceleration must not silently select another backend.

The existing published Span checkpoint stays the default during this investigation. Additional weights are research artifacts. Conditional word prediction, complete-pair accuracy and sustained prose are different acceptance decisions. Do not promote any candidate without the previous matched natural-generation test, stable transfer, and a substantial gain on unseen probes. There is no claim that any training schedule or model size is sufficient.

### Distant recurrence and binding

Reproduce the submitted results with the published weights. Reconstruct the same contrasts independently in higher precision. Check every scored choice, not just the sign of the change in odds. A reliable ownership claim on a frame requires a strict majority of complete reversals in both query colors and a working single-owner control. Also report how often a name wins over the entire vocabulary. Primary additional challenge: previously unused names, objects, two wording families, and ownership after a transfer, both short and with at least 128 identical recent tokens. Change the initial assignment while holding the rest fixed. Keep the positive and unassigned controls and distinguish position, repetition and wording effects. Matched variants are dependent. The test is a challenge set, with no population interval.

### Learning intervention

Compare ordinary next-token continuation with the same natural labels plus an auxiliary sequence-recall objective. Start from Span. Use 1,536 updates of four unstructured 128-position windows each from the next 16 MB of the training file. Drop partial documents, deduplicate against all earlier training and used validation slices. The auxiliary arm also sees random lists of unique token IDs and learns to predict a key's following ID when the key repeats later. No English templates, prepared story plans, ownership instructions, external memory or output filtering. This synthetic component is a controlled intervention. The two arms receive unequal compute.

Use final weights only. Evaluate recall on new random lists with both seen and withheld token IDs. Record accuracy at a distance of more than 128 with a changed partner and fixed queries. Require over half the held-out pairs to switch both ways before claiming robust transfer of the operation to withheld IDs. Score all 1,280 logits without a candidate filter. For genuine language, compare full-context loss on a new validation interval [18,000,000,21,000,000) against both Span and the natural control, plus separate books never used for tuning. Report raw draws. A task improvement at a cost to writing or language transfer stays experimental.

### Data and engineering

Use [Tom Sawyer](https://www.gutenberg.org/ebooks/74), [The Wonderful Wizard of Oz](https://www.gutenberg.org/ebooks/55) and [The Age of Innocence](https://www.gutenberg.org/ebooks/541) as evaluation-only sources, subject to provenance checks. Score nonoverlapping complete token blocks, report each work separately. Exclude overlapping windows from training. A working research baseline must pass tests from a clean package, include failure evidence and preserve explicit capability limits. A hardware or capability claim needs its own evidence even if the package passes.
