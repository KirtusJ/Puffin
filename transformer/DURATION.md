# Additional pretraining and a separate validation slice

The first 16 longer continuations failed both continuity readings. This motivates a follow-up on more raw training documents. The result cannot distinguish model capacity from optimization limits. Keep the two earlier arms and all their results.

Start at the 256-position checkpoint with SHA-256 `57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82`. Repeat the same 3,584-update training schedule, including the optimizer reset. Use bytes [80,000,000,112,000,000) from the same source, excluding normalized duplicate documents across the training ranges. Make no change to vocabulary, architecture, next-token objective or sampler. Do not choose an intermediate checkpoint. This tests a training recipe using more text and compute together.

Use validation bytes [11,000,000,14,000,000), excluding all earlier ranges by normalized document hash. Repeat the [context measurements](CONTEXT.md) on the first 512 long examples in a seeded shuffle. Compare the prior and new 256-position weights in the full window, including 16-token tail loss. Keep a comparison with the short control. The old intervention and the new intervention have separate test populations. Never subtract their raw scores as if they were paired.

Generate 32 natural openings with the same seeds and budgets, including 192 tokens for both 256-position arms. Mix the first 16 extended passages from **each** arm under a fixed permutation. Give each automated reader one passage per request. Use the same independent rubric and require both readers to count a pass. Report failures and inter-reader agreement. These are sample counts with no human validation.

Select the additional weights as the default predictive model only if the paired 95% document bootstrap for the benefit on tokens 129–256 has a positive lower endpoint, opening loss does not increase and the continuity count does not fall. A claim of consistent contextual prose requires at least 12 of 16 complete joint passes. That is a project gate on this sample. It is not a population guarantee or a definition of general intelligence.

Training-only unlikelihood penalties and filtering by protagonist count would change separate assumptions. No such penalty, scene bank, name constraint, or reranking is used here.
