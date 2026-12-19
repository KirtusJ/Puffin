# Original 128-position decoders

This small causal transformer learns the next text token from scratch. It generates English directly from a prefix. It frequently loses track of names, pronouns and events. Use [guided mode](../workshop/paragraph/README.md) for consistent short stories within the supported topics.

## Try it

Run from the repository root with Python and NumPy. These historical commands use the current natural-stop sampler. The archived evidence uses the older four-punctuation limit. The shipped weights and tokenizer work offline. The second command uses the experimental continuation checkpoint.

```sh
python transformer/inference.py "One day, Mira and her dog" --seed 1001
python transformer/inference.py "One day, Mira and her dog" --seed 1001 --openings
```

The archived sample begins “One day, Mira and her dog, a small dog, went to play.” It then refers to a “box of ball” and changes the character's name. The experimental sample introduces Tim without explanation. [All 128 test completions](evidence/samples.jsonl) include the supplied prefix, seed, generated text and stopping rule.

## Implementation

| File | Role |
| --- | --- |
| [tokens.py](tokens.py) | A vocabulary of 256 bytes, three special symbols and 1,021 learned merges. Any UTF-8 input has a lossless byte representation. |
| [prepare.py](prepare.py) | Normalization, deduplication and one contiguous window per training story. Byte counts refer to the normalized text. |
| [network.py](network.py), [train.py](train.py) | CPU training in PyTorch. Four pre-normalized decoder blocks, four heads each, width 128, feed-forward width 384, learned positions and tied embeddings. |
| [inference.py](inference.py) | Independent NumPy reader, key and value cache, sampling and explicit bounds. No scene bank, retrieval, grammar constraints or reranker. |
| [verify.py](verify.py) | Numerical parity with PyTorch, causal perturbation, padding, byte round trips, cache checks and optional native ticket selection. |
| [evaluate.py](evaluate.py), [paired.py](paired.py) | Loss, phrase overlap, sample collection and the two fixed tests. |
| [check_evidence.py](check_evidence.py) | Offline replay of 224 saved outputs and recomputation of the masked rating totals. |

The 836,736-parameter network uses a 128-token context. The [RBT1 file](direct.rbt) starts with four ASCII magic bytes followed by little-endian float32 arrays in row-major order. Each layer stores two normalization gain vectors, the down and attention output matrices, then the combined query/key/value and up matrices. The final gain vector, position matrix and vocabulary matrix follow the four layers. This version fixes all dimensions. The [manifest](manifest.json) binds the stream and tokenizer to this build. Use a trusted checkout. A co-located digest alone cannot establish authorship.

The CPU reader applies temperature 0.80 and a cumulative probability cutoff of 0.90 after suppressing start and padding tokens. The retained weights become positive integers for seeded ticket selection. Adding `--emperor` after building the engine moves the cumulative ticket selection to [rank.emp](../workshop/english/rank.emp). The transformer matrix products still run in NumPy. The [guest](../workshop/pcpos/README.md) uses the smaller action network. The CLI escapes nonprinting characters. The archived evaluation stops on the end symbol, four new punctuation marks from period, question mark or exclamation point, 96 generated tokens, or exhaustion of the position window. Punctuation approximated sentence endings poorly. Current interactive decoding only uses the window and end symbol.

## First test

The [protocol](PROTOCOL.md) specifies a fresh 2 MB validation interval. The tokenizer was fitted to the training partition only. The training split used 55,606 documents and 7,110,932 prediction targets. The [fit](evidence/fit.json) selected step 3,476 by development loss. The first 256 of 2,939 development documents were used for selection. On 512 unseen source documents the first 128 text tokens per document contributed 65,473 targets and 223,917 normalized bytes. Start supplies context for the first prediction. Padding and end symbols do not contribute to this text measure. All scores use the same tokenizer.

| Predictor | Bits per byte |
| --- | ---: |
| Initial parameters | 3.0308 |
| Add-half unigram | 2.4114 |
| Smoothed bigram | 1.3844 |
| Pretrained transformer | 0.8766 |

[The paired bootstrap](evidence/generalization.json) gives a 95% interval of 0.4991 to 0.5167 bits saved per byte over the bigram. This conditions on one fit and a synthetic source. No open-domain claim follows. All 128 runs stopped after four punctuation marks. Within generated continuations, 1,720 of 2,863 five-word spans and 535 of 2,479 eight-word spans occur in the training documents. Eight continuations repeated a five-word span internally.

The [two automated reviewers](evidence/votes.json) both accepted grammar in 13/32, internal consistency in 9/32 and progression in 0/32. Joint acceptance was zero. The [first-sentence diagnostic](evidence/diagnostic.json) gave 18/32, 4/32 and 0/32. Bits per byte averaged 0.604 at positions 1–16, 0.904 at 17–64 and 0.928 thereafter. This weakens an explanation based only on difficulty at the opening. Only eight true document endings fit in the diagnostic window. There was no human panel.

## Continued pretraining

The [follow-up](OPENINGS.md) tested 768 additional updates with 1,571,281 targets. The training batch included 9,316 start markers and 219 end targets. The fresh comparison used 512 different stories and 222,587 normalized bytes. For generation we used identical prefixes and seeds in each pair and shuffled the two conditions together before scoring. Each reviewer received two batches of 32 texts. The three digits of each rating indicate grammar, consistency and progression respectively.

| Checkpoint | Bits per byte | Grammar | Consistency | All three |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.8797 | 22/32 | 11/32 | 0/32 |
| [Additional training](experimental/openings/manifest.json) | 0.8276 | 18/32 | 7/32 | 2/32 |

[The result](evidence/paired.json) fails the adoption rule. Two wins, zero losses and 30 ties give an exact two-sided sign probability of 0.50. Only prediction loss improved clearly. Extra updates and window selection changed together, so the experiment cannot isolate either cause. The base checkpoint remains the default. Both are preserved for comparison.

## Reproduce

The release used Python 3.14, NumPy 2.5.5 and PyTorch 2.16.0+cpu. The [source](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) is TinyStories V2 GPT-4 by Ronen Eldan and Yuanzhi Li. Only training and the corpus evaluations fetch data. The commands below use the repository root and a trusted native build. The numerical checks also run without `--emperor`. Replaying archived votes does not call a reviewer.

```sh
python -O transformer/check_evidence.py
python -O workshop/tools/build.py
python -O transformer/verify.py --emperor
python -O transformer/evaluate.py
python -O transformer/diagnose.py
python -O transformer/paired.py
```

Use a separate checkout to refit. Training writes under out/direct. The explicit publish step replaces the historical base model and fit records. It performs no remote operation. A fresh fit can differ across environments. Do not apply old ratings to changed outputs.

```sh
python transformer/prepare.py
python transformer/train.py
python transformer/publish.py
python transformer/evaluate.py
python transformer/openings.py
python transformer/paired.py --retrained
```

The [base checks](evidence/checks.json) and [continued checks](evidence/opening_checks.json) cover sampled inputs. Both showed zero measured effect from modifying later tokens at the tested positions. Logit differences versus PyTorch were below 0.00002 and cache comparisons below 0.000021. Six native ticket-selection examples per model matched host-only sampling. Floating-point variations can affect individual draws.

## Background

The design draws on [causal attention](https://arxiv.org/abs/1706.03762), [subword segmentation](https://aclanthology.org/P16-1162/), [nucleus sampling](https://arxiv.org/abs/1904.09751) and [TinyStories](https://arxiv.org/abs/2305.07759). These references motivate the implementation and provide context for the historical measurements.
