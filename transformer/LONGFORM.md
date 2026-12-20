# Context length, paragraph order and essay prediction

**Decision.** Retain Span as the default. The longer decoder used distant context in the final part of a window. It lost to the matched local decoder on whole essays and failed the [predeclared order criterion](LONG_PLAN.md). The [unfiltered writing samples](evidence/longform/samples.json) are unsuitable for a long-form writing release.

## Design and evidence

The unit of comparison is a document. Clone the 853,120-parameter Span checkpoint, append six copies of its last 128 absolute position vectors, and train both 951,424-parameter students on identical examples in identical order. Long can attend causally across 1,024 positions. Local has the same positions with attention reset every 256, including during cached decoding. Both fit all weights. Four heads per layer, four layers, width 128, fixed byte-pair vocabulary. No outline, retrieval, generated example selection or editing.

One CPU run per arm used 384 paired AdamW steps, 786,432 essay targets and 161,973 nonpadding story targets per arm. Each step combines two contiguous essay examples and two independent story rehearsals with respective loss weights 0.75 and 0.25. The [training script](long_fit.py) records the initialization, gradient clipping, learning rate schedule and [loss trajectory](evidence/longform/fit.json). The position vectors can diverge, though [adjacent copies](evidence/longform/cross.json) retained mean cosine similarity above 0.99. The checks cannot isolate a causal effect of that initialization.

The [source ledger](evidence/longform/sources.json) pins the actual bytes. We used [The Spectator, volumes 1–3](https://www.gutenberg.org/ebooks/12030) for early training and later evaluation, split by parser section index, and [Bacon's essays](https://www.gutenberg.org/ebooks/575) as a different collection. Section IDs denote extraction order. The first 457 eligible Spectator texts supplied the training pool. Extracted texts can contain epigraphs, quotations or editorial material. The [parser](long_data.py) drops short paragraphs and cuts at footnote markers. This is a chronological split within a collection, with possible author overlap. Bacon measures transfer to another author and collection. The new story range covers bytes 176,000,000 through 191,999,999 of the [pinned TinyStories file](README.md). Normalized duplicate checks against the earlier source ranges cannot exclude paraphrases or partial overlaps. See the [source terms](../README.md#credits-and-licensing).

## Prediction

Values are mean bits per target token, weighted equally by document. Lower is better. The intervals are paired percentile resamples of documents, 5,000 draws at seed 315. They describe these collections conditional on one fit. Dependence between issues, reused donors, checkpoint selection in previous work and multiple contrasts limit inference.

| Complete material | Documents | Span | Local | Long | Local minus Long, 95% interval |
|---|---:|---:|---:|---:|---:|
| Later Spectator | 155 | 8.157 | 5.932 | 5.958 | −0.0264 [−0.0293, −0.0236] |
| Bacon | 57 | 7.772 | 6.502 | 6.519 | −0.0175 [−0.0250, −0.0100] |
| Stories | 256 | 2.923 | 3.106 | 3.097 | +0.0088 [+0.0063, +0.0113] |

Each original token is scored once. Essay windows initially cover 1,024 targets. Later windows carry 256 unscored inputs and restart positions. Local's mask prevents its scored positions from seeing those carried inputs. Span uses disjoint 256-token blocks. All models use disjoint 256-token blocks for story retention. Training segments can start inside a document, evaluation opens with the start token. Span differs in data exposure and context length. Both trained models regress on stories.

### What does the last part of a window measure?

[Paired evidence](evidence/longform/results.json) for targets 897–1,024 of each eligible document. Differences are comparator cost minus Long on the original text. Positive means Long with the original prefix did better.

| Comparator | Spectator, 155 | Bacon, 50 |
|---|---:|---:|
| Local under its trained rule | +0.0437 [0.0363, 0.0511] | +0.0406 [0.0188, 0.0609] |
| Long with 256-position resets | +0.1337 [0.1226, 0.1451] | +0.1033 [0.0769, 0.1285] |
| Long with foreign opening | +0.0096 [0.0042, 0.0164] | +0.0055 [−0.0051, 0.0171] |
| Long with rotated opening | +0.0019 [−0.0010, 0.0049] | −0.0090 [−0.0156, −0.0025] |
| Long with complete early paragraphs reversed | +0.0019 [−0.0009, 0.0045], n=119 | −0.0031 [−0.0123, 0.0074], n=9 |

The opening interventions leave BOS, all tokens from index 640 onward and absolute positions fixed. Even the first target keeps 257 recent inputs. Foreign donors cycle to the next eligible essay within the collection. Rotation moves the first of three 213-token blocks to the end. Reversal requires two complete paragraphs ending in double newlines within the first 639 text tokens. Bacon's small subset gives little precision. Synthetic permutations can also change surface cues, as discussed in [Evaluating Document Coherence Modeling](https://aclanthology.org/2021.tacl-1.38/).

### Follow-up after seeing the reversal

[Scores in 128-target bins](evidence/longform/probe.json) expose the sampling effect. In the Spectator comparison, Local minus Long is −0.1640 at targets 769–896, then +0.0437 at 897–1,024. In Bacon it goes from −0.1616 to +0.0406. Even on just the first 1,024 targets of the eligible texts the overall difference favors Local (−0.0271 and −0.0163). Selecting the last bin would reverse the decision.

[Cross-evaluation](long_cross.py) tests both sets of weights with both masks. It also recomputes all 26,240 tail predictions of Long from scratch with exactly 256 visible inputs, preserving absolute positions. Truncating a cache could leak earlier context through retained activations. Compared to the normal Long fit, this restriction increases loss by **0.1499 [0.1403, 0.1600]** and **0.0944 [0.0763, 0.1117]**. Local beats restricted Long by 0.1062 and 0.0538 respectively. This decomposition separates a change of inputs within the frozen model from the rest of the difference. Removing prefix tokens changes the model's input distribution, attention normalization and access to the start token. It cannot establish a benefit specific to earlier *meaning*.

## Generation and inspection

The first four held-out texts per group supply the prompts. Sampling uses the ordinary nucleus rule with seeds 4980–4983, fixed per opening. Essay prompts use 96 tokens and allow 896 new tokens within model capacity. Story prompts use 48 and allow 144. All eight Long essay attempts reached the length limit. One begins to invent words immediately after a political observation. In one short story a couch becomes the contents of a bowl. Low four-token repetition on essays coexists with unreadable words. These examples and full outputs provide a failure analysis, without a human-rated pass rate.

The [network map](../gui/NETWORK.md) observed eight 896-input prefixes and matched the direct next-token distribution. Local gave exactly zero weight to keys before index 768. Long used earlier keys, with considerable variation across heads. [Measurements](evidence/longform/maps.json) record mass before index 640. All activation observations are descriptive.

## Reproduction

Use a trusted checkout with the [training dependencies](README.md). For the frozen data-free checks, only NumPy is required. Torch comparisons in the tests run when installed.

~~~sh
python -O transformer/check_long.py
python -O -m unittest transformer.test_long transformer.test_links
python transformer/candidate.py long "A traveler returned to the town" --tokens 512
python puffin_gui.py --map
~~~

The following commands download the pinned source bytes and write to the ignored directory `out/direct/long`. The lesson replay needs no API access. Run from the repository root.

~~~sh
python transformer/long_data.py
python transformer/long_fit.py
python transformer/lesson.py replay transformer/evidence/longform/ballot.json
python transformer/long_eval.py
python transformer/long_probe.py
python transformer/long_cross.py
python transformer/long_samples.py
~~~

Compare the new fit digests to the [archived fit](evidence/longform/fit.json). Evaluation loads **published Long and Local** by default and the replayed lesson weights where specified. To evaluate a different fit, change the experiment path in an isolated copy after recording the new digests. Floating-point results and seeded generation can vary by platform. The [consistency checker](check_long.py) cannot establish training provenance. No independent multi-seed training replication or CUDA run was performed.
