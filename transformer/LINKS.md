# Name prediction under controlled continuation training

[Calibration and transfer](CALIBRATION.md) tests whether the raw balanced advantage persists after adjusting confidence. The adjusted interval includes zero.

**Retain Span.** Among the two-block students, external teacher alignment improved mean probability estimates on a selected name task. It did not recover the four-block baseline, beat a very cheap recency heuristic on the main set, or protect ordinary text prediction.

## Measured results

Each input ends just before a name in a story. Its two candidate names have both occurred in the visible prefix. The true continuation supplies the target. Name loss in bits renormalizes the next-token distribution over just those two names. The full top-one test gives no candidates to the model. “Swapped” exchanges both names consistently throughout the prefix and target and then uses two choices. “Older” reports loss on the 40 cases where the target name's nearest mention was more than 64 tokens back. Lower loss and lower bits per byte (BPB) are better.

| Checkpoint | Name bits | Two choices | Full top one | Swapped | Older bits | Ordinary BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 1.2886 | 51.43% | 22.66% | 42.71% | 1.6329 | 1.1961 |
| ordinary | 1.1408 | 57.16% | 40.76% | 43.75% | 1.2441 | 1.2372 |
| observed | 1.0272 | 61.72% | 41.41% | 53.13% | 0.7208 | 1.2360 |
| aligned | 1.0063 | 62.50% | 41.93% | 53.78% | 0.7479 | 1.2365 |
| permuted | 1.0462 | 59.38% | 40.63% | 48.70% | 0.9477 | 1.2357 |
| smoothed | 1.0253 | 61.46% | 41.41% | 52.60% | 0.7518 | 1.2358 |
| within | 1.0274 | 61.72% | 41.15% | 52.34% | 0.7797 | 1.2353 |
| span | 0.6218 | 82.03% | 56.90% | 76.30% | 0.7049 | 0.9932 |

All rows use the same 768 name prompts and a separate 512 unselected-for-names passages totaling 427,687 scored bytes. The ordinary passages must be long enough for a 256-token window. The [readings](evidence/links/readings.json) include every case. The [summary](evidence/links/scores.json) includes interval estimates, unrounded values and four-token repetition counts. The [map](../gui/NETWORK.md) compares the checkpoints on arbitrary byte prompts.

## What the teacher contributed

All runs start at the [mixed student, order 802](DISTILLATION.md) with 524,928 parameters. Span has 853,120 parameters and a different training history. It is a reference, outside the causal training contrast. The [plan](LINK_PLAN.md) preceded these scores.

1. **Ordinary** continues autoregressive pretraining on all visible transitions including the named continuation.
2. **Observed** adds a two-choice cross entropy on the true name.
3. **Aligned** replaces its auxiliary label by half the true target plus half the frozen teacher distribution on the two names. The conditional teacher probability comes from [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). This is restricted [soft-target distillation](https://arxiv.org/abs/1503.02531). No teacher prose is generated.
4. **Permuted** shuffles teacher scores over training cases before mixing. This preserves the marginal scores but can inject confident errors.

The planned test required a positive lower endpoint against both auxiliary controls. The paired reductions were **0.02094 bits** against observed (95% interval 0.00986 to 0.03288) and **0.03989** against permuted (0.01160 to 0.06686). Each interval uses 4,000 percentile resamples of documents. They condition on this training run, include no seed uncertainty and make no familywise coverage claim. The aligned model only improves over observed on 46.4% of the documents. The median change is negative. Six additional correct answers contribute to a higher two-choice accuracy. The small older subset favors observed on loss.

Two controls were added after this comparison. **Smoothed** uses a constant error rate of 0.0384443, matching the mean entropy of the blended labels. **Within** shuffles blended probabilities only within each correct candidate side, preserving their entire conditional distribution. Alignment still saves 0.01903 bits against smoothed (0.00911 to 0.02937) and 0.02117 against within (0.00790 to 0.03429). These results weaken an explanation based solely on uniform smoothing. They cannot distinguish learning a contextual relation from learning a surface cue correlated with difficulty.

## Attempts to break the interpretation

**Recency.** The most recent candidate is correct in 186 of 768 cases. Predicting the other name gets 75.78%. An add-one estimate from the fit set assigns the most recent name probability 0.24319, costing just 0.79866 bits on test. Uniform guessing costs exactly one bit. Aligned has above-chance accuracy and worse log loss than uniform. Span beats the heuristic. Only nine test cases use name pairs absent from fitting. See [control labels](evidence/links/baselines.json).

**Balanced challenge.** After finding this bias, we took 384 new prompts from unused documents in the test range. The four cells cross alphabetically first or second correct name with recent or nonrecent correct name. Each holds 96 prompts. Any fixed rule based only on candidate side or only on recency scores 50%. Fixed positions, genre and wording can still help. The [separate replay](evidence/links/challenge.json) resamples inside cells.

| Reference | Correct of 384 | Name bits |
| --- | ---: | ---: |
| Span | 311 | 0.6157 |
| Mixed start | 223 | 1.2384 |
| Observed | 247 | 1.0327 |
| Aligned | 248 | 1.0162 |

Aligned saves 0.01644 bits against observed on this follow-up (0.00022 to 0.03418). It gets one additional answer right. This exploratory result does not establish robust long-range tracking.

**History and intervention.** Keeping only BOS and the last 32 content tokens at their original positions raises name loss by 0.825 bits for aligned and 0.822 for observed. This intervention removes names and other content simultaneously. A name exchange preserves token counts but can change gender associations or plausibility. Neither test isolates an abstract relation. Attention maps are observations of individual passes and cannot settle causal credit. See [Jain and Wallace](https://arxiv.org/abs/1902.10186).

**Broader text.** Aligned costs 0.04038 additional BPB versus the starting student (0.03836 to 0.04247). Every trained student regresses on these passages. There are [128 unfiltered completions](evidence/links/samples.json) from the first 16 ordinary passages, 16 prefix tokens and seeds 1650–1665. Each run requests up to 128 new tokens. The generated text contains repetitions and continuity errors. No claim of improved paragraph quality follows.

## Data and optimization

[Selection](links_data.py) uses disjoint 32 and 16 million byte ranges of [TinyStories V2 GPT-4 train](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64), starting at 128 and 160 million. Test is a held-out slice of the training file. It is not the corpus validation split. Boundary fragments are removed. Full documents are screened against previously enumerated source ranges with whitespace normalization, case folding and apostrophe normalization. Exact training prompts do not recur in the main name test. Partial text, templates and the external teacher's prior exposure may overlap. [Manifest](evidence/links/splits.json) hashes identify normalized text. Source bytes stay outside this repository.

Exactly two names from a fixed list of 15 must occur in the document. Use the last eligible mention with 24–152 prefix tokens including BOS. Both names have to be single tokens including the leading space. Re-encode the exchanged prefix to check that only the two IDs change. This is selected text. The model sees the prefix, while candidate selection uses the document. The model has no indication of whether a name is about to occur during open generation.

[Teacher inference](links_teacher.py) uses BOS 0 and CPU float32. It sees only fit prefixes and gathers the two candidate logits after the forward pass. The candidate tokens are boundary checked. The first unpadded full readout differs by at most 4.77 × 10⁻⁷ in those logits. The model's two-choice accuracy on these fit cases is 90.04%. [Scores](evidence/links/teacher.json) bind to the training file digest. The base model card lists Apache 2.0. Teacher weights and corpus files are excluded.

Each [training run](links_fit.py) takes four passes over 512 documents with 65,650 supervised transitions per pass. Batch size is eight. The shared order uses seed 994. The AdamW peak learning rate is 0.00015, with 16-step warmup, cosine decay, gradient norm cap 1 and auxiliary coefficient 0.1 in natural-log units. All final weights are kept. [Main trace](evidence/links/fit_trace.json) and [follow-up trace](evidence/links/control_trace.json) identify the actual checkpoints.

## Replay

From this directory with Python and NumPy, run `python -O check_links.py --draws` to check recorded cases, bootstrap summaries, file identities, boundary arithmetic and generations. This does not independently regenerate training or source selection. For an individual continuation use `python student.py aligned "One morning" --seed 1650`. To rebuild from data on a CPU, set OpenBLAS and OMP threads to one, then run the following commands in PowerShell. The training script sets its own two intra-op threads. The recorded environment used Python 3.14.7, NumPy 2.5.5 and PyTorch 2.16.0+cpu.

~~~powershell
python -O links_data.py
Copy-Item evidence/links/teacher.json ../out/direct/links/teacher.json
python -O links_fit.py
python -O links_fit.py --controls
python -O links_baselines.py
python -O links_score.py
python -O links_challenge.py
python -O witness.py
~~~

Outputs go to `../out/direct/links/`. Compare generated .f32 files to [released research weights](experimental/links/). The scoring scripts intentionally read the pinned checkpoints so a local rebuild cannot silently change the benchmark. `links_score.py` stores per-case columns in this order — name bits, forced correctness, top-one correctness, full vocabulary loss, exchange correctness, exchange loss, truncated loss and prediction switch on exchange. The balanced replay uses the same order. Numeric reproducibility across builds and processors is unestablished.

To regenerate the teacher file in place of the copy, install Transformers 4.57.6, tokenizers and safetensors. Supply the [pinned model.safetensors](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/model.safetensors) path to `python -O links_teacher.py PATH`. It checks the digest before use and loads the pinned configuration and tokenizer. The optional [signed-report experiment](WITNESS.md) uses independent mathematical labels.
