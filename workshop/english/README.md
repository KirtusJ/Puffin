# English pretraining and evaluation

[First protocol](PROTOCOL.md) · [Second protocol](SECOND.md) · [All first samples](evidence/samples.json) · [All second samples](evidence/second.json) · [Grades](evidence/ratings.json) · [Native checks](evidence/native.json)

## Training and holdout

The [loader](data.py) pins two file prefixes from [TinyStories V2 GPT-4](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). It discards boundary fragments and checks file digests. Training used 4,617 unique stories and development used 200 more. The test set consists of 300 validation stories, excluding normalized duplicates. Case and whitespace are normalized. The largest word five-gram Jaccard similarity between any test story and a training story was 0.090.

These are [synthetic stories from the TinyStories project](https://arxiv.org/abs/2305.07759). Its dataset card lists [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). The MIT license applies to the software. The training files remain outside the repository. Counts and overlap indexes can reveal information about training data.

[The model](model.py) lowercases ASCII words, keeps internal apostrophes, splits at sentence punctuation and maps rare words to an unknown token. Of the 4,262 vocabulary entries two represent unknown words and sentence ends. Start is context only. The token stream loses punctuation and some spelling information. Capitalization for display is learned separately.

The predictor stores 166,231 suffix contexts. Histories longer than one word need at least two observations. Following the general practice of [smoothing count models](https://aclanthology.org/P96-1041/), each shorter history gets some of the probability mass. First reserve one ticket per token out of 2²⁴. For each known suffix, longest first, with count N and T distinct successors, allocate floor(RN / (N + kT)) of the remaining R tickets. The unigram row spends the rest. An interval [l,h) gets floor(bh/N) − floor(bl/N) from a row budget b. This preserves the total. Integer rounding depends on vocabulary order.

## Frozen prediction

Lower bits per token mean higher probability on the same stream. No test-time learning occurs. Different smoothing factors and context lengths vary together in these comparisons. See [full measurements](evidence/metrics.json).

| History | k | Stories | Alice, chapter 1 |
|---|---:|---:|---:|
| Unigram | — | 8.031 | 9.125 |
| Four, shuffled within training sentences | 4 | 7.349 | 9.162 |
| One word | 1 | 5.581 | 8.612 |
| Two | 2 | 5.049 | 8.588 |
| Three | 3 | 4.938 | 8.465 |
| Four | 4 | 4.923 | 8.368 |

The stories contributed 53,326 scored tokens including 316 unknowns. The paired 95% percentile interval for four minus three was −0.0178 to −0.0117 bits/token over 2,000 story resamples. It conditions on one fitted model and source. The [Alice chapter](https://www.gutenberg.org/ebooks/11) contributed 2,246 tokens including 159 unknowns. Its higher unknown rate and different style limit comparison. One chapter gives weak evidence for transfer to human writing. The [byte model](../lm/TRANSFER.md) uses a different unit.

## Readability

The [word ranker](generate.py) samples from up to 40 likely tokens, suppresses some repetitions and ranks completed proposals by mean log probability, length, repetition and a predicate heuristic learned from pronoun and determiner followers. It requires at least three new words and must stop within 20 draws. It rejects exact training sentences and matching eight-word runs using a compact index. The independent overlap calculation uses exact word tuples.

The first test compared selection from 32 proposals with a single direct draw sequence. Two automated reviewers saw 12 masked pairs at seed 1. Each assessed grammar and meaning separately. Both accepted 10 ranked sentences and one control. This meets the stated threshold. The effects of filters, search budget and ranking are confounded.

Across all 36 ranked outputs there were no full training sentences or eight-word matches. Only 25.6% of five-word sequences were absent from training, compared with 72.0% for direct sampling. The reviewers accepted “They went to the park with his mom.” The referent is unclear in isolation. Both rejected “When the rain stopped and a big smile.”

The [second ranker](frames.py) learns word-class sequences over 16,160 contexts. It combines hand-labelled function words, inferred predicates and suffix heuristics. It penalizes familiar five-word spans, incomplete clauses, unformatted dialogue and some question forms. It affects candidate choice only. It does not change predictive loss.

| Same 64 proposals per prefix | Word ranker | With classes |
|---|---:|---:|
| Both reviewers accept grammar and meaning | 7/16 | 10/16 |
| Excluding a repeated development prefix | 6/15 | 9/15 |
| Five-word sequences absent from training | 35.1% | 45.1% |
| Full training sentences or eight-word matches | 0 | 0 |

Five of 16 choices changed. One independently supplied prefix, “After the storm”, also occurred in development. The class model is enabled by default. The evidence is inconclusive. After excluding the development prompt, the three discordant pairs give a two-sided exact sign probability of 0.25. See [scope and controls](../tests/REVIEW.md) for changes after the recorded evaluation. This small comparison shares reviewers and training data with the first test. Both decoders still produced “The big red ball was time to go home.” Different seeds can select the same sentence. Grammar, physical plausibility and narrative continuity remain unreliable.

Each [grade](evidence/ratings.json) records four bits in order, grammar A, meaning A, grammar B and meaning B. The outer keys identify reviewers. The [tally](ratings.py) reconstructs presentation order. The graders agreed on 48/48 binary decisions in the first test and 60/64 in the second. The rubric allowed minor punctuation issues and personification. Truncation and abstention failed. Human readers may disagree.

## Emperor boundary

The [Emperor library](https://github.com/KirtusJ/emperor-lang/tree/3657077b7f49be160449e70c0d2c7685b5997bd5/library) supplies the two Profile 1 images and the selection adapter. For scoring, the host supplies counts, penalties and interval bounds to `share.emp`. The kernel computes the budget recurrence and interval differences. The host adds the one-ticket floor. All 53,326 native masses agreed individually with the portable model. PCP-OS replayed every 401st packet starting at zero, for 133 comparisons. These use host-prepared rows.

During native generation `rank.emp` scans 30 weights per page. The first and second grids took 62,657 and 37,052 page calls. Training, table lookup, random tickets, candidate probabilities, ranking and formatting remain on the host. Neither guest execution nor the arithmetic lemmas verify the complete pipeline.

## Replay

Use Python 3.11+ from the `workshop/` directory. Only initial training and fetching the validation and Alice files require network access. The small fixture and recorded grades work offline.

```sh
python -O english/check.py
python robird.py train
python robird.py write "Every summer"
python -O english/check.py --trained
python english/ratings.py
```

For native execution use x86-64 with clang and lld. The final command is optional. Supply the separate Emperor tree and VM from the [project instructions](../README.md#source-and-verification).

```sh
python -O tools/build.py
python -O english/check.py --emperor
python -O english/samples.py --emperor
python -O english/compare.py --emperor
python -O english/evaluate.py
python -O english/score_native.py
python -O english/score_native.py --guest EMPEROR_SRC WORK
```

The development grid runs with `python -O english/model.py`. Regenerate the paired class file with `python -O english/frames.py` afterwards. The reference used 64-bit Windows, Python 3.14.7 and zlib-ng 1.3.1. Compressed bytes can depend on the compressor. [File and logical payload digests](evidence/artifacts.json) distinguish those differences. Use trusted local files. A checksum inside a model cannot authenticate it.

## Acknowledgements

Kirtus Justus. Codex implemented and tested the models and runtime integration. Claude proposed the full-page scan, reviewed the ABI and supplied the second prompt set. Gemini advised on copy controls and experimental design. OpenAI models contributed integer interpolation and verification arguments. Masked reviewer keys A and B correspond to Gemini and OpenAI respectively.
