# Guided paragraph model

This offline mode writes four sentences in one of sixteen scenes. The character, topic and random seed are inputs. [Try the same model inside PCP-OS](../pcpos/README.md) or use the Python standard library.

```sh
python robird.py story kite Mira 17
```

> Mira found a red kite in the shed and took it up the hill. At the top, Mira saw that the tail had caught on a thorn. Working slowly, Mira untangled the tail and pulled it free. The line pulled tight and Mira felt the kite lift into the wind.

## Model boundary

The [scene bank](scenes.txt) supplies the wording and the order of four phases. Each phase offers four clauses with manually chosen action labels. A fixed character binding prevents name drift. A learned lexical table chooses from four screened adjectives using adjacent word counts plus one. The [direct transformer](../../transformer/README.md) has a different task.

The [1,620-byte RBN1 network](rook.rbn) learns an action distribution. A story is represented by the most frequent of the sixteen nouns and the first recognized action word in each sentence, up to sixteen actions. This gives the model topic information from the whole story. It cannot earn credit for inferring the topic. A word match need not be a sentence's main verb.

The model has 16 hidden units, 32 action labels, an extra start symbol and 16 topic embeddings. [Inference](predict.py) starts at zero, adds the previous-action and topic vectors to a recurrent matrix product, clamps activations to [0,1] in units of 1/64 and uses integer piecewise-linear exponential weights. Phase probabilities mix two thirds of the normalized eligible weights with one third uniform. Each draw uses three 32-bit LCG advances and a floor-scaled cumulative ticket. The mixture is a design choice.

## Evidence

The [protocol](PROTOCOL.md) predates fitting. The [split](corpus.py) takes pinned prefixes from [TinyStories V2 GPT-4](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). Of 58,546 training fragments, 27,006 lacked a topic and 43 lacked four actions. The fit used 28,348 stories and 307,186 labels. The remaining 3,149 stories were assigned to development. Checkpoint selection used the first 384 development examples. A gradient check caught an extra factor of ln 2 in an initial implementation. A new fit followed the correction.

| Predictor | Held-out bits per action |
| --- | ---: |
| Frequency | 4.2803 |
| Topic and previous action with smoothing | 4.0089 |
| Recurrent, 10% of fit stories | 4.0866 |
| Recurrent, 30% | 4.0452 |
| Recurrent, all | 3.9986 |
| Within-story order permuted for training | 4.1862 |
| Recurrent state reset each step | 4.5681 |

[Evaluation](evidence/test.json) covers 32,218 conditional predictions in 2,991 validation stories. A paired bootstrap of 2,000 whole-story resamples gives a 95% interval of 0.0024 to 0.0183 bits saved per action over the smoothed first-order predictor. This small difference is conditional on the trained models. On the 260 unseen topic–previous–next triples the small fit beat the full fit, 6.116 versus 6.184. The near-duplicate screen found no eight-word shingle Jaccard overlap above one half. It cannot exclude shared plots.

| Condition | Both accepted grammar | Both accepted all three criteria |
| --- | ---: | ---: |
| Trained | 128/128 | 126/128 |
| Trained, paired subset | 32/32 | 31/32 |
| Uniform actions, paired subset | 32/32 | 32/32 |

[All outputs](evidence/grid.jsonl) and [masked automated ratings](evidence/votes.json) are included. Each digit represents grammar, consistency and progression in order. The last batch per reviewer is a separate [post-panel calibration check](calibration.py). Each reviewer accepted eight unchanged examples and rejected all 24 deliberately damaged examples on at least one dimension. Sensitivity to subtler failures is unknown. No human rating was collected.

The 128 trained requests produced 126 distinct texts and 114 action paths. Apple and cat had the two disagreements, each passing seven of eight. All 16 names were absent from the training prefix. Among generated word windows, 146 of 4,971 five-word windows and zero of 4,587 eight-word windows occurred in the fitted source. This measures training overlap and says nothing about reuse of authored clauses. Weighting changed 29 of 32 matched outputs. Uniform selection matched or exceeded trained acceptance. These data support guided readability and do not show that training improves it.

## Reproduction

Run from the `workshop/` directory with Python and NumPy. Training and evaluation fetch 53 MB on first use. Compare the generated weights under out/paragraph to [fit.json](evidence/fit.json) and the shipped network before substituting a new fit. The lexical rebuild writes modifiers.json. The final commands regenerate outputs and aggregate archived votes without calling a reviewer.

```sh
python -O paragraph/gradient.py
python paragraph/train.py
python -O paragraph/evaluate.py
python paragraph/story.py --lexicon
python paragraph/panel.py
python paragraph/calibration.py
python -O paragraph/measure.py
```

The division between planning and realization has precedents such as [Fan, Lewis and Dauphin](https://aclanthology.org/P19-1254/). This implementation uses a much narrower authored inventory.
