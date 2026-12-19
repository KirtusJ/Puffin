# Context, recall and changes of ownership

**Decision.** Keep the 853,120-parameter Span checkpoint for local experiments. It predicts some distant repeated words more accurately with longer context. It did not reliably identify which person owned an object after an assignment changed. Controlled continuation training produced a strong but position-sensitive copying behavior. No alternative met the [advance criteria](TRIAL.md) for replacing Span.

## Audit method

The focused review separates reproduction, attempted disproof and the decision about each claim. The laboratory asset is the [published Span stream](checkpoints/span/manifest.json) at [c040787](https://github.com/KirtusJ/Puffin/tree/c0407877078e63b135dbbf1150953da1020386c4). The supplied review is a source of hypotheses. The [independent check](audit_ownership.py) treats its ZIP as data and reconstructs the stimuli from two literal strings without running packet code. It uses the same tokenizer, weights and prompts but a different forward implementation and float64 arithmetic.

The original programs were also inspected and replayed in a separate checkout. Their 16 example forward comparisons gave a maximum absolute logit difference of 0.00001293 here. Rerunning [the natural recurrence study](recurrence.py) from source reproduced [the archived JSON](evidence/recurrence.json) byte for byte. The 139 selected distant recurrences yield 62 top choices with intact history and 20 after reset, with mean savings of 2.430 bits per selected target. Reset affects absolute positions. The sample is selected for recurrence, not ownership.

### Assignment reversal

The two names each occupy one token. Exchange red and blue in the description. Keep the question fixed. Repeat with the other question color. A complete success requires the correct name to outrank the rival on **all four** prompts. This is less demanding than generating the name without a candidate list. Ties fail. Rows share names, objects and a filler, so counts describe these cases only.

| Supplied frame | Red pairs passed / 168 | All four passed / 168 | Correct among 672 two-name choices |
| --- | ---: | ---: | ---: |
| Had, near | 8 | 0 | 338 |
| Had, far | 3 | 0 | 337 |
| Repeated relation, near | 6 | 0 | 335 |
| Repeated relation, far | 9 | 0 | 340 |

The [double-precision reconstruction](evidence/recall/reconstruction.json) covered 4,992 distinct prefixes and 7,800 numerical comparisons including the extension. The largest absolute change in any recorded numerical contrast was below 0.000051 bits. No recorded signs or discrete decisions changed. Another filler with three pairs of colors gave 215/432 and 214/432 correct individual choices. The extra stimulus file is private to its submitter. Reproduction of those specific prompts requires the ZIP identified in the output. All new tests below run without it.

Let D be the change in log2 odds of name A versus B from assigning red to B to assigning red to A. In the far “had” frame the mean D was +0.1824 for the red question, +0.1877 for blue and +0.1901 for unassigned green. Correct direction requires positive for red **and negative for blue**. Zero of 168 rows met both. Positive average movement alone is compatible with a wording or order effect. A generic article can outrank both names. A failed next-token test does not rule out all information inside hidden states.

### New challenges

[Four other names and three other objects](ownership.py) give 36 ordered rows per condition. Each pair preserves the token multiset. The far cases share the latest 128 tokens across the assignment reversal and use 139 filler tokens. Compare direct ownership, a repeated question pattern and a trade that reverses the answer. Each model saw 1,440 distinct prefixes including the unassigned controls. No test template participates in generation or training.

All six two-owner conditions yielded **0/36 complete rows** for each of the five checkpoints. [Span](evidence/recall/span-ownership.json) gave 72/144 correct pairwise decisions on the far direct ownership condition. In the easier one-owner case the named owner and bystander exchange roles while their order remains fixed. Span passed both assignments in 2/36 near rows and 0/36 far. Failure at short range blocks a specific attribution to memory length. Single-owner controls test a different predicate and use two decisions. [Emperor scripts](../integrations/emperor/) independently score all 30 exported four-decision streams.

This distinction follows the experimental concerns in [Entity Tracking in Language Models](https://aclanthology.org/2023.acl-long.213/), [state changes](https://proceedings.mlr.press/v306/tang26ah.html) and [context perturbations](https://aclanthology.org/2021.acl-long.70/). None of those sources evaluated Puffin.

## CPU training experiments

[Two continuation runs](recall_fit.py) started at Span, with identical 785,753 natural labels in 6,144 windows, 1,536 AdamW updates, peak rate 0.0004. Association added 0.35 times the mean cross entropy on follow-up queries to random lists of distinct merge IDs. This uses more compute. Hold out 204 of 1,021 merge IDs from the auxiliary stream only. Earlier natural text can contain these IDs. The list answer is the token after the repeated key. At test, swap the two answers while keeping each query fixed. Count a row only if both queries under both assignments are correct out of the whole vocabulary.

| List length and key offset | IDs used in auxiliary training | IDs withheld from it |
| --- | ---: | ---: |
| 32, even | 128/128 | 40/128 |
| 176, even | 124/128 | 4/128 |
| 176, odd | 0/128 | 0/128 |

[Raw results](evidence/recall/swaps.json) include forced comparisons. Baseline and text-only control had zero complete rows. At 176, all answers lie outside an identical 128-token suffix. The first even and odd samples use different lists. A [paired intervention](offset_test.py) rotates the same first 48 IDs together while preserving labels and the last 128 tokens. On fresh familiar IDs, offset 0, 1 and 2 gave [122, 0 and 124](evidence/recall/offset.json) complete rows out of 128. The same 121 rows passed, failed and passed again. Withheld IDs gave 6, 0 and 4. Rotation moves distractors too. The regularity supports position dependence. It does not identify a circuit, demonstrate memorization or establish a limitation of all transformers. [Induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) motivate the copying task.

The [exploratory follow-up](FOLLOWUP.md) used full windows, peak rate 0.0002 and 1,283,260 matched text targets. Varied changed list lengths, positions and query sampling. On [fresh length-175 lists](evidence/recall/fresh.json), Association got 95/128 and 0/128 at even and odd offsets with familiar IDs. Varied achieved 3 and 1. Neither reached the threshold on either withheld group. Multiple simultaneous changes preclude single-cause claims.

## Natural prediction

Lower bits per byte is better. Each column is the total negative log2 likelihood divided by total scored bytes. Reset to a start token for every block of 256 target tokens. Exclude trailing fragments. Fiction uses the first full window of 512 eligible TinyStories validation documents. Books are separate contiguous, nonoverlapping blocks. The same tests were reused during the exploratory follow-up.

| Model | Fiction | Tom Sawyer | Oz | Age of Innocence |
| --- | ---: | ---: | ---: | ---: |
| Span | 0.99211 | 3.38966 | 3.08271 | 3.52632 |
| Natural, 128 | 1.13840 | 3.33852 | 3.04543 | 3.49967 |
| Association, 128 | 1.19525 | 3.70487 | 3.39181 | 3.82859 |
| Full, 256 | 0.99133 | 3.37294 | 3.06482 | 3.51338 |
| Varied, 256 | 1.02917 | 3.64108 | 3.33614 | 3.78669 |

[Initial costs and paired resampling](evidence/recall/transfer.json) · [follow-up](evidence/recall/followup.json) · [position intervention](evidence/recall/position.json) · [48 original draws](evidence/recall/draws.json) · [32 follow-up draws](evidence/recall/more-draws.json). The natural 128 run improved all three book scores despite worsening synthetic-fiction prediction. Restoring only the second half of Span's position table left the regression largely intact. Full moved the fiction score slightly. These runs lack independent evidence of improved paragraph coherence.

The [book audit](transfer_books.py) checks [Tom Sawyer](https://www.gutenberg.org/ebooks/74), [The Wonderful Wizard of Oz](https://www.gutenberg.org/ebooks/55) and [The Age of Innocence](https://www.gutenberg.org/ebooks/541) by source digest. [Body statistics](evidence/recall/books.json) include a separate 4,096-byte duplicate check. No exact normalized 50-word overlap was found against the four training ranges. Punctuation, alternate editions, shorter overlaps and near duplicates can evade this check. Typography differs. Blocks in a book are correlated. Three historical US novels cannot establish general English performance.

## Replay

From this directory use NumPy and CPU PyTorch. Recorded versions were Python 3.14.7, NumPy 2.5.5 and Torch 2.16.0+cpu. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Fresh downloads require the exact versions in [sources.py](sources.py) and [transfer_books.py](transfer_books.py). Tests write to the ignored output directory. Evaluation reads shipped weights. New fits go under `out/direct/recall` and never replace them. To evaluate new fits point the path tables in a scratch copy at the new folders. Timings are local observations under concurrent CPU load.

~~~sh
python -O check_recall.py --draws
python -O transfer_books.py
python -O recall_test.py
python -O ownership.py span natural association full varied
python -O offset_test.py
python -O followup.py
~~~

For fresh training, run `python recall_fit.py` with one of `prepare`, `natural`, `association`, then `prepare-full`, `full`, `varied`, in that order. The optional external input command is `python audit_ownership.py PATH_TO_ORIGINAL_ZIP`. The [distillation trial](DISTILLATION.md) is a separate decision.
