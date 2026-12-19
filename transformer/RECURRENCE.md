# Distant word recurrence

This is an exploratory follow-up after the checkpoint decision. It cannot change the model choice. It is motivated by [broad-context word prediction](https://aclanthology.org/P16-1144/) and [controlled changes to context](https://aclanthology.org/2021.acl-long.70/). The targets here are automatic. No human selected difficult instances.

## Design before scoring

Use [14,000,000,18,000,000) of the pinned validation file. Exclude normalized duplicates of all training ranges and the earlier validation ranges, and deduplicate within the new slice. Shuffle with seed 614. Use original text with whitespace normalization. No name dictionary, model selection or generated scenarios.

Predict one whole word represented by exactly one token. Its spelling is a space, one ASCII upper-case letter, then at least one ASCII lower-case letter. Require a lower-case ASCII letter before the space and exclude an immediately following ASCII letter. These tokens are proxies for name-like words. Some are not names and the test excludes most possible words. Use the first qualifying target in each stratum in each story, taking at most 256 stories per stratum. Strata can share stories.

Use 129–256 preceding text tokens, retaining at most the last 256. Prepend the start symbol only when the complete history and start fit. Split the text history before its last 128 tokens. Check absence case-insensitively on whole words. For presence require an identical complete single-token spelling.

* Distant only. Present in the older portion and absent in the last 128.
* Recent only. Present in the last 128 and absent in the older portion.
* Absent. Absent from both portions.

Report the teacher-forced cost of the observed token in bits under each 256-position checkpoint, its rank among all 1,280 tokens and paired changes with (a) only the latest 128 tokens, resetting the positions, and (b) the older tokens shuffled, preserving their counts, the start symbol if present, all recent tokens and positions. Use the same permutations for both models. Retain a record per document without redistributing passages. No conditioning on the observed losses.

The primary contrast is the mean cost of the recent-only **input** minus the intact input for distant-only **targets**. With at least 32 examples, a strictly positive lower endpoint of the descriptive 95% document bootstrap supports a predictive advantage on this subset. Other comparisons are diagnostic. A similar score after shuffling would be compatible with recall from an unordered collection of words. Neither contrast establishes tracking of a person's state. In particular the token before the target can itself be a strong cue.

## Measured recurrence

The new slice contained 4,883 eligible documents after filtering. It yielded 139 distant, 883 recent and 94 absent cases, counted before the per-stratum cap. The final groups cover 439 distinct stories. Each row scores the **actual** next token against the entire vocabulary. Lower cost is better.

| Observed token stratum | Cases | Span, intact bits | Span, 128-input bits | Added bits after reset, 95% interval | First choice intact / reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distant only | 139 | 3.617 | 6.047 | [2.028, 2.856] | 62 / 20 |
| Recent only | 256 | 2.986 | 2.809 | [−0.289, −0.072] | 126 / 124 |
| Absent | 94 | 6.197 | 6.090 | [−0.285, 0.073] | 14 / 14 |

The [primary result](evidence/recurrence.json) supports predictive sensitivity on selected recurrences. For Span, shuffling the older text cost 0.825 bits [0.593, 1.070], leaving about two thirds of the 2.430-bit advantage. Four further permutations gave costs from 0.746 to 0.847 bits. A shuffle breaks words as well as order. A restart changes positions as well as content. The 19 target forms include Ben, Lily and Tom, together accounting for 72 of the 139 observations. They also include titles and ordinary words. Across forms weighted equally, 18 of 19 had a positive mean reset cost. Two target-ending strings of 16 tokens occurred verbatim in the training slices. Near duplicates remain possible.

Duration also benefits on this stratum, by 2.389 bits [1.977, 2.817], with 66 versus 19 first choices. It shares the same ancestry and examples. This does not supply another independent experiment.

## Challenges after seeing the result

**Token substitution.** [Replace](replacement.py) each occurrence of the old target ID by a different one from the observed set, preferring a similar byte length and excluding strings already present. Keep the last 128 inputs and the target unchanged. The log base two odds of the replacement relative to the original increased in [139 of 139 cases](evidence/replacement.json), median 5.28 bits. This test deliberately knows the answer. It changes the input token stream and can create unusual text. It demonstrates a lexical effect on odds without demonstrating an understanding of the role.

**Restricted ranking.** The [copy controls](copy_check.py) construct a pool of capitalized single-token spellings seen in older text and absent as token IDs in the latest 128. They use only the prefix to build the pool, but the selected target is guaranteed to be inside it. In 115 cases with at least two choices, always returning the earliest, latest or most frequent older candidate scored 56, 51 or 53. Ranking only this pool gave Span 108/115 with full history and **109/115 with the older history removed from the network**. The pool itself gives the shorter input access to older information. Many distractors are easy to eliminate. Only six cases retained the target and at least one alternative when we required older candidates to follow a lower-case letter. Five of those six were correct under each input length. There is no demonstrated ability to disambiguate comparable characters using distant context.

**False positives.** A separate pass took the first 512 sufficiently long stories from the same shuffle. Across positions 129–256 there were 65,536 possible predictions. [42,309 had a nonempty older pool](evidence/copy_check.json) constructed before examining the next token. The actual token was in the pool 215 times. Span proposed an older candidate 181 times, getting 101 exact matches and 80 wrong. Always echoing the latest older candidate got 130 right but made 42,309 proposals. The target here can begin a longer word. This check uses a different denominator and should not be combined with the selected recurrence scores.

No copy rule, token substitution or restricted ranking enters the public decoder.
