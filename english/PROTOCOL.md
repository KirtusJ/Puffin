# Short English continuations

The question is whether a small trained model can predict unseen English more accurately and produce a readable sentence from a short prompt. The byte model keeps its own probability space and compatibility tests. A word score cannot be compared numerically with bytes from the range coder.

## Data and controls

Use the [TinyStories V2 GPT-4 text release](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) at that revision. These are synthetic stories. Limit downloads to the first 4,000,000 training bytes and 500,000 validation bytes. Discard the first and last fragments. Normalize whitespace and case for story deduplication. Reserve the first 200 unique training stories for development, the rest for fitting. Use the first 300 eligible validation stories for final evaluation. Reject duplicate stories across splits. Report near duplication and the selection method. No validation text enters the vocabulary, counts, prompts or tuning.

Use a frozen sentence model with explicit end markers and an unknown-token category. Compare unigram, within-sentence shuffled training, one previous token and longer suffix histories on identical token streams. Report bits per predicted token including ends, unknown rate, serialized size and paired story-bootstrap intervals. Lower held-out loss is the predictive test. Losing to simpler controls or gaining only on duplicates is evidence against the added complexity.

## Decoding

Choose the decoder on development prompts. Freeze these evaluation prefixes before implementation, pairing each with seeds 1, 2 and 3.

```text
The little bird
She opened the
When the rain
The old man
They went to
A small dog
He looked at
In the morning
Her mother
On the way
The children
One day
```

Save every result, including misses. Compare direct draws against the selected decoder. Count exact normalized training spans including the prompt. Reject a selected result with an eight-word contiguous match, or one that fails to close a sentence. Report failures in the denominator. A prompt may force abstention. This limit permits shorter borrowed phrases and cannot exclude paraphrase.

Shuffle and mask the two outputs for each prefix at seed 1 for two reviewers. Judge sentence grammar and plausible meaning separately. An intelligible sentence can still contradict itself. Report disagreements and distinguish automated reviewers from people. A working target is at least 9 of 12 selected sentences accepted on both criteria by both reviewers. Keep the results when this fails.

A successful result concerns short synthetic narrative in this domain. Longer contexts, factuality and generalization to human writing need separate tests. Never substitute a hand-edited sample for model output.
## Frozen operating point

Development compared history depths 2 through 4 and interpolation factors 1, 2, 3, 4, 6 and 8, plus the unigram and one-word controls. Use depth 4 and factor 4, with the same parameter for the shuffled model. The single-word control uses factor 1. Report an additional out-of-domain check on chapter 1 of [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) with no fitting. Search for duplicates using case-folded word five-gram Jaccard similarity at least 0.5 against training.

The decoder uses 32 candidates, with a 20-step limit per candidate and at most 40 tokens per proposal distribution. Enforce the copy limit and additionally reject any exact training sentence. Require a likely predicate, inferred from training followers of a small list of pronouns and determiners. Prefer likely, short, nonrepetitive completions. The direct sampler uses the same frozen model, full vocabulary and a single 20-step draw. Ellipsis marks a run out of steps. Neither output will be edited. All seeds and trial counts in the original protocol stand.
