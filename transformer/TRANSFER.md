# Prediction beyond the training domain

[Compare the same sentences across five tokenizers](VOCABULARY.md) for a separate measurement of the prompt budget.

The [Puffin checkpoints](README.md) have the same byte-pair vocabulary. A text round trip tests whether bytes survive encoding. A likelihood test measures how much probability the model actually assigns to the resulting tokens. The distinction matters for a language-independent interface. [Petrov et al.](https://arxiv.org/abs/2305.15425) discuss cross-language differences in tokenization length.

## Corpus and measures

The diagnostic uses Parallel Universal Dependencies, release 2.15. The original treebanks and contributors are documented for [English](https://universaldependencies.org/treebanks/en_pud/index.html), [French](https://universaldependencies.org/treebanks/fr_pud/index.html), [Arabic](https://universaldependencies.org/treebanks/ar_pud/index.html) and [Japanese](https://universaldependencies.org/treebanks/ja_pud/index.html). These sources are listed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The text comes from news and Wikipedia, with translation and varying original languages. No corpus text is included here.

[The scorer](parallel.py) pins all four files by SHA-256, verifies the same 1,000 sentence IDs in order, reads only the language's text field for prediction and checks all 4,000 round trips. Each segment starts anew. It scores up to 256 labels, then blocks of up to 128 with 128 earlier inputs. No label is scored twice. Only canonical text token probabilities enter the sum. Scores exclude the cost of signalling length, end markers and a vocabulary. They do not marginalize over alternative tokenizations. We evaluate the published weights without sampling or fitting.

| Language | Tokens per Unicode code point | Segments over 256 tokens | Span BPB | Duration BPB | Increase, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 0.438 | 0 | 3.622 | 3.649 | [0.021, 0.034] |
| French | 0.596 | 0 | 6.538 | 6.622 | [0.077, 0.092] |
| Arabic | 1.805 | 118 | 9.502 | 11.490 | [1.957, 2.019] |
| Japanese | 2.906 | 28 | 8.779 | 13.411 | [4.600, 4.664] |

The [aggregates](evidence/parallel.json) also give bits per token, bits per code point, token coverage and a uniform-token reference. BPB uses the unmodified UTF-8 bytes as the denominator. Each interval uses 4,000 bootstrap samples of the 397 source document groups, pairing checkpoints within a language. This is an exploratory audit after the model runs. Translation, topic, script and encoding vary, so the absolute BPB values do not rank language complexity or understanding.

## Where the additional cost arose

* Arabic has 151,448 non-ASCII single-byte tokens in 169,568 source bytes. Their contribution rose by 2.475 BPB. Better scores on ASCII single bytes offset about 0.486 BPB.
* Japanese has 138,430 non-ASCII single-byte tokens in 140,588 bytes. Their contribution rose from 8.615 to 13.211 BPB. Both models saw exactly the same segmentation.
* Even in English, the additional fiction training cost 0.028 BPB on this separate register. The advantage on a children's novel did not carry over.

Independent uniform bytes cost 8 bits each when length is known. This is a weak coding reference, since valid UTF-8 has structure. A uniform choice among the 1,280 tokens has a different cost per byte. Both models exceed the raw-byte reference on these Arabic and Japanese data. This is evidence of poor probability allocation. No claim follows about the mechanism inside a particular layer. These evaluation texts should remain outside future training and model selection.
