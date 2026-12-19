# Token budget across four languages

Which texts fit in 255 prompt tokens? This is a CPU measurement of encoding length on the [parallel corpus](TRANSFER.md), across 1,000 aligned sentences per language. We fetched public configurations and tokenizer data from Hugging Face at the linked revisions. We did not load any peer model weights, run remote repository code or send sentences to an inference service.

## Results

Each language column shows total tokens across its 1,000 sentences. The last column counts sentences requiring more than 255 tokens across all languages. Automatic special tokens, truncation, chat formatting and padding are off.

| Vocabulary | English | French | Arabic | Japanese | Over 255 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Puffin](checkpoints/span/) | 48,264 | 75,595 | 169,421 | 140,338 | 149 |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 23,999 | 43,509 | 88,935 | 83,975 | 0 |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/fcdab600285a1a9288ed2b08a38e2499bb9cca79) | 23,219 | 35,191 | 36,606 | 34,556 | 0 |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) | 23,750 | 35,400 | 36,755 | 33,538 | 0 |
| [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M/tree/77f1b168e219585646439073245fe87e56b3023e) | 23,136 | 43,405 | 94,357 | 65,891 | 1 |

Puffin overflowed on **119 Arabic and 30 Japanese** prompts. TinyStories-1M overflowed once in Arabic. All 20,000 encodings decoded to the original text. These are the same sentence IDs, not equal-length strings in different languages. This threshold tests Puffin’s prompt budget with a start token. The [earlier loss study](TRANSFER.md) counted more than 256 **labels**, so its counts can differ by one-token boundary cases.

## Cost and decision

Puffin's single tied table uses 1,280 × 128 = 163,840 parameters. At the **same width**, even the smallest peer configuration here, with 49,152 rows, would require 6,291,456 parameters for that table alone. That exceeds the entire 853,120-parameter decoder sevenfold. Configured rows include any padding. For example Qwen configures 151,936 rows but exposes 151,665 token IDs in the examined file. No existing weights can simply be paired with a different set of IDs.

Keep the current byte interface until a matched training comparison is available. A useful experiment would compare multilingual merges at the existing vocabulary size against a larger factorized embedding table, holding the total parameter budget fixed. Compare loss per byte, the number of prompts that fit, CPU time and memory. Report each language separately. Shorter sequences can reduce attention cost, while a larger output table can cost more per prediction. This test measures neither speed nor language ability.

[Petrov et al.](https://arxiv.org/abs/2305.15425) motivate examining cost by language. [MobileLLM](https://arxiv.org/abs/2402.14905) studies sharing and attention design at a different scale. For closed-weight systems, the [GPT-4.1 evaluation](https://openai.com/index/gpt-4-1/) distinguishes retrieving one item from disambiguating several, and [Anthropic’s context engineering discussion](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) describes degradation with more context. A relevant next control for Puffin is to vary the number of competing assignments while holding total prefix length and answer position fixed. The closed systems' reports motivate the control. They are not measured baselines here.

## Replay

[Source and pins](peer_vocab.py) · [Per-language evidence](evidence/vocab.json). From this directory, use NumPy and Hugging Face Tokenizers. Source digests and sentence alignment are checked locally. The first run requires network access. The script writes aggregate counts only to `out/direct/vocab.json`.

~~~sh
python -m pip install tokenizers==0.22.2
python -O peer_vocab.py
~~~

The measurement also ran with Tokenizers 1.0.0 using its compiled interface. Both versions yielded identical aggregate dictionaries, including the largest observed token IDs and round-trip counts. That agreement does not establish identical token sequences for every input.
