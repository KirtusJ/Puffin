# RoBird

RoBird learns to finish short English sentences. It also includes a byte predictor for lossless compression and online learning. Both use [Emperor](https://github.com/KirtusJ/emperor-lang). The two models have separate training procedures and evaluation measures.

## Write a sentence

Use Python 3.11 or later. The English model uses the standard library. Training fetches a pinned 4 MB prefix of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), checks its digest and writes two local model files. Skip training if both files are already in `out/`. Generation runs offline.

```sh
python robird.py train
python robird.py write "He found a"
```

> He found a long stick on the ground.

This is the complete output at seed 17. Other starts can produce fragments or contradictions. For example, “The front door” produced “The front door and they all lived happily ever after.” RoBird has no knowledge base or conversation memory.

```sh
python robird.py write "The hungry cat" --seed 17 --count 3
python robird.py write
```

With no prefix, enter one opening per line. An empty line ends the session. The input is a sequence of English words. Punctuation is stripped. Each response is an independently selected sentence. Use `--word-only` to disable the learned word-class ranker.

## Results

| Question | Observed result |
|---|---|
| Does word order help on unseen stories? | 4.923 bits per predicted token across 300 stories, against 7.349 with shuffled training |
| Does the sentence ranker help? | Both automated reviewers accepted 10 of 16 sentences, against 7 with word-only ranking. One development prefix recurred. |
| How much of the computation runs in Emperor? | The native allocation kernel matched 53,326 individual conditional masses. A second kernel selects a word using pages of up to 30 integer weights. |

The sample sets are small and the stories are synthetic. See the [English model, results and limitations](english/README.md), [all paired sentences](english/evidence/second.json) and [replay instructions](english/README.md#replay). Training and context lookup run on the host. The published language tests concern short completions. They do not establish reliable grammar or long-form coherence.

## Run the Emperor path

On x86-64 Windows or Linux with clang and lld, build the trusted local engine and request native selection. Training is the same as above.

```sh
python -O tools/build.py
python robird.py write "He found a" --emperor
python -O english/check.py --emperor
```

The [weighted selection and allocation programs](https://github.com/KirtusJ/emperor-lang/tree/3657077b7f49be160449e70c0d2c7685b5997bd5/library) include their emitters, independent evaluators and Lean arithmetic contracts. The portable path uses integer arithmetic in Python.

## Byte model

Python 3.11+, Rust, clang and lld on x86-64 Windows or Linux are sufficient for the native path. The reference predictor needs only Rust. No corpus, account or network connection is required for these examples.

```sh
python -O tools/build.py
cd lm
python gen.py 15 14 ../out/images
rustc -O host.rs -o ../out/host
rustc -O twin.rs -o ../out/twin
python -O check.py --bin ../out
```

On Windows add `.exe` to the two Rust output paths. See [training, sampling and decoding](lm/README.md), [wire formats](lm/FORMAT.md), [transfer](lm/TRANSFER.md) and [benchmark details](lm/RESULTS.md). The full enwik8 figure in the original measurements belongs to the Rust twin. The native image path and the twin are separately testable.

## Source and verification

The [original implementation](https://github.com/KirtusJ/emperor-lang/tree/10db7632982877748b82461c0b112f8ff49426fa/lm) retains its commit history here through a path split. The compact engine sources in `engine/` and platform adapter in `tools/sysv.s` are copied from that same Emperor revision under the [MIT license](LICENSE). The build and two encoders are reduced to the dependencies of this project. Changes to the shared runtime belong upstream.

For the optional offline PCP-OS transfer check, set `EMPEROR_SRC` to a trusted [Emperor checkout with the allocation library](https://github.com/KirtusJ/emperor-lang/tree/3657077b7f49be160449e70c0d2c7685b5997bd5), run its `python tools/build.py` as well as the local build, then run `python -O lm/pcpos/check.py WORK out/twin` here. Supply your own PCP-OS lab directory containing the expected VM and QEMU. The test compares flat engines and uses the external guest boot utilities.

Experimental software. Use trusted models and programs and retain the source data. Read the measurement boundaries before relying on a result.

Copyright © 2026 Kirtus Justus. AI-assisted design, implementation and review by Codex, Claude, Gemini and OpenAI models.
