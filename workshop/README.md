# Companion workshop

These programs keep the historical RoBird identifiers in their commands, recordings, binary interfaces and reproduction instructions. Run the commands below **from this directory**. Each experiment has its own data, task and evidence.

The PCP-OS application can display guided paragraphs without any transformer. It is unsuitable for measuring [Puffin](../README.md) or its learned coherence. The optional Emperor library also supplies a ticket selector for Puffin.

## Write a paragraph

From the `workshop/` directory, run the guided model with Python 3.11 or later. It needs only the standard library.

```sh
python robird.py story kite Mira 17
```

> Mira found a red kite in the shed and took it up the hill. At the top, Mira saw that the tail had caught on a thorn. Working slowly, Mira untangled the tail and pulled it free. The line pulled tight and Mira felt the kite lift into the wind.

The topic chooses one of 16 scenes. The model scores actions, the scene supplies eligible clauses and the name is carried through the story. In a masked automated review, both reviewers accepted 126 of 128 paragraphs. Uniform action choices passed 32 of 32 matched requests, versus 31 of 32 with the trained model. The evidence supports the combination of constraints and generation. It does not establish that the learned scores improved readability.

The original 128-position decoder can also run from this directory using NumPy. For the current model, start [here](../README.md).

```sh
python ../transformer/inference.py "One day, Mira and her dog" --seed 1001
```

The transformer improved held-out prediction relative to the bigram baseline. It still changes names, loses track of events and repeats phrases. Neither 128-position checkpoint reached the direct paragraph target. [See the complete test, including failures](../transformer/ARCHIVE.md).

## Choose a path

| Component | What runs | Evidence |
| --- | --- | --- |
| [PCP-OS](pcpos/README.md) | Reading view and command console in the same offline guest. Press F2 to switch. | [160 exact paragraph replays](pcpos/guest.json) |
| [Guided stories](paragraph/README.md) | Recurrent action model, lexical counts and authored scenes. Six Emperor programs in the guest. | [Output panel](paragraph/evidence/grid.jsonl) |
| [Original direct text](../transformer/ARCHIVE.md) | 836,736-parameter causal transformer with a byte-pair tokenizer and optional Emperor ticket selection on the host | [512-story prediction test](../transformer/evidence/generalization.json) and [paired follow-up](../transformer/evidence/paired.json) |
| [Single sentences](english/README.md) | Interpolated word counts and optional class ranking | [Historical tests and current limitations](tests/REVIEW.md) |
| [Byte model](lm/README.md) | Online context mixing, range coding, sampling and transfer | [Measurements](lm/RESULTS.md) |

## Build and check

With an x86-64 host, clang and lld, build the native engine and run checks. The paragraph reference runs without this step. The [guest build](pcpos/README.md#build-and-test) additionally uses a provisioned PCP-OS research disk, QEMU and firmware. The automated guest tests use an isolated disk snapshot.

```sh
python -O tools/build.py
python -O pcpos/check.py
python -O ../transformer/check_evidence.py
python ../transformer/inference.py "The cat" --emperor
```

## Single-sentence baseline

Training fetches a pinned 4 MB prefix and writes two count models under out/. Supply space-separated words with optional internal apostrophes. Use `--word-only` to disable the class model. Both launchers use 64 draws by default. The old evidence replays its original ranking rules.

```sh
python robird.py train
python robird.py write "He found a"
python -O tests/bounds.py
python -O english/check.py --emperor
```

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

The [original implementation](https://github.com/KirtusJ/emperor-lang/tree/10db7632982877748b82461c0b112f8ff49426fa/lm) retains its commit history here through a path split. The compact engine sources in `engine/` and platform adapter in `tools/sysv.s` are copied from that same Emperor revision under the [MIT license](../LICENSE). The build and two encoders are reduced to the dependencies of this project. Changes to the shared runtime belong upstream.

For the optional offline PCP-OS transfer check, set `EMPEROR_SRC` to a trusted [Emperor checkout with the allocation library](https://github.com/KirtusJ/emperor-lang/tree/3657077b7f49be160449e70c0d2c7685b5997bd5), run its `python tools/build.py` as well as the local build, then run `python -O lm/pcpos/check.py WORK out/twin` here. Supply your own PCP-OS lab directory containing the expected VM and QEMU. The test compares flat engines and uses the external guest boot utilities.

## Data and acknowledgments

Training and validation use pinned slices from [TinyStories V2 GPT-4](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) by Ronen Eldan and Yuanzhi Li, identified by its publisher under [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/). The full corpus is excluded. Evaluation files include short source prefixes, whitespace normalization and generated completions. The software license applies to the code. The [font license](pcpos/fonts/LICENSE.md) accompanies the glyph atlas.

Copyright © 2026 Kirtus Justus. Codex implemented and tested the integrated application. Claude contributed architecture and adversarial review. Gemini and OpenAI models contributed training and evaluation design, independent review and automated ratings. In the rating files A denotes Gemini and B denotes OpenAI. Automated judgments are fallible. No human panel is claimed.
