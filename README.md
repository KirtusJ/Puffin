![Puffin · a mechanical puffin with a red optical lens](branding/puffin.png)

# Puffin

Puffin is a lightweight pretrained causal language model for CPU inference. **Puffin 853K** has 853,120 parameters and a 256-token context. The [weights and tokenizer](transformer/checkpoints/span/) ship in this repository. The [model format](transformer/FORMAT.md) specifies the byte interface, tensor layout and inference equations independently of any runtime.

The published checkpoint learned from synthetic English fiction. It accepts arbitrary bytes, but evidence of language ability is much narrower. It can lose track of people, invent objects and contradict itself within a paragraph. Treat output as experimental text. General-purpose reasoning, reliable long-form writing and multilingual competence remain open goals.

## Run locally

Use Python 3.11 or later and NumPy. After installation, generation needs no network connection. Run from the root of a trusted checkout.

~~~sh
python -m pip install numpy
python puffin.py "The bird landed beside" --seed 1001 --tokens 96
python puffin.py "The bird landed beside" --seed 1001 --tokens 96 --json
python puffin.py --info --json
python puffin_gui.py
python puffin_gui.py --map
~~~

The [desktop app](gui/) needs Tk. It offers completion, rolling context comparison, exact byte views, cancellation and local JSON export. The [CLI](puffin.py) also accepts `--stdin` for byte input and `--raw` for continuation bytes in a pipe. Use `--json` for a replayable trace. Both interfaces use the same pinned weights and tokenizer.

NumPy on CPU is the default. [Optional PyTorch](transformer/DEVICES.md) supports `--device torch-cpu` and explicit `--device cuda`. CPU parity has been tested. CUDA execution still needs a hardware run. Unavailable devices give an error.

The decoder samples successive tokens directly. It uses no story templates, name lists, external retrieval, edits or candidate reranking. The JSON option includes exact bytes, IDs, weight and tokenizer digests, and the reason generation stopped.

~~~python
import puffin

model = puffin.load()
raw, token_ids, stop = model.sample(b"After the rain", seed=42, max_tokens=96)
print(raw.decode("utf-8", errors="replace"), stop)
~~~

## Compare model iterations

Open the [network map](gui/NETWORK.md) with `python puffin_gui.py --map`. Select two of 20 local checkpoints and edit one shared prompt. The view shows layer activity, individual attention heads and prediction changes. **Details** identifies each weight file, shows available held-out measurements and saves the comparison locally.

[![Puffin network comparison](gui/network-wide.png)](gui/NETWORK.md)

The [1,024-position comparison](transformer/LONGFORM.md) and [teacher-guided lesson](transformer/LESSONS.md) are experimental. To inspect the former, choose **Long** and **Local** and paste a prefix longer than 256 tokens. To inspect the latter, compare **Lesson · teachers** against **Lesson · random** or **Span**.

## Check what context changes

~~~sh
python puffin.py "The bird landed beside the stream. A red feather fell into the stream." --compare-context 8
~~~

Puffin scores the same suffix twice, first with all preceding tokens and then with only the latest eight. Positive differences favor the full input. Add `--json` to inspect the cost of each prediction. Changing the window also resets the positions. This is a local comparison, with no outside reviewer or network request.

## Evidence

| Question | Observation |
| --- | --- |
| Do earlier paragraphs improve predictions? | The [longer model](transformer/LONGFORM.md) did better near the end of a window and worse over whole essays than the matched local model. Neither produced coherent essays. |
| Can continuation ranking improve sustained writing? | [Three matched orders](transformer/PAIRS.md) improved story margins but failed the transfer and writing criteria. The [training inventory](transformer/evidence/pair/index.json) separates updates and evaluation. |
| Can teachers select useful training data? | In [one lesson](transformer/LESSONS.md) direct selection did worse than a matched random schedule on two collections of essay openings. |
| Can numerical work move outside Python? | [Rust and Emperor Mathematics](integrations/emperor/attention/README.md) replay one four-head attention row. Full inference and training retain their dependencies. |
| Does a larger teacher help keep track of names? | On [384 balanced cases](transformer/LINKS.md), Span gets 311 right, the teacher-trained student 248 and its hard-label control 247. The raw gain against hard labels becomes inconclusive after [temperature adjustment](transformer/CALIBRATION.md). |
| What is gained by removing two blocks? | [One-thread CPU measurements](transformer/CPU_PROBE.md) show faster cached decoding in the smaller model. [Design choices](transformer/CPU_DIRECTION.md) include memory costs and quality limits. |
| Can the same file contain support and opposition? | The [structured evidence test](transformer/WITNESS.md) separates four report states. [Two Emperor scripts](integrations/emperor/evidence/) retrieve the first witness for each sign. Text extraction remains open. |
| Does older text affect the next prediction? | For 139 selected distant word recurrences, full history ranked the observed token first 62 times versus 20 with a shorter history. [The forced-choice control](transformer/RECURRENCE.md) gives no evidence of deeper character tracking. |
| Can it track ownership when assignments change? | Span failed to choose both owners correctly across both assignments on any row of the [four main challenge groups](transformer/RECALL.md). |
| Can a smaller decoder learn from Span? | [Two training orders](transformer/DISTILLATION.md) improved prediction by about 0.07 bits/token over the matched two-block control. The 524,928-parameter student still trails its teacher. |
| Does more pretraining improve writing? | A further 5.99 million targets improved prediction on synthetic fiction. Neither checkpoint passed all three criteria on any of 16 matched continuations. [The earlier checkpoint remains the default](transformer/RESULTS.md). |
| Does it generalize across languages? | [Parallel text in four languages](transformer/TRANSFER.md) round-tripped, but Arabic and Japanese prediction cost more than eight bits per byte. [Token counts across five vocabularies](transformer/VOCABULARY.md) show the context cost. |

[Adversarial Claim Review](AUDIT.md) separates prediction, sensitivity to prior context and sustained coherence. Each claim has an explicit comparison, reproducible checks and a failure criterion. The model does not perform its own audit.

* [Experiments and limitations](transformer/RESULTS.md) cover matched training, distant-context substitution, prose transfer and automated readings.
* [Unedited completions](transformer/evidence/duration/unfiltered.json) include both 256-position checkpoints. The [reader record](transformer/evidence/duration/ratings.json) includes specific failures.
* [Training and verification](transformer/README.md) describe the CPU pipeline, independent NumPy and PyTorch implementations and input provenance.

## Repository guide

| Path | Contents |
| --- | --- |
| [puffin.py](puffin.py) | Offline CLI and byte-completion API |
| [puffin_gui.py](puffin_gui.py) · [desktop](gui/) | Native desktop client using the same model and byte interface |
| [transformer/](transformer/) | Model, pretrained checkpoints, training code and tests |
| [integrations/](integrations/) | [Native Emperor scripts](integrations/emperor/) for scoring and window counts, optional ticket selector and guest checks |
| [workshop/](workshop/) | Separate guided story application, older count models, compressor and their test suites |
| [branding/](branding/) | Original mark and wordmark rendered in PCP-OS with Relief |

## Verify a checkout

~~~sh
python -O -m unittest transformer.test_puffin transformer.test_cli
python -O transformer/check_recall.py
python -O transformer/check_links.py --draws
python -m unittest gui.test_gui gui.test_network
~~~

The window tests require a working desktop. [Training and verification](transformer/README.md) describe optional dependencies and data sources. The [Emperor scripts](integrations/emperor/) run independently of Python on Windows x64.

## Credits and licensing

Kirtus Justus · [MIT license for the software](LICENSE). The [TinyStories V2 GPT-4 data](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) by Ronen Eldan and Yuanzhi Li is listed under [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/). The training corpus is excluded. Evaluation records include short source prefixes, generated text and scores. See the [workshop font license](workshop/pcpos/fonts/LICENSE.md) for the separate guest application.

**AI assistance.** Codex implemented and tested the model, evaluation and artwork. Claude, Gemini and OpenAI models contributed technical review, Emperor scripts, training and evaluation design. A frozen [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) supplied the separate two-choice labels for the Links study. The reader labels A and B denote Gemini and OpenAI respectively. The separate paired-continuation study used Claude Fable and OpenAI. These assessments have no human calibration.
