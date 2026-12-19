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
python -O transformer/test_puffin.py
~~~

The decoder samples successive tokens directly. It uses no story templates, name lists, external retrieval, edits or candidate reranking. The JSON option includes exact bytes, IDs, weight and tokenizer digests, and the reason generation stopped.

~~~python
import puffin

model = puffin.load()
raw, token_ids, stop = model.sample(b"After the rain", seed=42, max_tokens=96)
print(raw.decode("utf-8", errors="replace"), stop)
~~~

## Check what context changes

~~~sh
python puffin.py "The bird landed beside the stream. A red feather fell into the stream." --compare-context 8
~~~

Puffin scores the same suffix twice, first with all preceding tokens and then with only the latest eight. Positive differences favor the full input. Add `--json` to inspect the cost of each prediction. Changing the window also resets the positions. This is a local comparison, with no outside reviewer or network request.

## Evidence

| Question | Observation |
| --- | --- |
| Does older text affect the next prediction? | For 139 selected distant word recurrences, full history ranked the observed token first 62 times versus 20 with a shorter history. [The forced-choice control](transformer/RECURRENCE.md) gives no evidence of deeper character tracking. |
| Does more pretraining improve writing? | A further 5.99 million targets improved prediction on synthetic fiction. Neither checkpoint passed all three criteria on any of 16 matched continuations. [The earlier checkpoint remains the default](transformer/RESULTS.md). |
| Does it generalize across languages? | [Parallel text in four languages](transformer/TRANSFER.md) round-tripped, but Arabic and Japanese prediction cost more than eight bits per byte. |

[Adversarial Claim Review](AUDIT.md) separates prediction, sensitivity to prior context and sustained coherence. Each claim has an explicit comparison, reproducible checks and a failure criterion. The model does not perform its own audit.

* [Experiments and limitations](transformer/RESULTS.md) cover matched training, distant-context substitution, prose transfer and automated readings.
* [Unedited completions](transformer/evidence/duration/unfiltered.json) include both 256-position checkpoints. The [reader record](transformer/evidence/duration/ratings.json) includes specific failures.
* [Training and verification](transformer/README.md) describe the CPU pipeline, independent NumPy and PyTorch implementations and input provenance.

## Repository guide

| Path | Contents |
| --- | --- |
| [puffin.py](puffin.py) | Offline CLI and byte-completion API |
| [transformer/](transformer/) | Model, pretrained checkpoints, training code and tests |
| [integrations/](integrations/) | Optional Emperor selector and PCP-OS service checks |
| [workshop/](workshop/) | Separate guided story application, older count models, compressor and their test suites |
| [branding/](branding/) | Original mark and wordmark rendered in PCP-OS with Relief |

## Credits and licensing

Kirtus Justus · [MIT license for the software](LICENSE). The [TinyStories V2 GPT-4 data](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) by Ronen Eldan and Yuanzhi Li is listed under [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/). The training corpus is excluded. Evaluation records include short source prefixes, generated text and scores. See the [workshop font license](workshop/pcpos/fonts/LICENSE.md) for the separate guest application.

**AI assistance.** Codex implemented and tested the model, evaluation and artwork. Claude, Gemini and OpenAI models contributed technical review, training and evaluation design. The reader labels A and B denote Gemini and OpenAI respectively. These assessments have no human calibration.
