# CPU design choices for Puffin

The most useful specialization to test is offline comparison of explicit claims and contrary evidence under a fixed memory budget. A successful system would recover supporting and opposing passages, keep track of which observations are absent and refer the reader to the underlying sources. General next-token prediction still needs separate testing. The current model does not reliably perform this task on prose.

## Evidence from this implementation

* [Single-thread input replay](CPU_PROBE.md) on the i5-10210U measured a 2.02× short-prefix and 1.86× long-prefix advantage for the two-block mixed student against the four-block Span model with a growing cache. At 256 positions, float32 keys and values require 2 × 256 × 128 × 4 bytes per block, giving 512 KiB for the student and 1 MiB for Span. This excludes all other allocations. The probe measures decoder work with a known suffix.
* [Held-out continuation](LINKS.md) favors Span. The smaller model trades away accuracy on name prediction and ordinary text. Removing layers is an experimental speed choice. A teaching signal from a larger model improved a narrow loss while leaving a large gap.
* [Explicit witness detection](WITNESS.md) has a different failure. Adding weak scores can make repetitions of a single irrelevant record look decisive. A bounded max operation retains existence correctly for the fitted comparison model. Neither that model nor the [independent script](../integrations/emperor/evidence/) learns how to parse claims in unrestricted English.
* [Tokenizer comparisons](VOCABULARY.md) and [language-transfer measurements](TRANSFER.md) matter for a CPU with a small window. Bytes per second, input length after tokenization and quality on the same underlying text all belong beside tokens per second.

## External comparisons and their limits

The following are design references. Reported performance comes from the linked authors. No cross-machine ranking or reproduction is implied.

| Source | Relevant observation | Consequence for an experiment |
| --- | --- | --- |
| [MobileLLM](https://arxiv.org/abs/2402.14905) | Evaluates deep, narrow sub-billion models, shared embeddings and grouped-query attention. | Compare equal-weight-budget depth and width. A two-layer pruned student cannot answer that question. |
| [Daedalus-150M](https://arxiv.org/abs/2608.20210) | The preprint reports six full-attention and twelve short-convolution blocks. It reports 1.76× the matched all-attention decode rate at 2,048 tokens and little gain at short context. | Benchmark a local mixer only when long context is measurable. Puffin currently stops at 256 positions. Include distant-name and conflicting-report failures in any comparison. |
| [Pipeline-Native Transformers](https://arxiv.org/abs/2608.23841) | The report studies tiled weights, active experts and scheduling on TinyStories models. Its bandwidth estimates concern a specific execution strategy. | Split model time from Python overhead. Test a packed kernel at batch one against the same weights and logits before interpreting throughput. |
| [Liquid's LFM2 report](https://www.liquid.ai/blog/liquid-foundation-models-v2-our-second-series-of-generative-ai-models) | A vendor describes hardware-aware architecture search and deployment on multiple processor types. | Record processor, runtime, thread count, prefill, cache state and first-token delay independently. Vendor speed ratios do not transfer to this host. |
| [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285) and [model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | Native low-bit training and specialized execution are a joint design. | Measure actual resident bytes and throughput of a packed runtime. A float32 matrix populated by low-bit values gives no deployment evidence. |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | A separately trained model small enough for local scoring on this CPU. | Freeze the teacher. Compare candidate-aligned supervision to hard, smoothed and permuted controls. This is the route actually exercised here. |

## Capacity and decision boundaries

24 billion parameters is a design ceiling. The [Mistral Small 3.1 base](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503) is a reference at that scale. For exactly 24 billion scalar parameters the dense payload alone is 12 GB at four bits, 24 GB at eight bits or 48 GB at sixteen bits, in decimal units. Quantizer metadata, working buffers, runtime, context, optimizer and gradients are additional. No 24B training or deployment result is claimed.

For the next architecture comparison, hold corpus order, target count, tokenizer and evaluation set fixed. Separate a memory limit from a latency limit. Require both a numerical check against the reference reader and quality under fresh name swaps, long interruptions and adverse ordinary-text controls. Accelerators remain optional through the [device interface](DEVICES.md). CUDA still needs hardware validation.

An ACR-oriented application should preserve the original query, independent sources and contrary witnesses, including uncertainty in any extraction step. The review protocol remains a separate method. The CPU measurements establish an engineering budget. They provide no guarantee of factual reliability.
