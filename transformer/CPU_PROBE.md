# Puffin on one CPU thread

On an Intel Core i5-10210U, the two-block mixed student processed cached inputs **2.02× as fast** as Span after a 16-position prefix and **1.86× as fast** after 224 positions. Both comparisons use Puffin's default growing cache. The student also finished prefill sooner in all 16 paired rounds at both lengths.

The [earlier distillation test](DISTILLATION.md) measured a cost for that speed. The order-802 mixed student scored 3.92116 bits per token against Span's 3.25514 on held-out stories. Lower is better. The student is a candidate for CPU experiments where a separate task test can establish whether it meets the quality requirement. Span remains the released default.

## Median timings

| Prefix positions | Model | Cache | Prefill, ms | Decode, µs/token | Decode, tokens/s |
| ---: | --- | --- | ---: | ---: | ---: |
| 16 | Span | Growing | 2.57 | 1,074 | 931 |
| 16 | Mixed | Growing | 1.31 | 532 | 1,881 |
| 16 | Span | Fixed | 2.59 | 1,001 | 999 |
| 16 | Mixed | Fixed | 1.46 | 557 | 1,797 |
| 224 | Span | Growing | 26.56 | 1,272 | 786 |
| 224 | Mixed | Growing | 14.76 | 683 | 1,464 |
| 224 | Span | Fixed | 27.41 | 1,185 | 844 |
| 224 | Mixed | Fixed | 14.20 | 592 | 1,690 |

Preallocating helped long-prefix decode in 13 of 16 rounds for Span and 12 of 16 for the student. For the short student case the fixed cache had slightly lower median throughput. The machine was shared and CPU load varied. For example, the middle half of the long-prefix growing-cache rounds spanned 1,149–1,358 µs/token for Span and 642–746 µs/token for the student. These are local observations from one run.

## Memory and numerical checks

| Model | Parameters | Float32 weight bytes | KV bytes per position | KV bytes at 256 positions |
| --- | ---: | ---: | ---: | ---: |
| Span | 853,120 | 3,412,480 | 4,096 | 1,048,576 |
| Mixed | 524,928 | 2,099,712 | 2,048 | 524,288 |

Each position stores keys and values for 128 channels per block at four bytes per value. The probe checks these payload sizes against NumPy arrays. They exclude Python objects, temporary arrays, the tokenizer and other process memory.

After a 224-position prefix, the growing cache recopies 224 positions on the first decode step, 225 on the next and so on through 255 on the last. That totals 31,391,744 bytes for Span and 15,695,872 for Mixed. The fixed buffer avoids those copies by reserving the full request length at prefill. Both end with the same payload for a given model.

For each model and length the two cache paths returned identical logits at the prompt end and all 32 following steps. The maximum absolute difference from the corresponding rows of an uncached causal pass was 0.00002861 across all 1,280 vocabulary entries and all steps. The probe rejects nonfinite values and errors above 0.00005.

## Reproduction

Run `python -O cpu_probe.py` from this directory to print a new JSON report. The [probe](cpu_probe.py) sets OpenBLAS, OMP and MKL thread counts to one before importing NumPy. The [recorded run](evidence/cpu_probe.json) includes version information, checkpoint and input digests, numerical errors and every timing. It used Windows 11, Python 3.14.7, NumPy 2.5.5 and OpenBLAS.

Batch size is one. A repeated English text provides two prefixes, each including the start token, and one common 32-token suffix. Every case replays the same suffix without sampling. Prefill includes creating a fresh cache and computing the last prompt logits. Decode times 32 single-token forward calls with that cache. Weight loading, tokenization, sampling and text rendering are excluded. The rates measure model computation only.

Each case gets four warm-up replays. The next 16 rounds rotate case order in both directions. Each recorded time sums four fresh replays. Divide the median prefill time by four and the median decode time by 128 for per-prompt and per-token times respectively. Throughput is the reciprocal of median seconds per decoded input.
