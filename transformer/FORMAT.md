# Puffin model interface

The decoder maps causal token prefixes to logits. A speech engine, a chat service and a set of authored stories are outside this interface. Any implementation that reads the published weights and tokens can reproduce the same mathematical model within floating-point error.

## Weight stream

Open the chosen checkpoint directory. The manifest binds `direct.rbt` and `pairs.json` by SHA-256. The old filename is retained for all checkpoints. Verify it against a trusted copy. A digest next to a file does not authenticate the source.

The deployed 256-position stream starts with four ASCII bytes `PFN1`. A 128-position control starts with `RBT1`. Both contain contiguous little-endian binary32 values in row-major order. There is no executable object graph. The dimensions in the manifest are vocabulary size 1,280, width 128, four heads, four layers and context 128, 256 or 1,024. Array order within **each** of four blocks follows the table.

| Array | Shape | Role |
| --- | --- | --- |
| a | 128 | Attention layer normalization gain |
| b | 128 | Feed-forward layer normalization gain |
| down | 128 × 384 | Feed-forward contraction |
| proj | 128 × 128 | Attention output |
| qkv | 384 × 128 | Query, key and value rows in that order |
| up | 384 × 128 | Feed-forward expansion |

Finish with the final gain (128), learned positions (context × 128) and tied embeddings (1,280 × 128). Require exact length. The 256-position stream holds 853,120 parameters in 3,412,484 bytes including the header. Reject nonfinite values and magnitudes above 64.

Two experimental streams have 951,424 parameters in 3,805,700 bytes. `PFNL` uses 1,024 positions with the usual causal rule. `PFNB` uses the same 1,024 absolute positions with an additional restriction in every head and layer. A query at zero-based position i can use a key at j only if j ≤ i and floor(i/256) = floor(j/256). Apply this restriction on cached steps too. A decoder that cannot honor the rule must reject the header.

Start from the token and position embedding sum. Normalize over 128 features with population variance, epsilon 0.00001 and learned gain. All linear maps multiply by the transposed weight matrix, without biases. Split projected queries, keys and values into four 32-feature heads. Apply causal softmax to the dot product divided by √32, allowing the diagonal. Concatenate heads, project and add the residual. Normalize with the second gain, expand, apply the tanh approximation to GELU, contract and add that residual. After the fourth block apply the final normalization and project through the transposed token table.

## Tokens and sampling

Token IDs 0–255 are literal bytes. IDs 256, 257 and 258 are beginning, end and padding. Pairs in the JSON array define IDs 259–1279, each by concatenating two earlier nonspecial byte strings. The checkpoint tokenizer's piece boundaries follow the byte expression in [tokens.py](tokens.py). Repeatedly choose the lowest-ranked pair present in one piece and replace nonoverlapping occurrences from left to right. Preserve input bytes. Empty input is valid. A nonempty output can end midway through a UTF-8 sequence.

The reference runtime accepts at most 4,096 input bytes before tokenization and at most 255 text tokens in the long model. Include the start token at position zero. At most 256 minus the number of text tokens can be predicted. Never silently discard the beginning. A generated end token terminates output and is omitted from the returned IDs. The CLI names the other stop conditions `window` and `limit`. A limit equal to the remaining capacity counts as a window stop.

The reference sampling experiment applies temperature 0.8, masks beginning and padding, uses a stable descending sort, and retains the shortest prefix carrying at least 90% probability. Round each retained exponential relative to the largest to a positive ticket count at scale 2³⁰, using nearest-even rounding with a floor of one. Select by a uniform integer draw from zero through total minus one. The reference uses Python's seeded Random instance. An implementation may choose another sampling strategy. Matching logits does not in itself imply identical samples.

`puffin.py --json` exposes input bytes, continuation bytes, IDs and stop reason. `hex` is the authoritative continuation. Nonprinting bytes are escaped in terminal mode. The optional Emperor adapter performs only the cumulative ticket selection.

## Local context comparison

`puffin.compare_context(model, data, history)` teacher-forces one prefix of at most 4,096 bytes that encodes to at most 256 tokens. For a history of N, the first scored target has zero-based token index N+1. Thus the rolling input loses at least one text token for every prediction. The full run starts at position zero with BOS, the short run starts there with the earliest retained text token. No target enters its own history. Use the canonical token sequence and unmodified logits. The per-token cost is the negative base-two log softmax probability of that target. Divide total cost by the total decoded byte count of the scored targets. No EOS or prompt-length cost is included. The reported difference is short minus full. This per-token rolling comparison differs from the 16-target blocks used in the study.

`--json` includes model fingerprints in both modes. Comparing the token trace and fingerprints can expose accidental changes to input or weights. A matching fingerprint is meaningful only relative to a trusted reference.

## Text scope

Arbitrary bytes can round-trip. The tokenizer's piece boundaries distinguish ASCII letters and digits. Its fitted merges favor English, and the released pretraining is on synthetic English fiction. Broad language coverage and topic-independent reasoning require their own corpora and tests.
