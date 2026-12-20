# First-layer attention arithmetic

This experiment reads the frozen Span checkpoint, produces three sets of actual binary32 operand pairs in scalar Rust, and passes each through [Emperor Mathematics](https://github.com/KirtusJ/emperor-lang/tree/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82/mathematics). It runs without Python, NumPy or Torch. A second path reconstructs all four heads for one query. The production model and training paths remain unchanged.

| Input | Pairs | Emperor steps | Once-rounded result | Distance from sequential binary32 |
|---|---:|---:|---:|---:|
| First query projection at position 7 | 128 | 62,226 | 1.44782317 | 0 |
| Start query against start key | 32 | 15,724 | 30.87670517 | 1 adjacent encoding |
| Last query against start key | 32 | 15,790 | 23.67737007 | 0 |

[Recorded results](result.json) include operand hashes, exact integers and the two binary32 encodings. The prompt is **The little bird flew over the**. [Rust](head.rs) uses its known token IDs, adds position embeddings, applies layer normalization and computes head zero's query and key vectors. Puffin uses no projection bias. The projection check sums pairs of one learned row and one normalized input. Both attention checks use Rust-rounded Q and K inputs. They omit scaling by the square root of the head width, masking and softmax.

## One complete attention row

For the same eight tokens, [row.ps1](row.ps1) forms four distributions over the eight keys at position 7 of block one. The Rust projection code provides the binary32 query and key operands. Emperor Mathematics accumulates each unscaled score exactly and rounds it once. The host checks all 32 results with independent big integers and performs the irrational scale and stable softmax in binary64. No future key is present. See the [score codes, operand hashes and probabilities](row.json).

| Binary32 operation order | Codes different from exact accumulation rounded once | Within-head reversals out of 112 |
|---|---:|---:|
| Sequential products and additions | 18/32 | 0 |
| Adjacent pairs reduced in a balanced tree | 16/32 | 0 |
| Sequential fused multiply-add | 21/32 | 0 |

No ties changed. The maximum absolute probability difference against the network map on the same prefix was 2.20 × 10⁻⁷ or less. The reader computes its own projections as well. The difference cannot be attributed solely to dot products. In a separate synthetic control, one key gives products 16777216, 1, −16777216 and zeros. The other gives 0.5 and zeros. Sequential rounding reverses that comparison.

Only the unscaled product for **supplied binary32 vectors** has the exact accumulation contract. Tokenization, projection, scaling, softmax and the rest of the transformer are outside it. One row says little about typical ranking stability. The verifier still launches separate processes. This is a dependency experiment, with no claim that it accelerates training.

## Run the native check

Use PowerShell 7.2 or later, a trusted Rust compiler with its normal standard library and linker, and [Emperor for Windows x64](https://github.com/KirtusJ/emperor-lang/tree/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82) at the linked commit. Build its runner with `cmd/build.cmd`. From this directory, supply the actual checkout path and a new output directory.

~~~powershell
rustc --edition=2021 -O head.rs -o head.exe
if ($LASTEXITCODE) { throw "compiler" }
./check.ps1 -Emperor C:/src/emperor-lang -Head ./head.exe -Work ./attention-run
./row.ps1 -Emperor C:/src/emperor-lang -Head ./head.exe -Work ./row-run
~~~

The recorded Windows run used rustc 1.100.1 with rust-lld, the Windows SDK and a local CRT startup shim because the standard MSVC linker was unavailable. The portable rustc command above requires a configured toolchain. The checker verifies weight and script hashes. Its .NET BigInteger reference reconstructs every input as an integer in units of 2⁻¹⁴⁹. [dot32.emp](https://github.com/KirtusJ/emperor-lang/blob/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82/mathematics/README.md) outputs the exact signed sum in units of 2⁻²⁹⁸. The checker compares that value, padding, count and the [rounded code](https://github.com/KirtusJ/emperor-lang/blob/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82/mathematics/round32.md) against the two adjacent midpoints with ties to even. The script's rounding check is restricted to these nonzero finite fixtures. See [binary32 representation](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html) and [Berkeley's exact accumulation work](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2018/EECS-2018-51.html).

For each product the checker increases the unsigned encoding of each factor at indices 0, 7 and 31 separately. The exact change must equal the signed operand increment times the unchanged partner. All 18 checks passed. This tests the derivative of the underlying bilinear map on represented inputs. It does not differentiate a rounding operation or validate end-to-end gradients. Exact step credit succeeded. One step less and a final NaN each suppressed the result. These are CPU host checks. No new guest execution is claimed.

For an optional comparison with the current NumPy implementation, run `python compare.py ./attention-run ./row-run`. The largest absolute difference between exported operands and vectorized operands was 1.44×10⁻⁶ or less. Exact accumulation cannot correct discrepancies introduced before accumulation, and process-per-product execution would be impractical in the training loop. Retain this path for auditing. No speed advantage is claimed.
