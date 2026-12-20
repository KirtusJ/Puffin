# First-layer attention arithmetic

This experiment reads the frozen Span checkpoint, produces three sets of actual binary32 operand pairs in scalar Rust, and passes each through [Emperor Science](https://github.com/KirtusJ/emperor-lang/tree/85bebcecb95078b36aed1a65008fecc0f4763e19/science). It runs without Python, NumPy or Torch. It covers three unscaled products in the first block. The production model and training paths remain unchanged.

| Input | Pairs | Emperor steps | Once-rounded result | Distance from sequential binary32 |
|---|---:|---:|---:|---:|
| First query projection at position 7 | 128 | 62,226 | 1.44782317 | 0 |
| Start query against start key | 32 | 15,724 | 30.87670517 | 1 adjacent encoding |
| Last query against start key | 32 | 15,790 | 23.67737007 | 0 |

[Recorded results](result.json) include operand hashes, exact integers and the two binary32 encodings. The prompt is **The little bird flew over the**. [Rust](head.rs) uses its known token IDs, adds position embeddings, applies layer normalization and computes head zero's query and key vectors. Puffin uses no projection bias. The projection check sums pairs of one learned row and one normalized input. Both attention checks use Rust-rounded Q and K inputs. They omit scaling by the square root of the head width, masking and softmax.

## Run the native check

Use PowerShell 7.2 or later, a trusted Rust compiler with its normal standard library and linker, and [Emperor for Windows x64](https://github.com/KirtusJ/emperor-lang/tree/85bebcecb95078b36aed1a65008fecc0f4763e19) at the linked commit. Build its runner with `cmd/build.cmd`. From this directory, supply the actual checkout path and a new output directory.

~~~powershell
rustc --edition=2021 -O head.rs -o head.exe
if ($LASTEXITCODE) { throw "compiler" }
./check.ps1 -Emperor C:/src/emperor-lang -Head ./head.exe -Work ./attention-run
~~~

The recorded Windows run used rustc 1.100.1 with rust-lld, the Windows SDK and a local CRT startup shim because the standard MSVC linker was unavailable. The portable rustc command above requires a configured toolchain. The checker verifies weight and script hashes. Its .NET BigInteger reference reconstructs every input as an integer in units of 2⁻¹⁴⁹. [dot32.emp](https://github.com/KirtusJ/emperor-lang/blob/85bebcecb95078b36aed1a65008fecc0f4763e19/science/README.md) outputs the exact signed sum in units of 2⁻²⁹⁸. The checker compares that value, padding, count and the [rounded code](https://github.com/KirtusJ/emperor-lang/blob/85bebcecb95078b36aed1a65008fecc0f4763e19/science/round32.md) against the two adjacent midpoints with ties to even. The script's rounding check is restricted to these nonzero finite fixtures. See [binary32 representation](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html) and [Berkeley's exact accumulation work](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2018/EECS-2018-51.html).

For each product the checker increases the unsigned encoding of each factor at indices 0, 7 and 31 separately. The exact change must equal the signed operand increment times the unchanged partner. All 18 checks passed. This tests the derivative of the underlying bilinear map on represented inputs. It does not differentiate a rounding operation or validate end-to-end gradients. Exact step credit succeeded. One step less and a final NaN each suppressed the result. These are CPU host checks. No new guest execution is claimed.

For an optional comparison with the current NumPy implementation, run `python compare.py ./attention-run`. The largest absolute difference between exported operands and vectorized operands was 1.44×10⁻⁶ or less. Exact accumulation cannot correct discrepancies introduced before accumulation, and process-per-product execution would be impractical in the training loop. Retain this path for auditing. No speed advantage is claimed.
