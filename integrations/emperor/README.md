# Emperor scripts for Puffin

A separate [attention calculation](attention/) reads the Span weights in Rust and replays a full four-head attention row using Emperor Mathematics.

The five scoring programs here and two [signed evidence scripts](evidence/) run on [Emperor Core profile 1](https://github.com/KirtusJ/emperor-lang/blob/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82/spec/1.md). They consume files without Python, NumPy, Torch, model weights or a network. They check evaluation records, training-window accounting and signed assertions. Model inference and the production of the input records are separate tasks.

## Run on Windows x64

Use [empfold](https://github.com/KirtusJ/emperor-lang/blob/95998ebebe319fe3e9b9bc39a8351fcd0e34ea82/cmd/empfold.md) from Emperor commit `95998ebebe319fe3e9b9bc39a8351fcd0e34ea82`. Its native build uses LLVM. From the Puffin repository root with an adjacent Emperor checkout, run these commands in PowerShell.

~~~powershell
& ../emperor-lang/cmd/build.cmd
if ($LASTEXITCODE) { throw "build" }
$run = (Resolve-Path ../emperor-lang/out/empfold.exe).Path
Set-Location integrations/emperor
& $run update.emp finish.emp vector.bin 4 184
& $run update.emp group36.emp ../../transformer/evidence/recall/span-owned-near.bin 4 1712
& $run windows.emp targets.emp ../../transformer/evidence/recall/distillation/census.bin 8 27767
~~~

Check each exit status. Only exit zero with phase 6 and status zero publishes a result. The expected scalar strings are `"1"`, `"0"` and `"430866"`. Zero complete reversals in the second job is a valid measurement.

### Ownership

[The scorer](update.emp) reads records of four bytes. Each byte identifies the higher-scoring name, 1 for the first, 2 for the second and 0 for a tie. Values above 2 veto the whole job. Each record gives both assignments for red, then both assignments for blue. [The exporter](../../transformer/ownership.py) swaps the labels for transfer questions and preserves ties. Therefore a complete success is always `01 02 02 01`. Single-owner controls have only two decisions and are excluded.

A batch holds up to 48 records. The state contains six little-endian unsigned 64-bit counters for complete records, hits in each of four positions, and total ties. The last eight bytes contain a zero u32 followed by the u32 record count. [finish.emp](finish.emp) requires at least one record. Its scalar counts complete successes. The exact credit for N valid nonempty records is `41 ceil(N/48) + 45 N + 8`.

[group36.emp](group36.emp) requires 36 records, zero reserved bits, and position counts between complete successes and 36. At most 144 positions can be correct or tied. At most three per incomplete record can be correct. Its final call costs 51 steps. Both finalizers trust batching and initialization. Neither detects renamed stimuli or a permutation of whole rows.

### Distillation

[windows.emp](windows.emp) reads a little-endian u32 ordinal, u16 start offset in token IDs and u16 target count. The ordinal must start at zero and increment by one. Each count is in 1 through 256. Offset is metadata, checked against the manifest outside the engine. The 16-byte state holds a u64 sum, zero u32 and u32 record count. Up to 29 records fit. [targets.emp](targets.emp) requires exactly 2,048 records and returns the sum. The valid job costs `71 × 16 + 2048 × 13 + 7 = 27767` steps. Two compensating edits survive. Compare the full [manifest](../../transformer/evidence/recall/distillation/manifest.json) and ordered stream digests for stronger evidence.

## Reproduction and adverse checks

The binary images are the programs. [images.ps1](images.ps1) is an optional cell listing that checks their exact bytes or emits copies to a new directory. In PowerShell 7, from this directory, run these checks with the same `$run`.

~~~powershell
./images.ps1
./check.ps1 -Runner $run -Exhaustive
./census.ps1 -Runner $run
~~~

[Decision checks](check.ps1) include every valid record in isolation, all 253 invalid values at every position in a second batch, exact batch boundaries, ties, short credit, malformed tails, large repeated calls and the 30 exported groups. A regression fixture has one complete record among three. Its state can be right while the returned scalar is wrong, so the tests verify both. [Census checks](census.ps1) include incomplete records, an extra record, bad ordinals, out-of-range labels and compensating edits.
