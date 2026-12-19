# RoBird

A language modelling laboratory for [Emperor](https://github.com/KirtusJ/emperor-lang). The byte predictor learns online, compresses data losslessly and transfers a small learned prior between documents. A separate [English experiment](english/PROTOCOL.md) studies the quality of short continuations.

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

For the optional offline PCP-OS transfer check, set `EMPEROR_SRC` to a trusted checkout of that Emperor revision, run its `python tools/build.py` as well as the local build, then run `python -O lm/pcpos/check.py WORK out/twin` here. Supply your own PCP-OS lab directory containing the expected VM and QEMU. The test compares flat engines and uses the external guest boot utilities.

Experimental software. Use trusted models and programs and retain the source data. Read the measurement boundaries before relying on a result.

Copyright © 2026 Kirtus Justus. AI-assisted design, implementation and review by Codex, Claude, Gemini and OpenAI models.
