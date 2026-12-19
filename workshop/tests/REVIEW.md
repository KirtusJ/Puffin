# Statistical model checks

The [sentence](../english/README.md) and [compression](../lm/README.md) baselines answer different questions. The word model uses histories up to four words. The compression model uses bitwise context mixing. Neither produces the neural checkpoint in the [direct text experiment](../../transformer/README.md).

## Sentence ranking

The earlier comparison changed five of sixteen pairs. After dropping the development prefix, both automated reviewers accepted nine of fifteen class-ranked completions and six of fifteen word-ranked completions. The discordant counts were 3 and 0, giving an exact two-sided paired sign probability of 2 × (1/2)³ = 0.25 under symmetric discordance. There is insufficient evidence for a general advantage. The previously published five-word overlap and single-symbol unknown rates remain limitations. The training dictionary cannot charge the spelling cost of an unknown word.

The suffix test assigned the morphological class ed to bed, red, shed, sled, seed and speed. It also classified need as a verb by the distributional rule, and Fred and Ted as names. The suffix no longer suffices as verb evidence. A pronoun context and a length threshold limit its effect. The location and question heuristics remain imperfect. In particular, adding a subject heuristic still let through “Under the bed a small town there lived an idea.” This decoder can generate nonsense. Do not infer robustness from a corrected penalty.

The active decoder checks the seam bigram and rejects punctuation it cannot represent. Both command paths use 64 draws by default. The two original grids explicitly select the archived decoding rules and draw counts for reproducibility. These historical scores do not evaluate the modified rules. [Tests](bounds.py) recheck the 3–0 pairs, malformed tables with valid digests, native multiplication limit and prompt controls.

## Integrity and resource boundaries

The Python loader bounds records before unpacking, checks table shapes, context classes and positive counts, and rejects row totals of 2⁴⁰ or larger. Since the allocation is at most 2²⁴, each product fits an unsigned 64-bit word in that domain. Atomic replacement covers each file individually. A stale companion is rejected by its base digest. The byte host checks word and output spans, consumption, update counts and file extent. The source limit is a workload limit. It does not bound peak process memory. The trusted engine and manifest are still required, and the mailbox must remain exclusive to one call at a time.

The Rust sources [host](../lm/host.rs) and [twin](../lm/twin.rs) and the [selection](../english/rank.emp) and [allocation](../english/share.emp) images are tracked in this repository. Agreement on sampled inputs does not constitute a complete runtime audit. The default native build targets Profile 1. The Profile 0 path still needs the whole mailbox. Its entry clearing and exit clearing cover different regions by design. The unused extended-engine build option has been removed.

The sampling seed intentionally retains historical stream compatibility. Forcing the state odd aliases seeds. A reversible mixer followed by the same forced bit would still alias them. Count trials by distinct streams, and treat this generator only as a reproducibility aid. Prior statistics may reveal source characteristics. A checksum detects some errors and cannot authenticate a donor. With a 46,108-byte prior, dividing by an illustrative 132-byte saving gives 350 blocks rounded up. A median saving alone cannot predict the total.

## Local reproduction

After the [root build](../README.md), run the following. All tests raise on failures under optimized Python.

```sh
python -O tests/bounds.py
python -O english/check.py --emperor
python -O lm/check.py
```
