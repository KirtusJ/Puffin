# Confidence calibration and transfer

The [name-choice experiment](LINKS.md) compared teacher-aligned and hard-label training. A separate review of [bd442d2](https://github.com/KirtusJ/Puffin/tree/bd442d2c44c286337f2b121a789d532f2f50c2c2) proposed temperature calibration, transfer tasks, a multiplicity bound and a negative test of the release checker. Here are the independent checks and their limits.

## Confidence and ranking

For conditional binary loss L in bits, the correct logit minus its rival is x = −log(2^L − 1). [Recompute](review03.py) fits a positive inverse temperature s by bisection on the zero of the sum of x/(1+exp(sx)). This minimizes mean binary log loss on the 768 original observations. We then apply the frozen scalar to 384 document-disjoint, balanced cases. See [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) for temperature scaling. This retrospective comparison reuses published evaluation data. It does not calibrate the full vocabulary.

| Hard-label minus aligned loss, bits | Mean | Paired 95% interval |
|---|---:|---:|
| Original balanced result | +0.01644 | [+0.00022, +0.03418] |
| Per-model temperatures | −0.00185 | [−0.00781, +0.00446] |
| One common temperature | −0.00182 | [−0.00843, +0.00529] |
| Both names exchanged, per model | +0.00116 | [−0.00499, +0.00691] |

[Results](evidence/longform/review.json) include all eight temperatures, binary Brier scores and 4,000 paired stratified draws. Refitting temperatures on paired calibration resamples gives [−0.00819, +0.00433]. Only five original choices differ. The raw effect is sensitive to confidence. This does not establish equivalence or identify the mechanism behind the change.

## Roles and prose

On the giving template each ordered pair of 15 names and each of two objects has four prompts, crossing giver identity and the words *gave* and *got*. All eight checkpoints scored zero complete rows and zero rows moving in both correct directions out of 420. None produced the correct name at rank one of the full vocabulary. The answer key passes a constructed perfect-margin control. A single English construction cannot settle the general ability to represent roles. [Indirect object identification](https://arxiv.org/abs/2211.00593) is related, with different prompts and models.

[Replay](role_replay.py) also recomputed all 5,136 prose blocks. Each checkpoint scored 214 contiguous blocks of 256 tokens from each of three books with a fresh start marker. Each new student lost to Mixed on all three. The eight sets of categorical counts match the supplied CSV. A first 0.00001 absolute comparison failed for one interaction. Comparing every numerical row instead gave maximum absolute differences of 0.00001617 bits on name margins, 0.00002116 on interactions and 0.000189 bits per 256-token prose block. These platform differences are recorded in [the row-comparison summary](evidence/longform/roles.json). The original prose is previously examined material with uncertain training overlap.

## Duplicate reports

For the frozen [signed witness](WITNESS.md), the largest match and mismatch entries occur at 11 and 10. Every query has exactly C(12,k) distinct misses at Hamming distance k. The sigmoid increases with its argument, so replacing matching and mismatching entries by the respective maxima bounds their total mass. The all-ones query realizes every maximum simultaneously. [Rational bounds](evidence/longform/review.json) for the binary64 table give total nonmatch mass about 0.08772602. Five copies per key per sign are safe. Six permit eleven single-bit misses repeated six times each plus three copies of the last one-bit miss. All 69 contributions are maximal. Even 68 maximal terms stay below one half. An actual match alone clears the threshold. This concerns the sum-pooling rule in real arithmetic. Unbounded duplicates still require a different rule. The calculation uses a positive Taylor series with a geometric tail and rounds the resulting bounds outward.

## Reproduction and scope

The original checker accepted a negative exchanged-name loss in the balanced set. [Validation](check_links.py) now checks each column, finite range, flag type, exchange identities, ties and conditional versus vocabulary scores before aggregation. [Mutation tests](test_links.py) include each column in both tables. All 9,216 archived observations pass. Plausible fabricated rows can still pass.

~~~sh
python -O -m unittest transformer.test_links transformer.test_long
python -O transformer/check_links.py --draws
python -O transformer/review03.py
python -O transformer/role_replay.py
~~~

For the last command place the following exact UTF-8 source files in `data/`. The script checks each digest. To compare the external review tables, supply the original archive with `--archive PATH`. Only the two data tables are read.

* [Alice](https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/7f18748e114b994d5d9454d5793581bc0b9cf9d7/11.txt) as `wave-alice.txt`
* [The Time Machine](https://raw.githubusercontent.com/GITenberg/The-Time-Machine_35/154a5c628743bd7d35d1af0fc4bcc017f0e111e1/35.txt) as `wave-time.txt`
* [Pride and Prejudice](https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342.txt) as `wave-pride.txt`

The review archive digest was `90ab0ef9785f0cc26ad20efbbe67cf580cdff912afa0e9656ef116caf050adaf`. We did not repeat its hardware speed measurements, its separate eight-fold estimate or the original teacher training.
