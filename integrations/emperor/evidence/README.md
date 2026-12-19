# Signed evidence for an ordered pair

Two [Emperor programs](../README.md) inspect a file of explicit assertions. The return value encodes whether each sign occurs for the requested pair. The state supplies the first witness on each side. An absent sign says nothing about the truth of the claim.

From this directory, with the Windows x64 adapter built from [Emperor 85bebce](https://github.com/KirtusJ/emperor-lang/blob/85bebcecb95078b36aed1a65008fecc0f4763e19/cmd/empfold.md), run

~~~powershell
& $run update.emp finish.emp both.bin 4 116
~~~

Require exit 0, phase 6 and status 0. This [example](both.bin) returns 3 and state `05090000010000000300000004000000`. The query is (5,9). Record 1 asserts the pair. Record 2 denies (9,5), which has the other order. Record 3 denies (5,9).

| File record | Byte 0 | Byte 1 | Byte 2 | Byte 3 |
| --- | --- | --- | --- | --- |
| Query at index 0 | First ID, 0–63 | Second ID, 0–63 | 0 | 0 |
| Each later record | First ID, 0–63 | Second ID, 0–63 | 1 for support or 2 for opposition | 0 |

At least one assertion is required. The update program rejects malformed fields even in unrelated assertions. Every batch carries at most 58 complete records. The four little-endian u32 fields in the state hold the packed query, first supporting index, first opposing index and number of records including the query. Index 0 denotes a missing witness. The finish result is 0 for neither, 1 for support alone, 2 for opposition alone or 3 for both. Permutations preserve this result. They may change the indices.

## Step accounting

For a successful file with *m* records, *b* = ⌈*m*/58⌉ batches and *h* matching assertions, the predicted charge is **16m + 34b + 12 + 3h**. The first update spends 45 fixed steps and subsequent updates spend 34. Each assertion costs 16 plus three if its key matches, even when it repeats. The two sign branches cannot both fire on a valid assertion. The finish costs 17. Thus 19m + 34b + 9 steps suffice. This derivation assumes the pinned adapter and its batch packing. It does not bound host I/O time or prove the runtime correct.

The [annotated byte listing](images.hex) reproduces [update.emp](update.emp) and [finish.emp](finish.emp). The optional [host checker](check.py) compares the bytes and runs 308 native invocations. It checks order, repeated witnesses, exact and depleted budgets, incomplete files, invalid register fields and batch boundaries. The 116-step example with 115 steps traps at finish and publishes neither state nor value. Run `python -O check.py $run` to replay.

The [learning experiment](../../../transformer/WITNESS.md) uses an independent reader of structured keys. Neither text parsing nor model inference is part of these two scripts.
