"""Prepare matched, single-document context windows for Puffin."""
from hashlib import sha256
import json
from random import Random

import numpy as np

from inference import HERE, verified
from prepare import OUT, normalize
from sources import read
from tokens import BOS, EOS, PAD

BASE = HERE / "experimental/openings"
RUN = OUT / "span"
N = 28672
BATCH = 8


def additional(more=False):
    seen = {normalize(r)[1] for r in read("train")}
    if more:
        seen.update(normalize(r)[1] for r in read("additional"))
    docs = []
    for r in read("more" if more else "additional"):
        d, h = normalize(r)
        if d and h not in seen:
            docs.append(d)
            seen.add(h)
    Random(14023).shuffle(docs)
    return docs, seen


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8", newline="\n")


def reshape(a, size):
    if size == 256:
        return a
    if size != 128:
        raise ValueError("unsupported context")
    # The boundary token serves as the first input in the second half.
    # It is never predicted twice and we add no artificial sentinels.
    return np.stack((a[:, :129], a[:, 128:]), axis=1).reshape(-1,129)


def make(folder=RUN, *, more=False):
    folder.mkdir(parents=True, exist_ok=True)
    codec = verified(BASE).codec
    docs, _ = additional(more)
    if len(docs) < N:
        raise ValueError("insufficient documents")
    rng = Random(504)
    rows = []
    for doc in docs[:N]:
        ids = [BOS, *codec.encode(doc), EOS]
        extra = max(0, len(ids)-257)
        # Half of long documents show a uniformly sampled offset.
        start = rng.choice((0, extra, rng.randrange(extra+1), rng.randrange(extra+1)))
        rows.append(ids[start:start+257])
    # Bucket within shuffled pools. Randomize the order of whole batches afterwards.
    batches = []
    for i in range(0, N, 512):
        pool = sorted(rows[i:i+512], key=len)
        batches.extend(pool[j:j+BATCH] for j in range(0, len(pool), BATCH))
    rng.shuffle(batches)
    a = np.full((N,257), PAD, dtype="<u2")
    for i, row in enumerate(row for batch in batches for row in batch):
        a[i, :len(row)] = row
    short = reshape(a,128)
    if not np.array_equal(short[:,1:].reshape(N,256), a[:,1:]):
        raise ValueError("target mismatch")
    np.save(folder/"windows.npy", a, allow_pickle=False)
    report = dict(eligible=len(docs), windows=N, targets=int((a[:,1:]!=PAD).sum()),
                  bos=int((a[:,0]==BOS).sum()), eos=int((a[:,1:]==EOS).sum()),
                  whole=int(((a[:,0]==BOS)&(a[:,1:]==EOS).any(axis=1)).sum()),
                  sha256=sha256(a.tobytes()).hexdigest(),
                  target_sha256=sha256(a[:,1:].tobytes()).hexdigest())
    print(report)
    save(folder/"windows.json", report)


if __name__ == "__main__":
    make()
