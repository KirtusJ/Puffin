"""Frozen count model with positive, exactly normalized integer predictions."""
from bisect import bisect_left
from collections import Counter
import hashlib
import os
from tempfile import NamedTemporaryFile
import json
from math import log2
from pathlib import Path
import random
import struct
import zlib

from data import ROOT, WORD, grams, sentences, training

MASS = 1 << 24
END, UNK, START = 0, 1, -1
DEFAULT = ROOT / "out/story.rbw"
DEPTH = 4


def atomic_write(path, data):
    """Publish one complete model file. Its companion verifies the pairing digest."""
    tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp=Path(f.name)
            f.write(data)
        os.replace(tmp,path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def decompress(data, limit):
    try:
        z=zlib.decompressobj()
        buf=z.decompress(data,limit)
    except zlib.error as e:
        raise ValueError("compressed payload") from e
    if not z.eof or z.unused_data:
        raise ValueError("compressed size or trailing bytes")
    return buf


def table(data):
    def distinct(items):
        d=dict(items)
        if len(d)!=len(items):
            raise ValueError("duplicate key")
        return d
    try:
        return json.loads(data.decode("utf-8"),object_pairs_hook=distinct)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as e:
        raise ValueError("invalid table") from e


def span(ws):
    return hashlib.blake2b(" ".join(ws).encode("ascii"), digest_size=8).digest()


class Row:
    __slots__ = ("ids", "sums")

    def __init__(self, pairs):
        self.ids, self.sums = [], [0]
        for token, n in pairs:
            self.ids.append(token)
            self.sums.append(self.sums[-1] + n)

    def share(self, budget, token):
        i = bisect_left(self.ids, token)
        if i == len(self.ids) or self.ids[i] != token:
            return 0
        s = self.sums
        return budget*s[i+1]//s[-1] - budget*s[i]//s[-1]

    def add(self, budget, dst):
        last = 0
        for i, token in enumerate(self.ids, 1):
            stop = budget*self.sums[i]//self.sums[-1]
            dst[token] += stop-last
            last = stop


class Model:
    def __init__(self, forms):
        self.forms = forms
        self.lookup = {x.lower(): i for i, x in enumerate(forms)}
        self.rows = {}
        self.spans = set()

    def encode(self, words):
        return [self.lookup.get(w.lower(), UNK) for w in words]

    def components(self, history, depth=DEPTH, k=1):
        left = MASS-len(self.forms)
        for n in range(min(depth, len(history)), 0, -1):
            row = self.rows.get(tuple(history[-n:]))
            if row:
                amount = left*row.sums[-1]//(row.sums[-1]+k*len(row.ids))
                yield row, amount
                left -= amount
        yield self.rows[()], left

    def weights(self, history, depth=DEPTH, k=1):
        counts = [1]*len(self.forms)
        for row, budget in self.components(history, depth, k):
            row.add(budget, counts)
        return counts

    def mass(self, h, target, depth=DEPTH, k=1):
        return 1+sum(row.share(b, target) for row, b in self.components(h, depth, k))

    def score(self, doc, depth=DEPTH, k=1):
        bits = tokens = unknown = 0
        for sentence in sentences(doc):
            hist = (START,)
            for token in self.encode(sentence)+[END]:
                bits += 24-log2(self.mass(hist, token, depth, k))
                unknown += token == UNK
                tokens += 1
                hist = (*hist[-3:], token)
        return bits, tokens, unknown

    def save(self, file):
        # Fixed-endian rows in a deterministic order. No executable deserialization.
        vocab = json.dumps(self.forms, ensure_ascii=True, separators=(",", ":")).encode()
        buf = bytearray(struct.pack("<III", len(vocab), len(self.rows), len(self.spans)))
        buf.extend(vocab)
        for h, row in sorted(self.rows.items()):
            buf.extend(struct.pack("<BH", len(h), len(row.ids)))
            for key in h:
                buf.extend(struct.pack("<h", key))
            for i, value in enumerate(row.ids):
                buf.extend(struct.pack("<HI", value, row.sums[i+1]-row.sums[i]))
        buf.extend(b"".join(sorted(self.spans)))
        file.parent.mkdir(exist_ok=True, parents=True)
        atomic_write(file,b"RBW2"+hashlib.sha256(buf).digest()+zlib.compress(buf, 6))

    @classmethod
    def load(cls, file):
        with file.open("rb") as source:
            data = source.read(32*1024*1024+1)
        if len(data) > 32*1024*1024 or data[:4] != b"RBW2":
            raise ValueError("model header or size")
        buf = decompress(data[36:], 48*1024*1024)
        if hashlib.sha256(buf).digest() != data[4:36]:
            raise ValueError("model integrity")
        pos = 0

        def read(fmt):
            nonlocal pos
            if pos+struct.calcsize(fmt)>len(buf):
                raise ValueError("truncated table")
            vals = struct.unpack_from(fmt, buf, pos)
            pos += struct.calcsize(fmt)
            return vals

        size, rows, spans = read("<III")
        if not (size <= 200000 and 0 < rows <= 400000 and spans <= 1000000):
            raise ValueError("table bounds")
        if pos+size>len(buf):
            raise ValueError("truncated vocabulary")
        forms = table(buf[pos:pos+size])
        pos += size
        if (not isinstance(forms, list) or not 3 <= len(forms) <= 12002
                or forms[:2] != ["<end>", "<unk>"]
                or any(not isinstance(w, str) or not WORD.fullmatch(w) for w in forms[2:])
                or len({w.lower() for w in forms}) != len(forms)):
            raise ValueError("vocabulary")
        model = cls(forms)
        edges = 0
        for _ in range(rows):
            length, count = read("<BH")
            edges += count
            if length > DEPTH or not 1 <= count <= len(forms) or edges > 2000000:
                raise ValueError("row size")
            key = read("<"+"h"*length)
            if key in model.rows or any(t < -1 or t >= len(forms) or t == END for t in key):
                raise ValueError("context")
            pairs = [read("<HI") for _ in range(count)]
            if any(n == 0 or t >= len(forms) or (i and t <= pairs[i-1][0])
                   for i, (t,n) in enumerate(pairs)):
                raise ValueError("successor")
            if sum(c for _,c in pairs) >= (1<<40):
                raise ValueError("native share product exceeds domain")
            model.rows[key] = Row(pairs)
        if () not in model.rows or len(buf)-pos != 8*spans:
            raise ValueError("incomplete model")
        model.spans = {buf[i:i+8] for i in range(pos,len(buf),8)}
        if len(model.spans) != spans:
            raise ValueError("duplicate span")
        return model


def fit(docs, shuffled=False, index=True):
    freq, upper, inner = Counter(), Counter(), Counter()
    for doc in docs:
        for words in sentences(doc):
            freq.update(w.lower() for w in words)
            for w in words[1:]:
                inner[w.lower()] += 1
                upper[w.lower()] += w[0].isupper()
    vocab = [s for s,n in sorted(freq.items(), key=lambda p: (-p[1],p[0])) if n >= 3][:12000]
    model = Model(["<end>", "<unk>"]+[s.capitalize() if upper[s]*2 > inner[s] else s for s in vocab])
    rng = random.Random(1427)
    seq = []
    for doc in docs:
        for words in sentences(doc):
            ids = model.encode(words)
            if shuffled:
                rng.shuffle(ids)
            seq.append([START]+ids+[END])
    for n in range(DEPTH+1):
        counts = {}
        for sentence in seq:
            for i in range(max(1,n), len(sentence)):
                key = tuple(sentence[i-n:i])
                d = counts.setdefault(key, {})
                t = sentence[i]
                d[t] = d.get(t,0)+1
        for h, row in counts.items():
            if n <= 1 or sum(row.values()) >= 2:
                model.rows[h] = Row(sorted(row.items()))
        del counts
    if index:
        for doc in docs:
            model.spans.update(span(["<sentence>"]+ws) for ws in sentences(doc.lower()))
            model.spans.update(span(ws) for ws in grams(WORD.findall(doc.lower()), 8))
    return model


if __name__ == "__main__":
    train, dev = training()
    m = fit(train)
    m.save(DEFAULT)
    print(len(train), "stories,", len(m.forms), "tokens,", len(m.rows), "rows,",
          DEFAULT.stat().st_size, "bytes,", hashlib.sha256(DEFAULT.read_bytes()).hexdigest())
    del m
    m = Model.load(DEFAULT)
    for order,k in [(0,1),(1,1)] + [(d,k) for d in (2,3,4) for k in (1,2,3,4,6,8)]:
        scores = [m.score(s, order, k) for s in dev]
        print("dev", order, k, sum(r[0] for r in scores)/sum(r[1] for r in scores))
