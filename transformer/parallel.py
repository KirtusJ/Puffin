"""Cross-language stress test. No fitting, source sentences or machine translation in the outputs."""
from hashlib import sha256
from urllib.request import urlopen

import numpy as np

from context_test import losses, paired
from inference import HERE, verified
from sources import DATA
from tokens import BOS
from windows import RUN, save

# Parallel Universal Dependencies, release 2.15. CC BY-SA 3.0 per source tree.
SLICES = {
    "en": ("English", "63eb7eca373bd45912c01f15f1e445d5cdd41245f20da1669474728e484e096d"),
    "fr": ("French", "d305b524a3f14c5f7e397ab0e2e3dca351acf5bb2f4233d721040cf4b28fc03c"),
    "ar": ("Arabic", "a6d574a46815f6d6e7fa2e92944a2bbde0acaad5013010d92a99f1ef711ce17b"),
    "ja": ("Japanese", "a764cab064e087b7cbb4072a8fcf29a12a8dfc131a85858af67ef62078f3d5c4")
}


def load(key):
    lang, digest = SLICES[key]
    source = f"UniversalDependencies/UD_{lang}-PUD/r2.15/{key}_pud-ud-test.conllu"
    path = DATA/f"pud-215-{key}.conllu"
    with (path.open("rb") if path.exists() else
          urlopen("https://raw.githubusercontent.com/"+source, timeout=60)) as f:
        b = f.read(8_000_000)
    if sha256(b).hexdigest()!=digest:
        raise ValueError("different treebank",key)
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        path.write_bytes(b)
    pairs = {}
    doc = None
    for block in b.strip().split(b"\n\n"):
        def field(prefix):
            x, = [s[len(prefix):] for s in block.splitlines() if s.startswith(prefix)]
            return x
        if b"# newdoc id = " in block:
            doc = field(b"# newdoc id = ")
        i = field(b"# sent_id = ")
        if not doc or not i.startswith(doc):
            raise ValueError("source grouping")
        if i in pairs:
            raise ValueError("duplicate id")
        pairs[i] = doc,field(b"# text = ")
    if len(pairs)!=1000:
        raise ValueError("alignment")
    return pairs


def bits(model, ids):
    # Score the full sentence once. Overflow blocks see 128 preceding inputs.
    parts = [losses(model,[BOS],ids[:256])]
    for i in range(256,len(ids),128):
        parts.append(losses(model,ids[i-128:i],ids[i:i+128]))
    return np.concatenate(parts)


def trial():
    models = {k:verified(HERE/"checkpoints"/k) for k in ("span","duration")}
    if any(m.context!=256 or m.codec.raw!=models["span"].codec.raw for m in models.values()):
        raise ValueError("model mismatch")
    codec = models["span"].codec
    reference = None
    result = {}
    for key in SLICES:
        corpus = load(key)
        if reference is None:
            reference = list(corpus)
        if list(corpus)!=reference:
            raise ValueError("sentence identifiers")
        total = {k:0. for k in models}
        size = chars = tokens = overflow = 0
        groups = {}
        names = ("ascii_byte","other_byte","merged")
        by_kind = {n:{k:0. for k in models} for n in names}
        coverage = {n:0 for n in names}
        for group,b in corpus.values():
            ids = codec.encode(b)
            if not ids or codec.decode(ids)!=b:
                raise ValueError("lossy encoding")
            size += len(b)
            chars += len(b.decode("utf8"))
            tokens += len(ids)
            overflow += len(ids)>256
            part = np.array([0 if t<128 else 1 if t<256 else 2 for t in ids])
            entry = groups.setdefault(group,[0.,0])
            entry[1] += len(b)
            for t,j in zip(ids,part):
                coverage[names[j]] += len(codec.raw[t])
            for k,m in models.items():
                v = bits(m,ids)
                total[k] += float(v.sum())
                entry[0] += float(v.sum())*(1 if k=="duration" else -1)
                for i,n in enumerate(names):
                    by_kind[n][k] += float(v[part==i].sum())
        if len(groups)!=397 or sum(coverage.values())!=size:
            raise ValueError("source totals")
        delta = paired(*zip(*groups.values()))
        result[key] = dict(sentences=len(corpus),bytes=size,codepoints=chars,tokens=tokens,
                           tokens_per_codepoint=tokens/chars,over_256=overflow,
                           byte_coverage=coverage,duration_minus_span=delta,
                           bpb_contribution={n:{k:v/size for k,v in x.items()} for n,x in by_kind.items()},
                           uniform_token_bpb=float(np.log2(1280)*tokens/size),
                           bits_per_token={k:v/tokens for k,v in total.items()},
                           bits_per_byte={k:v/size for k,v in total.items()},
                           bits_per_codepoint={k:v/chars for k,v in total.items()})
        print(key,result[key],flush=True)
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"parallel.json",result)


if __name__=="__main__":
    trial()
