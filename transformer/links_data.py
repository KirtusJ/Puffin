"""Selection of unedited name completions. Only IDs of source records leave the data directory."""
import json
from hashlib import sha256
from random import Random
import re

from inference import HERE, verified
from prepare import normalize, OUT
from sources import read, SOURCES
from tokens import BOS
from windows import save

DEST=OUT/"links"
NAMES="Tim Lily Tom Sue Max Ben Sam Mia Bob Lucy Anna Amy Sara Sally Jack".split()
WORD=re.compile(rb"\b(?:" + b"|".join(n.encode() for n in NAMES) + rb")\b")


def select(codec,doc):
    found=list(WORD.finditer(doc))
    names=sorted({m[0] for m in found})
    if len(names)!=2 or len(found)<3:
        return
    # Use a genuine space-prefixed occurrence. Require the entire prefix to be visible.
    for m in reversed(found[2:]):
        j=m.start()-1
        if j<0 or doc[j:j+1]!=b" " or j>950:
            continue
        prefix=doc[:j]
        if set(WORD.findall(prefix))!=set(names):
            continue
        x=[BOS,*codec.encode(prefix)]
        if not 24<=len(x)<=152:
            continue
        a,b=(codec.encode(b" "+w) for w in names)
        if len(a)!=1 or len(b)!=1 or min(x.count(a[0]),x.count(b[0]))<1:
            continue
        i=int(m[0]==names[1])
        y=(a[0],b[0])[i]
        if codec.encode(doc[:m.end()])!=x[1:]+[y]:
            continue
        # The exchanged input must still have the same tokens except for the two names.
        swapped=WORD.sub(lambda q:names[int(q[0]==names[0])],prefix)
        z=[BOS,*codec.encode(swapped)]
        if z!=[{a[0]:b[0],b[0]:a[0]}.get(t,t) for t in x]:
            continue
        # Also reject candidates with a matching token at the start of a longer word.
        if any(x.count(t[0])!=len([w for w in WORD.findall(prefix) if w==name])
               for name,t in zip(names,(a,b))):
            continue
        return dict(ids=x,candidates=[a[0],b[0]],target=i,distance=x[::-1].index(y)+1)


def prepare():
    DEST.mkdir(exist_ok=True,parents=True)
    codec=verified(HERE/"checkpoints/span").codec
    seen={normalize(raw)[1] for k in SOURCES if not k.startswith("links") for raw in read(k)}
    splits={}
    for k,n in (("fit",512),("test",768)):
        pool=[]
        for raw in read("links_"+k):
            doc,h=normalize(raw)
            if doc and h not in seen:
                seen.add(h)
                pool.append(doc)
        Random(8327 if k=="fit" else 8721).shuffle(pool)
        rows=[]
        plain=[]
        used=set()
        for doc in pool:
            prefix=select(codec,doc) if len(rows)<n else None
            if prefix:
                digest=sha256(doc).hexdigest()
                rows.append(dict(doc=digest,**prefix))
                used.add(digest)
            elif k=="test" and len(rows)==n and len(plain)<512:
                ids=codec.encode(doc)
                if len(ids)>=256:
                    plain.append(dict(doc=sha256(doc).hexdigest(),ids=[BOS]+ids[:256]))
            if len(rows)==n and (k=="fit" or len(plain)==512):
                break
        print(k,len(pool),len(rows),len(plain),flush=True)
        if len(rows)!=n or (k=="test" and len(plain)!=512):
            raise ValueError("insufficient cases")
        if any(p["doc"] in used for p in plain):
            raise ValueError("overlap")
        for part,records in ((k,rows),("plain",plain)):
            if not records:
                continue
            path=DEST/(part+".json")
            save(path,records)
            splits[part]=dict(rows=len(records),eligible_docs=len(pool),
              sha256=sha256(path.read_bytes()).hexdigest(),
              ids=[r["doc"] for r in records])
    save(DEST/"splits.json",splits)


def load(part):
    raw=(DEST/(part+".json")).read_bytes()
    meta=json.loads((DEST/"splits.json").read_bytes())[part]
    if sha256(raw).hexdigest()!=meta["sha256"]:
        raise ValueError("split digest")
    return json.loads(raw)


if __name__=="__main__":
    prepare()
