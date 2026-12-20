"""Document-disjoint language-model and reciprocal continuation tasks."""
import json
import re
from random import Random
from hashlib import sha256
from urllib.request import Request,urlopen

import numpy as np

from inference import verified,HERE
from links_data import WORD
from long_data import fetch,SPAN
from prepare import normalize,OUT
from sources import DATA,URL,SOURCES,read
from tokens import BOS,EOS,PAD
from windows import save

BASE=OUT/"pair"
RANGES={192:"40ef9cefb8314d2e1cce40c7134241650fc8e0bc2cb3614110c0b57b62874956",
        208:"571ccb11ad78b1ebc7bbf519edf733d45b078842d6bcef23910a4017ef939cd6"}
SPLIT=re.compile(rb'[.?!]"?(?= )')
WORDS=re.compile(rb"[a-z]{4,}")
GAP=64
LEN=48


def source(start):
    path=DATA/f"t{start}-{start+16}.txt"
    if not path.exists():
        lo=start*1000000
        span=f"bytes={lo}-{lo+15999999}"
        req=Request(URL+"train.txt",headers={"Range":span})
        with urlopen(req,timeout=90) as stream:
            if stream.status!=206 or not stream.headers.get("Content-Range","").startswith(span.replace("="," ")+"/"):
                raise ValueError("range mismatch")
            raw=stream.read(16000001)
    else:
        raw=path.read_bytes()
    if sha256(raw).hexdigest()!=RANGES[start]:
        raise ValueError("wrong slice")
    if not path.exists():
        path.write_bytes(raw)
    return raw.split(b"<|endoftext|>")[1:-1]


def candidate(codec,doc):
    # Cut after the first eligible sentence. The cut itself cannot identify the source.
    for m in SPLIT.finditer(doc):
        if m.end()<40:
            continue
        left=doc[:m.end()]
        names=set(WORD.findall(left))
        if len(names)!=1:
            if names:
                break
            continue
        pref=codec.encode(left)
        if len(pref)>72:
            break
        if len(pref)<24:
            continue
        x=codec.encode(doc)
        if x[:len(pref)]!=pref or len(x)<len(pref)+GAP+LEN:
            break
        tail=codec.decode(x[len(pref)+GAP:len(pref)+GAP+LEN])
        return (next(iter(names)),len(pref)),(doc,x,set(WORDS.findall(left.lower())),set(WORDS.findall(tail.lower())))


def match(codec,docs):
    pool={}
    for doc in docs:
        r=candidate(codec,doc)
        if r:
            key,v=r
            pool.setdefault(key,[]).append(v)
    pairs=[]
    for (_,length),group in sorted(pool.items()):
        while len(group)>1:
            a=group.pop()
            # Prefer donors with identical overlap counts in both directions.
            def cost(b):
                return sum(abs(len(x[2]&x[3])-len(y[2]&x[3])) for x,y in ((a,b),(b,a)))
            j=min(range(len(group)),key=lambda i:cost(group[i]))
            b=group.pop(j)
            if a[1][:length]!=b[1][:length]:
                pairs.append((length,a,b,cost(b)))
    return pairs


def key(doc):
    return sha256(doc).hexdigest()


def row(x):
    return ([BOS]+x+[EOS]+[PAD]*257)[:257]


def main():
    BASE.mkdir(exist_ok=True,parents=True)
    seen={normalize(raw)[1] for k in SOURCES for raw in read(k)}
    seen.update(normalize(raw)[1] for raw in fetch("stories").split(b"<|endoftext|>")[1:-1])
    codec=verified(SPAN).codec
    meta=dict(pins=RANGES)
    for start,label,n in ((192,"train",768),(208,"test",256)):
        pool=[]
        rng=Random(2701+start)
        for raw in source(start):
            doc,h=normalize(raw)
            if doc and h not in seen:
                pool.append(doc)
                seen.add(h)
        rng.shuffle(pool)
        if label=="test":
            plain=[d for d in pool if len(codec.encode(d))>=128][:512]
            plain_set=set(plain)
            pool=[d for d in pool if d not in plain_set]
            meta["plain"]=[key(d) for d in plain]
            np.save(BASE/"plain.npy",np.array([row(codec.encode(d)) for d in plain],dtype="<u2"))
        pairs=match(codec,pool)
        rng.shuffle(pairs)
        print(label,"available",len(pairs),"lexical ties",sum(t[3]==0 for t in pairs),flush=True)
        if len(pairs)<n:
            raise ValueError("insufficient pairs",label)
        pairs=pairs[:n]
        meta[label]=[[s,key(a[0]),key(b[0]),c] for s,a,b,c in pairs]
        np.save(BASE/(label+".npy"),np.array([[row(a[1]),row(b[1])] for _,a,b,_ in pairs],dtype="<u2"))
    meta["arrays"]={k:sha256((BASE/(k+".npy")).read_bytes()).hexdigest() for k in ("plain","train","test")}
    save(BASE/"cohort.json",meta)


def material(k):
    meta=json.loads((BASE/"cohort.json").read_bytes())
    path=BASE/(k+".npy")
    if sha256(path.read_bytes()).hexdigest()!=meta["arrays"][k]:
        raise ValueError("array mismatch")
    arr=np.load(path,allow_pickle=False).astype(np.int64)
    if k=="plain":
        return arr
    return arr,np.array([r[0]+1 for r in meta[k]])


if __name__=="__main__":
    main()
