"""Pinned corpus construction. No source prose is stored in the code tree."""
from hashlib import sha256
import json
from random import Random
import re
from urllib.request import Request,urlopen

import numpy as np
from inference import HERE,verified
from prepare import OUT,normalize
from sources import DATA,URL,read,SOURCES
from tokens import BOS,EOS,PAD
from windows import save

DEST=OUT/"long"
SPAN=HERE/"checkpoints/span"
SOURCE={
    "12030":"88ed504c584362eea18834cca08daab9d570916a5387055eb1462966d9d32fc3",
    "575":"4434aa015d325e65816eb0e694e7c573fa4b71523530e45adfeb23e7fcf63bf1",
    "stories":"6f01c0a1d5106eaa84e76c68946bee94e1e2a5552964c25c08bee163594cb8d3",
}


def fetch(k):
    f=DATA/("wave-"+k+".txt")
    if f.exists():
        raw=f.read_bytes()
    else:
        req=(Request(URL+"train.txt",headers={"Range":"bytes=176000000-191999999"})
             if k=="stories" else f"https://www.gutenberg.org/cache/epub/{k}/pg{k}.txt")
        with urlopen(req,timeout=60) as stream:
            raw=stream.read(16000001)
    if sha256(raw).hexdigest()!=SOURCE[k]:
        raise ValueError("source changed",k)
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(raw)
    return raw


def essays():
    spec=fetch("12030").decode("utf-8-sig").replace("\r","")
    for i,s in enumerate(re.split(r"(?m)^[ *]{12,}\* *$",spec)):
        header,_,body=s.strip().partition("\n")
        m=re.match(r"No\.? +(\d+)\b.*day",header)
        if not m:
            continue
        body=body.split("[Footnote")[0]
        paras=paragraphs(body)
        if len(paras)>=4:
            yield ("fit" if i<500 else "spectator"),"S"+str(i),paras
    bacon=fetch("575").decode("utf-8-sig").replace("\r","").split("A Glossary Of Archaic Words")[0]
    for i,body in enumerate(re.split(r"(?m)^Of [A-Z].{0,66}$",bacon)[1:],1):
        if i<58:
            yield "bacon","B"+str(i),paragraphs(body)


def paragraphs(body):
    paras=[]
    for p in re.split(r"\n\s*\n",body):
        p=re.sub(r"\[\d+\]|_","",p)
        p=" ".join(p.split())
        if len(p)>=30:
            paras.append(p.encode())
    return paras


def stories():
    seen={normalize(r)[1] for k in SOURCES for r in read(k)}
    raw=fetch("stories").split(b"<|endoftext|>")[1:-1]
    Random(529).shuffle(raw)
    for row in raw:
        doc,h=normalize(row)
        if doc and h not in seen:
            seen.add(h)
            yield doc


def docs():
    return json.loads((DEST/"docs.json").read_bytes())


def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    codec=verified(SPAN).codec
    rows=[]
    material={k:[] for k in ("fit","spectator","bacon","stories")}
    seen=set()
    for part,key,pp in essays():
        doc=b"\n\n".join(pp)
        h=sha256(doc).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        x=codec.encode(doc)
        if len(x)<129:
            continue
        if part=="fit":
            for j in range(0,len(x)-1024,1025):
                rows.append((key,j,x[j:j+1025]))
        material[part].append(dict(key=key,sha256=h,ids=x))
    rng=Random(642)
    rng.shuffle(rows)
    if len(rows)<512:
        raise ValueError("not enough essay windows",len(rows))
    rows=rows[:min(768,len(rows)//2*2)]
    stories_used=[]
    short=[]
    for d in stories():
        ids=codec.encode(d)
        if len(ids)<128:
            continue
        h=sha256(d).hexdigest()
        if len(material["stories"])<256:
            material["stories"].append(dict(key=h[:12],sha256=h,ids=ids))
        else:
            stories_used.append(h)
            short.append(([BOS]+ids+[EOS]+[PAD]*257)[:257])
            if len(short)==len(rows):
                break
    x=np.array([r[2] for r in rows],dtype="<u2")
    y=np.array(short,dtype="<u2")
    if len(x)!=len(y):
        raise ValueError("short rehearsal")
    np.save(DEST/"essay.npy",x,allow_pickle=False)
    np.save(DEST/"story.npy",y,allow_pickle=False)
    save(DEST/"sources.json",dict(pins=SOURCE,docs={k:[[r["key"],r["sha256"],len(r["ids"])] for r in v]
            for k,v in material.items()},essay_starts=[r[:2] for r in rows],story_fit=stories_used,
            essay=sha256(x.tobytes()).hexdigest(),story=sha256(y.tobytes()).hexdigest()))
    (DEST/"docs.json").write_text(json.dumps({k:v for k,v in material.items() if k!="fit"}))
    print("fit windows",len(x),"documents, >=1024",{
        k:(len(v),sum(len(r["ids"])>=1024 for r in v)) for k,v in material.items()})


if __name__=="__main__":
    prepare()
