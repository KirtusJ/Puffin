"""Compare the frozen and opening-aligned decoders on disjoint fresh documents."""
from hashlib import sha256
import json
import math
import random
import urllib.request

import numpy as np
from prepare import ROOT,documents,normalize,read,CTX,OUT
from openings import HERE,ALT,verified
from sources import URL
from legacy_rubric import RUBRIC
from tokens import BOS
from verify import nll


def fresh():
    _,_,seen=documents()
    second=(ROOT/"data/next2.txt").read_bytes()
    if sha256(second).hexdigest()!="23c63b8f090160de0f51b66223476dc8f96fd086f0808fc4f1b1946afd718b11":
        raise ValueError("old slice")
    seen.update(normalize(raw)[1] for raw in read("valid")+second.split(b"<|endoftext|>")[1:-1])
    path=ROOT/"data/start1.txt"
    if path.exists():
        data=path.read_bytes()
    else:
        req=urllib.request.Request(URL+"valid.txt",headers={"Range":"bytes=7000000-7999999"})
        with urllib.request.urlopen(req,timeout=90) as r:
            data=r.read(1000001)
    if sha256(data).hexdigest()!="c6b62b527c734d073ca8e701433c8aa1a255aa2dcce7cf582454e61b658e1557":
        raise ValueError("new slice")
    if not path.exists():
        path.write_bytes(data)
    out=[]
    for row in data.split(b"<|endoftext|>")[1:-1]:
        doc,h=normalize(row)
        if h not in seen and len(doc.split())>=8:
            out.append(doc)
            seen.add(h)
    random.Random(7812).shuffle(out)
    if len(out)<512:
        raise ValueError("too few documents")
    return out[:512]


def generate(retrained=False):
    docs=fresh()
    ALT.mkdir(parents=True,exist_ok=True)
    models=[verified(HERE),verified(ALT if retrained else HERE/"experimental/openings")]
    if models[0].codec.raw!=models[1].codec.raw:
        raise ValueError("different vocabulary")
    rows=[]
    totals=np.zeros(2)
    nbytes=0
    for i,doc in enumerate(docs):
        y=models[0].codec.encode(doc)[:CTX]
        x=[BOS]+y[:-1]
        nbytes+=len(models[0].codec.decode(y))
        for arm,m in enumerate(models):
            totals[arm]+=nll(m.forward(x),y)
            if i<32:
                prompt=" ".join(doc.decode().split()[:8])
                extra,stop=m.legacy_four(prompt,4811+i)
                rows.append(dict(pair=i,arm=arm,prompt=prompt,extra=extra.decode(errors="replace"),stop=stop))
    random.Random(9901).shuffle(rows)
    for j in range(2):
        prompts=RUBRIC.replace("A continuing","Fits the given opening. A continuing")
        prompts+="The first eight words are supplied. Reject unfinished last sentences. Never infer an ending.\n"
        batch=rows[j*32:(j+1)*32]
        prompts+="\n".join(f"{i:02} "+r["prompt"]+r["extra"] for i,r in enumerate(batch,1))
        (ALT/f"mask{j}.txt").write_text(prompts+"\n",encoding="utf8",newline="\n")
    stats=dict(documents=len(docs),ids=sha256(b"\n".join(docs)).hexdigest(),bytes=nbytes,
               bits_per_byte=(totals/nbytes).tolist())
    print(stats,flush=True)
    (ALT/"paired.json").write_text(json.dumps(dict(**stats,rows=rows),indent=2)+"\n",
                                   encoding="ascii",newline="\n")


def summarize(evidence):
    rows=evidence["rows"]
    passes=[{},{}]
    grammar=[0,0]
    for i,x in enumerate(rows):
        a,b=[evidence["votes"][k][i] for k in "AB"]
        passes[x["arm"]][x["pair"]]=(a==b=="111")
        grammar[x["arm"]]+=int(a[0]==b[0]=="1")
    base,aligned=passes
    wins=sum(aligned[i] and not base[i] for i in range(32))
    losses=sum(base[i] and not aligned[i] for i in range(32))
    n=wins+losses
    p=min(1.,sum(math.comb(n,j) for j in range(min(wins,losses)+1))*2/(2**n))
    return dict(grammar=grammar,joint=[sum(d.values()) for d in passes],wins=wins,
                losses=losses,ties=32-n,p_two_sided=p,adopt=bool(p<.05 and wins>losses and
                grammar[1]>=28 and sum(aligned.values())>=24 and
                evidence["bits_per_byte"][1]-evidence["bits_per_byte"][0]<=.01))


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--retrained",action="store_true",help="use the local fit instead of the archived comparison")
    generate(ap.parse_args().retrained)
