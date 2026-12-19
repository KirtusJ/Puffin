"""Locked direct language-model test. The input prompts are never used in fitting."""
from collections import Counter
import json
import re
import urllib.request
from hashlib import sha256
from pathlib import Path

import numpy as np
from inference import HERE,verified
from prepare import ROOT,OUT,CTX,documents,normalize,read
from tokens import BOS,EOS,V
from sources import URL
from legacy_rubric import RUBRIC


def fresh_docs(seen):
    cache=ROOT/"data"/"next2.txt"
    if cache.exists():
        data=cache.read_bytes()
    else:
        req=urllib.request.Request(URL+"valid.txt",headers={"Range":"bytes=5000000-6999999"})
        with urllib.request.urlopen(req,timeout=90) as r:
            data=r.read(2000001)
    if sha256(data).hexdigest()!="23c63b8f090160de0f51b66223476dc8f96fd086f0808fc4f1b1946afd718b11":
        raise ValueError("validation interval")
    if not cache.exists():
        cache.write_bytes(data)
    seen.update(normalize(s)[1] for s in read("valid"))
    out=[]
    for s in data.split(b"<|endoftext|>")[1:-1]:
        doc,h=normalize(s)
        if h in seen or len(doc.split())<8:
            continue
        seen.add(h)
        out.append(doc)
        if len(out)==512:
            return out
    raise ValueError("too few documents")


def baselines(train,codec):
    big=np.zeros((V,V))
    for doc in train:
        ids=[BOS,*codec.encode(doc),EOS]
        np.add.at(big,(ids[:-1],ids[1:]),1)
    uni=big.sum(axis=0)+.5
    uni/=uni.sum()
    cond=(big+16*uni)/(big.sum(axis=1,keepdims=True)+16)
    return -np.log2(uni),-np.log2(cond)


def evidence():
    OUT.mkdir(parents=True,exist_ok=True)
    import torch
    from network import fresh
    from verify import nll
    torch.set_num_threads(1)
    random=fresh().eval()
    net=verified(HERE)
    train,_,seen=documents()
    test=fresh_docs(seen)
    enc=net.codec
    uni,cond=baselines(train,enc)
    values=[]
    for doc in test:
        y=enc.encode(doc)[:CTX]
        x=[BOS]+y[:-1]
        with torch.no_grad():
            raw=random(torch.tensor([x]))[0].numpy()
        values.append([len(enc.decode(y)),len(y),uni[y].sum(),cond[x,y].sum(),
                       nll(raw,y),nll(net.forward(x),y)])
    a=np.array(values,dtype=np.float64)
    totals=a.sum(axis=0)
    rng=np.random.default_rng(72251)
    boot=[]
    for i in range(4000):
        b=a[rng.integers(len(a),size=len(a))].sum(axis=0)
        boot.append((b[3]-b[5])/b[0])
    report=dict(documents=len(a),ids=sha256(b"\n".join(test)).hexdigest(),
                bytes=int(totals[0]),tokens=int(totals[1]),
                bits_per_byte=dict(zip(["unigram","bigram","initial","model"],(totals[2:]/totals[0]).tolist())),
                bigram_minus_model_95=np.quantile(boot,[.025,.975]).tolist())
    print(report,flush=True)
    samples=[]
    for i,doc in enumerate(test[:128]):
        prompt=" ".join(doc.decode().split()[:8])
        extra,stop=net.legacy_four(prompt,1001+i)
        more=extra.decode(errors="replace")
        samples.append(dict(index=i,seed=1001+i,prompt=prompt,continuation=more,stop=stop,
                            raw_hex=extra.hex() if "\ufffd" in more else None))
    report.update(stats(samples,train))
    (OUT/"samples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in samples),encoding="ascii",newline="\n")
    (OUT/"generalization.json").write_text(json.dumps(report,indent=2)+"\n",encoding="ascii",newline="\n")
    prompt=RUBRIC.replace("A continuing","Fits the given opening. A continuing")
    prompt+="The first eight words are supplied. Reject unfinished last sentences. Never infer an ending.\n"
    prompt+="\n".join(f"{i:02} "+r["prompt"]+r["continuation"] for i,r in enumerate(samples[:32],1))
    (OUT/"masked.txt").write_text(prompt+"\n",encoding="utf8",newline="\n")
    print(report,flush=True)


def stats(samples,train):
    def spans(s,k):
        words=re.findall("[a-z]+(?:'[a-z]+)*",s.casefold())
        return list(zip(*(words[i:] for i in range(k))))
    r=dict(stops=dict(Counter(row["stop"] for row in samples)),
           unicode_replacements=sum("\ufffd" in row["continuation"] for row in samples))
    for n in (5,8):
        seq=[spans(row["continuation"],n) for row in samples]
        keys=Counter(g for items in seq for g in items)
        r[f"repeated_{n}"]=sum(len(set(items))<len(items) for items in seq)
        hit=set()
        for d in train:
            hit.update(g for g in spans(d.decode(),n) if g in keys)
        r[f"train_{n}"]=[sum(keys[g] for g in hit),keys.total()]
    return r


if __name__=="__main__":
    evidence()
