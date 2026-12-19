"""Document-isolated windows for direct text pretraining."""
import json
import random
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from tokens import BOS,EOS,PAD,Codec,fit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(1,str(ROOT/"paragraph"))
from corpus import read
OUT=ROOT/"out/direct"
CTX=128
SEED=17412


def normalize(raw):
    text=" ".join(raw.decode("utf8").split())
    key=sha256(text.casefold().replace("’","'").encode()).digest()
    return text.encode(),key


def documents():
    train,dev,seen=[],[],set()
    for raw in read("train"):
        doc,h=normalize(raw)
        if not doc or h in seen:
            continue
        seen.add(h)
        (train if int.from_bytes(h,"big")%20 else dev).append(doc)
    return train,dev,seen


def make():
    OUT.mkdir(parents=True,exist_ok=True)
    train,dev,_=documents()
    rng=random.Random(SEED)
    print("stories",len(train),len(dev),flush=True)
    merges=fit(train)
    enc=Codec(merges)
    print("byte pairs",len(merges),flush=True)
    (OUT/"pairs.json").write_text(json.dumps(merges,separators=(",",":")),encoding="ascii")
    report={}
    for part,docs in [("train",train),("dev",dev)]:
        rng.shuffle(docs)
        a=np.full((len(docs),CTX+1),PAD,dtype="<u2")
        total=0
        for i,doc in enumerate(docs):
            ids=enc.encode(doc)
            if enc.decode(ids)!=doc:
                raise ValueError("byte round trip")
            total+=len(ids)
            s=[BOS,*ids,EOS]
            k=rng.randrange(max(1,len(s)-CTX))
            row=s[k:k+CTX+1]
            a[i,:len(row)]=row
        np.save(OUT/f"{part}.npy",a,allow_pickle=False)
        report[part]=dict(stories=len(docs),all_text_tokens=total,
                          targets=int((a[:,1:]!=PAD).sum()),array_sha256=sha256(a.tobytes()).hexdigest())
        print(part,report[part],flush=True)
    (OUT/"windows.json").write_text(json.dumps(report,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    make()
