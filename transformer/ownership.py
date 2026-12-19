"""Counterfactual name diagnostics, independent of the submitted packet."""
from itertools import permutations, product
import argparse
from hashlib import sha256

import numpy as np
import torch

from audit_ownership import Batch
from inference import verified
from recall_fit import RUN, SPAN
from recall_test import PATHS
from rolling import reader
from windows import save

FILL=(" In the park, a little dog was trying to catch a leaf. The wind took it up"
      " into the air, over a wall, and down to a small pond. The dog ran all the way"
      " around the wall to look for it. At the pond, a duck was swimming in a wide"
      " circle. It made little waves that went all the way to the other side. The leaf"
      " came back to the dog at last. The dog picked it up and took it home. It was"
      " time to eat and then to go to sleep. It lay down on a soft mat by the door.")
NAMES=("Bob","Lucy","Amy","Jack")
OBJECTS=("book","box","doll")
COLORS=("red","blue","green")
LABELS=(1,2,2,1)


def build(q):
    forbidden=set(map(q.token,NAMES+COLORS+OBJECTS))
    gap=q.codec.encode(FILL.encode())
    if not 128<=len(gap)<=185 or forbidden.intersection(gap):
        raise ValueError("filler",len(gap),forbidden.intersection(gap))
    cases=[]
    for (a,b),obj,dist in product(permutations(NAMES,2),OBJECTS,("near","far")):
        fill=FILL if dist=="far" else ""
        for style in ("owned","repeat","transfer","single"):
            rows=[]
            for query in COLORS:
                for swap in (0,1):
                    x,y=("blue","red") if swap else ("red","blue")
                    if style=="single":
                        first,second=(b,a) if swap else (a,b)
                        p=f" {first} owned the red {obj}. {second} just looked."
                        if swap:
                            p=f" {second} just looked. {first} owned the red {obj}."
                    elif style=="owned":
                        p=f" {a} owned the {x} {obj} and {b} owned the {y} {obj}."
                    else:
                        p=f" The owner of the {x} {obj} was {a}. The owner of the {y} {obj} was {b}."
                        if style=="transfer":
                            p+=f" Then {a} and {b} traded their {obj}"+("es." if obj=="box" else "s.")
                    ids=q.add(p+fill+f" The owner of the {query} {obj} was")
                    if swap and (sorted(rows[-1])!=sorted(ids) or
                                 (dist=="far" and rows[-1][-128:]!=ids[-128:])):
                        raise ValueError("matched pair",a,b,obj,style)
                    rows.append(ids)
                if style=="single":
                    break
            cases.append((style,dist,a,b,obj,rows))
    return cases,len(gap)


def assess(q,cases):
    groups={}
    for style,dist,a,b,obj,ids in cases:
        z,tops=zip(*(q.score(row,a,b) for row in ids))
        wanted=(1,2) if style=="single" else LABELS
        # Report cue-specific movement and the unassigned cue separately.
        if style=="transfer":
            wanted=tuple(3-t for t in wanted)
        g=groups.setdefault(style+"-"+dist,dict(rows=0,correct=0,open=0,
                    complete=0,first=0,directional=0,effects=[],records=bytearray()))
        g["rows"]+=1
        decisions=[1 if v>0 else 2 if v<0 else 0 for v in z[:len(wanted)]]
        g["correct"]+=sum(r==t for r,t in zip(decisions,wanted,strict=True))
        g["first"]+=decisions.count(1)
        g["open"]+=sum(tops[i]==q.token(a if choice==1 else b) for i,choice in enumerate(wanted))
        g["complete"]+=int(tuple(decisions)==wanted)
        delta=[u-v for u,v in zip(z[::2],z[1::2])]
        if style=="transfer":
            delta=[-x for x in delta]
        g["effects"].append(delta)
        g["directional"]+=int(delta[0]>0 and (len(delta)==1 or delta[1]<0))
        if style!="single":
            # Normalize the two labels for transferred ownership. Keep ties as ties.
            g["records"].extend(3-v if style=="transfer" and v else v for v in decisions)
    for g in groups.values():
        g["mean_effects_bits"]=np.mean(g.pop("effects"),axis=0).tolist()
    return groups


def run(model_names):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    q=Batch(verified(SPAN).codec)
    cases,n=build(q)
    RUN.mkdir(parents=True,exist_ok=True)
    for name in model_names:
        path=PATHS.get(name,SPAN.parent.parent/"experimental"/name)
        if (path/"pairs.json").read_bytes()!=(SPAN/"pairs.json").read_bytes():
            raise ValueError("tokenizer mismatch")
        q.predict(reader(path))
        result=assess(q,cases)
        for group,metrics in result.items():
            data=metrics.pop("records")
            if data:
                (RUN/f"{name}-{group}.bin").write_bytes(data)
                metrics["sha256"]=sha256(data).hexdigest()
        save(RUN/f"{name}-ownership.json",dict(filler_tokens=n,unique=len(q.cache),groups=result))
        print(name,{k:v["complete"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="+",choices=(*PATHS,"full","varied"))
    run(parser.parse_args().models)
