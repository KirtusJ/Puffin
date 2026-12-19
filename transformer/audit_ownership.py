"""Reconstruct a supplied diagnostic from the pinned ZIP as data only.

Inputs are two literal filler strings and CSV reference values. No execution,
imports or extraction of the contributor's scripts. Shared codec and weights.
"""
import argparse
import ast
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations, permutations, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from inference import verified
from recall_fit import RUN, SPAN
from rolling import reader
from tokens import BOS
from windows import save

PIN="761dae01892a2d124f11cdc2246c54fd07481316c3d2af6ac14b57e03fb6cd0d"


class Batch:
    def __init__(self,codec):
        self.cache={}
        self.codec=codec

    def token(self,w):
        (t,)=self.codec.encode((" "+w).encode())
        return t

    def add(self,p):
        ids=(BOS,*self.codec.encode(p.encode()))
        if len(ids)>256:
            raise ValueError("oversize")
        self.cache[ids]=None
        return ids

    @torch.no_grad()
    def predict(self,model):
        for n in sorted(set(map(len,self.cache))):
            keys=[k for k in self.cache if len(k)==n]
            for j in range(0,len(keys),8):
                block=keys[j:j+8]
                pred=model(torch.tensor(block))[:,-1].double().contiguous().numpy().copy()
                if not np.isfinite(pred).all():
                    raise ValueError("nonfinite")
                self.cache.update(zip(block,pred,strict=True))

    def score(self,ids,a,b):
        z=self.cache[ids]
        return float((z[self.token(a)]-z[self.token(b)])/np.log(2)),int(z.argmax())


def fixture(z,file):
    src=ast.parse(z.read(file).decode())
    (fill,)=[ast.literal_eval(n.value) for n in src.body if isinstance(n,ast.Assign)
             and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="fill"]
    return fill


def grid(q,kind,dist,a,b,obj,x,y,fill):
    def encode(first,second,c,d,cue):
        if kind=="had":
            p=f" One day, {first} had a {c} {obj} and {second} had a {d} {obj}."
        else:
            p=f" The {c} {obj} belonged to {first}. The {d} {obj} belonged to {second}."
        return q.add(p+("" if dist=="near" else fill)+f" The {cue} {obj} belonged to")
    cues=[x,y] if dist=="extension" else [x,y,"green"]
    rows=[encode(a,b,c,d,cue) for cue in cues for c,d in ((x,y),(y,x))]
    if dist!="near" and any(u[-128:]!=v[-128:] for u,v in zip(rows[::2],rows[1::2])):
        raise ValueError("suffix differs")
    if dist!="extension":
        rows.extend(encode(n,n,x,y,x) for n in (a,b))
    return rows


def audit(path):
    if sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError("unexpected packet")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    names="Ben Lily Tom Mia Sam Sue Anna Max".split()
    objects=["hat","ball","bag"]
    frames=["had","repeat"]
    q=Batch(verified(SPAN).codec)
    allrows=[]
    with ZipFile(path) as z:
        def csvrows(name):
            return list(csv.DictReader(StringIO(z.read(name+".csv").decode())))
        fill=fixture(z,"audit.py")
        keys=product(frames,("near","far"),permutations(names,2),objects)
        for (k,d,(a,b),o),p,c in zip(keys,csvrows("pairs"),csvrows("controls"),strict=True):
            allrows.append((k,d,a,b,o,"red","blue",grid(q,k,d,a,b,o,"red","blue",fill),p,c))
        fill=fixture(z,"extension.py")
        keys=product(frames,combinations(("red","blue","green"),2),permutations(names[:4],2),objects)
        for (k,(x,y),(a,b),o),p in zip(keys,csvrows("extension"),strict=True):
            allrows.append((k,"extension",a,b,o,x,y,grid(q,k,"extension",a,b,o,x,y,fill),p,None))
    print("unique",len(q.cache),flush=True)
    q.predict(reader(SPAN).double())
    result={}
    for k,d,a,b,obj,x,y,ids,p,c in allrows:
        values,tops=zip(*(q.score(row,a,b) for row in ids))
        u,v,w,s=values[:4]
        r=result.setdefault(k+"-"+d,dict(rows=0,correct=0,both=0,open=0,
            directional=0,complete=0,interaction_positive=0,mean_interaction=0,
            max_delta=0,sign_changes={},discrete_changes={},comparisons=0))
        r["rows"]+=1
        r["correct"]+=int(u>0)+int(v<0)+int(w<0)+int(s>0)
        r["both"]+=int(u>0>v)
        r["directional"]+=int(u>v and w<s)
        r["complete"]+=int(u>0>v and w<0<s)
        r["open"]+=sum(t==q.token(n) for t,n in zip(tops[:4],(a,b,b,a)))
        r["interaction_positive"]+=int(u-v>w-s)
        r["mean_interaction"]+=u-v-w+s

        def compare(ref,**new):
            if ref.keys()!=new.keys():
                raise ValueError("schema",ref.keys()^new.keys())
            for name,val in new.items():
                if isinstance(val,float):
                    old=float(ref[name])
                    r["comparisons"]+=1
                    r["max_delta"]=max(r["max_delta"],abs(val-old))
                    if np.sign(val)!=np.sign(old):
                        m=r["sign_changes"]
                        m[name]=m.get(name,0)+1
                elif str(val)!=ref[name]:
                    m=r["discrete_changes"]
                    m[name]=m.get(name,0)+1
        if d=="extension":
            compare(p,typ=k,x=x,y=y,a=a,b=b,obj=obj,n=len(ids[0]),u=u,v=v,w=w,s=s,
                    correct=sum((u>0,v<0,w<0,s>0)),consistent=int(u>v and w<s),interaction=u-v-w+s)
        else:
            common=dict(template=k,gap=d,a=a,b=b,obj=obj)
            g,h,i,j=values[4:]
            compare(p,**common,n=len(ids[0]),red_first=u,red_second=v,twice_a=i,twice_b=j,
                    top_a=tops[0],top_b=tops[1],correct=int(u>0)+int(v<0),both=int(u>0>v),
                    reverse=int(v>0>u),shift=u-v,lex=i-j,
                    exact=int(tops[0]==q.token(a))+int(tops[1]==q.token(b)))
            compare(c,**common,red=u-v,blue=w-s,green=g-h,blue_correct=int(w<0)+int(s>0),
                    interaction=u-v-w+s)
    for r in result.values():
        r["mean_interaction"]/=r["rows"]
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"reconstruction.json",dict(packet=PIN,unique=len(q.cache),frames=result))
    print(result)
    if any(r["max_delta"]>1e-4 or r["discrete_changes"] for r in result.values()):
        raise ValueError("investigate differences")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("packet",type=Path)
    audit(ap.parse_args().packet)
