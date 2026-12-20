"""Separate matched continuation, held-out role binding and ordinary likelihood."""
from collections import Counter
from hashlib import sha256
import json
import math

import numpy as np
import torch

from long_eval import whole,paired,dataset
from pair_data import BASE,BOS,PAD,SPAN,GAP,material,save,verified
from pair_fit import SEEDS,ARMS,hybrid,costs,region
from rolling import reader

NAMES="Vek Zek Zun Qim Niv Dez Fos Siv Yal Mef Tav Zin Pel Bim Rin Kif Dax Nel Brev Tok".split()
THINGS="book ball hat doll box bag car toy bear dress".split()
PAUSES=(
    " The children walked down the path that led from the old school to the river. "
    "They stopped to watch a family of ducks float under the bridge. The sun was high "
    "and the water sparkled. After a while they turned back and walked up the hill to school.",
    " The rain came down all afternoon. From the windows the children watched large drops "
    "race each other down the glass. Then the sky grew brighter and the last of the clouds "
    "went away. Soon it was time to go home. Before leaving the room they stopped by the door.",
    " The two friends sat down on the steps to rest. It was quiet except for the wind "
    "in the leaves and the distant sound of a train. At last the front door opened. "
    "It was time for the party to start. The friends stood up together and went inside."
)


def reversals(codec):
    def enc(s):
        return codec.encode(s.encode())
    for t,pause in enumerate(PAUSES):
        for i in range(10):
            a,b=NAMES[2*i:2*i+2]
            for j,obj in enumerate(THINGS):
                other=THINGS[(j+1)%10]
                who=(i+j+t)%2
                targets=[obj,other][::1-2*who]
                labels=[enc(" "+w) for w in targets]
                query=pause+" "+[a,b][who]+" still had the"
                rows=[]
                for u,v in ((obj,other),(other,obj)):
                    start=f"{a} took the {u}. {b} took the {v}."
                    ids=enc(start+query)
                    if ids!=enc(start)+enc(query) or len(enc(pause))<64:
                        raise ValueError("unaligned or too short",len(enc(pause)))
                    rows.append([BOS]+ids)
                if (Counter(rows[0])!=Counter(rows[1]) or rows[0]==rows[1] or
                    len(rows[0])>256 or any(len(x)!=1 for x in labels)):
                    raise ValueError("reversal encoding")
                yield rows,[x[0] for x in labels],[BOS]+enc(query)


def choice(m,items):
    out=[]
    for j in range(0,len(items),8):
        part=items[j:j+8]
        seq=[v for pair,_,_ in part for v in pair]
        length=torch.tensor([len(v) for v in seq])
        x=torch.tensor([v+[PAD]*(int(length.max())-len(v)) for v in seq])
        logits=m(x)[torch.arange(len(x)),length-1]
        ids=torch.tensor([p for _,p,_ in part for _ in range(2)])
        a,b=logits.gather(1,ids).unbind(1)
        out.extend(((a-b).reshape(-1,2)*torch.tensor([1,-1])/math.log(2)).tolist())
    return out


def measure(m,x,c,plain,items,essays):
    out={k:[] for k in ("gap64","gap16","plain")}
    for j in range(0,len(c),4):
        b,cut=x[j:j+4],c[j:j+4]
        ref=costs(m,b.flatten(0,1))
        for g in (GAP,16):
            adverse=costs(m,hybrid(b,cut,g))
            val=(region(adverse,cut,g)-region(ref,cut,g))/math.log(2)
            out[f"gap{g}"].extend(val.reshape(-1,2).tolist())
    for b in plain.split(8):
        out["plain"].extend((costs(m,b).double().sum(1)/(b[:,1:]!=PAD).sum(1)/math.log(2)).tolist())
    out["roles"]=choice(m,items)
    for k in ("bacon","spectator"):
        out[k]=whole(m,"span",essays[k]).tolist()
    return out


def metrics(row,ties):
    result={}
    for k,val in row.items():
        z=np.asarray(val)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite")
        if k in ("roles","gap64","gap16"):
            hit=(z>0).all(axis=1).astype(float)
            result[k]=hit
            result[k+"_margin"]=z.mean(axis=1)
            if k=="gap64":
                result["tied"]=hit[ties]
            if k=="roles":
                result["roles_each"]=(z>0).mean(axis=1)
        else:
            result[k]=z
    return result


def summary(rows,ties):
    v={k:metrics(r,ties) for k,r in rows.items()}
    means={k:{a:float(s.mean()) for a,s in z.items()} for k,z in v.items()}
    arms={a:{k:np.mean([v[f"{seed}/{a}"][k] for seed in SEEDS],axis=0)
             for k in v["span"]} for a in ARMS}
    tests={k:paired(arms["reciprocal"][k]-arms["ordinary"][k]) for k in v["span"]}
    regression=paired(arms["reciprocal"]["plain"]-v["span"]["plain"])
    promote=(all(tests[k][1]>0 for k in ("gap64","tied","roles"))
             and tests["roles"][0]>=.05 and regression[0]<=0)
    return dict(means=means,delta=tests,story_against_span=regression,numerical_gate=bool(promote),
                role_templates={k:r["roles"].reshape(3,100).mean(1).tolist() for k,r in v.items()})


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    x,c=map(torch.from_numpy,material("test"))
    plain=torch.from_numpy(material("plain"))
    ties=np.array([z[-1]==0 for z in json.loads((BASE/"cohort.json").read_bytes())["test"]])
    items=list(reversals(verified(SPAN).codec))
    if (len(x),int(ties.sum()),len(plain),len(items))!=(256,113,512,300):
        raise ValueError("wrong cohort")
    essays=dataset()
    rows={}
    for name in ["span"]+[f"{s}/{a}" for s in SEEDS for a in ARMS]:
        folder=SPAN if name=="span" else BASE/name
        if name!="span":
            s,a=name.split("/")
            fit=json.loads((BASE/"fit.json").read_bytes())
            if sha256((folder/"direct.rbt").read_bytes()).hexdigest()!=fit["orders"][s][a]["sha256"]:
                raise ValueError("training provenance")
        m=reader(folder).eval()
        rows[name]=measure(m,x,c,plain,items,essays)
        save(BASE/"scores.json",rows)
        print(name,{k:round(float(z.mean()),5) for k,z in metrics(rows[name],ties).items()},flush=True)
    save(BASE/"summary.json",summary(rows,ties))


if __name__=="__main__":
    main()
