"""Recompute retrospective temperature contrasts and bound the tied witness table."""
from fractions import Fraction as Q
import json
from math import comb
import numpy as np

from inference import HERE
from windows import save

ROOT=HERE/"evidence/links"
LN2=np.log(2.)
PAIR=("observed","aligned")


def margin(bits):
    return -np.log(np.expm1(LN2*bits))


def cost(x,s):
    return np.logaddexp(0.,-s*x)/LN2


def scale(x):
    lo=np.zeros(x.shape[:-1]+(1,))
    hi=lo+10.
    for _ in range(44):
        mid=(lo+hi)/2
        slope=np.sum(x/(1+np.exp(mid*x)),axis=-1,keepdims=True)
        lo,hi=np.where(slope>0,mid,lo),np.where(slope>0,hi,mid)
    if np.any(lo<=0) or np.any(hi>=10):
        raise ValueError("optimum outside bracket")
    return (lo+hi)/2


def interval(v):
    if len(v)!=384:
        raise ValueError("unbalanced")
    gen=np.random.default_rng(2387)
    boot=sum(c[gen.integers(96,size=(4000,96))].mean(1) for c in np.split(v,4))/4
    return [float(v.mean()),*np.quantile(boot,[.025,.975]).tolist()]


def temperatures():
    a,b=(json.loads((ROOT/(k+".json")).read_bytes()) for k in ("readings","challenge"))
    ids=[v["doc"] for v in a["cases"]]+b["docs"]
    if len(set(ids))!=len(ids) or len(ids)!=1152:
        raise ValueError("overlap")
    train={k:margin(np.array(v["readings"])[:,0]) for k,v in a["arms"].items()}
    rows={k:np.array(v) for k,v in b["readings"].items()}
    scales={k:scale(x).item() for k,x in train.items()}
    balanced={k:margin(r[:,0]) for k,r in rows.items()}
    losses={k:cost(x,scales[k]) for k,x in balanced.items()}
    out=dict(temperatures={k:1/s for k,s in scales.items()},
        adjusted={k:v.mean().item() for k,v in losses.items()},
        brier={k:float(np.square(1-2**-v).mean()) for k,v in losses.items()},
        calibrated_minus_aligned={k:interval(v-losses["aligned"]) for k,v in losses.items()})
    o,t=PAIR
    out["raw"]=interval(rows[o][:,0]-rows[t][:,0])
    out["disagreements"]=int(np.count_nonzero(rows[o][:,1]!=rows[t][:,1]))
    s=scale(np.concatenate([train[o],train[t]])).item()
    out["common"]=interval(cost(balanced[o],s)-cost(balanced[t],s))
    out["exchanged"]=interval(cost(margin(rows[o][:,5]),scales[o])-cost(margin(rows[t][:,5]),scales[t]))
    rng=np.random.default_rng(93017)
    d=[]
    for _ in range(40):
        fit=rng.integers(768,size=(100,768))
        test=np.concatenate([96*j+rng.integers(96,size=(100,96)) for j in range(4)],axis=1)
        vals=[cost(balanced[k][test],scale(train[k][fit])).mean(1) for k in PAIR]
        d.extend(vals[0]-vals[1])
    out["refit"]=np.quantile(d,[.025,.975]).tolist()
    return out


def exp_bounds(x):
    # For x >= 0 bound the remaining exp series by a geometric tail.
    if x<0:
        raise ValueError("negative")
    s=term=Q(1)
    for j in range(1,49):
        term=term*x/j
        s+=term
    r=x/49
    if r>=1:
        raise ValueError("range")
    return s,s+term*r/(1-r)


def witness():
    weights=json.loads((ROOT/"witness.json").read_bytes())["weights"]["tied"]
    a,b,c,d=map(Q,weights["lookup"])
    bias=Q(weights["bias"])
    if not (d>=a>0>c>=b and 12*a+bias>0):
        raise ValueError("entry ordering")
    # sigmoid(-x)=1/(1+exp(x)). Reduce the argument, then raise to 16.
    lo=hi=Q(0)
    for k in range(1,13):
        x=-(bias+(12-k)*d+k*c)
        l,h=exp_bounds(x/16)
        # Coarsen outward to keep sums cheap.
        base=10**17
        low=Q(base//(1+h**16),base)
        high=Q(base//(1+l**16)+1,base)
        if k==1:
            bounds=(low,high)
        lo+=comb(12,k)*low
        hi+=comb(12,k)*high
    if not (5*hi<Q(1,2) and 68*bounds[1]<Q(1,2)<69*bounds[0]):
        raise ValueError("nonmatch bound")
    return dict(tied_binary64=True,minimum_match_logit=str(12*a+bias),distinct=[str(lo),str(hi)],
                one_miss=list(map(str,bounds)),max_safe_per_key=5,fewest_false_positive=69)


if __name__=="__main__":
    result=dict(calibration=temperatures(),multiplicity=witness())
    print(result)
    destination=HERE.parent/"out/direct/long"
    destination.mkdir(parents=True,exist_ok=True)
    save(destination/"review.json",result)
