"""Observe the real decoder at a fixed query. No interpretation of heads as causes."""
from pathlib import Path
import sys
import json
import numpy as np
from pair_data import BASE,SPAN,material,save,verified
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gui.network_data import compare


def main():
    x,c=material("test")
    codec=verified(SPAN).codec
    data=[]
    for i in range(16):
        k=int(c[i])
        for swap in (False,True):
            ids=x[i,0,:k+64].copy()
            if swap:
                ids[:k]=x[i,1,:k]
            raw=codec.decode(ids[1:].tolist())
            z=compare("pair_lm","pair_rank",raw)
            if z["token_ids"]!=ids.tolist():
                raise ValueError("different prefix")
            r=dict(pair=i,swapped=swap,js=z["js_bits"],opening=k-1)
            for side in ("left","right"):
                model=z[side]
                att=np.array([b["attention"] for b in model["blocks"]])
                if att.shape!=(4,4,len(ids)) or np.max(abs(att.sum(-1)-1))>1e-5:
                    raise ValueError("attention normalization")
                r[side]=att[:,:,1:k].sum(-1).mean(-1).tolist()
            data.append(r)
    save(BASE/"network.json",data)
    for s in (False,True):
        print(s,{k:np.mean([r[k] for r in data if r["swapped"]==s],axis=0) for k in ("js","left","right")})


if __name__=="__main__":
    main()
