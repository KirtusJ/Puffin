"""Exploratory follow-up. Vary the part of the score being averaged, not the weights."""
import numpy as np
import torch
from long_eval import dataset,MODELS
from long_eval import loss,paired,reader,SPAN,DEST,save,BOS

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    results={}
    data=dataset()
    models={k:reader(MODELS/k,explicit_mask=True) for k in ("local","long")}
    learners={k:reader(DEST/"lesson"/k) for k in ("guided","random")}
    learners["span"]=reader(SPAN)
    for key in ("spectator","bacon"):
        part=data[key]
        rows=[[BOS]+d["ids"][:1024] for d in part if len(d["ids"])>=1024]
        curves={}
        for model,m in models.items():
            curves[model]=np.concatenate([loss(m,rows[i:i+4],model) for i in range(0,len(rows),4)])
        delta=(curves["local"]-curves["long"]).reshape(-1,8,128).mean(2)
        # Restrict to the same essays for the lesson readout.
        updates={}
        for name,m in learners.items():
            updates[name]=np.concatenate([loss(m,[r[:257] for r in rows[i:i+8]],"span").mean(1)
                                        for i in range(0,len(rows),8)])
        results[key]=dict(n=len(rows),local_minus_long=[paired(col) for col in delta.T],
            local_minus_long_all=paired(delta.mean(1)),
            openings={k:float(v.mean()) for k,v in updates.items()},
            random_minus_guided=paired(updates["random"]-updates["guided"]),
            span_minus_guided=paired(updates["span"]-updates["guided"]))
        print(key,results[key],flush=True)
    save(DEST/"probe.json",results)


if __name__=="__main__":
    main()
