"""Cross both attention rules with both fits. Independently rebuild strict suffixes."""
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from long_eval import dataset,MODELS,loss,paired,reader,SPAN,DEST,save,BOS


def suffix(model,x):
    # Targets 897..1024 (one based). Never reuse a precomputed key or hidden state.
    pos=torch.arange(256)[None,:]+torch.arange(641,769)[:,None]
    idx=torch.tensor(x)
    out=[]
    for start in range(0,128,16):
        sl=pos[start:start+16]
        h=model.words(idx[sl])+model.pos[sl]
        for block in model.layers:
            h=block(h)
        logits=F.linear(model.norm(h[:,-1]),model.words.weight)
        out.append(F.cross_entropy(logits,idx[sl[:,-1]+1],reduction="none"))
    return torch.cat(out).double().numpy()/np.log(2)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    models={k:reader(MODELS/k,explicit_mask=True) for k in ("local","long")}
    curves={}
    for name,m in models.items():
        p=m.pos[128:].reshape(7,128,-1)
        initial=reader(SPAN).pos[128:]
        curves[name]=dict(mean_cosine_to_source=F.cosine_similarity(p,initial,dim=-1).mean(1).tolist(),
            mean_cosine_to_next_clone=F.cosine_similarity(p[:-1],p[1:],dim=-1).mean(1).tolist())
    result=dict(positions=curves)
    clock=perf_counter()
    for k,part in dataset().items():
        if k=="stories":
            continue
        rows=[[BOS]+d["ids"][:1024] for d in part if len(d["ids"])>=1024]
        costs={}
        for fit,m in models.items():
            for rule in models:
                costs[fit+"_"+rule]=np.concatenate([loss(m,rows[i:i+4],rule)
                                                       for i in range(0,len(rows),4)])
        tails={name:v[:,-128:].mean(1) for name,v in costs.items()}
        binned={name:v.reshape(-1,8,128).mean((0,2)).tolist() for name,v in costs.items()}
        masks={f:[paired(col) for col in (costs[f+"_local"]-costs[f+"_long"]).reshape(-1,8,128).mean(2).T]
               for f in models}
        tail=[]
        for i,row in enumerate(rows):
            strict=suffix(models["long"],row)
            if not i:
                control=row.copy()
                control[:641]=[5]*641
                np.testing.assert_array_equal(strict,suffix(models["long"],control))
            tail.append(float(strict.mean()))
            if i%10==0:
                print(k,i,len(rows),round(perf_counter()-clock,1),flush=True)
        tails["strict256"]=np.array(tail)
        comparison={}
        for a,b in (("local_local","strict256"),("strict256","long_long"),("local_local","long_long"),
                    ("local_long","long_long"),("long_local","long_long")):
            comparison[a+"-"+b]=paired(tails[a]-tails[b])
        np.testing.assert_allclose(tails["local_local"]-tails["long_long"],
            (tails["local_local"]-tails["strict256"])+(tails["strict256"]-tails["long_long"]))
        result[k]=dict(bin_means=binned,local_minus_full_by_fit=masks,tail_costs={n:v.tolist() for n,v in tails.items()},
                       contrasts=comparison)
        print(k,comparison,flush=True)
        save(DEST/"cross.json",result)


if __name__=="__main__":
    main()
