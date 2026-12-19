"""Post hoc challenge to generalization across position, vocabulary and task."""
import json

import numpy as np
import torch

from inference import verified, HERE
from recall_fit import RUN, SPAN, pool, vocabulary
from recall_test import PATHS, swaps, recall, text_loss
from rolling import reader
from tokens import BOS
from transfer_books import BOOKS, work
from windows import save


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    paths=dict(PATHS,full=HERE/"experimental/full",varied=HERE/"experimental/varied")
    models={k:reader(p) for k,p in paths.items()}
    codec=verified(SPAN).codec
    for p in paths.values():
        if (p/"pairs.json").read_bytes()!=(SPAN/"pairs.json").read_bytes():
            raise ValueError("codec mismatch")
    recall_results={}
    for group,v in enumerate(vocabulary()):
        for parity in (0,1):
            key=f"{('seen','withheld')[group]}-175-{parity}"
            block=swaps(v,175,parity,8360+2*group+parity)
            recall_results[key]={k:recall(m,block) for k,m in models.items()}
            print(key,{k:r["top"]["complete"] for k,r in recall_results[key].items()},flush=True)
    save(RUN/"fresh.json",recall_results)
    docs=pool(True)
    rows=[]
    for doc in docs:
        ids=codec.encode(doc)
        if len(ids)>=256:
            rows.append(ids[:256])
        if len(rows)==512:
            break
    if len(rows)!=512:
        raise ValueError("not enough documents")

    def cost(m):
        a=torch.tensor([[BOS]+r for r in rows])
        bits=[]
        for b in a.split(8):
            lp=torch.log_softmax(m(b[:,:-1]).double(),dim=-1)
            bits.append(-lp.gather(2,b[:,1:,None]).squeeze(-1).numpy()/np.log(2))
        halves=np.concatenate(bits).reshape(len(rows),2,128).sum((0,2))
        sizes=[sum(len(codec.decode(r[i:i+128])) for r in rows) for i in (0,128)]
        return dict(half_bpb=(halves/sizes).tolist(),total=float(halves.sum()/sum(sizes)))

    report={"original":{k:cost(m) for k,m in models.items()},"restored":{}}
    for k in ("natural","association"):
        models[k].pos[128:].copy_(models["span"].pos[128:])
        report["restored"][k]=cost(models[k])
    print(report,flush=True)
    save(RUN/"position.json",report)
    # Discard the intervened models before any other scoring.
    more={k:models[k] for k in ("span","full","varied")}
    matches=json.loads((RUN/"books.json").read_text())
    validation=text_loss(more,codec,rows)
    if any(abs(b-report["original"][k]["total"])>1e-9 for k,b in validation["bpb"].items()):
        raise ValueError("validation totals")
    transfer={"validation":validation}
    for number in BOOKS:
        if matches[str(number)]["training_overlap_50"]:
            raise ValueError("overlap",number)
        ids=codec.encode(work(number))
        blocks=[ids[j:j+256] for j in range(0,len(ids)-255,256)]
        transfer[number]=text_loss({k:more[k] for k in ("full","varied")},codec,blocks)
        print(number,transfer[number],flush=True)
    save(RUN/"followup.json",transfer)
    draws=[]
    prompts=[r for r in json.loads((RUN/"draws.json").read_text()) if r["model"]=="span"]
    for name in ("full","varied"):
        net=verified(paths[name])
        for r in prompts:
            raw,ids,stop=net.sample(r["prompt"].encode(),r["seed"],192)
            draws.append(dict(model=name,seed=r["seed"],prompt=r["prompt"],stop=stop,
                              tokens=len(ids),hex=raw.hex(),text=raw.decode(errors="replace")))
    save(RUN/"more-draws.json",draws)


if __name__=="__main__":
    run()
