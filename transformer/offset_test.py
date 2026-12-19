"""Matched-prompt control for recall when cues change index by one."""
import torch

from recall_fit import RUN, vocabulary
from recall_test import PATHS, swaps
from rolling import reader
from windows import save


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    m=reader(PATHS["association"])
    report={}
    for label,vocab in zip(("seen","withheld"),vocabulary(),strict=True):
        x,y,_=swaps(vocab,176,0,42017)
        counts=[]
        for offset in (0,1,2):
            # Rotate the first 48 IDs together. Positions 0..45 encompass all key/value pairs.
            test=x.clone()
            test[:,1:49]=torch.roll(test[:,1:49],offset,dims=1)
            if not torch.equal(test[:,-128:],x[:,-128:]):
                raise ValueError("suffix")
            for r,target in zip(test.tolist(),y.tolist(),strict=True):
                if r[1+r.index(r[-1])]!=target:
                    raise ValueError("label")
            z=torch.cat([m(block)[:,-1].clone() for block in test.split(8)])
            if not z.isfinite().all():
                raise ValueError("logits")
            correct=(z.argmax(1)==y)
            counts.append(correct.reshape(-1,4).all(1))
        report[label]=dict(complete=[p.sum().item() for p in counts],
                           pass_fail_pass=(counts[0]&~counts[1]&counts[2]).sum().item(),
                           trials=len(counts[0]))
    print(report)
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"offset.json",report)


if __name__=="__main__":
    main()
