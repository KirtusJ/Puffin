"""Post hoc controls for repeated openings, cue balance and fixed answers."""
import json
import numpy as np

from pair_data import BASE,GAP,SPAN,WORDS,material,save,verified,PAD
from pair_fit import ARMS,SEEDS
from long_eval import paired


def main():
    train,lengths=material("train")
    x,cuts=material("test")
    scores=json.loads((BASE/"scores.json").read_bytes())
    cohort=json.loads((BASE/"cohort.json").read_bytes())
    openings={tuple(r[:k]) for pair,k in zip(train,lengths) for r in pair}
    codec=verified(SPAN).codec
    def terms(v):
        return set(WORDS.findall(codec.decode(v.tolist()).lower()))
    shared=[]
    matched=[]
    for i,(pair,k) in enumerate(zip(x,cuts)):
        shared.append([tuple(r[:k]) in openings for r in pair])
        intro=[terms(r[1:k]) for r in pair]
        gap=[terms(r[k:k+GAP]) for r in pair]
        matched.append(all(len(intro[0]&g)==len(intro[1]&g) for g in gap))
    novel=~np.any(shared,axis=1)
    tied=np.array([r[-1]==0 for r in cohort["test"]])
    def hit(a):
        return np.mean([np.all(np.array(scores[f"{s}/{a}"]["gap64"])>0,1) for s in SEEDS],0)
    diff=hit("reciprocal")-hit("ordinary")
    keep={"new":novel,"new_tied":novel&tied,"both_counts":tied&matched,"new_both_counts":novel&tied&matched}
    fixed={}
    for a in ARMS:
        z=np.array([scores[f"{s}/{a}"]["roles"] for s in SEEDS])
        fixed[a]=dict(same=int((z.prod(-1)<0).sum()),correct=int((z>0).all(-1).sum()),
                      tied=int((z==0).any(-1).sum()))
    result=dict(shared=np.argwhere(shared).tolist(),fixed=fixed,
                filters={k:dict(n=int(m.sum()),delta=paired(diff[m])) for k,m in keep.items()},
                plain_targets=int((material("plain")[:,1:]!=PAD).sum()))
    save(BASE/"audit.json",result)
    print(result)


if __name__=="__main__":
    main()
