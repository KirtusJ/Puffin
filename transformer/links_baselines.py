"""Post-score controls. Keep teacher outputs and source text out of the report."""
from collections import Counter
import math
import json
from links_data import DEST,load,save


def recent(r):
    return next(x for x in reversed(r["ids"]) if x in r["candidates"])==r["candidates"][r["target"]]


def main():
    fit,test=load("fit"),load("test")
    names=lambda r:tuple(r["candidates"])
    pairs=set(map(names,fit))
    freq=(sum(map(recent,fit))+1)/(len(fit)+2)
    last=[recent(r) for r in test]
    unseen=[names(r) not in pairs for r in test]
    ft={tuple(r["ids"]) for r in fit}
    starts=Counter(tuple(r["ids"]) for r in test)
    loss=[-math.log2(freq if yes else 1-freq) for yes in last]
    labels=dict(recent_fit_add_one=freq,recent_accuracy=sum(last)/len(test),
                recent_test_bits=sum(loss)/len(test),new_pairs=sum(unseen),
                unique_test_prompts=len(starts),prefix_overlap=len(ft.intersection(starts)),
                recent=last,unseen=unseen)
    print({k:v for k,v in labels.items() if not isinstance(v,list)})
    save(DEST/"baselines.json",labels)


if __name__=="__main__":
    main()
