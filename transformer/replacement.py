"""Post-hoc lexical intervention on frozen weights. No changes to training or generation."""
from collections import defaultdict
from hashlib import sha256
import json
from random import Random

import numpy as np

from inference import HERE, verified
from recurrence import probes, stories, predict
from sources import read
from prepare import normalize
from tokens import BOS
from windows import RUN, save


def contrast(m,x,t,other):
    y = m.forward(x,last=True)[0].astype(float)
    return float((y[other]-y[t])/np.log(2))


def macro(rows):
    groups = defaultdict(list)
    for t,v in rows:
        groups[t].append(v)
    x = np.asarray([np.mean(v) for v in groups.values()])
    rng = np.random.default_rng(508)
    boots = rng.choice(x,size=(4000,len(x))).mean(1)
    return dict(types=len(x),mean=float(x.mean()),positive=int(sum(x>0)),
                interval=np.quantile(boots,[.025,.975]).tolist())


def run():
    model = verified(HERE/"checkpoints/span")
    codec = model.codec
    data = json.loads((HERE/"evidence/recurrence.json").read_bytes())
    source = {r["doc"]:r for r in data["records"] if r["stratum"]=="distant"}
    vocab = sorted({r["target"] for r in source.values()})
    corpus = b"\0".join(normalize(d)[0] for k in ("train","additional") for d in read(k))
    values = []
    for doc in stories():
        key = sha256(doc).hexdigest()
        if key not in source:
            continue
        old = source.pop(key)
        name,i,x,t = next(row for row in probes(doc,codec) if row[0]=="distant")
        if (old["index"],old["target"])!=(i,t) or t in x[-128:]:
            raise ValueError("wrong target")
        prefix = codec.decode(x).lower()
        options = [w for w in vocab if w!=t and codec.raw[w].lower().strip() not in prefix]
        Random(key).shuffle(options)
        alt = min(options,key=lambda w:abs(len(codec.raw[w])-len(codec.raw[t])))
        head = [BOS] if i<256 else []
        changed = [alt if k==t else k for k in x]
        if len(x)!=len(changed) or changed[-128:]!=x[-128:] or x==changed:
            raise ValueError("invalid substitution")
        diff = contrast(model,head+changed,t,alt)-contrast(model,head+x,t,alt)
        prior = old["span"]
        intact = prior["intact"]["bits"]
        deltas = [prior["shuffled"]["bits"]-intact]
        for seed in range(1,5):
            early = x[:-128]
            Random(key+str(i)+":"+str(seed)).shuffle(early)
            deltas.append(predict(model,head+early+x[-128:],t)["bits"]-intact)
        values.append(dict(doc=key,target=t,substitute=alt,log2_odds_shift=diff,
                           reset=prior["reset"]["bits"]-intact,shuffles=deltas,
                           match_16=codec.decode(x[-15:]+[t]) in corpus))
    if source or len(values)!=139:
        raise ValueError("different cohort")
    a = np.array([r["log2_odds_shift"] for r in values])
    out = dict(records=values,positive=int((a>0).sum()),median=float(np.median(a)),
               reset_by_type=macro((r["target"],r["reset"]) for r in values),
               odds_by_type=macro((r["target"],r["log2_odds_shift"]) for r in values),
               shuffle_means=np.mean([r["shuffles"] for r in values],axis=0).tolist(),
               matches=sum(r["match_16"] for r in values))
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"replacement.json",out)
    print({k:v for k,v in out.items() if k!="records"})


if __name__=="__main__":
    run()
