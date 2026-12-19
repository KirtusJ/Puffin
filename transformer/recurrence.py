"""Predict natural single-token recurrences from a fresh slice. See RECURRENCE.md."""
from collections import Counter
from hashlib import sha256
import re
from random import Random

import numpy as np

from inference import HERE, verified
from prepare import normalize
from sources import read
from tokens import BOS
from windows import RUN, additional, save

WORD = re.compile(rb" [A-Z][a-z]+")
ALPHA = re.compile(rb"[a-zA-Z]")
BINS = ("distant", "recent", "absent")


def stories():
    _, seen = additional(True)
    for k in ("valid","second","third","continuity","replication"):
        seen.update(normalize(r)[1] for r in read(k))
    pool = []
    for raw in read("recurrence"):
        doc,key = normalize(raw)
        if doc and key not in seen:
            seen.add(key)
            pool.append(doc)
    Random(614).shuffle(pool)
    return pool


def probes(doc,codec):
    tokens = codec.encode(doc)
    units = [codec.raw[t] for t in tokens]
    pos = np.cumsum([0]+list(map(len,units)))
    used = set()
    for i in range(129,len(tokens)):
        word = units[i]
        if not WORD.fullmatch(word) or not 97<=units[i-1][-1]<=122:
            continue
        if i+1<len(tokens) and ALPHA.match(units[i+1]):
            continue
        # Examine each complete occurrence within the input. The window might
        # start mid-word. Include that boundary fragment in the absence filter.
        left = max(0,i-256)
        mid = i-128
        def status(a,b):
            if any(units[j]==word and not ALPHA.match(units[j+1]) for j in range(a,b)):
                return "hit"
            if re.search(rb"(?<![A-Za-z])"+word[1:]+rb"(?![A-Za-z])",doc[pos[a]:pos[b]],re.I):
                return "ambiguous"
            return "missing"
        name = {("hit","missing"):"distant",("missing","hit"):"recent",
                ("missing","missing"):"absent"}.get((status(left,mid),status(mid,i)))
        if name is None or name in used:
            continue
        used.add(name)
        if codec.encode(doc[:pos[i]])!=tokens[:i]:
            raise ValueError("unavailable token prefix")
        yield name,i,tokens[left:i],tokens[i]
        if len(used)==3:
            break


def predict(model,context,target):
    z = model.forward(context,last=True)[-1].astype(np.float64)
    order = 1+int((z>z[target]).sum())
    z -= z.max()
    return dict(bits=float((np.log(np.exp(z).sum())-z[target])/np.log(2)),rank=order)


def average(delta):
    x = np.asarray(delta,dtype=float)
    if not len(x):
        return None
    out = dict(mean=float(x.mean()),positive=float(np.mean(x>0)))
    if len(x)>=32:
        rng = np.random.default_rng(1234)
        reps = rng.choice(x,size=(4000,len(x))).mean(1)
        out["interval"] = np.quantile(reps,[.025,.975]).tolist()
    return out


def summary(rows):
    result = {}
    for k in BINS:
        group = [r for r in rows if r["stratum"]==k]
        if not group or len(set(r["doc"] for r in group))!=len(group):
            raise ValueError("bad stratum")
        out = dict(n=len(group),unique_ids=len({r["target"] for r in group}),
                   most_frequent=Counter(r["target"] for r in group).most_common(1)[0][1])
        for label in ("span","duration"):
            costs = [r[label] for r in group]
            stats = {}
            for arm in ("intact","reset","shuffled"):
                stats[arm] = dict(bits=float(np.mean([r[arm]["bits"] for r in costs])),
                                  top1=sum(r[arm]["rank"]==1 for r in costs))
                if arm!="intact":
                    stats[arm+"_minus_intact"] = average([r[arm]["bits"]-r["intact"]["bits"] for r in costs])
            out[label] = stats
        out["span_minus_duration"] = average([r["span"]["intact"]["bits"]-r["duration"]["intact"]["bits"] for r in group])
        result[k] = out
    return result


def run():
    models = {k:verified(HERE/"checkpoints"/k) for k in ("span","duration")}
    codec = models["span"].codec
    if codec.raw!=models["duration"].codec.raw:
        raise ValueError("codec mismatch")
    pool = stories()
    rows = []
    eligible = Counter()
    for doc in pool:
        for name,index,x,t in probes(doc,codec):
            eligible[name] += 1
            if eligible[name]>256:
                continue
            key = sha256(doc).hexdigest()
            row = dict(stratum=name,doc=key,index=index,target=t)
            head = [BOS] if index<256 else []
            early,last = x[:-128],x[-128:]
            shuffled = early.copy()
            Random(key+str(index)).shuffle(shuffled)
            for k,m in models.items():
                row[k] = dict(intact=predict(m,head+x,t),reset=predict(m,last,t),
                              shuffled=predict(m,head+shuffled+last,t))
            rows.append(row)
    RUN.mkdir(exist_ok=True,parents=True)
    s = summary(rows)
    save(RUN/"recurrence.json",dict(pool=len(pool),eligible=eligible,summary=s,records=rows))
    print(len(pool),eligible,s["distant"])


if __name__=="__main__":
    run()
