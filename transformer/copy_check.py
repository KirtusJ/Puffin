"""Challenge the recurrence result with copying and an outcome-unselected denominator."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from inference import HERE, verified
from recurrence import ALPHA, WORD, probes, stories
from tokens import BOS
from windows import RUN, save


def candidates(units):
    # The final piece has no observable right boundary. Treat it as a candidate.
    return [j for j,u in enumerate(units) if WORD.fullmatch(u)
            and (j+1==len(units) or not ALPHA.match(units[j+1]))]


def past(x,raw):
    units = [raw[t] for t in x]
    visible = candidates(units)
    # A privileged baseline knows which part of the past to draw from.
    # Absence of the exact token, rather than text, uses only prefix IDs.
    last = set(x[-128:])
    old = [x[j] for j in visible if j<len(x)-128 and x[j] not in last]
    return [x[j] for j in visible],old


def selected(docs,models):
    codec = models["span"].codec
    records = json.loads((HERE/"evidence/recurrence.json").read_bytes())["records"]
    expected = {(r["doc"],r["index"]):r for r in records if r["stratum"]=="distant"}
    if len(expected)!=139:
        raise ValueError("wrong primary sample")
    summaries = []
    for doc in docs:
        key = sha256(doc).hexdigest()
        for name,i,x,t in probes(doc,codec):
            if (key,i) not in expected:
                continue
            orig = expected.pop((key,i))
            all_ids,old = past(x,codec.raw)
            if name!="distant" or t!=orig["target"] or t not in old:
                raise ValueError("inconsistent recurrence")
            pool = sorted(set(old))
            # Highest count with latest occurrence as tie-break.
            common = Counter(reversed(old)).most_common(1)[0][0]
            r = dict(choices=len(pool),latest=all_ids[-1]==t,latest_old=old[-1]==t,
                     earliest_old=old[0]==t,most_old=common==t)
            logits = {}
            for model,m in models.items():
                history = ([BOS] if i<256 else [])+x
                a = m.forward(history,last=True)[-1]
                if 1+int(np.sum(a>a[t]))!=orig[model]["intact"]["rank"]:
                    raise ValueError("rank mismatch")
                logits[model] = a
                logits[model+"_reset"] = m.forward(x[-128:],last=True)[-1]
                for q in (model,model+"_reset"):
                    r[q] = pool[int(np.argmax(logits[q][pool]))]==t
            # Check distractor quality. Tuples in the narrower comparison are
            # drawn from words occurring after a lowercase letter in the old text.
            # This can exclude the correct token. Never insert it by hand.
            units = [codec.raw[z] for z in x]
            names = [x[j] for j in candidates(units) if x[j] in pool
                     and 0<j<len(x)-128 and 97<=units[j-1][-1]<=122]
            narrow = sorted(set(names))
            r["narrow"] = None
            if t in narrow and len(narrow)>=2:
                r["narrow"] = {q:narrow[int(np.argmax(z[narrow]))]==t for q,z in logits.items()}
                r["narrow"].update(earliest_old=names[0]==t,latest_old=names[-1]==t,
                                   most_old=Counter(reversed(names)).most_common(1)[0][0]==t)
            summaries.append(r)
    if expected:
        raise ValueError("missing examples")
    out = {"sizes":dict(Counter(r["choices"] for r in summaries))}
    for tag,n in (("all",1),("ambiguous",2)):
        cases = [r for r in summaries if r["choices"]>=n]
        out[tag] = dict(n=len(cases),**{k:sum(r[k] for r in cases)
                        for k in summaries[0] if k not in ("choices","narrow")})
    hard = [r["narrow"] for r in summaries if r["narrow"] is not None]
    out["narrow"] = dict(n=len(hard))
    if hard:
        out["narrow"].update({k:sum(r[k] for r in hard) for k in hard[0]})
    return out


def count(values,answer,guess,pool):
    values["opportunities"] += 1
    values["actual"] += int(answer in pool)
    values["proposed"] += int(guess in pool)
    values["correct"] += int(guess==answer and answer in pool)
    values["ordinary_correct"] += int(guess==answer)


def unselected(docs,models):
    # At each position construct the pool without consulting the next ID.
    # Membership concerns tokens. The next token could begin a longer word.
    codec = models["span"].codec
    rows = [ids[:256] for doc in docs if len(ids:=codec.encode(doc))>=256][:512]
    if len(rows)!=512:
        raise ValueError("long cohort")
    counts = {k:Counter(opportunities=0,actual=0,proposed=0,correct=0) for k in models}
    echo = hits = 0
    for row in rows:
        outputs = {k:m.forward([BOS]+row[:-1]).argmax(1) for k,m in models.items()}
        units = [codec.raw[t] for t in row]
        early = []
        for i in range(128,256):
            j = i-129
            if j>=0 and WORD.fullmatch(units[j]) and not ALPHA.match(units[j+1]):
                early.append(row[j])
            pool = set(early).difference(row[i-128:i])
            if not pool:
                continue
            echo += 1
            latest = next(t for t in reversed(early) if t in pool)
            hits += int(latest==row[i])
            for k,out in outputs.items():
                count(counts[k],row[i],int(out[i]),pool)
    return dict(documents=len(rows),positions=128*len(rows),opportunities=echo,
                latest_old_correct=hits,models=counts,
                tokens_sha256=sha256(np.asarray(rows,dtype="<u2").tobytes()).hexdigest())


def run():
    docs = stories()
    models = {k:verified(HERE/"checkpoints"/k) for k in ("span","duration")}
    result = dict(selected=selected(docs,models),unselected=unselected(docs,models))
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"copy_check.json",result)
    print(result)


if __name__=="__main__":
    run()
