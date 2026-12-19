"""Replay panel aggregation, name isolation and contiguous phrase overlap."""
from collections import Counter
import json

from corpus import TOPICS,WORDS,OUT,read,split
from panel import HERE,NAMES,grid
from calibration import controls


def windows(words,n):
    for i in range(len(words)-n+1):
        yield tuple(words[i:i+n])


def measure():
    panel=grid()
    source=HERE/"evidence"
    if panel!=[json.loads(s) for s in (source/"grid.jsonl").read_text().splitlines()]:
        raise ValueError("different generation")
    votes=json.loads((source/"votes.json").read_bytes())
    for rows in votes.values():
        if len(rows)!=6 or any(len(r)!=32 for r in rows):
            raise ValueError("missing ratings")
    marks=[]
    for i,r in enumerate(panel):
        a,b=[votes[k][i//32][i%32] for k in "AB"]
        marks.append((a,b))
    result={}
    for label,idx in [("trained",[i for i,r in enumerate(panel) if not r["uniform"]]),
                      ("matched",[i for i,r in enumerate(panel) if not r["uniform"] and r["seed"]<=2]),
                      ("uniform",[i for i,r in enumerate(panel) if r["uniform"]])]:
        def ok(j):
            return marks[j]==("111","111")
        result[label]=dict(
            n=len(idx),both=[sum(all(m[t]=="1" for m in marks[i]) for i in idx) for t in range(3)],
            joint=sum(ok(i) for i in idx),different_votes=sum(marks[i][0]!=marks[i][1] for i in idx),
            passed={t:sum(ok(i) for i in idx if panel[i]["topic"]==t) for t in TOPICS},
            texts=len(set(panel[i]["text"] for i in idx)),
            paths=len(set(tuple(panel[i]["actions"]) for i in idx)),
            issues=[[panel[i]["batch"],panel[i]["id"],*marks[i]] for i in idx if not ok(i)])
    paired={(r["topic"],r["seed"]):r for r in panel if r["uniform"]}
    compared=[(r,paired[r["topic"],r["seed"]]) for r in panel if not r["uniform"] and r["seed"]<=2]
    result["changed"]=sum(r["text"]!=alt["text"] for r,alt in compared)
    result["calibration"]={k:dict(Counter(kind for (kind,_),vote in zip(
        controls(),rows[-1],strict=True) if vote=="111")) for k,rows in votes.items()}
    names=set(x.lower() for x in NAMES)
    for item in read("train"):
        if names.intersection(WORDS.findall(item.decode().casefold())):
            raise ValueError("name reuse")
    result["names_absent"]=len(names)
    fit=split()[0]
    for n in [5,8]:
        counts=Counter(k for r in panel if not r["uniform"]
                       for k in windows(WORDS.findall(r["text"].casefold()),n))
        seen=set()
        for *_,s in fit:
            seen.update(k for k in windows(WORDS.findall(s),n) if k in counts)
        result[f"reuse{n}"]=[sum(counts[k] for k in seen),counts.total()]
    return result


if __name__=="__main__":
    scores=measure()
    (OUT/"panel.json").write_text(json.dumps(scores,indent=2)+"\n",encoding="ascii",newline="\n")
    print(scores)
