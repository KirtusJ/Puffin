"""Offline check of all shipped completions and the three rating tables."""
from collections import Counter
from hashlib import sha256
import json
from paired import summarize
from inference import HERE,verified


def need(ok,tag):
    if not ok:
        raise ValueError(tag)


def table(path):
    return json.loads((HERE/"evidence"/path).read_bytes())


def grade(v,n):
    need(set(v)=={"A","B"},"reviewers")
    a,b=v["A"],v["B"]
    need(len(a)==len(b)==n and all(len(x)==3 and not set(x)-set("01") for x in a+b),"ratings")
    return [sum(x[i]==y[i]=="1" for x,y in zip(a,b)) for i in range(3)],sum(
        x==y=="111" for x,y in zip(a,b))


def run():
    base=verified(HERE)
    alt=verified(HERE/"experimental/openings")
    results=table("generalization.json")
    samples=[json.loads(s) for s in (HERE/"evidence/samples.jsonl").read_bytes().splitlines()]
    need(len(samples)==128 and dict(Counter(x["stop"] for x in samples))==results["stops"],"samples")
    for i,row in enumerate(samples):
        extra,stop=base.legacy_four(row["prompt"],1001+i)
        need(row["index"]==i and row["seed"]==1001+i and len(row["prompt"].split())==8 and
             extra==row["continuation"].encode() and stop==row["stop"],("sample",i))
    for name in ("votes.json","diagnostic.json"):
        r=table(name)
        need(grade(r["votes"],32)==(r["both"],r["joint"]),name)
        if name=="diagnostic.json":
            need(len(r["rows"])==32,"diagnostic")
            for i,row in enumerate(r["rows"]):
                extra,stop=base.legacy_four(row["prompt"],1001+i)
                need(extra==row["extra"].encode() and stop==row["stop"],("diagnostic",i))
    paired=table("paired.json")
    grade(paired["votes"],64)
    digest=sha256((HERE/"experimental/openings/direct.rbt").read_bytes()).hexdigest()
    need(digest==paired["training"]["checkpoint"],"experimental weights")
    need(len(paired["rows"])==64,"panel length")
    need(summarize(paired)==paired["summary"],"paired result")
    for i in range(32):
        pair=sorted([r for r in paired["rows"] if r["pair"]==i],key=lambda r:r["arm"])
        need([r["arm"] for r in pair]==[0,1] and pair[0]["prompt"]==pair[1]["prompt"],"pair")
        for engine,row in zip((base,alt),pair):
            extra,stop=engine.legacy_four(row["prompt"],4811+i)
            need(extra==row["extra"].encode() and stop==row["stop"],("pair",i))
    print("224 completions reproduced. Archived ratings agree with three summaries.")


if __name__=="__main__":
    run()
