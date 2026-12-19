"""Read-only verification of the paired-context packets. Requires only NumPy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random

import numpy as np

from context_test import paired
from inference import HERE, verified
from panel_span import scores
from panel_replication import summarize, questions
from windows import BASE


def require(ok, field):
    if not ok:
        raise ValueError(field)


def load(folder, name):
    return json.loads((folder/name).read_bytes())


def verify(replication=False, replay=False):
    d=HERE/"evidence"/("duration" if replication else "span")
    weights=HERE/"checkpoints/duration" if replication else HERE/"checkpoints/span"
    ctrl=HERE/"experimental/matched"
    parent=HERE/"checkpoints/span" if replication else BASE
    fit=load(weights,"fit.json")
    require(fit["final"]==sha256((weights/"direct.rbt").read_bytes()).hexdigest(),"weights")
    require(fit["initial"]==sha256((parent/"direct.rbt").read_bytes()).hexdigest(),"parent")
    require(fit["updates"]==fit["timing"][-1]["update"]==3584,"schedule")
    require(fit["timing"][-1]["targets"]==fit["windows"]["targets"],"target count")
    if not replication:
        control=load(ctrl,"fit.json")
        require(control["windows"]==fit["windows"] and control["initial"]==fit["initial"],"matching")
        require(control["final"]==sha256((ctrl/"direct.rbt").read_bytes()).hexdigest(),"control")
    result=load(d,"results.json")
    docs=load(d,"documents.json")
    require(len(docs)==result["documents"]==512 and len(set(r["doc"] for r in docs))==512,"document cohort")
    for key in ("donor","order","permuted","local","reset"):
        effect=paired([r[key]-r["intact"] for r in docs],[r["byte_count"] for r in docs])
        require(result["context"][key]==effect,key)
    for key,rows in (("absent",docs),("absent_unique",[r for r in docs if r["no_match"]])):
        effect=paired([r["absent_delta"] for r in rows],[r["absent_bytes"] for r in rows])
        require(result["context"][key]==effect,key)
    require(sum(not r["no_match"] for r in docs)==result["context"]["target_matches"],"overlap")
    rolling=load(d,"rolling.json")
    require(rolling["documents"]==512 and rolling["bytes"]==sum(s["scores"]["bytes"][1] for s in docs),"rolling cohort")
    for k in ("control","reset","full"):
        stored=rolling[k+"_by_block"]
        require(len(stored)==8 and abs(stored[-1]-result["stories"]["last"]["long" if k=="reset" else k])<1e-5,"rolling "+k)
        if k!="full":
            require(abs(rolling[k]-rolling["full"]-rolling[k+"_minus_full"]["change"])<1e-10,"rolling change")
    require(abs(rolling["full"]-result["stories"]["later"]["full"])<1e-5,"rolling intact")
    for k in ("begin","later","last"):
        sizes=[s["scores"]["tail_bytes"] if k=="last" else s["scores"]["bytes"][int(k=="later")] for s in docs]
        table=result["stories"][k]
        for name in docs[0]["scores"][k]:
            mean=sum(r["scores"][k][name] for r in docs)/sum(sizes)
            require(abs(table[name]-mean)<1e-10, (k,name))
            if name+"_minus_candidate" in table:
                comp="long" if k=="begin" else "full"
                effect=paired([s["scores"][k][name]-s["scores"][k][comp] for s in docs],sizes)
                require(effect==table[name+"_minus_candidate"],"paired "+name)
    readings=load(d,"ratings.json")
    free=load(d,"unfiltered.json")
    require(len(free)==32,"free cohort")
    require(readings["summary"]==(summarize if replication else scores)(readings["ratings"]),"votes")
    if replication:
        for record,(arm,i,q) in zip(readings["ratings"],questions(free),strict=True):
            require((record["sample"],record["arm"],record["question_sha256"])==
                    (i,arm,sha256(q).hexdigest()),"masked request")
    else:
        order=list(range(16))
        Random(95017).shuffle(order)
        require(readings["order"]==order,"reader permutation")
    models=dict(initial=verified(parent),control=verified(ctrl),long=verified(weights))
    models["extended"]=models["long"]
    if replication:
        models["prior_extended"]=models["initial"]
    require(set(models)==set(result["free"]),"sample arms")
    for k,m in models.items():
        stops=Counter()
        total=dup=0
        for i,row in enumerate(free):
            entry=row[k]
            raw=bytes.fromhex(entry["hex"])
            require(row["seed"]==7351+i and raw.decode("utf8","backslashreplace")==entry["text"],"decode")
            if k.endswith("extended"):
                short=row["initial" if k=="prior_extended" else "long"]
                require(raw.startswith(bytes.fromhex(short["hex"])) and short["count"]<=entry["count"],"shared draw")
            if replay:
                b,t,why=m.sample(row["prompt"].encode(),row["seed"],192 if k.endswith("extended") else 96)
                require((b,len(t),why)==(raw,entry["count"],entry["stop"]),("sample",k,i))
            words=entry["text"].casefold().split()
            grams=[tuple(words[j:j+4]) for j in range(len(words)-3)]
            dup+=len(grams)-len(set(grams))
            total+=len(grams)
            stops[entry["stop"]]+=1
        require(result["free"][k]==dict(stops=dict(stops),repeated_fourgrams=dup,fourgrams=total),k)
    print(d.name,len(docs),"documents",32*len(models),"samples", "regenerated" if replay else "record checks")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--samples",action="store_true",help="also regenerate all raw output bytes")
    ap.add_argument("--duration",action="store_true")
    args=ap.parse_args()
    verify(args.duration,args.samples)
