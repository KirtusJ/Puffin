"""Offline release checks. NumPy only. --draws replays every continuation."""
import argparse
from hashlib import sha256
import json
import math
import struct

import numpy as np

from inference import HERE,verified
from student import Student, SIZE, DATA
from tokens import BOS

ROOT=DATA.parent
ARMS=("span","natural","association","full","varied")


def need(predicate,label):
    if not predicate:
        raise ValueError(label)


def read(file):
    return json.loads((ROOT/file).read_bytes())


def check_decisions(name):
    res=read(name+"-ownership.json")
    need(res["filler_tokens"]>=128 and res["unique"]==1440,name)
    for style in ("owned","repeat","transfer"):
        for length in ("near","far"):
            key=style+"-"+length
            v=res["groups"][key]
            b=(ROOT/(name+"-"+key+".bin")).read_bytes()
            need(len(b)==144 and max(b)<=2 and sha256(b).hexdigest()==v["sha256"],key)
            rows=np.frombuffer(b,np.uint8).reshape(36,4)
            hit=rows==[1,2,2,1]
            need(v["rows"]==36 and v["complete"]==int(hit.all(1).sum())==0,key)
            need(v["correct"]==int(hit.sum()),"scored choices")
            need(v["first"]==int((rows==(2 if style=="transfer" else 1)).sum()),"first")


def check_distillation():
    report=read("distillation/result.json")
    need(report["student_parameters"]==SIZE,"size")
    need(report["manifest"]==sha256((DATA/"manifest.json").read_bytes()).hexdigest(),"manifest")
    manifest=read("distillation/manifest.json")
    need(len(manifest)==len(set(m[0] for m in manifest))==len(set(m[3] for m in manifest))==2048,"duplicates")
    census=b"".join(struct.pack("<IHH",i,r[1],r[2]) for i,r in enumerate(manifest))
    need(census==(DATA/"census.bin").read_bytes(),"census")
    need(all(1<=r[2]<=256 for r in manifest),"target lengths")
    need(report["orders"]["802"]["order"]!=report["orders"]["803"]["order"],"shuffle")
    for seed in ("802","803"):
        rec=report["orders"][seed]
        costs=read("distillation/costs-"+seed+".json")
        need(rec["targets"]==sum(r[2] for r in manifest),"target sum")
        for arm in ("teacher","initial","mixed","hard","shuffled"):
            bpt=math.fsum(costs[arm])/131072
            need(len(costs[arm])==512 and abs(bpt-rec["bpt"][arm])<1e-10,"bpt")
            need(abs(2**bpt-rec["perplexity"][arm])<1e-9,"perplexity")
        passed=True
        for arm in ("hard","shuffled","teacher"):
            delta=(np.asarray(costs[arm])-costs["mixed"])/256
            ids=np.random.default_rng(428).integers(512,size=(4000,512))
            expected=np.quantile(delta[ids].mean(1),[.025,.975])
            stats=rec["gain"][arm]
            need(np.allclose(expected,stats["interval"],rtol=0,atol=1e-10),"bootstrap")
            need(abs(delta.mean()-stats["change"])<1e-10 and stats["tokens"]==131072,"delta")
            if arm!="teacher":
                passed=passed and expected[0]>0
        need(rec["pass"]==bool(passed),"decision")
    for arm in ("hard","mixed"):
        student=Student(arm)
        # Compare directly with full-row logits recorded by the training implementation.
        reference=read("distillation/probe.json")[arm]
        values=student.forward([BOS,*range(128)],last=True)[0]
        need(len(reference)==len(values)==1280,"probe")
        need(np.max(np.abs(np.asarray(reference)-values))<5e-5,"student independent logits")


def run(draws):
    result=read("reconstruction.json")
    need(result["unique"]==4992,"reconstruction")
    for frame,r in result["frames"].items():
        need(r["complete"]==0 and not r["discrete_changes"] and
             not r["sign_changes"] and r["max_delta"]<1e-4,frame)
    trials=read("swaps.json")
    for case,expected in {"seen-176-0":124,"seen-176-1":0,"withheld-176-0":4}.items():
        need(trials[case]["association"]["top"]["complete"]==expected,case)
    sequences=read("draws.json")+read("more-draws.json")
    for name in ARMS:
        path=HERE/("checkpoints/span" if name=="span" else "experimental/"+name)
        m=verified(path)
        if name!="span":
            fit=json.loads((path/"fit.json").read_bytes())
            need(fit["final"]==m.weights_sha256 and fit["parent"]==read("distillation/result.json")["teacher"],name)
            data=read("full.json" if name in ("full","varied") else "text.json")
            need(fit["text_sha256"]==data["sha256"] and fit["natural"]==data["targets"],"target identity")
        check_decisions(name)
        examples=[r for r in sequences if r["model"]==name]
        need([r["seed"] for r in examples]==list(range(27100,27116)),name)
        for r in examples:
            raw=bytes.fromhex(r["hex"])
            need(raw.decode(errors="replace")==r["text"],"decode")
            if draws:
                actual,tokens,stop=m.sample(r["prompt"].encode(),r["seed"],192)
                need((raw,r["tokens"],r["stop"])==(actual,len(tokens),stop),"generation")
    check_distillation()
    print("Recall records, training provenance, 30 decision streams and student probes passed.")
    if draws:
        print("Replayed all 80 continuations.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--draws",action="store_true")
    run(p.parse_args().draws)
