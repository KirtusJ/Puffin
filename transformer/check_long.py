"""CPU-only consistency checks for archived results. Does not authenticate the experiments."""
import json
from pathlib import Path
from hashlib import sha256
from random import Random

import numpy as np

from inference import HERE,verified
from review03 import temperatures,witness

D=HERE/"evidence/longform"
BASE=HERE/"experimental/longform"


def read(name):
    return json.loads((D/(name+".json")).read_bytes())


def require(ok,label):
    if not ok:
        raise ValueError(label)


def paired(values):
    x=np.asarray(values)
    if not np.isfinite(x).all() or x.ndim!=1 or not len(x):
        raise ValueError("observations")
    g=np.random.default_rng(315)
    draws=x[g.integers(len(x),size=(5000,len(x)))].mean(1)
    return [x.mean(),*np.quantile(draws,[.025,.975])]


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0,equal_nan=False)


def check():
    fit=read("fit")
    roster=read("sources")
    models={k:verified(BASE/k) for k in ("local","long","guided","random")}
    models["span"]=verified(HERE/"checkpoints/span")
    counts={"spectator":155,"bacon":57,"stories":256}
    require(len({m.merges_sha256 for m in models.values()})==1,"vocabulary")
    require(fit["steps"]==384 and fit["essay_targets"]==768*1024 and fit["story_targets"]==161973,"exposures")
    require(models["local"].segment==256 and models["long"].segment is None,"barrier")
    docs=roster["docs"]
    hashes=[r[1] for group in docs.values() for r in group]+roster["story_fit"]
    require(len(set(hashes))==len(hashes),"duplicate digest")
    for k in ("local","long"):
        require(fit["sha256"][k]==models[k].weights_sha256,"fit")
    results=read("results")
    cross=read("cross")
    probe=read("probe")
    for name,size in counts.items():
        group=results[name]
        all_docs=group["whole"]
        keys=[r[0] for r in docs[name]]
        require(len(keys)==len(set(keys))==size and keys==all_docs["keys"],"coverage")
        for arm,seq in all_docs["costs"].items():
            require(len(seq)==size and np.isfinite(seq).all() and min(seq)>=0,"costs")
            same(np.mean(seq),all_docs["means"][arm])
        for label,est in all_docs["gaps"].items():
            a,b=label.split("-")
            same(est,paired(np.subtract(all_docs["costs"][a],all_docs["costs"][b])))
        if name=="stories":
            continue
        table=group["tail"]
        eligible=[r[0] for r in docs[name] if r[2]>=1024]
        require(list(table["rows"])==eligible and table["n"]==len(eligible),"eligibility")
        tail=table["rows"].values()
        require(sum("paragraphs" in r for r in tail)==table["n_paragraphs"],"paragraphs")
        for k in ("local","foreign","ablate","rotate","paragraphs"):
            vals=[r[k]-r["intact"] for r in tail if k in r]
            require(len(vals)==(table["n_paragraphs"] if k=="paragraphs" else len(tail)),"cell")
            same(table["summary"][k],paired(vals))
        curves=probe[name]["local_minus_long"]
        costs=cross[name]["tail_costs"]
        require(all(len(x)==len(eligible) for x in costs.values()),"contrast size")
        for label,est in cross[name]["contrasts"].items():
            a,b=label.split("-")
            same(est,paired(np.subtract(costs[a],costs[b])))
        for vec in (curves[-1],cross[name]["contrasts"]["local_local-long_long"]):
            np.testing.assert_allclose(vec,table["summary"]["local"],rtol=0,atol=2e-6)
        means=cross[name]["bin_means"]
        np.testing.assert_allclose(np.subtract(means["local_local"],means["long_long"]),
                                   np.array(curves)[:,0],rtol=0,atol=2e-6)
    generations=read("samples")
    require(len(generations)==12,"attempt count")
    for group in counts:
        group_rows=[e for e in generations if e["group"]==group]
        require([r["key"] for r in group_rows]==[r[0] for r in docs[group][:4]],"sample selection")
        for i,row in enumerate(group_rows):
            require(row["seed"]==4980+i and set(row["attempts"])=={"span","local","long"},"sampler")
            for k,v in row["attempts"].items():
                require(v["stop"] in ("window","limit","eos") and 0<=v["tokens"]<=896,"sample")
                require(sha256(v["text"].encode()).hexdigest()==v["sha256"],"sample bytes")
    require(len(read("maps"))==8,"maps")
    for r in read("maps"):
        for k in ("local","long"):
            require(r[k]["sha256"]==fit["sha256"][k],"map weights")
            a=np.array(r[k]["mass_before_640"])
            require(a.shape==(4,4) and (a>=0).all() and (a<=1.000001).all(),"weights")
            require(bool(a.any())==(k=="long"),"local mask")
    grade=read("grades")
    rng=Random(407)
    require(grade["orders"]==[rng.sample(["span","guided","random"],3) for i in range(4)],"blind order")
    students=read("students")
    for k,entry in students["models"].items():
        require(entry["sha256"]==models[k].weights_sha256,"student")
    require(students["labels"]["guided"]==sum((t["ids"] for t in read("ballot")["teachers"]),[]),"votes")
    for name,entry in read("roles").items():
        require(entry["rows"]==420 and entry["counts"][2:]==[0,0,0],"transfer")
    bound=read("review")
    require(bound["multiplicity"]==witness(),"multiplicity")
    cal=temperatures()
    for k in ("raw","common","refit","exchanged"):
        same(cal[k],bound["calibration"][k])
    print("468 documents, 205 extended windows, 36 samples, 8 maps, 2 lesson arms, 2 long arms")


if __name__=="__main__":
    check()
