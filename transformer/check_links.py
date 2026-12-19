"""Offline consistency check of the serialized trials. Optional generation replay."""
import argparse
from hashlib import sha256
import json
import math

from inference import HERE,verified
import numpy as np

from student import Student,LINKS,CONTROLS
from links_score import card,summarize

D=HERE/"evidence/links"


def load(file):
    return json.loads((D/(file+".json")).read_bytes())


def require(ok,*what):
    if not ok:
        raise ValueError(*what)


def compare(a,b):
    if isinstance(a,dict):
        require(set(a)==set(b),"fields")
        for k,v in a.items():
            compare(v,b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    elif type(a) is float:
        require(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),"numeric",a,b)
    else:
        require(type(a)==type(b) and a==b,"unequal",a,b)


def witness():
    state=load("witness")
    w=state["weights"]["tied"]
    a,b,c,d=w["lookup"]
    # Loose rational bounds avoid relying on the last bits of a matrix kernel.
    require(.65<a<.67 and .65<d<.67 and max(b,c)<-9.37 and -2.8<w["bias"]<-2.79,"margin")
    z=state["boundary"]
    require(z["table"]==w["lookup"] and z["bias"]==w["bias"],"weight table")
    require(z["minimum_match_logit"]>5 and z["maximum_miss_logit"]<-4.9,"wrong separation")
    miss=11*max(a,d)+max(b,c)+w["bias"]
    mass=1/(1+math.exp(-miss))
    compare([miss,mass,12*min(a,d)+w["bias"]],
            [z["maximum_miss_logit"],z["miss_mass"],z["minimum_match_logit"]])
    require(68*mass<.5<69*mass and z["first_duplicate_false_positive"]==69,"duplicates")
    require(state["adverse_rows"]==16384 and state["groups"]==128 and len(state["scores"])==6,"witness count")
    for key,row in state["scores"].items():
        require(row["tied_max"]==128 and row["tied_sum"]==(0 if key.endswith("_512") else 128),
                "aggregation",key)


def check(draws):
    splits=load("splits")
    ids=[]
    for k,n in [("fit",512),("test",768),("plain",512)]:
        require(len(splits[k]["ids"])==splits[k]["rows"]==n,"manifest",k)
        ids.extend(splits[k]["ids"])
    require(len(set(ids))==len(ids),"duplicate id")
    teacher=load("teacher")
    require(len(teacher["p_first"])==512 and all(0<=t<=1 for t in teacher["p_first"]),"teacher")
    require(splits["fit"]["sha256"]==teacher["fit"],"order")
    student=Student("mixed")
    for file,keys in (("fit_trace",LINKS),("control_trace",CONTROLS)):
        t=load(file)
        require(t["initial"]==student.weights_sha256 and t["steps"]==256 and
                t["tokens_per_pass"]==65650 and set(t["digests"])==set(keys),"training")
        require(t["teacher"]==sha256((D/"teacher.json").read_bytes()).hexdigest(),"soft labels")
    data=load("readings")
    samples=load("samples")
    require([r["doc"] for r in data["cases"]]==splits["test"]["ids"],"test order")
    labels=load("baselines")
    recent=labels["recent"]
    require(len(recent)==768 and sum(recent)==186 and sum(labels["unseen"])==9,"simple control")
    p=labels["recent_fit_add_one"]
    compare(-sum(math.log2(p if r else 1-p) for r in recent)/768,labels["recent_test_bits"])
    require(set(samples)==set(data["arms"])=={"mixed","span",*LINKS,*CONTROLS},"arms")
    result=summarize(data)
    for key,d in data["arms"].items():
        m=verified(HERE/"checkpoints/span") if key=="span" else Student(key)
        require(d["weights"]==m.weights_sha256,"weights",key)
        x=np.array(d["readings"])
        require(x.shape==(768,8) and np.isfinite(x).all() and (x>=0).all(),"observations")
        require(np.all(x[:,0]<=x[:,3]+1e-8) and (x[:,2]<=x[:,1]).all(),"vocabulary")
        require((x[:,1]==(x[:,0]<1)).all() and (x[:,4]==(x[:,5]<1)).all(),"accuracy")
        require(len(d["plain"])==512 and sum(y[1] for y in d["plain"])==427687,"plain")
        group=samples[key]
        require(len(group)==16,"draw count")
        for i,r in enumerate(group):
            raw=bytes.fromhex(r["hex"])
            prefix=bytes.fromhex(r["prefix_hex"])
            require(r["seed"]==1650+i and r["prefix_hex"]==samples["mixed"][i]["prefix_hex"],"prompt")
            require(raw.decode(errors="replace")==r["continuation"] and
                    prefix.decode(errors="replace")==r["prefix"],"text")
            if draws:
                text,tokens,stop=m.sample(prefix,r["seed"],128)
                grams=[tuple(tokens[j:j+4]) for j in range(len(tokens)-3)]
                require(text==raw and stop==r["stop"] and len(tokens)==r["tokens"] and
                        len(grams)-len(set(grams))==r["repeats"],"draw",key,i)
        result["arms"][key].update(repeated_fourgrams=sum(r["repeats"] for r in group),
                                   sample_tokens=sum(r["tokens"] for r in group))
    compare(result,load("scores"))
    compare(card(data,result),load("card"))
    from links_challenge import summarize as balanced,balanced_card
    challenge=load("challenge")
    require(len(challenge["docs"])==len(set(challenge["docs"]))==384 and
            set(challenge["docs"]).isdisjoint(ids),"balanced document overlap")
    require(set(challenge["readings"])==set(samples),"balanced arms")
    for rows in challenge["readings"].values():
        require(np.asarray(rows).shape==(384,8),"balanced observations")
    compare(balanced(challenge["readings"]),challenge["summary"])
    compare(balanced_card(challenge["summary"]),load("balance_card"))
    witness()
    print("384 disjoint balanced cases")
    print("8 checkpoints, 768 name cases, 512 ordinary windows, teacher alignment, paired summaries, witness bounds")
    if draws:
        print("128 draws replayed")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--draws",action="store_true")
    check(ap.parse_args().draws)
