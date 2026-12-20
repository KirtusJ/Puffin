"""Offline consistency check of the serialized trials. Optional generation replay."""
import argparse
from hashlib import sha256
import json
import math
from sys import float_info

from inference import HERE,verified
from student import Student,LINKS,CONTROLS
from links_score import card,summarize
from tokens import V

D=HERE/"evidence/links"
TIE_TOL=1e-12


def load(file):
    return json.loads((D/(file+".json")).read_bytes())


def require(ok,*what):
    if not ok:
        raise ValueError(*what)


def check_readings(tables,count,*,balanced=False):
    """Check links_score.single rows before any column can be averaged or discarded."""
    # links_challenge.prepare orders the cells by target, then recency. The main
    # release omits target sides, but every arm must agree on a side inferred by a tie.
    targets=[int(i>=count//2) if balanced else None for i in range(count)]
    split="balanced" if balanced else "main"
    for key,rows in tables.items():
        require(type(rows) is list and len(rows)==count,"reading count",split,key)
        for i,row in enumerate(rows):
            where=(split,key,i)
            require(type(row) is list and len(row)==8,"reading shape",*where)
            bits,forced,first,full,swapped,exchange,short,switch=row
            require(all(type(x) in (float,int) and 0<=x<=float_info.max
                        for x in (bits,full,exchange,short)),"invalid loss",*where)
            require(all(type(x) is int and x in (0,1) for x in (forced,first,swapped,switch)),
                    "invalid flag",*where)
            # Exchange reverses the target. The predicted name changes exactly
            # when the two correctness flags agree.
            require(switch==(forced==swapped),"exchange switch",*where)
            for loss,hit,flip in ((bits,forced,False),(exchange,swapped,True)):
                if loss!=1 and hit==(loss<1):
                    continue
                # Equal logits can round a few ulps away from one bit. Infer
                # a tie only when a strict ordering cannot explain the flag.
                # argmax picks the first candidate even after exchange.
                require(abs(loss-1)<=TIE_TOL,"pair accuracy",*where)
                target=hit if flip else 1-hit
                require(targets[i] in (None,target),"tie target",*where)
                targets[i]=target
            require(bits<=full+1e-8,"vocabulary loss",*where)
            if first:
                # At a tie the two argmax calls can use different orders (token
                # IDs versus alphabetical names). No other token beats a winner.
                require(bits<=1+TIE_TOL and full<=math.log2(2**bits+V-2)+1e-8,
                        "vocabulary winner",*where)
            elif bits<1-TIE_TOL:
                # A strict pair winner that loses overall needs at least one
                # more token with probability at least that of the target.
                require(full+1e-8>=math.log2(2**bits+1),"vocabulary miss",*where)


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
    check_readings({k:d["readings"] for k,d in data["arms"].items()},768)
    challenge=load("challenge")
    require(len(challenge["docs"])==len(set(challenge["docs"]))==384 and
            set(challenge["docs"]).isdisjoint(ids),"balanced document overlap")
    require(set(challenge["readings"])==set(samples),"balanced arms")
    check_readings(challenge["readings"],384,balanced=True)
    result=summarize(data)
    for key,d in data["arms"].items():
        m=verified(HERE/"checkpoints/span") if key=="span" else Student(key)
        require(d["weights"]==m.weights_sha256,"weights",key)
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
