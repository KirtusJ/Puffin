"""Decode published binary ratings under the original masked permutations."""
from collections import Counter
from pathlib import Path
import json

import samples
import compare

EVIDENCE = Path(__file__).with_name("evidence")


def read(name):
    return json.loads((EVIDENCE/name).read_bytes())


def count(pairs, ratings, drop=()):
    joint, individual_a, individual_b, agree = Counter(), Counter(), Counter(), 0
    for (prompt, a, b, winner), ra, rb in zip(pairs, ratings["A"], ratings["B"], strict=True):
        if prompt in drop:
            continue
        for values in (ra,rb):
            if len(values)!=4 or not set(values) <= set("01") or (a==b and values[:2]!=values[2:]):
                raise ValueError(prompt, values)
        agree += sum(va == vb for va,vb in zip(ra,rb))
        for i,tag in [(0,"A"),(2,"B")]:
            key = "candidate" if tag == winner else "control"
            votes = (ra[i:i+2]=="11",rb[i:i+2]=="11")
            individual_a[key] += votes[0]
            individual_b[key] += votes[1]
            joint[key] += all(votes)
        joint["pairs"] += 1
        joint["changed"] += a != b
    return dict(joint=dict(joint), reviewer_a=dict(individual_a), reviewer_b=dict(individual_b),
                agreed_binary_grades=agree)


def report():
    ratings = read("ratings.json")
    r1 = samples.masked(read("samples.json"))
    r2 = compare.masked(read("second.json")["records"])
    return dict(first=count(r1,ratings["maskedEnglish"]), second=count(r2,ratings["maskedFrames"]),
                excluding_dev=count(r2,ratings["maskedFrames"],{"After the storm"}))


if __name__ == "__main__":
    print(json.dumps(report(),indent=2))
