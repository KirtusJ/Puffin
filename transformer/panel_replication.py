"""Masked per-document comparison using a fresh validation cohort and the same reader rubric."""
import json
from random import Random

from panel_span import RUBRIC, scores
from windows import RUN


def questions(rows):
    lookup = [(arm,i) for i in range(16) for arm in ("extended","prior_extended")]
    Random(7331).shuffle(lookup)
    for arm,i in lookup:
        text=rows[i]["prompt"]+rows[i][arm]["text"]
        yield arm,i,(RUBRIC+text+"\n").encode("utf8")


def prepare(folder):
    output=folder/"panel"
    output.mkdir(exist_ok=True)
    rows=json.loads((folder/"evaluation/unfiltered.json").read_bytes())
    for k,(_,_,q) in enumerate(questions(rows)):
        (output/f"{k}.txt").write_bytes(q)


def summarize(records):
    items={}
    result={}
    for r in records:
        items.setdefault(r["arm"],[]).append(r)
    if set(items)!={"extended","prior_extended"}:
        raise ValueError("arms")
    for key in items:
        result[key]=scores(sorted(items[key],key=lambda x:x["sample"]))
    return result


if __name__=="__main__":
    prepare(RUN/"duration")
