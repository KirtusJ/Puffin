"""Compare candidate ranking while holding prompts, draws and seeds fixed."""
import argparse
import json
from pathlib import Path
import random

from data import ROOT, training
from evaluate import overlap
from frames import Frames
from generate import Writer, Model, DEFAULT, native


def masked(records):
    rng = random.Random(41287)
    pairs = list(records)
    rng.shuffle(pairs)
    flags = [True,False]*(len(pairs)//2)
    rng.shuffle(flags)
    return [(p["prompt"],p["frames" if f else "word"],p["word" if f else "frames"],
             "A" if f else "B") for p,f in zip(pairs,flags,strict=True)]


def run(model,prompts,engine):
    writer = Writer(model,engine,archive=True)
    aux = Frames()
    rows = []
    for p in prompts:
        writer.frames = None
        a = writer.draw(p,17,drafts=64)
        writer.frames = aux
        b = writer.draw(p,17,drafts=64)
        rows.append(dict(prompt=p,word=a,frames=b))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts",type=Path,default=Path(__file__).with_name("evidence")/"prefixes.txt")
    ap.add_argument("--emperor",action="store_true")
    args = ap.parse_args()
    prompts = args.prompts.read_text(encoding="utf-8").strip().splitlines()
    if len(prompts) != 16 or len(set(prompts)) != 16:
        raise ValueError("expected sixteen distinct prefixes")
    engine = native() if args.emperor else None
    rows = run(Model.load(DEFAULT),prompts,engine)
    counts = overlap([dict(direct=r["word"],selected=r["frames"]) for r in rows],training()[0])
    report = dict(records=rows,word=counts["direct"],frames=counts["selected"])
    output = ROOT/"out"/("second-native.json" if engine else "second-portable.json")
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="ascii",newline="\n")
    if engine:
        print("Emperor calls",engine.calls)
