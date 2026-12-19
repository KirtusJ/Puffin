"""Run the locked prompt grid. The source of the prompts is the protocol."""
import argparse
import json
from pathlib import Path
import random

from generate import DEFAULT, Model, Writer, native, ROOT


def prompts():
    source = Path(__file__).with_name("PROTOCOL.md").read_text(encoding="utf-8")
    return source.split(chr(96)*3+"text\n")[1].split(chr(96)*3)[0].strip().splitlines()


def run(m, engine):
    w = Writer(m, engine, archive=True)
    records = []
    for prompt in prompts():
        for seed in (1, 2, 3):
            records.append(dict(prompt=prompt, seed=seed, direct=w.draw(prompt,seed,True),
                                selected=w.draw(prompt,seed,drafts=32)))
    return records


def masked(records):
    rng = random.Random(28120)
    pairs = [rec for rec in records if rec["seed"] == 1]
    rng.shuffle(pairs)
    flags = [False,True]*(len(pairs)//2)
    rng.shuffle(flags)
    return [(pair["prompt"],pair["selected" if flag else "direct"],
             pair["direct" if flag else "selected"], "A" if flag else "B")
            for pair, flag in zip(pairs, flags, strict=True)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emperor", action="store_true")
    args = ap.parse_args()
    engine = native() if args.emperor else None
    records = run(Model.load(DEFAULT), engine)
    out = ROOT/"out"
    dest = out/("native.json" if engine else "portable.json")
    dest.write_text(json.dumps(records, indent=2)+"\n", encoding="ascii", newline="\n")
    if engine:
        print("Emperor calls",engine.calls)
    print(dest)
