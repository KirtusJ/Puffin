"""Offline tests. Fail explicitly under python -O. No API access required."""
import argparse
from pathlib import Path
import random
import tempfile
import zlib

from data import ROOT
import generate
from generate import ORDER, K, Writer
from model import Model, DEFAULT, START, END, UNK, MASS, fit
import ratings


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def rejects(fn):
    try:
        fn()
    except (ValueError,zlib.error):
        return
    raise RuntimeError("accepted malformed file or prompt")


def fixture():
    sentences = ["One bird ran away. Two birds ran home.",
                 "Two birds sat still. One bird sat still."]*7
    tiny = fit(sentences)
    need(tiny.encode(["never_seen"]) == [UNK],"OOV")
    need(not any(END in h for h in tiny.rows), "boundary leaked")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"tiny.rbw"
        tiny.save(file)
        reloaded = Model.load(file)
        raw = file.read_bytes()
        for s in [b"", raw[:-1], raw+b"x", b"RBX2"+raw[4:], raw[:7]+bytes([raw[7]^1])+raw[8:]]:
            file.write_bytes(s)
            rejects(lambda:Model.load(file))
        for hist in [(),(START,),*tiny.rows]:
            want = tiny.weights(hist,ORDER,K)
            need(min(want)>0 and sum(want)==MASS,"normalization")
            need(want == [reloaded.mass(hist,t,ORDER,K) for t in range(len(tiny.forms))],"single token")
    w = Writer(tiny)
    rejects(lambda:w.draw("!?",1))
    rejects(lambda:w.draw("word "*65,1))
    need(w.draw("One bird ran away Two birds ran home",1) is None,"eight-word rejection")
    need(ratings.report()["first"]["joint"]["candidate"]==10,"first vote tally")
    need(ratings.report()["excluding_dev"]["joint"]["candidate"]==9,"fresh vote tally")


def trained(use_engine):
    from frames import Frames, AUX
    from samples import run
    from compare import run as compare
    facts = ratings.read("artifacts.json")
    m = Model.load(DEFAULT)
    need(DEFAULT.read_bytes()[4:36].hex()==facts["word"]["logical_sha256"],"word counts differ")
    need(AUX.read_bytes()[36:68].hex()==facts["frames"]["logical_sha256"],"frame counts differ")
    before = DEFAULT.read_bytes()
    rng = random.Random(271)
    contexts = list(m.rows)
    for h in rng.sample(contexts,50):
        weights=m.weights(h,ORDER,K)
        need(min(weights)>0 and sum(weights)==MASS,"trained normalization")
        for i in (END,UNK,weights.index(max(weights)),rng.randrange(len(weights))):
            need(weights[i]==m.mass(h,i,ORDER,K),"trained mass")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/"changed"
        f.write_bytes(AUX.read_bytes()[:-10])
        rejects(lambda: Frames(f))
        rejects(lambda: Frames(AUX,f))
    e = generate.native() if use_engine else None
    expected = ratings.read("samples.json")
    need(run(m,e)==expected,"first grid")
    if e:
        need(e.calls==62657,"first page count")
    second = ratings.read("second.json")
    prompts = (ratings.EVIDENCE/"prefixes.txt").read_text(encoding="utf8").splitlines()
    need(compare(m,prompts,e)==second["records"],"second grid")
    if e:
        need(e.calls==62657+37052,"second page count")
    need(DEFAULT.read_bytes()==before,"model mutated")
    print("Two prompt grids reproduced, 50 context checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained",action="store_true")
    parser.add_argument("--emperor",action="store_true")
    args = parser.parse_args()
    fixture()
    print("Fixture, normalization, ratings and adverse checks passed")
    if args.trained or args.emperor:
        trained(args.emperor)
