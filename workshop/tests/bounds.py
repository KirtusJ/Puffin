"""Value and replay controls for the two statistical models. Run after training."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json
import sys
import zlib
import struct

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/d) for d in ("english","lm")]
from frames import Frames,DEFAULT,AUX
from generate import Writer
from model import Model
import host
import ratings
from compare import masked


def reject(test):
    try:
        test()
    except ValueError:
        return
    raise RuntimeError("bad input accepted")


def check(test):
    if not test:
        raise ValueError("check failed")


def run():
    f=Frames()
    check(f.tags["bed"]=="ed" and f.tags["red"]=="ed")
    example="under the bed and found a big pile of leaves".split()
    check(f.adjust(example)<f.adjust(example,True)-1.5 and not f.subject(example,4))
    check(f.subject("under the bridge a boy sat".split(),5))
    check(f.subject("the red ball rolled".split(),3))
    check(f.subject("in winter she ran home".split(),3))
    check(f.subject("at night he saw a star".split(),3))
    check(not f.subject("in the middle of the park and ran".split(),7))
    for phrase in ["a girl who liked cats", "he knew where to go", "she showed him how to swim"]:
        a=phrase.split()
        check(f.adjust(a)>f.adjust(a,True)+1.2)
    reject(lambda:Writer(Model.load(DEFAULT)).draw("one-two 365",17))
    with TemporaryDirectory() as folder:
        path=Path(folder)/"fixture"
        def malformed(body,frame=False):
            prefix=AUX.read_bytes()[:36] if frame else b"RBW2"
            path.write_bytes(prefix+sha256(body).digest()+zlib.compress(body))
            reject(lambda:Frames(path) if frame else Model.load(path))
        for body in (b"",b"[",b"[[],[]]",b"[{},{}]",b"["*1200+b"]"*1200,
                     b'[{"bed":"ed"},{"^":{"ed":-24}}]',b'[{"bed":"ed"},{"^":{"ed":true}}]',
                     b'[{"bed":"ed"},{"^":{"ed":2,"ed":1}}]',b'[{"bed":"ed"},{"^":{"?":1}}]'):
            malformed(struct.pack("<I",len(body))+body,True)
        for body in (b"",struct.pack("<III",99,1,0),struct.pack("<III",1,1,0)+b"\xff",
                     struct.pack("<III",1,1,0)+b"{"):
            malformed(body)
        vocab=json.dumps(["<end>","<unk>"]+["w"+chr(97+i//26)+chr(97+i%26) for i in range(260)]).encode()
        def row(n):
            return (struct.pack("<III",len(vocab),1,0)+vocab+struct.pack("<BH",0,n)
                    +b"".join(struct.pack("<HI",i,2**32-1) for i in range(n)))
        malformed(row(257))
        valid=row(256)
        path.write_bytes(b"RBW2"+sha256(valid).digest()+zlib.compress(valid))
        check(Model.load(path).rows[()].sums[-1]<1<<40)
        path.write_bytes(b"abcdefgh")
        reject(lambda:host.read_input(path,"c",7,None))
        reject(lambda:host.read_input(path,"d",host.LIMIT+1,None))
        reject(lambda:host.read_input(path.parent,"d",12,None))
        check(host.read_input(path,"c",4,4)==b"abcd")
    for p,n in [(-1,1),(0,-1),(9,2),(2**32,15)]:
        reject(lambda:host.span(10,p,n))
    host.span(10,9,1)
    pairs=masked(ratings.read("second.json")["records"])
    marks=ratings.read("ratings.json")["maskedFrames"]
    results=[]
    for (prompt,a,b,side),x,y in zip(pairs,marks["A"],marks["B"],strict=True):
        if prompt=="After the storm":
            continue
        flags=[x[i:i+2]==y[i:i+2]=="11" for i in (0,2)]
        results.append(tuple(flags if side=="A" else flags[::-1]))
    check((results.count((True,False)),results.count((False,True)))==(3,0))
    print("Frame schema, location and question controls, native range, byte spans and 3:0 pairs passed.")


if __name__=="__main__":
    run()
