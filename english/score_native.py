"""Check conditional masses on the actual native engine. Optional guest replay."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from data import evaluation, ROOT, sentences
from generate import ORDER, K
from model import DEFAULT, START, END, Model, MASS

HERE = Path(__file__).resolve().parent
IMAGE = (HERE/"share.emp").read_bytes()
if sha256(IMAGE).hexdigest() != "b57d851516f54dca28c198fbc5abc6e7c4556e5d90dfeab654aa95171ed4d726":
    raise ValueError("allocation image mismatch")


def packet(m, history, target):
    # Supply only counts and endpoints, independently of Model.components.
    fields = [MASS-len(m.forms)]
    for size in range(min(ORDER,len(history)), -1, -1):
        row = m.rows.get(history[-size:] if size else ())
        if row is None:
            continue
        j = bisect_left(row.ids, target)
        present = j < len(row.ids) and row.ids[j] == target
        fields.extend([row.sums[-1], K*len(row.ids) if size else 0, row.sums[j], row.sums[j+present]])
    fields.extend([1,0,0,0]*((21-len(fields))//4))
    return struct.pack("<21Q", *fields)


def run(model,docs):
    sys.path.insert(0,str(ROOT/"lm"))
    from host import Engine
    eng = Engine()
    digest = sha256()
    vectors = []
    steps = n = 0
    for doc in docs:
        for words in sentences(doc):
            hist = (START,)
            for token in model.encode(words)+[END]:
                data = packet(model, hist, token)
                out, cost = eng.run("share", IMAGE, data)
                # The scalar is outside the output string in this ABI.
                import ctypes as ct
                native = 1+int.from_bytes(ct.string_at(eng.base+16, 8), "little")
                want = model.mass(hist, token, ORDER, K)
                if out or native != want or cost != 123:
                    raise RuntimeError("mass mismatch", n, native, want, cost)
                digest.update(struct.pack("<Q",native))
                if n % 401 == 0:
                    expected = struct.pack("<IIIIQI4x256s",0,0xffffffff,123,0,want-1,123,b"")
                    vectors.append((str(n), IMAGE, data, 123, expected))
                hist = (*hist[-3:],token)
                n += 1
                steps += cost
    return dict(masses=n,steps=steps,sha256_u64le=digest.hexdigest()), vectors


def boot(src, work, vectors):
    # Use the trusted Emperor boot kit in a separate Python process. Its tests
    # have a different module named control from the local minimal encoder.
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/"vectors.bin"
        f.write_bytes(b"".join(data+expected for _,_,data,_,expected in vectors))
        cmd = [sys.executable,"-O",str(HERE/"guest/score.py"),str(src),str(work),str(f)]
        p = subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=210)
        return json.loads(p.stdout.splitlines()[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guest",nargs=2,type=Path,metavar=("EMPEROR_SRC","WORK"))
    args = parser.parse_args()
    report, rows = run(Model.load(DEFAULT),evaluation())
    if args.guest:
        report["guest"] = boot(*[p.resolve() for p in args.guest],rows)
    print(json.dumps(report,indent=2))
