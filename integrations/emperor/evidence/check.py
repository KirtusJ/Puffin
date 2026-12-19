"""Independent host QA. Emperor consumes raw records, not Python or this checker."""
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent


def images():
    pieces=[line.split("#")[0].strip() for line in (HERE/"images.hex").read_text().splitlines()]
    for section,f in zip([s for s in "\n".join(pieces).split("\n\n") if s.strip()],
                         ("update.emp","finish.emp"),strict=True):
        if bytes.fromhex(section)!=(HERE/f).read_bytes():
            raise ValueError("image mismatch",f)


def check(exe):
    images()
    calls=0
    rng=Random(286)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"records.bin"
        def run(blob,budget):
            nonlocal calls
            path.write_bytes(blob)
            p=subprocess.run([exe,HERE/"update.emp",HERE/"finish.emp",path,"4",str(budget)],
                             capture_output=True,timeout=5)
            calls+=1
            return p.returncode,json.loads(p.stdout)
        def require(test,*details):
            if not test:
                raise ValueError(*details)
        def reject(blob,budget,phase,status):
            code,r=run(blob,budget)
            require(code!=0 and r["phase"]==phase and r["status"]==status
                    and r["value"]==r["output"]=="","failure published",r)
        def accept(blob):
            query=blob[:2]
            rows=[blob[i:i+4] for i in range(0,len(blob),4)]
            witnesses=[next((i for i,row in enumerate(rows) if row[:2]==query and row[2]==s),0)
                       for s in (1,2)]
            mask=sum(s for s,v in enumerate(witnesses,1) if v)
            state=rows[0]+b"".join(i.to_bytes(4,"little") for i in [*witnesses,len(rows)])
            cap=1321*((len(rows)+57)//58)+17
            code,r=run(blob,cap)
            require(code==0 and r["phase"]==6 and r["status"]==0 and int(r["value"])==mask
                    and r["output"]==state.hex() and r["accepted"]==len(blob),"state",r)
            steps=int(r["steps"])
            hits=sum(row[:2]==query for row in rows[1:])
            expected=16*len(rows)+34*((len(rows)+57)//58)+12+3*hits
            require(steps==expected,"step model",len(rows),hits,steps,expected)
            code,exact=run(blob,steps)
            require(code==0 and exact["output"]==r["output"] and exact["value"]==str(mask)
                    and exact["left"]=="0","exact budget",exact)
            reject(blob,steps-1,4,32)
        accept((HERE/"both.bin").read_bytes())
        for n in (1,2,56,57,58,59,114,115,116,117,511):
            for mask in range(4):
                if mask==3 and n<2:
                    continue
                a,b=rng.sample(range(64),2)
                rows=[bytes([b,a,rng.randint(1,2),0]) for _ in range(n)]
                if mask&1:
                    rows[0]=bytes([a,b,1,0])
                if mask&2:
                    rows[-1]=bytes([a,b,2,0])
                if n>3 and mask:
                    rows[n//2]=rows[0 if mask&1 else -1]
                prefix=bytes([a,b,0,0])
                accept(prefix+b"".join(rows))
                accept(prefix+b"".join(reversed(rows)))
        for k in (0,63):
            accept(bytes([k,k,0,0])+bytes([k,k,1,0])*174)
        vector=(HERE/"both.bin").read_bytes()
        reject(vector,98,3,32)
        reject(vector,99,4,32)
        for k in (b"",bytes(4)):
            reject(k,2000,4,37)
        for n in (1,2,3,5,11,17,18,19):
            reject(bytes(n),2000,7,0)
        for bad in ([64,0,0,0],[0,64,0,0],[0,0,1,0],[0,0,0,1]):
            reject(bytes(bad+[0,0,1,0]),2000,3,37)
        for bad in ([64,0,1,0],[0,64,1,0],[0,0,0,0],[0,0,3,0],[0,0,1,1]):
            for offset in (1,57,58,59,116):
                reject(bytes(4)+bytes([0,0,1,0])*(offset-1)+bytes(bad),10000,3,37)
        print(calls,"native invocations passed")


if __name__=="__main__":
    check(Path(sys.argv[1]).resolve())
