"""Native packet tests, including independent selection and expansion oracles."""
from pathlib import Path
import json
import random
import re
import struct
import sys

from emit import programs,TOPICS
from story import grammar,next4,MODS
from panel import grid
from corpus import OUT,ROOT

sys.path.insert(0,str(ROOT/"lm"))
from host import Engine


def need(ok,why):
    if not ok:
        raise ValueError(why)


def main():
    e=Engine()
    counts={}
    here=Path(__file__).parent
    images={k:(here/"images"/(k+".emp")).read_bytes() for k in
            ["state","weight","line","parse","pick","write"]}
    for k,v in programs().items():
        need(images[k]==v,k)
    def run(k,data,bad=False):
        counts[k]=counts.get(k,0)+1
        try:
            out,_=e.run(k,images[k],data)
        except RuntimeError:
            if bad:
                return
            raise
        need(not bad,"accepted malformed "+k)
        from ctypes import string_at
        return struct.unpack("<Q",string_at(e.base+16,8))[0],out
    def parse(s,bad=False):
        return run("parse",struct.pack("<2xBB4x32s",len(s),len(s),s.encode()),bad)
    for i,t in enumerate(TOPICS):
        for name,seed in [("a",1),("w"*12,9999),("vErA",20)]:
            val,out=parse(f"{t.upper()} {name} {seed}")
            need((val,out)==(i,struct.pack("<12sB3xQ",name.capitalize().encode(),len(name),seed)),t)
        need(parse(t)==(i,struct.pack("<12sB3xQ",b"Mira",4,17)),t)
    for i,s in enumerate(["help","next","clear","quit","gui","cli"]):
        need(parse(s)[0]==16+i,s)
        parse(s+" a",True)
    for s in (""," kite","kite ","kite  name","kite A 0","kite !","kite A 10000","kite A -1",
              "kite a 2 1","kite "+13*"w","kites","nonsense","kite a /","kite a 12.0","a"*32):
        parse(s,True)
    rand=random.Random(693)
    for i in range(2048):
        seed=rand.randrange(2**32)
        weights=[rand.randrange(1,2**24) for _ in range(32)]
        indices=rand.choices(range(32),k=4)
        x,y=next4(seed,[weights[j] for j in indices])
        pkt=struct.pack("<Q4B4x32I4x",seed,*indices,*weights)
        need(run("pick",pkt)==(y,struct.pack("<QB",x,indices[y])),"ticket")
    for seed,index,w in [(2**32,0,1),(1,32,1),(1,0,0),(1,0,2**24)]:
        run("pick",struct.pack("<Q4B4x32I4x",seed,index,0,0,0,*([w]*32)),True)
    longest=0
    for t,phases in enumerate(grammar()):
        for stage in phases:
            for _,body in stage:
                for adjective in MODS[t]:
                    noun=adjective+" "+TOPICS[t]
                    name="W"+"w"*11
                    pkt=struct.pack("<3B5x16s32s96s",len(body),len(name),len(noun),name.encode(),
                                    noun.encode(),body.encode())
                    text=(body.replace("@",name).replace("%",noun)+".").encode()
                    need(run("write",pkt)==(len(text),text.ljust(160,b"\0")),"rendered sentence")
                    longest=max(longest,len(text))
    for a,b,c in [(97,1,1),(1,13,1),(1,1,33),(96,12,32)]:
        run("write",struct.pack("<3B5x16s32s96s",a,b,c,b"A",b"cat",b"%"*96),True)
    info=dict(native=counts,longest_sentence=longest,expected_paragraphs=len(grid()))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"native.json").write_text(json.dumps(info,indent=2)+"\n",encoding="ascii",newline="\n")
    print(info)


if __name__=="__main__":
    main()
