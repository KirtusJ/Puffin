"""Emit the three RoBird-specific Profile 1 programs. All immediates are numeric."""
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"paragraph"))
from corpus import TOPICS


def make(fn,size,out):
    code=[]
    def x(op,a=0,b=0,c=0,k=0): code.append(struct.pack("<4BI",op,a,b,c,k))
    def imm(i,n):
        x(1,i,k=n&0xffffffff)
        if n>>32: x(3,i,i,k=n>>32)
    fn(x,imm)
    if len(code)>1024: raise ValueError(len(code))
    return struct.pack("<4sBBHHHHH",b"\xa7CR\x1a",1,1,0,len(code),size,out,0)+b"".join(code)


def pick(x,i):
    # seed u64, four class indices (u8), 4 zero bytes, 32 u32 scores + 4 bytes.
    # Check all four weights. Gather in scratch as four u64 words.
    x(5,1,0); i(2,0xffffffff); x(0x15,3,1,2); x(0x20,0,3,1); x(0x23)
    i(3,1664525); i(4,1013904223)
    for _ in range(3):
        x(0x12,1,1,3); x(0x10,1,1,4); x(0x15,1,1,2)
    i(3,8); i(4,4); i(5,16); i(6,32); i(7,1); i(8,1<<24)
    x(0x33,0,4,k=4)
    x(4,9,3)
    x(0x21,0,9,6); x(0x23)
    x(0x12,10,9,4); x(0x10,10,10,5)
    x(5,10,10); x(0x15,10,10,2)
    x(0x21,0,0,10); x(0x23); x(0x21,0,10,8); x(0x23)
    x(0x10,11,11,10)
    x(0x43,10,12); i(13,8); x(0x10,12,12,13)
    x(0x10,3,3,7); x(0x32,1)
    # ticket = floor(seed * 12 * sum / 2^32)
    x(0x12,9,11,1); x(0x12,9,9,3); x(0x19,9,9,6)
    i(12,0); i(15,0)
    x(0x33,0,4,k=4)
    x(0x41,10,12); x(0x12,10,10,13); x(0x10,10,10,11)
    x(0x10,14,14,10); x(0x10,12,12,13)
    x(0x21,0,9,14); x(0x30); x(0x31); x(0x10,15,15,7); x(0x32)
    x(0x32,1)
    x(0x21,0,15,4); x(0x23)
    x(0x45,1,0); x(0x10,2,15,13); x(4,2,2); x(0x44,2,13)
    x(0,15)


def parse(x,i):
    # Read 32 command bytes from a validated line record. ASCII letters only
    # for the first two tokens. The third is optional decimal 1..9999.
    def eq(a,n): i(14,n); x(0x20,0,a,14)
    def under(a,n): i(14,n); x(0x21,0,a,14); x(0x23)
    def positive(a): x(0x21,0,0,a); x(0x23)
    i(1,1); i(2,8); i(12,2); x(4,3,12); under(3,33); positive(3)
    i(11,32)
    x(0x33,0,3,k=32)
    x(4,4,2); x(0x10,2,2,1)
    eq(4,32); x(0x30)
    positive(6); i(6,0); x(0x10,5,5,1); under(5,3)
    x(0x31)
    eq(5,2); x(0x30)
    under(6,4); i(13,48); x(0x11,4,4,13); under(4,10)
    i(13,10); x(0x12,9,9,13); x(0x10,9,9,4)
    x(0x31)
    x(0x16,4,4,11); i(13,96); x(0x21,0,13,4); x(0x23); under(4,123)
    eq(5,0); x(0x30)
    under(6,9); x(0x42,4,6)
    x(0x31)
    under(6,12); eq(6,0); x(0x30); x(0x11,4,4,11); x(0x32)
    x(0x44,4,6); x(0x10,8,8,1)
    x(0x32); x(0x32)
    x(0x10,6,6,1); x(0x32); x(0x32,1)
    positive(6)
    # Match all nine bytes including the zero suffix. Sentinel 255 means no match.
    i(7,255); x(0x41,10,0); i(11,8); x(0x40,12,11)
    for token,key in enumerate(TOPICS+["help","next","clear","quit","gui","cli"]):
        raw=key.encode().ljust(9,b"\0")
        i(13,int.from_bytes(raw[:8],"little")); x(0x20,0,10,13); x(0x30)
        eq(12,raw[8]); i(13,token); x(0x22,7,13,0); x(0x32)
    under(7,22)
    i(13,15); x(0x21,0,13,7); x(0x30); eq(5,0); x(0x23); x(0x32)
    eq(8,0); x(0x30); i(8,4); i(13,int.from_bytes(b"Mira","little"))
    x(0x45,13,0); x(0x32)
    eq(5,2); x(0x30); positive(9); x(0x31); i(9,17); x(0x32)
    i(13,12); x(0x44,8,13); i(13,16); x(0x45,9,13)
    x(0,7)


def write(x,i):
    # Three count bytes then padding, 16 name bytes, 32 lexical bytes, 96 body bytes.
    i(1,1); i(2,56); x(4,3,0); i(14,97); x(0x21,0,3,14); x(0x23)
    x(4,4,1); i(14,13); x(0x21,0,4,14); x(0x23)
    i(14,2); x(4,5,14); i(14,33); x(0x21,0,5,14); x(0x23)
    x(0x33,0,3,k=96)
    x(4,6,2); x(0x10,2,2,1)
    i(14,64); x(0x20,0,6,14); x(0x30)
    i(7,8); x(2,8,4)
    x(0x31)
    i(14,37); x(0x20,0,6,14); x(0x30)
    i(7,24); x(2,8,5)
    x(0x31)
    x(0x44,6,9); x(0x10,9,9,1); i(8,0)
    x(0x32); x(0x32)
    x(0x33,0,8,k=32)
    x(4,10,7); x(0x44,10,9); x(0x10,7,7,1); x(0x10,9,9,1)
    x(0x32,1); x(0x32,1)
    i(6,46); x(0x44,6,9); x(0x10,9,9,1); x(0,9)


def programs():
    return {"pick":make(pick,148,9),"parse":make(parse,40,24),"write":make(write,152,160)}


if __name__=="__main__":
    for name,b in programs().items():
        (HERE/"images"/(name+".emp")).write_bytes(b)
