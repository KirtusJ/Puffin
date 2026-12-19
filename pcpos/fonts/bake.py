"""Make a monochrome glyph cache from the unmodified OFL font files."""
import argparse
from pathlib import Path
from struct import pack
from PIL import ImageFont

FACES = [(20,"Semibold"),(26,"Semibold"),(29,"Regular"),(36,"Regular"),
         (43,"Bold"),(55,"Bold")]


def build(path):
    bits=bytearray()
    index=bytearray()
    for size,weight in FACES:
        face=ImageFont.truetype(str(path/f"SourceSans3-{weight}.ttf"),size,
                                layout_engine=ImageFont.Layout.BASIC)
        for c in map(chr,range(32,127)):
            mask,(x,y)=face.getmask2(c,mode="L",anchor="ls")
            w,h=mask.size
            index+=pack("<IbbBBB3x",len(bits),x,y,w,h,round(face.getlength(c)))
            raw=bytes(mask)
            i=0
            while i<len(raw):
                start=i
                while i<len(raw) and raw[i]==raw[start] and i<start+255:
                    i+=1
                bits+=bytes((i-start,raw[start]))
    out=Path(__file__).parent/"atlas.bin"
    out.write_bytes(index+bits)
    print(len(index),len(bits))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("ttfs",type=Path)
    build(cli.parse_args().ttfs)
