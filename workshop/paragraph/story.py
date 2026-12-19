"""Controlled paragraph reference, trained on actions and noun modifiers."""
from pathlib import Path
from collections import Counter
import json
import struct

from corpus import TOPICS, ACTIONS, START, WORDS, split
from predict import Net,H
HERE=Path(__file__).resolve().parent
MODS="""colorful red green yellow
small red yellow blue
red blue shiny purple
thick special red magic
cardboard mysterious red shiny
delicate red yellow purple
red juicy green small
chocolate pink blue round
red yellow blue pink
red blue pink green
small blue red yellow
small black gray furry
friendly brown playful small
white small brown furry
colorful yellow pink blue
small blue pink red"""
MODS=[row.split() for row in MODS.splitlines()]
MIX=(1<<32)-1


def lexical(rows):
    counters=[Counter() for _ in TOPICS]
    for _,_,_,text in rows:
        w=WORDS.findall(text)
        for a,b in zip(w,w[1:]):
            if b in TOPICS:
                counters[TOPICS.index(b)][a]+=1
    return [[c[a]+1 for a in pool] for c,pool in zip(counters,MODS,strict=True)]


def grammar():
    result=[]
    for row in (HERE/"scenes.txt").read_text(encoding="ascii").splitlines():
        if not row or row.startswith("#"):
            continue
        if row.startswith("["):
            if row!="["+TOPICS[len(result)]+"]":
                raise ValueError(row)
            result.append([])
            continue
        verb,text=row.split(" ",1)
        if len(text)>96 or text.count("@")>1 or text.count("%")!=(len(result[-1])<4):
            raise ValueError(text)
        result[-1].append((ACTIONS.index(verb),text))
    if len(result)!=16 or any(len(row)!=16 for row in result):
        raise ValueError("incomplete grammar")
    return [[row[i:i+4] for i in range(0,16,4)] for row in result]


def next4(seed, weights):
    for _ in range(3):
        seed=(1664525*seed+1013904223)&MIX
    s=sum(weights)
    ticket=(seed*(12*s))>>32
    for i,w in enumerate(weights):
        ticket-=8*w+s
        if ticket<0:
            return seed,i
    raise ValueError("bad distribution")


class Story:
    def __init__(self):
        self.net=Net((HERE/"rook.rbn").read_bytes())
        self.grammar=grammar()
        self.mod=json.loads((HERE/"modifiers.json").read_bytes())

    def paragraph(self,topic,name,seed,uniform=False,*,actions_only=False):
        if type(topic)!=int or not 0<=topic<len(TOPICS):
            raise ValueError("invalid scene index")
        if not (name.isascii() and name.isalpha() and 1<=len(name)<=12 and 1<=seed<=9999):
            raise ValueError("use 1 to 12 letters and a seed in 1..9999")
        seed,m=next4(seed,[1]*4 if uniform else self.mod[topic])
        noun=MODS[topic][m]+" "+TOPICS[topic]
        h=[0]*H
        last=START
        output=[]
        actions=[]
        for options in self.grammar[topic]:
            h=self.net.step(topic,last,h)
            weights=[1 if uniform or actions_only else self.net.weight(h,a) for a,_ in options]
            seed,i=next4(seed,weights)
            last,text=options[i]
            output.append(text.replace("@",name.capitalize()).replace("%",noun)+".")
            actions.append(last)
        return " ".join(output),actions


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--lexicon",action="store_true")
    p.add_argument("topic",nargs="?",default="kite",choices=TOPICS)
    p.add_argument("name",nargs="?",default="Mira")
    p.add_argument("seed",nargs="?",type=int,default=17)
    args=p.parse_args()
    if args.lexicon:
        mods=lexical(split()[0])
        (HERE/"modifiers.json").write_text(json.dumps(mods)+"\n",encoding="ascii",newline="\n")
    print(Story().paragraph(TOPICS.index(args.topic),args.name,args.seed)[0])
