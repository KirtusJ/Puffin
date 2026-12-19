"""Check the workshop-specific audit claims independently of neural inference."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"paragraph"))
from story import Story, TOPICS, MODS, next4
from panel import grid


def check(ok,tag):
    if not ok:
        raise ValueError(tag)


def run():
    atlas=(ROOT/"pcpos/fonts/atlas.bin").read_bytes()
    # Reading view face 3. Bound both ink overhang and the selection rectangle.
    glyphs=[atlas[k:k+12] for k in range(95*3*12,95*4*12,12)]
    adv=max(g[8] for g in glyphs)
    right=max(int.from_bytes(g[4:5],"little",signed=True)+g[6] for g in glyphs)
    bound=max(540+31*adv+right,535+32*adv+12,540+32*adv+4)
    check(bound<=1588,"button overlap")
    w=glyphs[ord("W")-32][8]
    print("face 3",adv,"W",w,"rightmost exclusive",bound)
    model=Story()
    for tag in (-1,16,True,1.0):
        try:
            model.paragraph(tag,"Mira",2)
        except ValueError:
            continue
        raise RuntimeError("invalid topic")
    # Check historically matched action-only control and new fully uniform option.
    check(len(grid())==160,"panel")
    cases=0
    for topic in range(len(TOPICS)):
        for seed in range(1,65):
            _,idx=next4(seed,[1]*4)
            text,actions=model.paragraph(topic,"Mira",seed,uniform=True)
            check(MODS[topic][idx]+" "+TOPICS[topic] in text,"uniform adjective")
            check(actions==model.paragraph(topic,"Mira",seed,actions_only=True)[1],"uniform actions")
            cases+=1
    print("uniform modifier and action pairs",cases)


if __name__=="__main__":
    run()
