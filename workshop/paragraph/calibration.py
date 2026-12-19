"""Additional, post-panel check of the grading method. Separate from outcomes."""
from random import Random
from panel import Story, NAMES, RUBRIC, OUT


def controls():
    engine=Story()
    rows=[]
    for i in range(32):
        t=i%16
        name=NAMES[t]
        text=engine.paragraph(t,name,40+i)[0]
        parts=text[:-1].split(". ")
        error=["none","fragment","contradiction","unrelated"][i//8]
        if error=="fragment":
            parts[2]="When "+name+" was"
        if error=="contradiction":
            parts[3]=name+" had never been there at any time that day or any other day"
        if error=="unrelated":
            parts[3]=engine.paragraph((t+7)%16,NAMES[(t+7)%16],40+i)[0][:-1].split(". ")[3]
        rows.append((error,". ".join(parts)+"."))
    Random(2517).shuffle(rows)
    return rows


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    p=RUBRIC+"\n"+"\n".join(f"{i+1:02} {s}" for i,(_,s) in enumerate(controls()))+"\n"
    (OUT/"calibration.txt").write_text(p,encoding="ascii",newline="\n")
