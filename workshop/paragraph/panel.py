"""Freeze inputs, masking permutation and common rubric. Only emits local files."""
from random import Random
import json
from story import HERE,TOPICS,Story
from corpus import OUT

NAMES=("Nerali Jomel Tavri Zilma Kivon Lorvi Pelani Runel "
       "Mirela Vanoe Orleni Temri Cevon Palori Senli Jolvi").split()
RUBRIC="""Review the 32 independent short English paragraphs below. Treat each as a separate children's story. Invented names are allowed. Score each on its own merits, with no comparison to adjacent texts. Be strict and look for failures. Three binary ratings in this order, 1 only if satisfied, 0 if not or uncertain.
G: All sentences are complete, grammatical and readable English.
C: A continuing subject or object, sensible references and internally consistent events, places and actors. Reject contradictions and unsupported jumps.
P: The events go somewhere. A discernible setup leads to a meaningful development and resolution or closing observation.
Return exactly 32 lines. Each line contains the supplied two-digit number, one space and three digits GCP (e.g. 04 101). No commentary or Markdown.
"""


def cases():
    items=[(t,name,s,mode) for t,name in enumerate(NAMES) for s in range(1,9)
           for mode in range(2 if s<=2 else 1)]
    Random(579).shuffle(items)
    return items


def grid():
    model=Story()
    rows=[]
    for i,(topic,name,s,mode) in enumerate(cases()):
        text,ids=model.paragraph(topic,name,s,actions_only=bool(mode))
        if text.count(".")!=4 or name not in text or TOPICS[topic] not in text:
            raise ValueError(text)
        rows.append(dict(batch=i//32+1,id=i%32+1,topic=TOPICS[topic],name=name,
                         seed=s,uniform=mode,actions=ids,text=text))
    return rows


def prompts(rows):
    for batch in range(1,6):
        yield RUBRIC+"\n"+"\n".join(f"{x['id']:02} {x['text']}" for x in rows if x['batch']==batch)+"\n"


if __name__=="__main__":
    rows=grid()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"grid.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="ascii",newline="\n")
    for i,p in enumerate(prompts(rows)):
        (OUT/f"batch{i+1}.txt").write_text(p,encoding="ascii",newline="\n")
    print(len(rows),"paragraphs,",len(set(x["text"] for x in rows)),"distinct strings")
