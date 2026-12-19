"""Exploratory frozen-model diagnostics on the old test slice only."""
import json
import re
import numpy as np
from inference import HERE, verified,T
from prepare import OUT,documents
from tokens import BOS,EOS
from evaluate import fresh_docs,RUBRIC
from verify import nll


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    test=fresh_docs(documents()[2])
    m=verified(HERE)
    bins=np.zeros((3,2))
    eos=[]
    for doc in test:
        y=m.codec.encode(doc)
        x=([BOS]+y)[:T]
        logits=m.forward(x)
        for i,(a,b) in enumerate([(0,16),(16,64),(64,128)]):
            if len(y)>a:
                bins[i]+=[nll(logits[a:min(b,len(y))],y[a:b]),len(m.codec.decode(y[a:b]))]
        if len(y)<T:
            eos.append(nll(logits[-1:],[EOS]))
    out=dict(documents=len(test),first16_next48_rest=(bins[:,0]/bins[:,1]).tolist(),
             end_examples=len(eos),end_bits=float(np.mean(eos)) if eos else None)
    print(out,flush=True)
    rows=[]
    for i,doc in enumerate(test[:32]):
        s=doc.decode()
        end=re.search(r'[.?!]["”]?',s)
        prompt=s[:end.end()] if end else " ".join(s.split()[:8])
        if len(m.codec.encode(prompt.encode()))>=T:
            prompt=" ".join(s.split()[:8])
        result,stop=m.legacy_four(prompt,1001+i)
        rows.append(dict(prompt=prompt,extra=result.decode(errors="replace"),stop=stop))
    (OUT/"diagnostic.json").write_text(json.dumps(dict(**out,rows=rows),indent=2)+"\n",encoding="ascii",newline="\n")
    prompt=RUBRIC+"The initial sentence is supplied. Reject unfinished final sentences.\n"
    (OUT/"diag.txt").write_text(prompt+"\n".join(f"{i+1:02} "+r["prompt"]+r["extra"]
        for i,r in enumerate(rows))+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
