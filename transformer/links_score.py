"""Document-paired metrics. No teacher inference or teacher weights required."""
import json
import math

import numpy as np
from context_test import paired
from links_data import DEST,load,save
from student import Student,LINKS,CONTROLS
from tokens import BOS
from inference import HERE,verified


def bits(logits,i):
    z=logits.astype(np.float64)
    return float((np.logaddexp.reduce(z)-z[i])/math.log(2))


def single(m,r):
    x,choices,y=r["ids"],r["candidates"],r["target"]
    a,b=choices
    z=m.forward(x,last=True)[0]
    swapped=[{a:b,b:a}.get(t,t) for t in x]
    swap=m.forward(swapped,last=True)[0]
    skipped=max(0,len(x)-33)
    short=[BOS,*x[skipped+1:]]
    s=m.forward(short,last=True,skip_after_bos=skipped)[0]
    return [bits(z[choices],y),int(np.argmax(z[choices])==y),
            int(z.argmax()==choices[y]),bits(z,choices[y]),
            int(np.argmax(swap[choices])!=y),bits(swap[choices],1-y),bits(s[choices],y),
            int(swap[choices].argmax()!=z[choices].argmax())]


def plain_loss(m,r):
    ids=r["ids"]
    scores=m.forward(ids[:-1]).astype(np.float64)
    t=scores.max(axis=1)
    loss=np.log(np.exp(scores-t[:,None]).sum(axis=1))+t-scores[np.arange(len(t)),ids[1:]]
    return [float(loss.sum()/math.log(2)),len(m.codec.decode(ids[1:]))]


def draws(m,plain):
    result=[]
    for i,r in enumerate(plain[:16]):
        prefix=m.codec.decode(r["ids"][1:17])
        raw,ids,stop=m.sample(prefix,1650+i,128)
        grams=[tuple(ids[j:j+4]) for j in range(len(ids)-3)]
        result.append(dict(seed=1650+i,prefix=prefix.decode(errors="replace"),
            prefix_hex=prefix.hex(),continuation=raw.decode(errors="replace"),
            hex=raw.hex(),stop=stop,tokens=len(ids),repeats=len(grams)-len(set(grams))))
    return result


def contrast(delta):
    result=paired(delta,np.ones(len(delta),dtype=int))
    if result:
        del result["bytes"]
    return result


def summarize(records):
    rows=records["cases"]
    older=np.array([v["distance"]>64 for v in rows])
    results={}
    arr={}
    gen={}
    columns=["bits","forced","first","vocab_bits","swap_correct","swap_bits","recent_bits","switch"]
    for k,d in records["arms"].items():
        arr[k]=u=np.asarray(d["readings"])
        gen[k]=g=np.asarray(d["plain"])
        stats=dict(zip(columns,u.mean(0).tolist()))
        stats.update(older_cases=int(older.sum()),older_bits=float(u[older,0].mean()) if older.any() else None,
                     older_history_gain=contrast((u[:,6]-u[:,0])[older]),history_gain=contrast(u[:,6]-u[:,0]),
                     plain_bpb=float(g[:,0].sum()/g[:,1].sum()))
        results[k]=stats
    differences={k:contrast((a-arr["aligned"])[:,0]) for k,a in arr.items() if k!="aligned"}
    return dict(arms=results,bits_saved_by_alignment=differences,
        alignment_supported=all(differences[k]["interval"][0]>0 for k in ("observed","permuted")),
        plain_saving_vs_start=paired((gen["mixed"]-gen["aligned"])[:,0],gen["mixed"][:,1].astype(int)))


def card(records,summary):
    return {"schema":"puffin.links.v1","names":768,"plain":512,"arms":{
        name:dict(weights=d["weights"],**{k:summary["arms"][name][k] for k in
            ("bits","forced","first","plain_bpb")}) for name,d in records["arms"].items()}}


def main():
    test,plain=load("test"),load("plain")
    records=dict(cases=[dict(doc=r["doc"],distance=r["distance"]) for r in test],arms={})
    samples={}
    for arm in ("mixed",*LINKS,*CONTROLS,"span"):
        m=verified(HERE/"checkpoints/span") if arm=="span" else Student(arm)
        records["arms"][arm]=dict(weights=m.weights_sha256,
            readings=[single(m,r) for r in test],plain=[plain_loss(m,r) for r in plain])
        samples[arm]=draws(m,plain)
        print(arm,flush=True)
    summary=summarize(records)
    for k in summary["arms"]:
        summary["arms"][k]["repeated_fourgrams"]=sum(r["repeats"] for r in samples[k])
        summary["arms"][k]["sample_tokens"]=sum(r["tokens"] for r in samples[k])
    save(DEST/"samples.json",samples)
    (DEST/"readings.json").write_bytes(json.dumps(records,separators=(",",":")).encode()+b"\n")
    save(DEST/"scores.json",summary)
    save(DEST/"card.json",card(records,summary))
    print(summary["bits_saved_by_alignment"])


if __name__=="__main__":
    main()
