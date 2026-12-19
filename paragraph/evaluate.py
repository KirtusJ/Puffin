"""Frozen action prediction. Compare models on the very same selected actions."""
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np
from corpus import OUT, WORDS,START,split,load,manifest
from predict import H,Net,N,FILE


def vector(net,rows,drop=""):
    lengths = np.array([len(r[2]) for r in rows])
    scores = np.zeros((len(rows), max(lengths)))
    all_h = np.zeros((len(rows),H), dtype=np.int64)
    labels = np.array([r[2]+[0]*(max(lengths)-len(r[2])) for r in rows])
    topics = np.array([r[1] for r in rows])
    w,t,r,o,b = map(np.asarray,(net.words,net.topics,net.rec,net.out,net.bias))
    for j in range(max(lengths)):
        prev = labels[:,j-1] if j else np.full(len(rows),START)
        h = np.clip((all_h@r.T)//64+w[prev]+(0 if drop=="topic" else t[topics]),0,64)
        z = np.clip(2048+(h@o.T+b*64)//16,0,4095)
        mass = (256+z%256) << (z//256)
        scores[:,j] = np.where(j<lengths,np.log2(mass.sum(axis=1)/mass[np.arange(len(rows)),labels[:,j]]),0)
        if drop!="memory":
            all_h = h
    return scores


def transitions(rows):
    for i,(_,topic,seq,_) in enumerate(rows):
        prev=START
        for j,y in enumerate(seq):
            yield i,j,topic,prev,y
            prev=y


def shared_shingles(train,test):
    # Index only query sets. For any positive Jaccard similarity the intersection
    # contributes one hit per distinct shared eight-word sequence.
    def grams(s):
        w=WORDS.findall(s)
        return set(zip(*(w[i:] for i in range(8))))
    idx = defaultdict(list)
    sizes=[]
    for i,row in enumerate(test):
        ws=grams(row[3])
        sizes.append(len(ws))
        for x in ws:
            idx[x].append(i)
    maxima=np.zeros(len(test))
    for row in train:
        ws=grams(row[3])
        cnt=Counter(i for x in ws for i in idx.get(x,()))
        for i,c in cnt.items():
            maxima[i]=max(maxima[i],c/(sizes[i]+len(ws)-c))
    return dict(maximum=float(maxima.max()),over_half=int((maxima>=.5).sum()))


def results():
    train,dev,_,seen=split()
    rows,counts=load("valid",seen)
    test=manifest(rows)
    total=test["actions"]
    labels=np.zeros((len(rows),16),bool)
    freq=np.ones(N,np.int64)
    table=defaultdict(lambda:np.zeros(N,np.int64))
    for _,j,t,prev,y in transitions(train):
        freq[y]+=1
        table[t,prev][y]+=1
    rates=freq/freq.sum()
    def smooth(rows,k,mark=False):
        mat=np.zeros((len(rows),16))
        for i,j,t,prev,y in transitions(rows):
            row=table[t,prev]
            mat[i,j]=np.log2((row.sum()+k)/(row[y]+k*rates[y]))
            if mark:
                labels[i,j]=(row[y]==0)
        return mat
    k=min([1,4,16,32,64,128,256],key=lambda v:smooth(dev[:384],v).sum())
    scores={"topic_one":smooth(rows,k,True),"unigram":np.zeros((len(rows),16))}
    for i,j,t,prev,y in transitions(rows):
        scores["unigram"][i,j]=-np.log2(rates[y])
    for name in ("rook","permuted","small","middle"):
        net=Net((OUT/(name+".rbn")).read_bytes())
        scores[name]=vector(net,rows)
        if name=="rook":
            scores["without_topic"]=vector(net,rows,"topic")
            scores["zero_history"]=vector(net,rows,"memory")
            for i,(_,t,seq,_) in enumerate(rows[:40]):
                h,prev=[0]*H,START
                for j,y in enumerate(seq):
                    h=net.step(t,prev,h)
                    a=net.scores(h)
                    if abs(np.log2(sum(a)/a[y])-scores[name][i,j])>1e-12:
                        raise RuntimeError("vector mismatch")
                    prev=y
    sizes=np.array([len(r[2]) for r in rows])
    values=np.array([m.sum(axis=1) for m in scores.values()])
    rng=np.random.default_rng(134)
    boot=[]
    for _ in range(2000):
        ids=rng.integers(0,len(rows),size=len(rows))
        boot.append(values[:,ids].sum(axis=1)/sizes[ids].sum())
    boot=np.array(boot)
    central=list(scores).index("rook")
    out={}
    for j,(tag,m) in enumerate(scores.items()):
        out[tag]=dict(bits=float(m.sum()/total), unseen=float(m[labels].mean()),
                      minus_full_95=np.quantile(boot[:,j]-boot[:,central],[.025,.975]).tolist())
    print(counts,out,flush=True)
    return dict(split=counts,test=test,unseen=int(labels.sum()),smoothing=k,metrics=out,
                overlap=shared_shingles(train,rows))


if __name__=="__main__":
    r=results()
    print(r["overlap"])
    (OUT/"test.json").write_text(json.dumps(r,indent=2)+"\n",encoding="ascii",newline="\n")
