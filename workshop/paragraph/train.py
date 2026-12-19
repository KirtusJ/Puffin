"""Fit through time with a masked loss and a shared 16-channel state. No GPU."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
import hashlib
import numpy as np

from corpus import OUT, split, manifest, DEPTH, START, TOPICS
from predict import Net, FILE, N, H, Q

LOG2 = float(np.log(2.0))
BATCH = 256
SEED = 6124


def arrays(rows,shuffle):
    rng = np.random.default_rng(1922)
    topic = np.asarray([r[1] for r in rows])
    y = np.full((DEPTH,len(rows)),START,dtype=np.int32)
    for j,(_,_,steps,_) in enumerate(rows):
        y[:len(steps),j] = rng.permutation(steps) if shuffle else steps
    return topic,y


def initialize():
    rng = np.random.default_rng(SEED)
    def g(shape, sigma):
        return rng.normal(0,sigma,shape).astype("f")
    return [g((N+1,H),0.09)+0.35, g((len(TOPICS),H),0.07), g((H,H),0.16),
            g((N,H),0.13),np.zeros(N,"f")]


def forward_grad(params,topics,labels):
    seq, cue, rec, out, bias = params
    T,B = labels.shape
    x = np.vstack([np.full((1,B),START,dtype=np.int32),labels[:-1]])
    c = cue[topics]
    h = np.zeros((T+1,B,H),dtype=seq.dtype)
    for t in range(T):
        h[t+1] = np.clip(h[t]@rec.T + seq[x[t]] + c,0,1)
    visible = h[1:].reshape(-1,H)
    logits = (visible@out.T+bias)*LOG2
    logits -= logits.max(axis=1,keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(axis=1,keepdims=True)
    y = labels.ravel()
    valid = np.flatnonzero(y!=START)
    loss = -np.log2(prob[valid,y[valid]]).mean()
    prob[y==START]=0
    prob[valid,y[valid]] -= 1
    # ln(2) from softmax cancels 1/ln(2) from the loss in bits.
    dz = prob/len(valid)
    grad = [np.zeros_like(p) for p in params]
    grad[3] = dz.T@visible
    grad[4] = dz.sum(axis=0)
    hidden_error = (dz@out).reshape(T,B,H)
    da = np.empty_like(hidden_error)
    carry = 0
    for t in reversed(range(T)):
        da[t] = (hidden_error[t]+carry)*((h[t+1]>0)&(h[t+1]<1))
        carry = da[t]@rec
    grad[2] = da.reshape(-1,H).T@h[:-1].reshape(-1,H)
    # Repeated indices must accumulate. A vectorized indexed += is wrong here.
    np.add.at(grad[0],x.ravel(),da.reshape(-1,H))
    np.add.at(grad[1],topics,da.sum(axis=0))
    return loss,grad


def export(params):
    chunks = [np.clip(np.rint(a*Q),-127,127).astype("i1").tobytes() for a in params[:-1]]
    return b"RBN1"+b"".join(chunks)+np.rint(params[-1]*Q).astype("<i2").tobytes()


def qscore(data,rows,mode="full"):
    net = Net(data)
    losses = []
    for _,t,seq,_ in rows:
        h = [0]*H
        last = START
        bits = 0
        for y in seq:
            h = net.step(t,last,h if mode!="memory" else [0]*H, mode=="topic")
            weights = net.scores(h)
            bits += np.log2(sum(weights)/weights[y])
            last = y
        losses.append((float(bits),len(seq)))
    return losses


def fit(rows,dev,epochs,shuffle=False):
    rng = np.random.default_rng(SEED+1)
    p = initialize()
    m,v = [[np.zeros_like(a) for a in p] for _ in range(2)]
    topics,labels = arrays(rows,shuffle)
    counter = 0
    best = (float("inf"),0,None)
    scores = []
    for e in range(epochs):
        idx = rng.permutation(len(rows))
        for j in range(0,len(rows),BATCH):
            batch = idx[j:j+BATCH]
            loss,g = forward_grad(p,topics[batch],labels[:,batch])
            if not np.isfinite(loss):
                raise ArithmeticError("loss")
            counter += 1
            lr = .013*(1-.67*e/epochs)
            for i,param in enumerate(p):
                m[i] = .9*m[i]+.1*g[i]
                v[i] = .999*v[i]+.001*g[i]**2
                param -= lr*(m[i]/(1-.9**counter))/(np.sqrt(v[i]/(1-.999**counter))+1e-7)
                bound = 7 if i==4 else 1.96
                np.clip(param,-bound,bound,out=param)
        raw = export(p)
        scores_rows = qscore(raw,dev[:384])
        score = sum(r[0] for r in scores_rows)/sum(r[1] for r in scores_rows)
        scores.append(round(score,7))
        if score<best[0]:
            best = (score,e+1,raw)
    if best[2] is None:
        raise RuntimeError("no checkpoint")
    return best[2], dict(epochs=epochs,selected=best[1],dev_bits=scores)


if __name__=="__main__":
    train,dev,counts,_ = split()
    OUT.mkdir(parents=True,exist_ok=True)
    report = dict(split=counts,train=manifest(train),dev=manifest(dev),seed=SEED,numpy=np.__version__)
    print(counts,report["train"],flush=True)
    for key,pct,shuffle in [("rook",100,False),("small",10,False),("middle",30,False),("permuted",100,True)]:
        raw,log = fit(train[:len(train)*pct//100],dev,16,shuffle)
        (OUT/(key+".rbn")).write_bytes(raw)
        report[key] = dict(sha256=hashlib.sha256(raw).hexdigest(),**log)
        print(key,log["selected"],min(log["dev_bits"]),flush=True)
    (OUT/"fit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="ascii",newline="\n")
