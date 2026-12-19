"""Offline teacher, identical windows and a negative label control. See DISTILLATION.md."""
from copy import deepcopy
from hashlib import sha256
import math
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from context_test import paired
from inference import verified
from prepare import normalize
from recall_fit import SPAN, PIN, pool, RUN, NATURAL, PAST
from sources import read
import struct
from rolling import reader
from span import optimizer
from tokens import BOS, EOS, PAD
from windows import save

DEST=RUN/"distillation"
ARMS=("hard","mixed","shuffled")


def data():
    codec=verified(SPAN).codec
    rows=np.full((2048,257),PAD,dtype="<u2")
    rng=Random(725)
    train=pool(False)[6144:8192]
    tests=pool(True)
    seen_docs={normalize(d)[1] for k in NATURAL+PAST+("recall_fit","recall_test") for d in read(k)}
    for raw in read("tail"):
        doc,key=normalize(raw)
        if doc and key not in seen_docs:
            tests.append(doc)
            seen_docs.add(key)
    train_ids={normalize(d)[1] for d in train}
    if len(train_ids)!=2048 or any(normalize(d)[1] in train_ids for d in tests):
        raise ValueError("document selection")
    manifest=[]
    for r,d in zip(rows,train,strict=True):
        ids=[BOS,*codec.encode(d),EOS]
        j=rng.randrange(max(1,len(ids)-256))
        window=ids[j:j+257]
        r[:len(window)]=window
        manifest.append([sha256(d).hexdigest(),j,len(window)-1,sha256(r.tobytes()).hexdigest()])
    seen={r[-1] for r in manifest}
    if len(seen)!=len(rows):
        raise ValueError("duplicate window")
    eligible=0
    evaluation=[]
    for d in tests:
        ids=codec.encode(d)
        if len(ids)<256:
            continue
        eligible+=1
        if eligible<=512:
            continue
        row=np.array([BOS]+ids[:256],dtype="<u2")
        if sha256(row.tobytes()).hexdigest() in seen:
            raise ValueError("window overlap")
        evaluation.append(row)
        if len(evaluation)==512:
            break
    if len(evaluation)!=512:
        raise ValueError("test size")
    save(DEST/"manifest.json",manifest)
    (DEST/"census.bin").write_bytes(b"".join(struct.pack("<IHH",i,j,n)
        for i,(_,j,n,_) in enumerate(manifest)))
    return torch.from_numpy(rows.astype("int64")),torch.tensor(np.stack(evaluation),dtype=torch.long)


def stream(m):
    return b"".join(p.detach().numpy().astype("<f4",copy=False).tobytes()
                    for k,p in sorted(m.named_parameters()))


def prune(teacher):
    m=deepcopy(teacher)
    m.layers=torch.nn.ModuleList([m.layers[0],m.layers[-1]])
    return m.requires_grad_(True).train()


@torch.no_grad()
def causal(teacher,student,batch):
    # Change the very next target, then everything after it. Earlier scores must agree.
    x=batch[:1,:-1].clone()
    k=12
    if x[0,k+1]==PAD:
        raise ValueError("short probe")
    a,b=teacher(x),student(x)
    alt=x.clone()
    alt[:,k+1:]=(alt[:,k+1:]+1)%1280
    i,j=teacher(alt),student(alt)
    if not torch.equal(a[:,:k+1],i[:,:k+1]) or not torch.equal(b[:,:k+1],j[:,:k+1]):
        raise ValueError("prefix")
    if F.cross_entropy(b[:,k],x[:,k+1])==F.cross_entropy(j[:,k],alt[:,k+1]):
        raise ValueError("lost target")
    if not torch.equal(a[:,k].softmax(-1),i[:,k].softmax(-1)):
        raise ValueError("misaligned soft label")
    # Independent scalar teacher against the actual batch row used by the student.
    pred=verified(SPAN).forward(x[0,:k+1].tolist(),last=True)[0]
    return float(np.abs(pred-a[0,k].numpy()).max())


def train(seed,teacher,rows):
    seq=list(range(len(rows)))
    Random(seed).shuffle(seq)
    shuffle=torch.Generator().manual_seed(seed+10)
    models={k:prune(teacher) for k in ARMS}
    opts={k:optimizer(m) for k,m in models.items()}
    hashes={k:sha256() for k in ARMS}
    duration={k:0. for k in ("teacher",*ARMS)}
    start=sha256(stream(models["hard"])).hexdigest()
    if any(sha256(stream(m)).hexdigest()!=start for m in models.values()):
        raise ValueError("initialization")
    count=0
    max_error=0.0
    for step in range(512):
        batch=rows[seq[4*step:4*step+4]]
        x,y=batch[:,:-1],batch[:,1:]
        valid=y!=PAD
        active=y[valid]
        count+=len(active)
        clock=perf_counter()
        with torch.no_grad():
            teacher_scores=teacher(x)[valid]
            if not teacher_scores.isfinite().all():
                raise ValueError("teacher logits")
            raw_error=(teacher_scores.softmax(-1).sum(1)-1).abs().max().item()
            max_error=max(max_error,raw_error)
            soft=teacher_scores.double().softmax(-1).float()
            if not torch.allclose(soft.double().sum(1),torch.ones(len(active),dtype=torch.float64),atol=1e-6,rtol=0):
                raise ValueError("teacher distribution")
            negative=soft[torch.randperm(len(active),generator=shuffle)]
        duration["teacher"]+=perf_counter()-clock
        rate=0.0004*min(1,(step+1)/32)*(.55+.45*math.cos(math.pi*step/512))
        for arm,m in models.items():
            clock=perf_counter()
            hashes[arm].update(batch.numpy().astype("<u2").tobytes())
            opt=opts[arm]
            for group in opt.param_groups:
                group["lr"]=rate
            opt.zero_grad(set_to_none=True)
            logits=m(x)[valid]
            loss=F.cross_entropy(logits,active)
            if arm!="hard":
                target=soft if arm=="mixed" else negative
                loss=.5*(loss+F.cross_entropy(logits,target))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.step()
            duration[arm]+=perf_counter()-clock
        if (step+1)%128==0:
            print(seed,step+1,count,flush=True)
    if len({h.hexdigest() for h in hashes.values()})!=1:
        raise ValueError("data order mismatch")
    return models,dict(seconds=duration,targets=count,raw_float_sum_error=max_error,start=start,order=hashes["hard"].hexdigest())


@torch.no_grad()
def bits(m,rows):
    m.eval()
    costs=[]
    for x in rows.split(8):
        pred=m(x[:,:-1])
        cost=-pred.double().log_softmax(-1).gather(2,x[:,1:,None]).sum((1,2))/math.log(2)
        costs.extend(cost.tolist())
    if not np.isfinite(costs).all():
        raise ValueError("bad evaluation")
    return np.array(costs)


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True,exist_ok=True)
    rows,test=data()
    teacher=reader(SPAN).requires_grad_(False)
    initial=prune(teacher)
    if sha256(b"PFN1"+stream(teacher)).hexdigest()!=PIN:
        raise ValueError("teacher stream")
    delta=causal(teacher,initial,rows[:1])
    if delta>5e-5:
        raise ValueError("reference")
    fixed={"teacher":bits(teacher,test),"initial":bits(initial,test)}
    report=dict(teacher=PIN,torch=torch.__version__,causal_error=delta,
                student_parameters=len(stream(initial))//4,
                manifest=sha256((DEST/"manifest.json").read_bytes()).hexdigest(),
                test_rows=sha256(test.numpy().astype("<u2").tobytes()).hexdigest(),
                orders={})
    for seed in (802,803):
        models,stats=train(seed,teacher,rows)
        if teacher.training or sha256(b"PFN1"+stream(teacher)).hexdigest()!=PIN:
            raise ValueError("teacher changed")
        results={**fixed,**{k:bits(m,test) for k,m in models.items()}}
        for name,m in models.items():
            (DEST/f"{name}-{seed}.f32").write_bytes(stream(m))
        stats["digests"]={k:sha256(stream(m)).hexdigest() for k,m in models.items()}
        stats["bpt"]={k:float(v.mean()/256) for k,v in results.items()}
        stats["perplexity"]={k:2**v for k,v in stats["bpt"].items()}
        stats["gain"]={k:paired(results[k]-results["mixed"],[256]*len(test))
                       for k in ("teacher","hard","shuffled")}
        for g in stats["gain"].values():
            g["tokens"]=g.pop("bytes")
        stats["pass"]=all(stats["gain"][k]["interval"][0]>0 for k in ("hard","shuffled"))
        report["orders"][seed]=stats
        save(DEST/f"costs-{seed}.json",{k:v.tolist() for k,v in results.items()})
        save(DEST/"result.json",report)
        print(seed,stats["bpt"],stats["pass"],flush=True)


if __name__=="__main__":
    main()
