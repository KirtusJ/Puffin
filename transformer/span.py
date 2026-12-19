"""Matched CPU pretraining for the 128-token control and 256-token candidate."""
import argparse
from hashlib import sha256
import json
import math
import shutil
import time

import numpy as np
import torch

from network import Decoder
from tokens import PAD
from windows import BASE, RUN, BATCH, N, reshape, save

START = "0689bc3308c5c36c699772de737017070e25b4e471e90381bcaf964b654a4ec2"


def init(size, base=BASE, digest=START):
    torch.manual_seed(119)
    model = Decoder(size)
    raw = (base/"direct.rbt").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("incorrect initial model")
    offset = 4
    with torch.no_grad():
        for name,p in sorted(model.named_parameters()):
            dst = p[:128] if name == "pos" and raw[:4] == b"RBT1" else p
            vals = np.frombuffer(raw, dtype="<f4", count=dst.numel(), offset=offset)
            dst.copy_(torch.from_numpy(vals.copy().reshape(dst.shape)))
            offset += vals.nbytes
        if size == 256 and raw[:4] == b"RBT1":
            # Exclude the start embedding. Mix neighboring late positions with noise.
            src = model.pos[96:128]
            model.pos[128:] = src.mean(0) + 0.5 * src.std(0) * torch.randn_like(model.pos[128:])
    if offset != len(raw):
        raise ValueError("weight extent")
    return model


def load(folder=RUN):
    a = np.load(folder/"windows.npy", allow_pickle=False)
    j = json.loads((folder/"windows.json").read_bytes())
    if a.shape != (N,257) or sha256(a.tobytes()).hexdigest()!=j["sha256"]:
        raise ValueError("mismatched inputs")
    return a, j


def batches(a, size, trim):
    for i in range(0,len(a),BATCH):
        rows = reshape(a[i:i+BATCH],size)
        if trim:
            # Only remove rows with no targets and columns entirely beyond the last target.
            rows = rows[rows[:,1] != PAD]
            end = (rows != PAD).sum(axis=1).max()
            rows = rows[:,:end]
        yield torch.from_numpy(rows.astype("int64"))


def optimizer(model):
    params = [dict(params=[p for p in model.parameters() if p.ndim==n],
                   weight_decay=.1 if n==2 else 0.) for n in (1,2)]
    return torch.optim.AdamW(params, lr=.0006, betas=(.9,.95))


def step(model, opt, b):
    opt.zero_grad(set_to_none=True)
    loss = model.loss(b)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return loss.item()/math.log(2)


def benchmark(a):
    # In-process, swapped order, same 20 minibatches and optimizer initialization.
    report = []
    for threads,trim in [(2,True),(3,False),(3,True),(3,True),(3,False),(2,True)]:
        torch.set_num_threads(threads)
        model = init(256)
        opt = optimizer(model)
        start = 0
        for i,b in enumerate(batches(a[:24*BATCH],256,trim)):
            if i == 4:
                start = time.perf_counter()
            loss = step(model,opt,b)
        seconds = time.perf_counter()-start
        valid = int((a[4*BATCH:24*BATCH,1:]!=PAD).sum())
        report.append(dict(threads=threads,trim=trim,seconds=seconds,valid=valid,
                           per_second=round(valid/seconds),last_bits=loss))
        print(report[-1],flush=True)
    save(RUN/"bench.json",report)


def train(size, threads, a, j, *, output=RUN, base=BASE, digest=START):
    torch.set_num_threads(threads)
    model = init(size,base,digest)
    opt = optimizer(model)
    folder = output/str(size)
    folder.mkdir(exist_ok=True)
    steps = N//BATCH
    log = dict(initial=digest, torch=torch.__version__, seed=119, threads=threads,
               parameters=sum(p.numel() for p in model.parameters()), context=size,
               updates=steps, documents_per_update=BATCH, windows=j, timing=[])
    before = time.perf_counter()
    last = before
    tokens = count = 0
    acc = 0.
    for i,b in enumerate(batches(a,size,True),1):
        stage = max(0,(i-100)/(steps-100))
        lr = .00065*min(i/100,1)*(.12+.88*(1+math.cos(math.pi*stage))/2)
        for g in opt.param_groups:
            g["lr"] = lr
        value = step(model,opt,b)
        n = int((b[:,1:]!=PAD).sum())
        tokens += n
        count += n
        acc += n*value
        if i % 256 == 0 or i == steps:
            now = time.perf_counter()
            log["timing"].append(dict(update=i,targets=tokens,bits=acc/count,
                                      seconds=round(now-before,3),rate=round(count/(now-last))))
            print(size,log["timing"][-1],flush=True)
            count = 0
            acc = 0.
            last = now
            save(folder/"fit.json",log)
            model.save(folder/"direct.rbt")
    if tokens != j["targets"]:
        raise ValueError("missing targets")
    shutil.copyfile(base/"pairs.json",folder/"pairs.json")
    meta = json.loads((base/"manifest.json").read_bytes())
    meta["architecture"][-1] = size
    meta["direct.rbt"] = sha256((folder/"direct.rbt").read_bytes()).hexdigest()
    log["final"] = meta["direct.rbt"]
    save(folder/"fit.json",log)
    save(folder/"manifest.json",meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["benchmark","128","256","both"])
    parser.add_argument("--threads",type=int,choices=[1,2,3,4],default=3)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    data, info = load()
    if args.mode == "benchmark":
        benchmark(data)
    else:
        for context in ([256,128] if args.mode=="both" else [int(args.mode)]):
            train(context,args.threads,data,info)
