"""Direct conditional prediction and unfiltered sampling. See CONTEXT.md for the design."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import urllib.request

import numpy as np

from inference import HERE, verified
from prepare import normalize
from sources import DATA, read
from tokens import BOS
from windows import BASE, RUN, additional, save


def validation(replication=False):
    _, seen = additional(replication)
    if replication:
        seen.update(normalize(r)[1] for r in read("continuity"))
    for key in ("valid","second","third"):
        seen.update(normalize(r)[1] for r in read(key))
    rows = []
    for raw in read("replication" if replication else "continuity"):
        doc,h = normalize(raw)
        if doc and h not in seen:
            rows.append(doc)
            seen.add(h)
    Random(63019).shuffle(rows)
    return rows


def prose():
    """A single work evaluated as consecutive blocks. Never use it for fitting."""
    path = DATA/"alice.txt"
    if path.exists():
        text = path.read_bytes()
    else:
        with urllib.request.urlopen("https://www.gutenberg.org/cache/epub/11/pg11.txt", timeout=60) as f:
            text = f.read(400000)
    if sha256(text).hexdigest()!="01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e":
        raise ValueError("Project Gutenberg #11 snapshot differs")
    start = text.index(b"Alice was beginning")
    end = text.index(b"*** END OF",start)
    return normalize(text[start:end])[0]


def losses(m, history, target, *, skip=0):
    # Teacher force the identical suffix, including all but its last label as input.
    x = history + target[:-1]
    if not history or len(x)>m.context:
        raise ValueError("conditional extent")
    z = m.forward(x,skip_after_bos=skip)[-len(target):].astype("float64")
    z -= z.max(axis=1,keepdims=True)
    return (np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(target)),target])/np.log(2.)


def paired(delta, sizes):
    # Ratio of sums. Resampling units are documents, never tokens.
    delta = np.array(delta)
    sizes = np.asarray(sizes)
    use = sizes>0
    delta,sizes = delta[use],sizes[use]
    if not len(delta):
        return None
    rng = np.random.default_rng(428)
    sample = rng.integers(len(delta),size=(4000,len(delta)))
    boots = delta[sample].sum(axis=1)/sizes[sample].sum(axis=1)
    return dict(documents=len(sizes), bytes=int(sizes.sum()), change=float(delta.sum()/sizes.sum()),
                median=float(np.median(delta/sizes)), positive=float((delta>0).mean()),
                interval=np.quantile(boots,[.025,.975]).tolist())


def ablate(m, rows, text):
    c = m.codec
    rec = []
    for i,ids in enumerate(rows):
        old, recent, y = ids[:112], ids[112:240], ids[240:256]
        def score(prefix):
            return losses(m,[BOS]+prefix+recent,y)
        orig = score(old)
        donor = sum(score(rows[(i+j)%len(rows)][:112]) for j in (1,113))/2
        swapped = score(old[56:]+old[:56])
        shuffled = old.copy()
        Random(27301+i).shuffle(shuffled)
        permuted = score(shuffled)
        local = losses(m,[BOS]+recent,y,skip=112)
        reset = losses(m,ids[127:240],y)
        absent = np.array([t not in old for t in y])
        # Ignore held-out blocks with a verbatim match of all 16 targets.
        novel = c.decode(y) not in text
        rec.append(dict(doc=sha256(c.decode(ids)).hexdigest(),byte_count=len(c.decode(y)),
                        no_match=novel,absent_bytes=sum(len(c.raw[t]) for t in y if t not in old),
                        intact=orig.sum(),donor=donor.sum(),order=swapped.sum(),permuted=permuted.sum(),local=local.sum(),reset=reset.sum(),
                        absent_delta=(donor-orig)[absent].sum()))
    out = {}
    for key in ("donor","order","permuted","local","reset"):
        out[key] = paired([r[key]-r["intact"] for r in rec],[r["byte_count"] for r in rec])
    for key,rs in (("absent",rec),("absent_unique",[r for r in rec if r["no_match"]])):
        out[key] = paired([r["absent_delta"] for r in rs],[r["absent_bytes"] for r in rs])
    out["donor_minus_local"] = paired([r["donor"]-r["local"] for r in rec],[r["byte_count"] for r in rec])
    out["target_matches"] = sum(not r["no_match"] for r in rec)
    return out,rec


def predict(models, rows):
    doc = []
    codec = models["long"].codec
    for ids in rows:
        a,b = ids[:128],ids[128:256]
        byte = [len(codec.decode(t)) for t in (a,b)]
        r = dict(bytes=byte,begin={},later={},last={})
        for label,m in models.items():
            # Both 128-position decoders see position 128 as the initial input of block 2.
            r["begin"][label] = losses(m,[BOS],a).sum()
            r["later"][label] = losses(m,[a[-1]],b).sum()
            r["last"][label] = losses(m,ids[127:240],ids[240:256]).sum()
        if models["initial"].context==256:
            prior = losses(models["initial"],[BOS],ids)
            r["later"]["prior"] = prior[128:].sum()
            r["last"]["prior"] = prior[-16:].sum()
        full = losses(models["long"],[BOS],ids)
        r["later"]["full"] = full[128:].sum()
        r["last"]["full"] = full[-16:].sum()
        r["seam"] = [full[i:i+16].sum()/len(codec.decode(ids[i:i+16]))
                     for i in (96,112,128,144)]
        r["tail_bytes"] = len(codec.decode(ids[240:256]))
        doc.append(r)
    report = {}
    for k in ("begin","later","last"):
        size = [r["tail_bytes"] if k=="last" else r["bytes"][int(k=="later")] for r in doc]
        losses_by_label = {label:np.array([r[k][label] for r in doc]) for label in doc[0][k]}
        report[k] = {label:float(total.sum()/sum(size)) for label,total in losses_by_label.items()}
        best = "long" if k=="begin" else "full"
        for name in ("initial","control","prior"):
            if name not in losses_by_label:
                continue
            report[k][name+"_minus_candidate"] = paired(losses_by_label[name]-losses_by_label[best],size)
    report["mean_document_bpb_by_16_from_96"] = np.mean([r["seam"] for r in doc],axis=0).tolist()
    return report,doc


def generate(models, docs):
    codec = models["long"].codec
    rows = []
    summary = {}
    arms = ["initial","control","long","extended"]
    if models["initial"].context==256:
        arms.append("prior_extended")
    for doc in docs:
        p = b" ".join(doc.split()[:8])
        if len(doc.split())<8 or len(codec.encode(p))>31:
            continue
        seed = 7351+len(rows)
        row = dict(prompt=p.decode(),seed=seed)
        for arm in arms:
            m = models[{"extended":"long","prior_extended":"initial"}.get(arm,arm)]
            raw,ids,why = m.sample(p,seed,192 if arm.endswith("extended") else 96)
            row[arm] = dict(text=raw.decode("utf8","backslashreplace"),hex=raw.hex(),
                            count=len(ids),stop=why)
        rows.append(row)
        if len(rows)==32:
            break
    if len(rows)!=32:
        raise ValueError("sample count")
    for arm in arms:
        repeats = total = 0
        for r in rows:
            words = r[arm]["text"].casefold().split()
            grams = list(zip(words,words[1:],words[2:],words[3:]))
            repeats += len(grams)-len(set(grams))
            total += len(grams)
        summary[arm] = dict(stops=dict(Counter(r[arm]["stop"] for r in rows)),
                            repeated_fourgrams=repeats, fourgrams=total)
    return summary,rows


def run(folder, shipped,replication=False):
    folder.mkdir(parents=True,exist_ok=True)
    models = dict(initial=verified(BASE),
                  control=verified(HERE/"experimental/matched" if shipped else RUN/"128"),
                  long=verified(HERE/"checkpoints/span" if shipped else RUN/"256"))
    if replication:
        models["initial"] = models["long"]
        models["long"] = verified(HERE/"checkpoints/duration" if shipped else RUN/"duration/256")
    c = models["long"].codec
    if any(m.codec.raw!=c.raw for m in models.values()):
        raise ValueError("mismatched vocabulary")
    docs = validation(replication)
    rows = [ids[:256] for d in docs if len(ids:=c.encode(d))>=256][:512]
    if len(rows)!=512:
        raise ValueError("insufficient long documents")
    report = dict(validation_pool=len(docs),documents=len(rows),
                  tokens_sha256=sha256(np.asarray(rows,dtype="<u2").tobytes()).hexdigest())
    report["free"],free = generate(models,docs)
    save(folder/"unfiltered.json",free)
    print("free",report["free"],flush=True)
    report["stories"],predict_rows = predict(models,rows)
    print("stories",report["stories"]["last"],flush=True)
    sources = ["train","additional"] + (["more"] if replication else [])
    text = b"\0".join(normalize(r)[0] for k in sources for r in read(k))
    report["context"],records = ablate(models["long"],rows,text)
    del text
    for row,s in zip(records,predict_rows,strict=True):
        if abs(row["reset"]-s["last"]["long"])>1e-5 or abs(row["intact"]-s["last"]["full"])>1e-5:
            raise ValueError("inconsistent teacher forcing")
        row["scores"] = s
    save(folder/"documents.json",records)
    print("context",report["context"],flush=True)
    ids = c.encode(prose())
    blocks = [ids[i:i+256] for i in range(0,len(ids)-255,256)]
    transfer,_ = predict(models,blocks)
    report["prose"] = dict(blocks=len(blocks),**{k:{name:score for name,score in transfer[k].items()
                                      if type(score) is float} for k in ("begin","later","last")})
    save(folder/"results.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained",action="store_true",help="read local training results")
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    out = RUN/"duration" if args.replication else RUN
    run(out/("evaluation" if args.trained else "replay"), not args.trained, args.replication)
