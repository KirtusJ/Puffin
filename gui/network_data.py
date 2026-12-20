"""Read-only observations of the last position in the actual NumPy decoder."""
import json
import puffin
import numpy as np

from transformer.inference import BOS, EOS, PAD, HERE, verified
from transformer.student import CHOICES, Student

CATALOGUE={
    "span":("Span 853K","checkpoints/span"),
    "pair_lm":("Pair · ordinary","experimental/pair/ordinary"),
    "pair_rank":("Pair · reciprocal","experimental/pair/reciprocal"),
    "long":("Long · 1024","experimental/longform/long"),
    "local":("Local · 4×256","experimental/longform/local"),
    "mixed":("Distilled 525K","experimental/student/mixed-802.f32"),
    "hard":("Control 525K","experimental/student/hard-802.f32"),
    "guided":("Lesson · teachers","experimental/longform/guided"),
    "random":("Lesson · random","experimental/longform/random"),
    "ordinary":("Links · LM","experimental/links/ordinary.f32"),
    "observed":("Links · hard","experimental/links/observed.f32"),
    "aligned":("Links · teacher","experimental/links/aligned.f32"),
    "permuted":("Links · shuffled","experimental/links/permuted.f32"),
    "smoothed":("Links · smooth","experimental/links/smoothed.f32"),
    "within":("Links · by label","experimental/links/within.f32"),
    "duration":("Duration 853K","checkpoints/duration"),
    "natural":("Natural 853K","experimental/natural"),
    "association":("Association 853K","experimental/association"),
    "full":("Full 853K","experimental/full"),
    "varied":("Varied 853K","experimental/varied"),
}


def choices():
    return {k:label for k,(label,path) in CATALOGUE.items() if (HERE/path).exists()}


def load(key):
    if key not in CATALOGUE:
        raise ValueError("unknown checkpoint")
    if key=="span":
        return puffin.load()
    if key in CHOICES:
        return Student(key)
    try:
        return verified(HERE/CATALOGUE[key][1])
    except (FileNotFoundError,KeyError) as exc:
        raise ValueError("incomplete checkpoint") from exc


def label(codec,t):
    if t in (BOS,EOS,PAD):
        return {BOS:"[start]",EOS:"[end]",PAD:"[pad]"}[t]
    text=codec.raw[t].decode(errors="backslashreplace")
    return "".join("␣" if c==" " else c if c.isprintable() else ascii(c)[1:-1] for c in text)


def rms(x):
    return float(np.sqrt(np.square(x,dtype=np.float64).mean()))


def trace(key,model,ids):
    blocks=[]
    def record(i,heads,before,att,mlp,after):
        tensors=model.blocks[i]
        size=sum(w.size for w in tensors)
        blocks.append(dict(index=i+1,weight_rms=float(np.sqrt(sum(
            np.square(w,dtype=np.float64).sum() for w in tensors)/size)),
            input_rms=rms(before),attention_rms=rms(att),mlp_rms=rms(mlp),
            output_rms=rms(after),attention=heads.tolist()))
    logits=model.forward(ids,last=True,observe=record)[0].astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    p=np.exp(logits-logits.max())
    p/=p.sum()
    count=sum(w.size for block in model.blocks for w in block)
    count+=model.words.size+model.pos.size+model.gain.size
    return dict(id=key,name=CATALOGUE[key][0],sha256=model.weights_sha256,parameters=count,
                width=model.words.shape[1],heads=len(blocks[0]["attention"]),vocab=len(p),
                context=model.context,segment=model.segment,embedding_rms=blocks[0]["input_rms"],
                final_rms=blocks[-1]["output_rms"],blocks=blocks),p


def compare(left_id,right_id,prompt):
    if not isinstance(prompt,bytes) or len(prompt)>4096:
        raise ValueError("expected at most 4096 bytes")
    a=load(left_id)
    b=load(right_id)
    if a.merges_sha256!=b.merges_sha256:
        raise ValueError("tokenizers differ")
    ids=[BOS,*a.codec.encode(prompt)]
    if len(ids)>min(a.context,b.context):
        raise ValueError("prefix exceeds shared context")
    left,p=trace(left_id,a,ids)
    right,q=trace(right_id,b,ids)
    for panel,selected,other in ((left,p,q),(right,q,p)):
        panel["probabilities"]=selected.tolist()
        panel["top"]=[dict(id=int(i),token=label(a.codec,int(i)),p=float(selected[i]),
                          other_p=float(other[i]))
                      for i in np.argsort(-selected,kind="stable")[:5]]
    mean=(p+q)/2
    def kl(x):
        keep=x>0
        return (x[keep]*np.log2(x[keep]/mean[keep])).sum()
    return dict(schema="puffin.network.v1",prompt_hex=prompt.hex(),token_ids=ids,
                tokenizer_sha256=a.merges_sha256,backend="numpy",numpy=np.__version__,
                tokens=[label(a.codec,i) for i in ids],js_bits=float((kl(p)+kl(q))/2),
                left=left,right=right)


def scorecard(model):
    """Stored aggregate results for this exact file. Missing or stale records stay blank."""
    try:
        with (HERE/"evidence/links/card.json").open("rb") as f:
            raw=f.read(16385)
        if len(raw)>16384:
            return None
        data=json.loads(raw)
        if (data["schema"],data["names"],data["plain"])!=("puffin.links.v1",768,512):
            return None
        row=data["arms"][model["id"]]
        if model["sha256"]!=row["weights"]:
            return None
        if not all(type(row[k]) is float and np.isfinite(row[k]) and row[k]>=0
                   for k in ("bits","first","forced","plain_bpb")):
            return None
        if not row["first"]<=row["forced"]<=1:
            return None
        with (HERE/"evidence/links/balance_card.json").open("rb") as f:
            data=json.loads(f.read(16385))
        if (data["schema"],data["size"])!=("puffin.balance.v1",384):
            return None
        item=data["arms"][model["id"]]
        score=item["accuracy"]
        if item["weights"]!=model["sha256"] or type(score) is not float or not 0<=score<=1:
            return None
        row["balanced"]=score
        return row
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        return None
