"""Puffin's native NumPy CPU reader. Parameters are data, never pickled code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import os

# Small matrix/vector calls are usually quicker with a single worker.
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np

if __package__:
    from .tokens import BOS,EOS,PAD,V,Codec
else:
    from tokens import BOS,EOS,PAD,V,Codec

HERE=Path(__file__).resolve().parent
D=128
L=4
T=128
H=4
EPS=1e-5


def verified(folder):
    with (Path(folder)/"manifest.json").open("rb") as f:
        raw=f.read(4097)
    if len(raw)>4096:
        raise ValueError("excessive metadata")
    def unique(fields):
        obj=dict(fields)
        if len(fields)!=len(obj):
            raise ValueError("duplicate metadata field")
        return obj
    meta=json.loads(raw,object_pairs_hook=unique)
    if (not isinstance(meta,dict) or not isinstance(meta.get("architecture"),list)
            or not all(type(v) is int for v in meta["architecture"])
            or not all(isinstance(meta.get(k),str) for k in ("direct.rbt","pairs.json"))):
        raise ValueError("invalid checkpoint metadata")
    if meta["architecture"] not in ([V,D,H,L,128],[V,D,H,L,256],[V,D,H,L,1024]):
        raise ValueError("architecture mismatch")
    blobs=[]
    for name in ("direct.rbt","pairs.json"):
        cap=4000000 if name=="direct.rbt" else 32768
        with (Path(folder)/name).open("rb") as f:
            b=f.read(cap+1)
        if len(b)>cap or sha256(b).hexdigest()!=meta[name]:
            raise ValueError("unexpected model component "+name)
        blobs.append(b)
    reader=Model(*blobs)
    if reader.context!=meta["architecture"][-1]:
        raise ValueError("context mismatch")
    return reader


def norm(x,gain):
    z=x-x.mean(axis=-1,keepdims=True)
    return z/np.sqrt((z*z).mean(axis=-1,keepdims=True)+EPS)*gain


def gelu(x):
    return x*.5*(1+np.tanh(np.float32(0.7978845608028654)*(x+.044715*x*x*x)))


def choose(weights,total,ticket):
    for i,w in enumerate(weights):
        ticket-=w
        if ticket<0:
            return i
    raise ValueError("weight overflow")


def nucleus(logits,rng,selector=choose):
    if logits.shape!=(V,) or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    z=logits.astype(np.float64)/.80
    z[[BOS,PAD]]=-np.inf
    ids=np.argsort(-z,kind="stable")
    exp=np.exp(z[ids]-z[ids[0]])
    n=1+np.searchsorted(np.cumsum(exp),.90*exp.sum())
    weights=tuple(max(1,round(float(x)*(1<<30))) for x in exp[:n])
    total=sum(weights)
    index=selector(weights,total,rng.randrange(total))
    if type(index)!=int or not 0<=index<len(weights):
        raise ValueError("invalid ticket selection")
    return int(ids[index])


class KV:
    """One request per buffer. Prefixes cannot cross model instances."""
    def __init__(self,model,capacity):
        if type(capacity)!=int or not 1<=capacity<=model.context:
            raise ValueError("cache extent")
        self.model=model
        self.size=0
        self.buffer=np.empty((len(model.blocks),2,capacity,H,D//H),dtype=np.float32)


class Model:
    segment=None

    def __init__(self,src,merges):
        self.weights_sha256=sha256(src).hexdigest()
        self.merges_sha256=sha256(merges).hexdigest()
        self.codec=Codec(json.loads(merges))
        self.context={b"RBT1":128,b"PFN1":256,b"PFNB":1024,b"PFNL":1024}.get(src[:4])
        if src[:4]==b"PFNB":
            self.segment=256
        if not self.context or len(src)!=4+4*(820352+self.context*D):
            raise ValueError("model header or size")
        data=np.frombuffer(src,dtype="<f4",offset=4)
        self._parameters(data,L)

    def _parameters(self,data,depth):
        if not np.all(np.isfinite(data)) or np.max(abs(data),initial=0)>64:
            raise ValueError("weight range")
        p=0
        def take(n,m=None):
            nonlocal p
            shape=(n,) if m is None else (n,m)
            end=p+n*(m or 1)
            result=data[p:end].reshape(shape)
            p=end
            return result
        self.blocks=[(take(D),take(D),take(D,3*D),take(D,D),take(3*D,D),take(3*D,D))
                     for _ in range(depth)]
        self.gain,self.pos,self.words=take(D),take(self.context,D),take(V,D)
        if p!=data.size:
            raise ValueError("trailing weights")

    def forward(self,ids,cache=None,*,last=False,skip_after_bos=0,observe=None):
        """Append only new positions when the caller supplies an empty or partial KV list."""
        n=len(ids)
        fixed=isinstance(cache,KV)
        if fixed:
            offset=cache.size
            if cache.model is not self or offset+n>cache.buffer.shape[2]:
                raise ValueError("wrong model or insufficient cache")
        else:
            offset=0 if not cache else len(cache[0][0])
        if not 1<=n<=self.context-offset or min(ids)<0 or max(ids)>=V:
            raise ValueError("context extent")
        pos=self.pos[offset:offset+n]
        if skip_after_bos:
            # Evaluation only. Keep absolute positions of the retained suffix.
            if (self.segment or cache is not None or ids[0]!=BOS or type(skip_after_bos)!=int or
                    not 0<skip_after_bos<=self.context-n):
                raise ValueError("invalid position ablation")
            pos=np.concatenate([self.pos[:1],self.pos[1+skip_after_bos:n+skip_after_bos]])
        x=self.words[ids]+pos
        if n>1:
            row,col=np.triu_indices(n,1)
            col+=offset
        if self.segment:
            starts=np.arange(offset,offset+n)//self.segment*self.segment
            past=np.arange(offset+n)[None,:]<starts[:,None]
        for i,(a,b,down,proj,qkv,up) in enumerate(self.blocks):
            q,k,v=(norm(x,a)@qkv.T).reshape(n,3,H,D//H).transpose(1,0,2,3)
            if fixed:
                keys,values=cache.buffer[i]
                keys[offset:offset+n]=k
                values[offset:offset+n]=v
                k,v=keys[:offset+n],values[:offset+n]
            elif cache is not None:
                if offset:
                    k=np.concatenate([cache[i][0],k])
                    v=np.concatenate([cache[i][1],v])
                    cache[i]=(k,v)
                else:
                    cache.append((k.copy(),v.copy()))
            score=(q.transpose(1,0,2)@k.transpose(1,2,0))*np.float32((D//H)**-.5)
            if n>1:
                score[:,row,col]=-np.inf
            if self.segment:
                score[:,past]=-np.inf
            s=np.exp(score-score.max(axis=-1,keepdims=True))
            weights=s/s.sum(axis=-1,keepdims=True)
            z=weights@v.transpose(1,0,2)
            att=z.transpose(1,0,2).reshape(n,D)@proj.T
            before=x
            x=x+att
            mlp=gelu(norm(x,b)@up.T)@down.T
            x=x+mlp
            if observe is not None:
                observe(i,weights[:,-1].copy(),before[-1].copy(),att[-1].copy(),
                        mlp[-1].copy(),x[-1].copy())
        if fixed:
            cache.size+=n
        return norm(x[-1:] if last else x,self.gain)@self.words.T

    def sample(self, prompt, seed=1001, max_tokens=None, selector=choose, *, cancel=None, progress=None):
        """Return (raw continuation bytes, token IDs, stop). Budget counts new predictions."""
        if not isinstance(prompt,bytes) or len(prompt)>4096 or type(seed)!=int:
            raise ValueError("expected at most 4096 prompt bytes and an integer seed")
        if max_tokens is not None and (type(max_tokens)!=int or max_tokens<1):
            raise ValueError("positive generation budget required")
        prefix=[BOS]+self.codec.encode(prompt)
        room=self.context+1-len(prefix)
        if room<1:
            raise ValueError(f"prefix exceeds {self.context-1} tokens")
        budget=room if max_tokens is None else min(room,max_tokens)
        cache=[]
        rng=random.Random(seed)
        chunk=prefix
        out=[]
        for step in range(budget):
            if cancel is not None and cancel():
                raise InterruptedError("generation stopped")
            logits=self.forward(chunk,cache,last=True)[0]
            token=nucleus(logits,rng,selector)
            if progress is not None:
                progress(step+1,budget)
            if cancel is not None and cancel():
                raise InterruptedError("generation stopped")
            if token==EOS:
                return self.codec.decode(out),out,"eos"
            out.append(token)
            chunk=[token]
        return self.codec.decode(out),out,"window" if budget==room else "limit"

    def legacy_four(self,prompt,seed=1001,selector=choose):
        """Reproduce the original punctuation-truncated evaluation only."""
        if len(prompt.encode())>4096:
            raise ValueError("oversized prompt")
        prefix=[BOS]+self.codec.encode(prompt.encode())
        if len(prefix)>T:
            raise ValueError("prefix exceeds 127 tokens")
        cache=[]
        rng=random.Random(seed)
        ids=prefix
        result=b""
        stops=0
        for step in range(96):
            if len(prefix)+step>T:
                return result,"window"
            logits=self.forward(ids,cache)[-1]
            t=nucleus(logits,rng,selector)
            if t==EOS:
                return result,"eos"
            ids=[t]
            raw=self.codec.raw[t]
            result+=raw
            stops+=sum(c in b".?!" for c in raw)
            if stops>=4:
                return result,"four"
        return result,"limit"


def main():
    ap=argparse.ArgumentParser(description="Historical 128-position model. For Puffin 853K run puffin.py from the root.")
    ap.add_argument("prompt")
    ap.add_argument("--seed",type=int,default=1001)
    ap.add_argument("--openings",action="store_true",help="experimental continued-pretraining weights")
    ap.add_argument("--emperor",action="store_true",help="delegate weighted ticket selection to rank.emp")
    args=ap.parse_args()
    select=choose
    if args.emperor:
        sys.path.insert(0,str(HERE.parent/"workshop/english"))
        from choice import Selector
        select=Selector(HERE.parent/"workshop/out"/("emperor.dll" if sys.platform=="win32" else "emperor.so")).select
    engine=verified(HERE/"experimental/openings" if args.openings else HERE)
    more,_,_=engine.sample(args.prompt.encode(),args.seed,selector=select)
    # Display escaping is distinct from the byte stream returned by Model.sample.
    s=args.prompt+more.decode("utf8",errors="backslashreplace")
    s="".join(c if c.isprintable() else ascii(c)[1:-1] for c in s)
    sys.stdout.buffer.write(s.encode("utf8")+b"\n")


if __name__=="__main__":
    main()
