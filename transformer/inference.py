"""NumPy CPU path. RBT1 is a fixed little-endian stream, with no tensor program."""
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

from tokens import BOS,EOS,PAD,V,Codec

HERE=Path(__file__).resolve().parent
D=128
L=4
T=128
H=4
EPS=1e-5


def verified(folder):
    meta=json.loads((folder/"manifest.json").read_bytes())
    if meta["architecture"]!=[V,D,H,L,T]:
        raise ValueError("architecture mismatch")
    blobs=[]
    for name in ("direct.rbt","pairs.json"):
        with (folder/name).open("rb") as f:
            b=f.read(4000001)
        if len(b)>4000000 or sha256(b).hexdigest()!=meta[name]:
            raise ValueError("unexpected model component "+name)
        blobs.append(b)
    return Model(*blobs)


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


class Model:
    def __init__(self,src,merges):
        self.codec=Codec(json.loads(merges))
        if len(src)>4000000 or src[:4]!=b"RBT1" or len(src)%4:
            raise ValueError("model header or size")
        data=np.frombuffer(src,dtype="<f4",offset=4)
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
                     for _ in range(L)]
        self.gain,self.pos,self.words=take(D),take(T,D),take(V,D)
        if p!=data.size:
            raise ValueError("trailing weights")

    def forward(self,ids,cache=None):
        """Append only new positions when the caller supplies an empty or partial KV list."""
        n=len(ids)
        offset=0 if not cache else len(cache[0][0])
        if not 1<=n<=T-offset or min(ids)<0 or max(ids)>=V:
            raise ValueError("context extent")
        x=self.words[ids]+self.pos[offset:offset+n]
        for i,(a,b,down,proj,qkv,up) in enumerate(self.blocks):
            q,k,v=(norm(x,a)@qkv.T).reshape(n,3,H,D//H).transpose(1,0,2,3)
            if cache is not None:
                if offset:
                    k=np.concatenate([cache[i][0],k])
                    v=np.concatenate([cache[i][1],v])
                    cache[i]=(k,v)
                else:
                    cache.append((k.copy(),v.copy()))
            score=(q.transpose(1,0,2)@k.transpose(1,2,0))*np.float32((D//H)**-.5)
            if n>1:
                score[:,np.triu_indices(n,1)[0],offset+np.triu_indices(n,1)[1]]=-np.inf
            s=np.exp(score-score.max(axis=-1,keepdims=True))
            z=(s/s.sum(axis=-1,keepdims=True))@v.transpose(1,0,2)
            x=x+z.transpose(1,0,2).reshape(n,D)@proj.T
            x=x+gelu(norm(x,b)@up.T)@down.T
        return norm(x,self.gain)@self.words.T

    def write(self,prompt,seed=1001,selector=choose):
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
    ap=argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--seed",type=int,default=1001)
    ap.add_argument("--openings",action="store_true",help="experimental continued-pretraining weights")
    ap.add_argument("--emperor",action="store_true",help="delegate weighted ticket selection to rank.emp")
    args=ap.parse_args()
    select=choose
    if args.emperor:
        sys.path.insert(0,str(HERE.parent/"english"))
        from generate import native
        select=native().select
    engine=verified(HERE/"experimental/openings" if args.openings else HERE)
    more,_=engine.write(args.prompt,args.seed,select)
    # Display escaping is distinct from the byte stream returned by Model.write.
    s=args.prompt+more.decode("utf8",errors="backslashreplace")
    s="".join(c if c.isprintable() else ascii(c)[1:-1] for c in s)
    sys.stdout.buffer.write(s.encode("utf8")+b"\n")


if __name__=="__main__":
    main()
