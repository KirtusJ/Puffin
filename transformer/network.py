"""Training-only PyTorch decoder. Inference has an independent NumPy implementation."""
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from tokens import PAD,V

D=128
DEPTH=4
HEADS=4
CTX=128
EPS=1e-5
SEED=4081


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.LayerNorm(D,eps=EPS,bias=False)
        self.b=nn.LayerNorm(D,eps=EPS,bias=False)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.proj=nn.Linear(D,D,bias=False)
        self.up=nn.Linear(D,3*D,bias=False)
        self.down=nn.Linear(3*D,D,bias=False)

    def forward(self,x):
        n,t,d=x.shape
        q,k,v=self.qkv(self.a(x)).reshape(n,t,3,HEADS,d//HEADS).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        y=x+self.proj(a.transpose(1,2).reshape(n,t,d))
        return y+self.down(F.gelu(self.up(self.b(y)),approximate="tanh"))


class Decoder(nn.Module):
    def __init__(self, context=CTX):
        super().__init__()
        self.words=nn.Embedding(V,D)
        self.pos=nn.Parameter(torch.empty(context,D))
        self.layers=nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm=nn.LayerNorm(D,eps=EPS,bias=False)
        with torch.no_grad():
            for k,p in self.named_parameters():
                if p.ndim>=2:
                    std=0.02/math.sqrt(2*DEPTH) if (".down" in k or ".proj" in k) else 0.02
                    if k=="pos":
                        std=0.006
                    p.normal_(0,std)

    def forward(self,ids):
        x=self.words(ids)+self.pos[:ids.size(1)]
        for layer in self.layers:
            x=layer(x)
        return F.linear(self.norm(x),self.words.weight)

    def loss(self,s,reduction="mean"):
        return F.cross_entropy(self(s[:,:-1]).flatten(0,1),s[:,1:].reshape(-1),
                               ignore_index=PAD,reduction=reduction)

    def save(self,path):
        # A fixed-layout float32 stream. No Python object loading in the reader.
        tmp=Path(path).with_suffix(".pending")
        with tmp.open("wb") as f:
            if self.pos.size(0) not in (128,256):
                raise ValueError("context")
            f.write(b"RBT1" if self.pos.size(0)==128 else b"PFN1")
            for key,p in sorted(self.named_parameters()):
                f.write(p.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
        tmp.replace(path)


def fresh():
    torch.manual_seed(SEED)
    return Decoder()
