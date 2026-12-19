"""Transparent byte-pair tokenizer. Every byte is representable without UNK."""
from collections import Counter,defaultdict
from functools import lru_cache
import re

BOS,EOS,PAD=256,257,258
FIRST=259
V=1280
PIECES=re.compile(rb" ?[a-zA-Z]+| ?[0-9]+| ?[^a-zA-Z0-9\s]+|\s")


def combine(parts,a,b,code):
    seq=[]
    for t in parts:
        if seq and seq[-1]==a and t==b:
            seq[-1]=code
        else:
            seq.append(t)
    return tuple(seq)


def fit(docs):
    freq=Counter(w for doc in docs for w in PIECES.findall(doc))
    # Update only words containing the chosen pair. Stable IDs break all ties.
    seq=[tuple(w) for w in freq]
    count=list(freq.values())
    uses=defaultdict(set)
    pairs=Counter()
    def adjust(i,d):
        s=seq[i]
        for key,n in Counter(zip(s,s[1:])).items():
            pairs[key]+=n*count[i]*d
            if d>0:
                uses[key].add(i)
            else:
                uses[key].remove(i)
    for i in range(len(seq)):
        adjust(i,1)
    merges=[]
    for code in range(FIRST,V):
        best=max(pairs.values())
        if best<2:
            raise ValueError("too little data for vocabulary")
        a,b=min(key for key,n in pairs.items() if n==best)
        merges.append([a,b])
        for i in list(uses[a,b]):
            adjust(i,-1)
            seq[i]=combine(seq[i],a,b,code)
            adjust(i,1)
    return merges


class Codec:
    def __init__(self, merges):
        if len(merges)!=V-FIRST:
            raise ValueError("merge count")
        self.raw=[bytes([i]) for i in range(256)]+[b""]*3
        self.rank={}
        for i,(a,b) in enumerate(merges,FIRST):
            if (any(type(t)!=int or t<0 or t>=i or BOS<=t<FIRST for t in (a,b))
                or (a,b) in self.rank or len(self.raw[a])+len(self.raw[b])>96):
                raise ValueError("invalid pair")
            self.rank[a,b]=i
            self.raw.append(self.raw[a]+self.raw[b])

    @lru_cache(maxsize=65536)
    def piece(self,raw):
        s=tuple(raw)
        while len(s)>1:
            r,a,b=min((self.rank.get((a,b),V),a,b) for a,b in zip(s,s[1:]))
            if r==V:
                break
            s=combine(s,a,b,r)
        return s

    def encode(self,doc):
        return [t for word in PIECES.findall(doc) for t in self.piece(word)]

    def decode(self,ids):
        return b"".join(self.raw[i] for i in ids)
