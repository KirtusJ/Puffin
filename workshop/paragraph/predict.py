"""Portable, integer-only Elman cell with a clipped hidden state."""
from pathlib import Path
import struct
from corpus import ACTIONS, START, TOPICS, OUT

H = 16
N = len(ACTIONS)
Q = 64
FILE = OUT/"rook.rbn"


class Net:
    def __init__(self, data):
        if len(data)!=4+(N+1+len(TOPICS)+H+N)*H+N*2 or data[:4]!=b"RBN1":
            raise ValueError("unrecognized RBN payload")
        pos = 4

        def get(n):
            nonlocal pos
            vals = struct.unpack_from("<"+str(n*H)+"b",data,pos)
            pos += n*H
            return [vals[i:i+H] for i in range(0,len(vals),H)]

        self.words = get(N+1)
        self.topics = get(len(TOPICS))
        self.rec = get(H)
        self.out = get(N)
        self.bias = struct.unpack_from("<"+str(N)+"h",data,pos)

    def step(self, topic, last, state, mask=False):
        em, cue = self.words[last], self.topics[topic]
        h = []
        for i,row in enumerate(self.rec):
            x = sum(s*w for s,w in zip(state,row))//Q + em[i] + (0 if mask else cue[i])
            h.append(max(0,min(Q,x)))
        return h

    def weight(self, h, index):
        x = sum(s*w for s,w in zip(h,self.out[index])) + self.bias[index]*Q
        z = max(0,min(4095,2048+x//16))
        return (256+(z%256)) << (z//256)

    def scores(self, h):
        return [self.weight(h,i) for i in range(N)]
