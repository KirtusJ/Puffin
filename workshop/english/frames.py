"""Companion word-class model for scoring complete candidate sentences."""
from collections import Counter, defaultdict
from math import log2
import hashlib
import json
import struct
import zlib

from data import WORD, grams, sentences, training
from model import DEFAULT, Model, span, atomic_write, decompress, table

AUX = DEFAULT.with_suffix(".rbf")
# Hand-labelled function words are a decoder prior. The remaining classes are
# induced from form and pronoun/determiner followers in the word model.
GROUPS = {
    "pron": "he she i we you they it",
    "det": "a an the that this these those my her his our their your its",
    "prep": "in on out of with for from about inside into under over near behind by at through around up down",
    "aux": "was were did do does is am are will might would could can must should",
    "sub": "if while when after before until because as",
    "conj": "but or and so",
    "inf": "to",
    "neg": "not never",
}
CLOSED = {w:k for k,ws in GROUPS.items() for w in ws.split()}


def train(model,docs):
    from generate import predicate_ids
    verbs = predicate_ids(model)
    tags = {}
    for i,s in enumerate(model.forms):
        word = s.lower()
        tag = CLOSED.get(word)
        if not tag:
            if i in verbs:
                tag = "verb"
            elif s[0].isupper():
                tag = "name"
            elif word.endswith("ly"):
                tag = "adv"
            elif word.endswith("ing"):
                tag = "ing"
            elif word.endswith("ed"):
                tag = "ed"
            elif word.endswith("s"):
                tag = "plural"
            else:
                tag = "other"
        tags[word] = tag
    rows = defaultdict(Counter)
    seen = set()
    for doc in docs:
        seen.update(span(ws) for ws in grams(WORD.findall(doc.lower()),5))
        for words in sentences(doc.lower()):
            h = ["^"]
            for cat in [tags.get(w,"other") for w in words]+["$"]:
                for n in range(1,min(len(h),4)+1):
                    rows[" ".join(h[-n:])][cat] += 1
                h.append(cat)
    buf = json.dumps([tags,rows],sort_keys=True,separators=(",",":")).encode()
    body = struct.pack("<I",len(buf))+buf+b"".join(sorted(seen))
    atomic_write(AUX,b"RBF1"+hashlib.sha256(DEFAULT.read_bytes()).digest()+
                    hashlib.sha256(body).digest()+zlib.compress(body))


class Frames:
    def __init__(self, path=AUX, base=DEFAULT):
        with path.open("rb") as f:
            raw = f.read(16*1024*1024+1)
        with base.open("rb") as f:
            payload=f.read(32*1024*1024+1)
        if (len(payload)>32*1024*1024 or len(raw)>16*1024*1024 or raw[:4]!=b"RBF1"
                or raw[4:36]!=hashlib.sha256(payload).digest()):
            raise ValueError("companion mismatch")
        buf = decompress(raw[68:],24*1024*1024)
        if len(buf)<4 or raw[36:68]!=hashlib.sha256(buf).digest():
            raise ValueError("companion integrity")
        size, = struct.unpack_from("<I",buf)
        if size>12*1024*1024 or size+4>len(buf) or (len(buf)-size-4)%8:
            raise ValueError("companion length")
        body = table(buf[4:4+size])
        if not isinstance(body,list) or len(body)!=2:
            raise ValueError("frame structure")
        self.tags,self.rows=body
        tags=set(GROUPS)|{"verb","name","adv","ing","ed","plural","other"}
        if (not isinstance(self.tags,dict) or not 1<=len(self.tags)<=12002
                or any(not isinstance(t,str) or t not in tags or
                       (w not in ("<end>","<unk>") and (not WORD.fullmatch(w) or w!=w.lower()))
                       for w,t in self.tags.items())):
            raise ValueError("frame vocabulary")
        if not isinstance(self.rows,dict) or not 1<=len(self.rows)<=400000:
            raise ValueError("frame rows")
        for k,row in self.rows.items():
            seq=k.split(" ")
            if (not 1<=len(seq)<=4 or any(t not in tags and not (i==0 and t=="^")
                     for i,t in enumerate(seq)) or not isinstance(row,dict) or not row
                    or any((t not in tags and t!="$") or type(n)!=int or not 0<n<2**32
                           for t,n in row.items())):
                raise ValueError("invalid frame row")
        self.sums = {key:sum(r.values()) for key,r in self.rows.items()}
        self.seen = {buf[i:i+8] for i in range(4+size,len(buf),8)}
        if len(self.seen)*8!=len(buf)-size-4:
            raise ValueError("duplicate frame span")
        self.classes = len(set(self.tags.values())|{"$","other"})

    def subject(self, words, position):
        # Conservative abstention for ambiguous location-led prefixes. Require
        # a new explicit subject after the leading prepositional phrase.
        if self.tags.get(words[0])!="prep":
            return True
        # Require an object for the last preposition, including its optional
        # determiner, before seeking a new subject. This remains a heuristic.
        if position<=0:
            return False
        last = max(i for i in range(position) if self.tags.get(words[i])=="prep")
        first = last+1
        if first>=position:
            return False
        first += int(self.tags.get(words[first])=="det")
        return any(self.tags.get(w) in {"det","pron","name"} or w=="there"
                   for w in words[first+1:position])

    def adjust(self, words, archive=False):
        tags = [self.tags.get(w,"other") for w in words]
        history, loss = ["^"], 0.
        for token in tags+["$"]:
            p = 1/self.classes
            for n in range(1,min(len(history),4)+1):
                key = " ".join(history[-n:])
                if key in self.rows:
                    p = (self.rows[key].get(token,0)+24*p)/(self.sums[key]+24)
            loss -= log2(p)
            history.append(token)
        # Preferences for clause closure and narration with no dialogue formatting.
        # The ed class records morphology, not syntactic evidence of a verb.
        finite = [i for i,t in enumerate(tags) if i and tags[i-1]!="inf" and
                  (t in {"verb","aux"} or (t=="ed" and (archive or
                   (len(words[i])>4 and tags[i-1]=="pron"))))]
        clauses = 2 if words[0] in {"when","if","while","until","because"} else 1
        short = max(0,clauses-len(finite))
        speech = any(w in {"said","says","asked","shouted"} and words[i+1]!="that"
                     for i,w in enumerate(words[:-1]))
        borrowed = sum(span(ws) in self.seen for ws in grams(words,5))
        # Penalize a first verb with no subject after a coordination, and
        # apparent direct questions embedded in unpunctuated narration.
        dangling = bool(finite and tags[finite[0]-1] == "conj")
        question = any(w in {"why","who","what","where","how"} and
                       (archive or (i+2<len(tags) and tags[i+1]=="aux" and tags[i+2]=="pron"))
                       for i,w in enumerate(words) if i)
        return (-0.55*loss/(len(tags)+1) - 1.6*short - 1.85*speech
                - 1.55*dangling - 1.3*question
                - 0.75*borrowed/max(1,len(tags)-4) - 0.12*max(0,len(tags)-12))


if __name__ == "__main__":
    train(Model.load(DEFAULT), training()[0])
    f = Frames()
    print(len(f.rows),len(f.seen),AUX.stat().st_size,hashlib.sha256(AUX.read_bytes()).hexdigest())
