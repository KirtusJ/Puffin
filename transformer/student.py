"""Two-block research reader for pinned student checkpoints."""
import argparse
from hashlib import sha256
import json

import numpy as np

if __package__:
    from .inference import HERE, Model
    from .tokens import Codec
else:
    from inference import HERE, Model
    from tokens import Codec

DATA=HERE/"evidence/recall/distillation"
SIZE=524928
PAIRS="85036be6d50250f4cfdb4c8466875d724dd893cde3e4da2a6e856c961161d9c7"


LINKS=("ordinary","observed","aligned","permuted")
CONTROLS=("smoothed","within")
CHOICES=("mixed","hard",*LINKS,*CONTROLS)


class Student(Model):
    def __init__(self,arm):
        if arm not in CHOICES:
            raise ValueError("student arm")
        source=HERE/"checkpoints/span/pairs.json"
        with source.open("rb") as f:
            merges=f.read(32769)
        self.merges_sha256=sha256(merges).hexdigest()
        if self.merges_sha256!=PAIRS:
            raise ValueError("tokenizer mismatch")
        self.codec=Codec(json.loads(merges))
        if arm in LINKS+CONTROLS:
            trace="fit_trace.json" if arm in LINKS else "control_trace.json"
            meta=json.loads((HERE/"evidence/links"/trace).read_bytes())
            expected=meta["digests"][arm]
            source=HERE/f"experimental/links/{arm}.f32"
        else:
            meta=json.loads((DATA/"result.json").read_bytes())
            expected=meta["orders"]["802"]["digests"][arm]
            source=HERE/f"experimental/student/{arm}-802.f32"
        with source.open("rb") as f:
            raw=f.read(4*SIZE+1)
        self.weights_sha256=sha256(raw).hexdigest()
        if len(raw)!=4*SIZE or self.weights_sha256!=expected:
            raise ValueError("student weights")
        self.context=256
        self._parameters(np.frombuffer(raw,dtype="<f4"),2)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=CHOICES)
    ap.add_argument("prefix")
    ap.add_argument("--seed",type=int,default=1001)
    ap.add_argument("--tokens",type=int,default=96)
    args=ap.parse_args()
    try:
        m=Student(args.arm)
        raw,ids,stop=m.sample(args.prefix.encode(),args.seed,args.tokens)
    except (ValueError,OSError) as ex:
        ap.error(str(ex))
    print(json.dumps(dict(arm=args.arm,seed=args.seed,prompt=args.prefix,stop=stop,
        text=raw.decode(errors="replace"),hex=raw.hex(),ids=ids,weights_sha256=m.weights_sha256)))


if __name__=="__main__":
    main()
