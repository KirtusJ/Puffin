"""Create independent NumPy-reader test vectors using the training decoder."""
from hashlib import sha256
import json

import numpy as np
import torch

from distill import DEST, SPAN, prune, reader
from tokens import BOS
from windows import save


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    digests=json.loads((DEST/"result.json").read_bytes())["orders"]["802"]["digests"]
    probes={}
    for arm in ("hard","mixed"):
        model=prune(reader(SPAN)).eval()
        raw=(DEST/(arm+"-802.f32")).read_bytes()
        if sha256(raw).hexdigest()!=digests[arm]:
            raise ValueError("digest")
        start=0
        for _,p in sorted(model.named_parameters()):
            arr=np.frombuffer(raw,dtype="<f4",count=p.numel(),offset=start)
            p.copy_(torch.from_numpy(arr.copy()).reshape(p.shape))
            start+=arr.nbytes
        if len(raw)!=start:
            raise ValueError("extent")
        probes[arm]=model(torch.tensor([[BOS,*range(128)]]))[0,-1].tolist()
    save(DEST/"probe.json",probes)


if __name__=="__main__":
    main()
