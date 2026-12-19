"""Check identical fixed histories under growing and contiguous attention caches."""
import json
import statistics
import time

import numpy as np
from inference import KV, HERE, verified
from tokens import BOS
from windows import RUN, save


def bench(m,items):
    # Replay authentic generated histories instead of timing different samples.
    def replay(seq, cut, fixed):
        cache=KV(m,len(seq)) if fixed else []
        values=[m.forward(seq[:cut],cache,last=True)]
        for token in seq[cut:]:
            values.append(m.forward([token],cache,last=True))
        return np.concatenate(values)
    records=[]
    gap=0.
    for r in items:
        prefix=[BOS]+m.codec.encode(r["prompt"].encode())
        raw,tokens,_=m.sample(r["prompt"].encode(),r["seed"],192)
        if raw.hex()!=r["extended"]["hex"]:
            raise ValueError("different generated text")
        records.append((prefix+tokens[:-1],len(prefix)))
    for seq,k in records:
        gap=max(gap,float(abs(replay(seq,k,False)-replay(seq,k,True)).max()))
    if gap>5e-5:
        raise ValueError("different logits")
    calls=sum(len(s)-k+1 for s,k in records)
    data=[]
    for fixed in (False,True,True,False,True,False,False,True):
        start=time.perf_counter()
        for seq,k in records:
            replay(seq,k,fixed)
        delta=time.perf_counter()-start
        data.append(dict(contiguous=fixed,seconds=delta,calls_per_second=calls/delta))
    report=dict(prefixes=len(records),calls=calls,cache_bytes_per_position=KV(m,1).buffer.nbytes,
                max_logit_difference=gap,measurements=data,
                median_cps=[statistics.median(x["calls_per_second"] for x in data
                                             if x["contiguous"]==t) for t in [False,True]])
    return report


if __name__=="__main__":
    samples=json.loads((HERE/"evidence/span/unfiltered.json").read_bytes())
    result=bench(verified(HERE/"checkpoints/span"),samples[:8])
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"decode.json",result)
    print(result["median_cps"],result["max_logit_difference"])
