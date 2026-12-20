"""Generate the predeclared unedited continuations and network-map summaries."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from inference import HERE,verified
from long_data import DEST,SPAN,save,docs

sys.path.insert(0,str(HERE.parent))
from gui.network_data import compare,load


def main():
    models={k:load(k) for k in ("long","local","span")}
    codec=models["span"].codec
    generations=[]
    maps=[]
    for group,part in docs().items():
        for i,d in enumerate(part[:4]):
            ids=d["ids"]
            seed=4980+i
            prompt=codec.decode(ids[:48 if group=="stories" else 96])
            if codec.encode(prompt)!=ids[:48 if group=="stories" else 96]:
                raise ValueError("retokenization")
            attempts={}
            for k,m in models.items():
                n=144 if group=="stories" else 896
                raw,tokens,stop=m.sample(prompt,seed,n)
                grams=[tuple(tokens[j:j+4]) for j in range(len(tokens)-3)]
                attempts[k]=dict(text=raw.decode(errors="backslashreplace"),tokens=len(tokens),
                    repeat4=1-len(set(grams))/len(grams) if grams else None,
                    sha256=sha256(raw).hexdigest(),stop=stop)
            generations.append(dict(group=group,key=d["key"],prompt=prompt.decode(errors="backslashreplace"),
                seed=seed,attempts=attempts))
            print(group,d["key"],attempts["long"]["tokens"],attempts["long"]["text"][:80],flush=True)
        if group=="stories":
            continue
        for d in [r for r in part if len(r["ids"])>=1024][:4]:
            # Exactly 896 inputs, from BOS to the position predicting target 896.
            ids=d["ids"][:895]
            prefix=codec.decode(ids)
            result=compare("long","local",prefix)
            if result["token_ids"]!=[256]+ids:
                raise ValueError("map tokenization")
            row=dict(group=group,key=d["key"],n=896,prefix_sha256=sha256(prefix).hexdigest(),
                     js_bits=result["js_bits"])
            for side in ("left","right"):
                panel=result[side]
                m=models[panel["id"]]
                z=m.forward([256]+ids,last=True)[-1].astype(float)
                p=np.exp(z-z.max())
                np.testing.assert_allclose(p/p.sum(),panel["probabilities"],rtol=1e-9,atol=1e-10)
                att=np.array([b["attention"] for b in panel["blocks"]])
                np.testing.assert_allclose(att.sum(2),1,atol=2e-6)
                if side=="right" and np.any(att[:,:,:768]):
                    raise ValueError("attention outside segment")
                row[panel["id"]]=dict(sha256=panel["sha256"],mass_before_640=att[:,:,:640].sum(2).tolist(),
                                      predicted=int(z.argmax()))
            maps.append(row)
    save(DEST/"samples.json",generations)
    save(DEST/"maps.json",maps)


if __name__=="__main__":
    main()
