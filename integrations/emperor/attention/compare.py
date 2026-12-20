"""Optional NumPy cross-check on the Rust projection operands. Not part of the native path."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from transformer.inference import BOS,norm,verified

def main():
    folder=Path(sys.argv[1])
    model=verified(ROOT/"transformer/checkpoints/span")
    tokens=[BOS]+model.codec.encode(b"The little bird flew over the")
    if tokens!=[256,84,260,394,419,849,884,265]:
        raise ValueError("tokenizer")
    a,_,_,_,qkv,_=model.blocks[0]
    x=norm(model.words[tokens]+model.pos[:len(tokens)],a)
    q,k,_=(x@qkv.T).reshape(len(tokens),3,4,32).transpose(1,0,2,3)
    values={"projection":(qkv[0],x[-1]),"self":(q[0,0],k[0,0]),"cross":(q[-1,0],k[0,0])}
    if len(sys.argv)==3:
        from gui.network_data import compare
        folder2=Path(sys.argv[2])
        recorded=json.loads(Path(__file__).with_name("row.json").read_bytes())
        if recorded["ids"]!=tokens:
            raise ValueError("row tokenization")
        for h in range(4):
            for pos in range(8):
                name=f"h{h}_{pos}"
                raw=(folder2/(name+".bin")).read_bytes()
                if sha256(raw).hexdigest()!=recorded["scores"][name]["sha256"]:
                    raise ValueError("row differs",name)
                pairs=np.frombuffer(raw,dtype="<f4").reshape(32,2)
                np.testing.assert_allclose(pairs,np.stack([q[-1,h],k[pos,h]],1),atol=2e-5,rtol=1e-5)
        native=np.array(recorded["methods"]["exact"]["attention"])
        view=compare("span","span",b"The little bird flew over the")
        actual=np.array(view["left"]["blocks"][0]["attention"])
        np.testing.assert_allclose(native,actual,rtol=0,atol=5e-6)
        print("max absolute probability difference",float(abs(actual-native).max()))
    expected=json.loads(Path(__file__).with_name("result.json").read_bytes())
    if {e["name"] for e in expected}!=set(values):
        raise ValueError("records")
    for item in expected:
        name=item["name"]
        data=(folder/(name+".bin")).read_bytes()
        if sha256(data).hexdigest()!=item["sha256"]:
            raise ValueError("different operands",name)
        exported=np.frombuffer(data,dtype="<f4").reshape(-1,2)
        reference=np.stack(values[name],axis=1)
        np.testing.assert_allclose(exported,reference,atol=2e-5,rtol=1e-5)
        print(name,float(np.max(abs(exported-reference))),float(reference[:,0]@reference[:,1]),
              float(np.array(item["rounded"],dtype="<u4").view("<f4")))

if __name__=="__main__":
    main()
