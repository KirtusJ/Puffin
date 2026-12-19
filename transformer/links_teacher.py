"""Optional CPU scoring. Never run remote model code or use evaluation rows."""
from hashlib import file_digest,sha256
from pathlib import Path
import json
import sys

from peer_vocab import REFS,get
from links_data import DEST,load,save
from inference import HERE,verified

PIN="80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def score(path):
    import torch
    import transformers
    from transformers import LlamaConfig,LlamaForCausalLM
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with path.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=PIN:
            raise ValueError("teacher digest")
    name,rev,t,c=REFS[0]
    tok=Tokenizer.from_str(get(name,rev,"tokenizer",t).decode())
    cfg=LlamaConfig.from_dict(json.loads(get(name,rev,"config",c)))
    cfg._attn_implementation="sdpa"
    if cfg.bos_token_id!=0 or not cfg.tie_word_embeddings:
        raise ValueError("teacher architecture")
    model=LlamaForCausalLM(cfg).float()
    sd=load_file(str(path))
    inp=sd["model.embed_tokens.weight"]
    if not torch.equal(sd.setdefault("lm_head.weight",inp),inp):
        raise ValueError("untied")
    model.load_state_dict(sd,strict=True)
    model.tie_weights()
    model.eval()
    codec=verified(HERE/"checkpoints/span").codec
    def encode(raw):
        return tok.encode(raw.decode(),add_special_tokens=False).ids
    work=[]
    for i,row in enumerate(load("fit")):
        raw=codec.decode(row["ids"][1:])
        ids=encode(raw)
        cs=[]
        for choice in row["candidates"]:
            nxt=encode(raw+codec.raw[choice])
            if nxt[:-1]!=ids or tok.decode(nxt[-1:]).encode()!=codec.raw[choice]:
                raise ValueError("teacher boundary",i)
            cs.append(nxt[-1])
        work.append((i,[0]+ids,cs))
    work.sort(key=lambda r:len(r[1]))
    print("teacher cases",len(work),flush=True)
    p=[None]*len(work)
    with torch.inference_mode():
        for offset in range(0,len(work),8):
            rows=work[offset:offset+8]
            width=max(len(r[1]) for r in rows)
            x=torch.tensor([r[1]+[0]*(width-len(r[1])) for r in rows])
            cids=torch.tensor([r[2] for r in rows])
            # Right padding is in the strict future of every selected position.
            out=model.model(input_ids=x,use_cache=False).last_hidden_state
            last=out[torch.arange(len(rows)),[len(r[1])-1 for r in rows]]
            logits=(last[:,None]*model.lm_head.weight[cids]).sum(-1)
            if offset==0:
                check=model(x[:1,:len(rows[0][1])],use_cache=False).logits[0,-1,cids[0]]
                error=(check-logits[0]).abs().max().item()
                if not error<0.001:
                    raise ValueError("teacher readout",error)
            for (i,_,_),prob in zip(rows,logits.double().softmax(-1)[:,0].tolist()):
                if not 0<=prob<=1:
                    raise ValueError("invalid probability")
                p[i]=prob
            if offset%64==0:
                print(offset+len(rows),flush=True)
    save(DEST/"teacher.json",dict(model=name,rev=rev,weights=PIN,
        torch=torch.__version__,transformers=transformers.__version__,
        fit=sha256((DEST/"fit.json").read_bytes()).hexdigest(),
        first_unpadded_error=error,p_first=p))


if __name__=="__main__":
    score(Path(sys.argv[1]))
