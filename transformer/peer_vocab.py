"""Pinned tokenizer-only CPU comparison. No model code, prompts or weights from the Hub."""
from hashlib import sha256
import json
import os
from urllib.request import urlopen

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
import tokenizers

from inference import HERE,verified
from parallel import SLICES,load
from sources import DATA

# Repository, commit, SHA-256 of tokenizer.json, SHA-256 of config.json.
REFS=[
    ("HuggingFaceTB/SmolLM2-135M","93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
     "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
     "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"),
    ("HuggingFaceTB/SmolLM3-3B","fcdab600285a1a9288ed2b08a38e2499bb9cca79",
     "7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005",
     "c72b1031274ff4626e434d0019e88e95a767460135db9ee492eb80652b786af1"),
    ("Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
     "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
     "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59"),
    ("roneneldan/TinyStories-1M","77f1b168e219585646439073245fe87e56b3023e",
     "f6ed3d307010c244c22aeffbde05f419cf277c23e64cf98b673cac5449cfeff5",
     "ff74c30d5ebb5ab1da0f2ea479adf7197c504b42b5522a858c334ab91ed4958c"),
]


def get(name,rev,part,pin):
    file=DATA/f"{rev}-{part}.json"
    url=f"https://huggingface.co/{name}/resolve/{rev}/{part}.json"
    with (file.open("rb") if file.exists() else urlopen(url,timeout=45)) as f:
        data=f.read(24*1024*1024)
    if sha256(data).hexdigest()!=pin:
        raise ValueError("bytes changed",name,part)
    if not file.exists():
        DATA.mkdir(exist_ok=True,parents=True)
        file.write_bytes(data)
    return data


def measure(sources,encode,decode,capacity):
    result={}
    for k,strings in sources.items():
        diffs=total=overflow=maxid=0
        for s in strings:
            ids=encode(s)
            if not ids or min(ids)<0 or max(ids)>=capacity:
                raise ValueError("token extent")
            maxid=max(maxid,max(ids))
            total+=len(ids)
            overflow+=int(len(ids)>255)
            diffs+=int(decode(ids)!=s)
        result[k]=dict(tokens=total,codepoints=sum(map(len,strings)),over255=overflow,
                       failed_roundtrip=diffs,largest_id=maxid)
    return dict(rows=capacity,parameters_at_width_128=capacity*128,records=result)


def run():
    tables={k:load(k) for k in SLICES}
    ids=sorted(tables["en"])
    if any(sorted(t)!=ids for t in tables.values()):
        raise ValueError("mismatched sentences")
    sources={k:[t[i][1].decode() for i in ids] for k,t in tables.items()}
    codec=verified(HERE/"checkpoints/span").codec
    scores={"Puffin":measure(sources,lambda x:codec.encode(x.encode()),lambda x:codec.decode(x).decode(),1280)}
    for name,rev,v,c in REFS:
        cfg=json.loads(get(name,rev,"config",c))
        t=tokenizers.Tokenizer.from_str(get(name,rev,"tokenizer",v).decode())
        if t.padding is not None or t.truncation is not None:
            raise ValueError("expected unpadded, untruncated tokenizer")
        if hasattr(t,"compile"):
            t=t.compile()
        scores[name]=measure(sources,lambda s:t.encode(s,add_special_tokens=False).ids,
                             lambda z:t.decode(z,skip_special_tokens=False),cfg["vocab_size"])
        scores[name].update(commit=rev,defined_ids=t.get_vocab_size(with_added_tokens=True))
    dest=HERE.parent/"out"/"direct"
    dest.mkdir(parents=True,exist_ok=True)
    report={"tokenizers":tokenizers.__version__,"scores":scores}
    (dest/"vocab.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8",newline="\n")
    for model,d in scores.items():
        print(model,d["rows"],[(v["tokens"],v["over255"],v["failed_roundtrip"])
                                for v in d["records"].values()])


if __name__=="__main__":
    run()
