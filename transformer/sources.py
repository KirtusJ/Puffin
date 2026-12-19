"""Pinned byte ranges for training and testing. Ignore partial documents at each end."""
from hashlib import sha256
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
       "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-")
SOURCES = {
    "recurrence": ("v14-18.txt",4000000,"0ebdb79c7c934ece7aaaa4046cde0f3f623a1cd9667fcb4bf54764d738676006"),
    "more": ("t80-112.txt",32000000,"f5be6694ef323848ffafbea6f054f29c0907b2ffb6ecac6e259dd33451c49f64"),
    "replication": ("v11-14.txt",3000000,"646fb118de6976ff3a711a1cb71dfdaf4b642f5125da312f315636c340996119"),
    "train": ("training48.txt",48000000,"d19c3f8b50811445aec602f22514d5bbcac21653e736db60f020a74537a71929"),
    "valid": ("valid5.txt",5000000,"c9f65e8a510a8dae860691cdc7c04c3f137c9bac8440c97640a5b4d17312a6bd"),
    "additional": ("t48-80.txt",32000000,"69a717a6219bed0f5a01524b708ce6a8f9042b53ff0e655d8609257ade0fe12e"),
    "continuity": ("v8-11.txt",3000000,"a19eb954f9f9d9cf9e62fb54fc09eabfaf18d5251b0465cacbce8e9e5980384f"),
    "second": ("next2.txt",2000000,"23c63b8f090160de0f51b66223476dc8f96fd086f0808fc4f1b1946afd718b11"),
    "third": ("start1.txt",1000000,"c6b62b527c734d073ca8e701433c8aa1a255aa2dcce7cf582454e61b658e1557"),
}
START = {"recurrence":14000000, "more":80000000, "replication":11000000, "additional":48000000, "continuity":8000000, "second":5000000, "third":7000000}


def read(kind):
    name,n,expected = SOURCES[kind]
    file = DATA/name
    if file.exists():
        with file.open("rb") as f:
            raw = f.read(n+1)
    else:
        lo = START.get(kind, 0)
        u = URL + ("train" if kind in ("train","additional","more") else "valid") + ".txt"
        req = urllib.request.Request(u,headers={"Range":f"bytes={lo}-{lo+n-1}"})
        with urllib.request.urlopen(req,timeout=90) as r:
            if r.status != 206 or not r.headers.get("Content-Range","").startswith(f"bytes {lo}-{lo+n-1}/"):
                raise ValueError("wrong byte range")
            raw = r.read(n+1)
    if len(raw)!=n or sha256(raw).hexdigest()!=expected:
        raise ValueError("data differs from pinned slice",kind)
    if not file.exists():
        DATA.mkdir(exist_ok=True)
        file.write_bytes(raw)
    return raw.split(b"<|endoftext|>")[1:-1]
