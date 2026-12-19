"""Copy the checkpoint chosen by development loss for local evaluation or distribution."""
import json
import shutil
from hashlib import sha256
from prepare import OUT
from inference import HERE,V,D,H,L,T,verified

def install():
    info=json.loads((OUT/"fit.json").read_bytes())
    if info["checks"][-1]["step"]!=info["steps"]:
        raise ValueError("training incomplete")
    if min(info["checks"],key=lambda x:x["bits"])["step"]!=info["selected"]:
        raise ValueError("selection mismatch")
    digest=dict(architecture=[V,D,H,L,T])
    for name in ("direct.rbt","pairs.json"):
        digest[name]=sha256((OUT/name).read_bytes()).hexdigest()
    (OUT/"manifest.json").write_text(json.dumps(digest,indent=2)+"\n",encoding="ascii",newline="\n")
    verified(OUT)
    for name in ("direct.rbt","pairs.json","manifest.json"):
        shutil.copyfile(OUT/name,HERE/name)
    for name in ("windows.json","fit.json"):
        shutil.copyfile(OUT/name,HERE/"evidence"/name)
    print(digest)


if __name__=="__main__":
    install()
