"""Create or verify an inventory of the paired experiment and upstream references."""
from pathlib import Path
from hashlib import sha256
import argparse
import json

ROOT=Path(__file__).resolve().parent
PATH=ROOT/"evidence/pair/index.json"


def inventory():
    def pin(f):
        b=(ROOT/f).read_bytes()
        return {"bytes":len(b),"sha256":sha256(b).hexdigest()}
    def group(files):
        return {str(f):pin(f) for f in files}
    summary=json.loads((ROOT/"evidence/pair/fit.json").read_bytes())
    pins=json.loads((ROOT/"evidence/pair/cohort.json").read_bytes())
    def files(pattern):
        return [p.relative_to(ROOT).as_posix() for p in sorted(ROOT.glob(pattern)) if p.is_file() and p!=PATH]
    return dict(version=1,parameters=853120,fit_code="227d54d",
                initialization=group(["checkpoints/span/"+f for f in ("direct.rbt","pairs.json","manifest.json")]),
                cohort_code=group(["sources.py","long_data.py","links_data.py","prepare.py","tokens.py","pair_data.py"]),
                plan_and_update=group(["PAIR_PLAN.md","pair_fit.py","rolling.py","long_fit.py","span.py","inference.py"]),
                fit_inputs={"train.npy":pins["arrays"]["train"]},evaluation_inputs={k:v for k,v in pins["arrays"].items() if k!="train"},
                trained_weights={k:{a:r["sha256"] for a,r in v.items()} for k,v in summary["orders"].items()},
                delivered=group(files("experimental/pair/*/*")),
                evidence=group(files("evidence/pair/*")),
                evaluation_code=group(["pair_eval.py","pair_audit.py","pair_map.py","pair_samples.py","check_pair.py","long_eval.py"]),
                earlier_work=group(["evidence/recall/distillation/manifest.json","evidence/recall/distillation/result.json",
                                    "evidence/links/card.json","evidence/longform/sources.json","checkpoints/span/fit.json"]),
                training_authority="No permission inferred from file presence or digest. Review upstream terms separately.")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--write",action="store_true")
    if args.parse_args().write:
        PATH.write_text(json.dumps(inventory(),indent=2,sort_keys=True)+"\n",encoding="ascii",newline="\n")
    elif json.loads(PATH.read_bytes())!=inventory():
        raise ValueError("experiment inventory changed")
    print("paired training inventory checked")
