"""Offline replay of the summary, input provenance, test mechanics and blind order."""
from pathlib import Path
from hashlib import sha256
from random import Random
import json
import sys
import numpy as np
import torch

from pair_fit import SEEDS,ARMS,region,hybrid,costs
from pair_data import GAP,LEN,SPAN,verified,BOS,PAD
from pair_eval import reversals,summary,choice
from pair_samples import QUESTION
from rolling import reader

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"evidence/pair"


def read(name):
    return json.loads((DATA/(name+".json")).read_bytes())


def require(ok,where):
    if not ok:
        raise ValueError(where)


def check_scores():
    cohort=read("cohort")
    keys=[d for k in ("test","train") for v in cohort[k] for d in v[1:3]]+cohort["plain"]
    require((len(cohort["train"]),len(cohort["test"]),len(cohort["plain"]))==(768,256,512)
            and len(set(keys))==len(keys)==2560,"document keys")
    ties=np.array([r[-1]==0 for r in cohort["test"]])
    require(ties.sum()==113 and all(24<=v[0]<=72 for k in ("train","test") for v in cohort[k]),"cuts")
    fit=read("fit")
    require(fit["source"]==verified(SPAN).weights_sha256 and fit["parameters"]==853120,"base")
    scores=read("scores")
    require(set(scores)=={"span"}|{f"{s}/{a}" for s in SEEDS for a in ARMS},"models")
    for s in SEEDS:
        for a in ARMS:
            record=fit["orders"][str(s)][a]
            require(sum(v["targets"] for v in record["loss"])==315457,"training targets")
            if s==SEEDS[0]:
                require(verified(ROOT/"experimental/pair"/a).weights_sha256==record["sha256"],"first weights")
    for row in scores.values():
        for n,shape in dict(roles=(300,2),gap64=(256,2),gap16=(256,2),
                            plain=(512,),bacon=(57,),spectator=(155,)).items():
            require(np.shape(row[n])==shape,n)
    measured=summary(scores,ties)
    require(measured==read("summary") and measured["numerical_gate"] is False,"metrics")
    for a in ARMS:
        z=np.array([scores[f"{s}/{a}"]["roles"] for s in SEEDS])
        require(read("audit")["fixed"][a]==dict(same=int((z.prod(-1)<0).sum()),
            correct=int((z>0).all(-1).sum()),tied=int((z==0).any(-1).sum())),"role accounting")
    print("cohort, weights, numerical gate and paired intervals passed")


def check_blind(resample):
    samples=read("samples")
    rng=Random(4018)
    models={"span":verified(SPAN),**{k:verified(ROOT/"experimental/pair"/k) for k in ARMS}}
    questions=[]
    for i,r in enumerate(samples["rows"]):
        require(r["order"]==rng.sample(list(models),3) and r["seed"]==5723+i,"draw")
        raw=bytes.fromhex(r["prompt_hex"])
        for k,m in models.items():
            a=r["attempts"][k]
            require(bytes.fromhex(a["hex"]).decode(errors="backslashreplace")==a["text"],"text")
            if resample:
                cont,ids,stop=m.sample(raw,r["seed"],192)
                require((cont.hex(),len(ids),stop)==(a["hex"],a["tokens"],a["stop"]),"sample")
        questions.append(dict(prompt=raw.decode(errors="backslashreplace"),
            options=[r["attempts"][k]["text"] for k in r["order"]]))
    ask=QUESTION+"\n"+json.dumps(questions,ensure_ascii=False)
    require(len(questions)==8 and sha256(ask.encode()).hexdigest()==samples["sha256"],"blind prompt")
    judges=read("judges")
    require(set(judges)=={"fable","openai"},"judges")
    for j in judges.values():
        require(j["request"]==samples["sha256"] and len(j["votes"])==8 and
                all(v["pass"]==[] and v["best"] in range(4) for v in j["votes"]),"ballot")
    print("blind request and recorded votes checked", "with 24 draws" if resample else "")


@torch.no_grad()
def controls():
    m=reader(SPAN).eval()
    x=(torch.arange(4*257).reshape(2,2,257)%200).long()
    x[:,:,0]=BOS
    cuts=torch.tensor([25,73])
    # Use position labels as stand-in losses to check both ends of the target window.
    vals=torch.arange(1,257,dtype=torch.float32).repeat(4,1)
    for g in (16,GAP):
        y=hybrid(x,cuts,g)
        for i,k in enumerate(cuts.tolist()):
            for j in range(2):
                require(y[2*i+j,:k].equal(x[i,1-j,:k]) and y[2*i+j,k:].equal(x[i,j,k:y.size(1)]),"swap")
        require(region(vals,cuts,g).equal(cuts.repeat_interleave(2)+g+(LEN-1)/2),"target alignment")
        before=costs(m,y)
        y[:,90:]=PAD
        torch.testing.assert_close(before[:,:89],costs(m,y)[:,:89],atol=0,rtol=0)
    items=list(reversals(verified(SPAN).codec))
    require(len(items)==300,"audit suite size")
    erased=[([q,q],v,q) for _,v,q in items]
    gaps=np.array(choice(m,erased))
    require((np.abs(gaps.sum(1))<1e-5).all() and not (gaps>0).all(1).any(),"erased binding")
    for a in ARMS:
        model=reader(ROOT/"experimental/pair"/a).eval()
        observed=np.array(choice(model,items))
        np.testing.assert_allclose(observed,read("scores")["31/"+a]["roles"],atol=3e-5,rtol=1e-5)
    print("target windows, causal masking, erased assignment and 600 transfer items passed")


if __name__=="__main__":
    torch.set_num_threads(3)
    check_scores()
    controls()
    check_blind("--draws" in sys.argv)
