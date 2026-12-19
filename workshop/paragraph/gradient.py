"""Central differences on repeated indices, mixed-length labels and masked tails."""
import json
import numpy as np
from train import forward_grad, initialize, START

def check():
    rng=np.random.default_rng(517)
    p=[t.astype("d") for t in initialize()]
    idx=np.array([1,3,3,5,1])
    seq=np.array([[2,3,2,9,10],[3,6,2,2,START],[10,8,3,START,START],[2,10,START,START,START]])
    loss,g=forward_grad(p,idx,seq)
    errors=[]
    for tensor,grad in zip(p,g):
        largest=np.argsort(np.abs(grad.ravel()))[-10:]
        for i in list(largest)+list(rng.choice(tensor.size,6,replace=False)):
            saved=tensor.flat[i]
            eps=1.e-6
            tensor.flat[i]=saved+eps
            hi=forward_grad(p,idx,seq)[0]
            tensor.flat[i]=saved-eps
            lo=forward_grad(p,idx,seq)[0]
            tensor.flat[i]=saved
            errors.append(float(abs((hi-lo)/(2*eps)-grad.flat[i])))
    print(json.dumps(dict(entries=len(errors),max_abs=max(errors))))
    if max(errors)>1.e-7:
        raise ArithmeticError("base-2 gradient mismatch")


if __name__=="__main__":
    check()
