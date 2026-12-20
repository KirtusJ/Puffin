"""Independent evaluation of two ACR 03 protocols. Optional CSV comparison reads data only."""
import argparse
import csv
import itertools
import io
import math
import zipfile
from hashlib import sha256
from pathlib import Path
import numpy as np

from inference import BOS,verified
from student import Student
from long_data import DATA,SPAN,DEST,save

MODELS=("span","aligned","observed","ordinary","within","mixed","smoothed","permuted")
BOOKS=[
    ("alice","alice",b"CHAPTER I.","0f9ea0b148d553177962a25edd2f56d36342c22576a3253a127b4fbeffa5687d"),
    ("time","35",b"The Time Traveller (for","e2a41e811f74fba738384f6fdd39d1f426901f5857009bf3977cfb128d348fe4"),
    ("pride","1342",b"Chapter 1","441e778a4297bfc944dc254810e8ded3134cfb0e36d73eef6bb312b4ffd74d6a")]
NAMES="Tim Lily Tom Sue Max Ben Sam Mia Bob Lucy Anna Amy Sara Sally Jack".split()


def read_csv(z,name):
    with z.open(name+".csv") as f:
        data=f.read(2_000_000)
    out={}
    for r in list(csv.reader(io.StringIO(data.decode())))[1:]:
        n=4 if name=="transfer" else 3
        k=tuple(r[:n])
        if k in out:
            raise ValueError("duplicate row")
        out[k]=list(map(float,r[n:]))
        if len(out[k])!=(10 if name=="transfer" else 2) or not all(map(math.isfinite,out[k])):
            raise ValueError("malformed numeric data")
    return out


def books(codec):
    for filename,book,first,pin in BOOKS:
        raw=(DATA/f"wave-{filename}.txt").read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError("wrong text")
        text=raw[raw.index(first):raw.index(b"THE END") if book=="alice" else None]
        yield book,np.array(codec.encode(b" ".join(text.split()))[:54784]).reshape(214,256)


def roles(model,a,b,obj):
    encode=lambda s:model.codec.encode(s.encode())
    aa,bb=encode(" "+a),encode(" "+b)
    if len(aa)!=1 or len(bb)!=1 or aa==bb:
        raise ValueError("tokenization")
    margin=[]
    exact=0
    for who,question in itertools.product((a,b),("gave","got")):
        s=(f" One day, {a} and {b} were playing together. There were just two children. "
           f"{who} gave the {obj} to the other child. The child who {question} the {obj} was")
        logits=model.forward([BOS]+encode(s),last=True)[0]
        margin.append((float(logits[aa[0]])-float(logits[bb[0]]))/math.log(2))
        gold=aa if (who==a)==(question=="gave") else bb
        exact+=int(logits.argmax()==gold[0])
    return margin,decisions(margin)+[exact,margin[0]+margin[3]-margin[1]-margin[2]]


def decisions(m):
    a,b,c,d=m
    return [int(a>0)+int(c<0),int(b<0)+int(d>0),int(a>0>b and c<0<d),int(a>c and b<d)]


def main(archive):
    if decisions([1,-1,-1,1])!=[2,2,1,1] or decisions([0]*4)!=[0]*4:
        raise ValueError("answer key")
    result={}
    if archive:
        with zipfile.ZipFile(archive) as z:
            roles_ref=read_csv(z,"transfer")
            books_ref=read_csv(z,"prose")
    corpus=dict(books(verified(SPAN).codec))
    for name in MODELS:
        m=verified(SPAN) if name=="span" else Student(name)
        counts=np.zeros(5,dtype=int)
        total=0
        comparison=dict(score=0,interaction=0,book_bits=0)
        for (a,b),obj in itertools.product(itertools.permutations(NAMES,2),("ball","book")):
            scores,test=roles(m,a,b,obj)
            if archive:
                ref=roles_ref.pop((name,a,b,obj))
                np.testing.assert_array_equal(test[:5],ref[4:9])
                comparison["score"]=max(comparison["score"],float(np.max(np.abs(np.subtract(scores,ref[:4])))))
                comparison["interaction"]=max(comparison["interaction"],abs(test[-1]-ref[-1]))
            counts+=test[:5]
            total+=1
        prose={}
        for book,windows in corpus.items():
            costs=[]
            for j,y in enumerate(windows):
                z=m.forward([BOS]+y[:-1].tolist()).astype("float64")
                bits=(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).sum()/np.log(2)
                if archive:
                    b,n=books_ref.pop((name,book,str(j)))
                    if len(m.codec.decode(y.tolist()))!=n:
                        raise ValueError("block")
                    comparison["book_bits"]=max(comparison["book_bits"],abs(b-float(bits)))
                costs.append(float(bits))
            prose[book]=sum(costs)/windows.size
        result[name]=dict(counts=counts.tolist(),rows=total,books=prose,max_errors=comparison if archive else None)
        print(name,result[name],flush=True)
    if archive and (roles_ref or books_ref):
        raise ValueError("unmatched rows")
    DEST.mkdir(exist_ok=True,parents=True)
    save(DEST/"roles.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path)
    main(ap.parse_args().archive)
