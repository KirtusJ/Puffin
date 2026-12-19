"""Held-out frozen scoring, corpus overlap checks and paired story resampling."""
from collections import Counter
import hashlib
import json
import math
import random
import statistics
import urllib.request

from data import DATA, ROOT, training, evaluation, grams, WORD, sentences
from model import Model, DEFAULT, fit
from generate import ORDER, K


def alice():
    path = DATA/"alice.txt"
    if not path.is_file():
        with urllib.request.urlopen("https://www.gutenberg.org/cache/epub/11/pg11.txt", timeout=60) as f:
            content = f.read(400000)
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e":
        raise ValueError("Project Gutenberg file changed")
    if not path.exists():
        path.write_bytes(content)
    start = content.index(b"Alice was beginning")
    return content[start:content.index(b"CHAPTER II.",start)].decode().replace("’","'")


def near(docs, test):
    # Accumulate intersection sizes only for five-grams observed in validation.
    queries = [set(grams(WORD.findall(doc.lower()), 5)) for doc in test]
    index = {}
    for i, words in enumerate(queries):
        for w in words:
            index.setdefault(w, []).append(i)
    maxima = [0.0]*len(queries)
    for doc in docs:
        words = set(grams(WORD.findall(doc.lower()), 5))
        intersection = Counter(i for w in words for i in index.get(w, ()))
        for i, n in intersection.items():
            maxima[i] = max(maxima[i], n/(len(words)+len(queries[i])-n))
    return dict(max_jaccard=max(maxima), at_least_half=sum(f >= .5 for f in maxima))


def delta(a, b):
    rng = random.Random(9802)
    changes = [(x[0]-y[0], x[1]) for x,y in zip(a,b,strict=True)]
    estimates = []
    for _ in range(2000):
        sample = rng.choices(changes,k=len(changes))
        estimates.append(sum(x for x,n in sample)/sum(n for x,n in sample))
    estimates.sort()
    return [estimates[49],estimates[1949]]


def measure():
    docs, dev = training()
    test = evaluation()
    source = alice()
    report = dict(training=len(docs), dev=len(dev), validation=len(test), near=near(docs,test),
                  bytes=DEFAULT.stat().st_size, sha256=hashlib.sha256(DEFAULT.read_bytes()).hexdigest())
    m = Model.load(DEFAULT)
    report.update(vocabulary=len(m.forms), contexts=len(m.rows))
    shuffled = fit(docs,shuffled=True,index=False)
    if m.forms != shuffled.forms:
        raise ValueError("shuffle vocabulary drift")
    systems = [("unigram",m,0,1),("shuffled",shuffled,ORDER,K),("one",m,1,1),
               ("two",m,2,2),("three",m,3,3),("four",m,ORDER,K)]
    for label, dataset in [("stories",test),("alice",[source])]:
        records = {key:[model.score(s,d,k) for s in dataset] for key,model,d,k in systems}
        nt = sum(n for _,n,_ in records["four"])
        unk = sum(v for _,_,v in records["four"])
        if any([(n,v) for _,n,v in rows] != [(n,v) for _,n,v in records["four"]]
               for rows in records.values()):
            raise ValueError("unequal tokenization")
        scores = {key:sum(row[0] for row in rows)/nt for key,rows in records.items()}
        report[label] = dict(tokens=nt,unknowns=unk,bits_per_token=scores)
        if len(dataset)>1:
            report[label]["paired_95_four_minus"] = {
                key:delta(records["four"],rows) for key,rows in records.items() if key != "four"}
    return report


def overlap(records,docs):
    # Exact word tuples. Independent of the decoder's compact span index.
    report = {}
    exact = {tuple(s) for doc in docs for s in sentences(doc.lower())}
    for label in ["direct","selected"]:
        texts = [r[label] for r in records if r[label]]
        words = [WORD.findall(s.lower()) for s in texts]
        desired = {q for line in words for n in (5,8) for q in grams(line,n)}
        found = set()
        for doc in docs:
            line = WORD.findall(doc.lower())
            for n in (5,8):
                found.update(q for q in grams(line,n) if q in desired)
        fives = [q for line in words for q in grams(line,5)]
        report[label] = dict(outputs=len(texts),distinct=len(set(texts)),
                             closed=sum(s.endswith(".") for s in texts),
                             full_sentence=sum(tuple(line) in exact for line in words),
                             eight_word_hits=sum(any(q in found for q in grams(line,8)) for line in words),
                             five_word_novelty=sum(q not in found for q in fives)/max(1,len(fives)),
                             repeated_pairs=sum(len(set(grams(line,2))) < len(line)-1 for line in words))
    return report


if __name__ == "__main__":
    doc = measure()
    print(doc,flush=True)
    samples = json.loads((ROOT/"out/native.json").read_bytes())
    doc["generation"] = overlap(samples,training()[0])
    print(doc["generation"])
    (ROOT/"out/evaluation.json").write_text(json.dumps(doc,indent=2)+"\n",encoding="ascii",newline="\n")
