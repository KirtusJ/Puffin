"""Frozen evaluation-only texts. Do not use the documents for training."""
from hashlib import sha256
from urllib.request import urlopen
from unicodedata import normalize

from sources import DATA,read
from recall_fit import NATURAL,RUN
from windows import save

BOOKS = {
    74:("74d77384b123a6360db9ab58463cff8b38df8525fbdc6000c81ee388e1f3cf10","“TOM!”"),
    55:("969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75","Dorothy lived in the midst"),
    541:("aae279f1a60ac64be53f63357e708a2fdaabdb334a1c92f81fc1c3b5c848a092","On a January evening"),
}


def work(n):
    digest,begin = BOOKS[n]
    p = DATA/f"pg{n}.txt"
    url = f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt"
    with (p.open("rb") if p.exists() else urlopen(url,timeout=60)) as f:
        raw = f.read(4194305)
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("edition differs",n)
    if not p.exists():
        DATA.mkdir(exist_ok=True)
        p.write_bytes(raw)
    s = raw.decode().replace("\r\n","\n").split("*** START OF")[1].split("***",1)[1].split("*** END OF")[0]
    s = s[s.index(begin):].split("A Note on the Text")[0].strip()
    return normalize("NFC",s.replace("[Illustration]","")).encode()


def words(b):
    return b.decode().casefold().replace("’","'").split()


def check():
    # Every 50-word overlap contains a 25-word block on a multiple-of-25 book boundary.
    # The rolling integer filter only proposes matches. Compare exact word lists.
    index = {}
    report,books = {},{}
    blocks = set()
    mask = (1<<64)-1
    prime = 1859
    drop = pow(prime,25,1<<64)
    for n in BOOKS:
        raw = work(n)
        rows = words(raw)
        books[n] = rows
        length = len(raw)//4096
        report[n] = dict(bytes=len(raw),sha256=sha256(raw).hexdigest(),words=len(rows),
                         opening_quotes=raw.decode().count("“"),blocks4096=length,
                         training_overlap_50=False)
        for i in range(length):
            fragment = raw[i*4096:i*4096+4096]
            if fragment in blocks:
                raise ValueError("duplicate block")
            blocks.add(fragment)
        for i in range(0,len(rows)-24,25):
            a=0
            for word in rows[i:i+25]:
                a=(a*prime+hash(word))&mask
            index.setdefault(a,[]).append((n,i))
    if len(blocks)<128:
        raise ValueError("insufficient material")
    for k in (*NATURAL,"recall_fit"):
        for r in read(k):
            x=words(r)
            if len(x)<50:
                continue
            a=0
            h=list(map(hash,x))
            for j,y in enumerate(h):
                a=(a*prime+y-(drop*h[j-25] if j>=25 else 0))&mask
                if j<24 or a not in index:
                    continue
                for n,start in index[a]:
                    for shift in range(25):
                        u,v=start-shift,j-24-shift
                        if min(u,v)>=0 and v+50<=len(x) and x[v:v+50]==books[n][u:u+50]:
                            report[n]["training_overlap_50"]=True
    RUN.mkdir(exist_ok=True,parents=True)
    save(RUN/"books.json",report)
    print(report)


if __name__=="__main__":
    check()
