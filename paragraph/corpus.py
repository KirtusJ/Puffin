"""Training view. The topic is oracle context. No grammatical parser is implied."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"out/paragraph"
DATA = ROOT/"data"
URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
       "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-")
SOURCES = {
    "train": ("training48.txt",48000000,"d19c3f8b50811445aec602f22514d5bbcac21653e736db60f020a74537a71929"),
    "valid": ("valid5.txt",5000000,"c9f65e8a510a8dae860691cdc7c04c3f137c9bac8440c97640a5b4d17312a6bd"),
}
TOPICS = "kite boat ball book box flower apple cake hat bike bird cat dog rabbit butterfly fish".split()
LEXICON = """find finds found discover discovered
see sees saw spot spotted notice noticed
go goes went walk walked arrive arrived
bring brought carry carried take took
hear heard listen listened
sit sits sat rest rested
watch watched look looked stare stared
hold held catch caught grab grabbed
run ran race raced chase chased
give gave offer offered
ask asked say says said tell told
open opened unfold unfolded
touch touched pet stroked pat patted
help helped save saved fix fixed
try tried decide decided want wanted
play played kick kicked
fly flies flew soar soared
make made build built draw drew
ride rode roll rolled
throw threw toss tossed
eat ate taste tasted
read study studied
put place placed set leave left
smile smiled grin grinned
laugh laughed giggle giggled
thank thanked
share shared show showed
feel felt love loved like liked enjoy enjoyed
learn learned learnt know knew
return returned come came
wave waved jump jumped
keep kept wait waited stay stayed"""
ACTIONS = [s.split()[0] for s in LEXICON.splitlines()]
IDS = {word:i for i,s in enumerate(LEXICON.splitlines()) for word in s.split()}
WORDS = re.compile("[a-z]+(?:'[a-z]+)*")
START = len(ACTIONS)
DEPTH = 16


def read(kind):
    name,n,expected = SOURCES[kind]
    file = DATA/name
    if file.exists():
        with file.open("rb") as f:
            raw = f.read(n+1)
    else:
        req = urllib.request.Request(URL+kind+".txt",headers={"Range":f"bytes=0-{n-1}"})
        with urllib.request.urlopen(req,timeout=90) as r:
            raw = r.read(n)
    if len(raw)!=n or sha256(raw).hexdigest()!=expected:
        raise ValueError("data differs from pinned prefix",kind)
    if not file.exists():
        DATA.mkdir(exist_ok=True)
        file.write_bytes(raw)
    return raw.split(b"<|endoftext|>")[1:-1]


def extract(text):
    freq = Counter(WORDS.findall(text))
    topic = max(range(len(TOPICS)), key=lambda i:freq[TOPICS[i]])
    if not freq[TOPICS[topic]]:
        return None
    steps = []
    for sentence in re.split("[.!?]+",text):
        for word in WORDS.findall(sentence):
            if word in IDS:
                steps.append(IDS[word])
                break
        if len(steps)==DEPTH:
            break
    return topic, steps


def load(kind,seen):
    count = Counter()
    result = []
    for i,raw in enumerate(read(kind)):
        count["fragments"] += 1
        if kind=="valid" and i < 630:
            count["earlier"] += 1
            continue
        text = " ".join(raw.decode().casefold().split()).replace("’","'")
        key = sha256(text.encode()).digest()
        if key in seen:
            count["duplicate"] += 1
            continue
        seen.add(key)
        item = extract(text)
        if item is None:
            count["no_topic"] += 1
        elif len(item[1])<4:
            count["short"] += 1
        else:
            result.append((key, *item, text))
    # The random-looking digest order defines nested subsets independent of training labels.
    result.sort(key=lambda r:r[0])
    count["eligible"]=len(result)
    return result, dict(count)


def split():
    seen = set()
    accepted, report = load("train",seen)
    n = len(accepted)//10
    return accepted[n:],accepted[:n],report,seen


def manifest(rows):
    return {"stories":len(rows), "actions":sum(len(r[2]) for r in rows),
            "ids":sha256(b"".join(r[0] for r in rows)).hexdigest(),
            "by_topic":dict(Counter(TOPICS[r[1]] for r in rows))}
