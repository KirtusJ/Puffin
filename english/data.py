"""Pinned bounded downloads and split construction. No upstream code is executed."""
import hashlib
from pathlib import Path
import re
import urllib.request

BASE = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
        "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-")
SOURCES = {
    "train": (4000000, "6f5bc10ef50d0ed986885c92262438373b7eaff00a8c819c4b0d4d6f762fb4f4"),
    "valid": (500000, "9e65ffc58b0b42e4772da999edb0124721e19781743a76ee1a4fc491876ee86e"),
}
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORD = re.compile("[a-zA-Z]+(?:'[a-zA-Z]+)*")


def fetch(part, folder=DATA):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (part+".part")
    size, expected = SOURCES[part]
    if file.exists():
        with file.open("rb") as f:
            raw = f.read(size+1)
    else:
        req = urllib.request.Request(BASE+part+".txt", headers={"Range": f"bytes=0-{size-1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read(size)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"wrong {part} prefix in {file} or upstream")
    if not file.exists():
        file.write_bytes(raw)
    return raw.split(b"<|endoftext|>")[1:-1]


def distinct(part, seen, folder=DATA):
    for raw in fetch(part, folder):
        story = " ".join(raw.decode().split()).replace("’", "'")
        key = story.casefold()
        if key and key not in seen:
            seen.add(key)
            yield story


def training(folder=DATA):
    docs = list(distinct("train", set(), folder))
    return docs[200:], docs[:200]


def evaluation(folder=DATA):
    seen = set()
    list(distinct("train", seen, folder))
    docs = list(distinct("valid", seen, folder))[:300]
    if len(docs) != 300:
        raise ValueError("incomplete holdout")
    return docs


def sentences(doc):
    for text in re.split(r"[.?!]+", doc):
        words = WORD.findall(text)
        if words:
            yield words


def grams(words, size):
    for i in range(len(words)-size+1):
        yield tuple(words[i:i+size])
