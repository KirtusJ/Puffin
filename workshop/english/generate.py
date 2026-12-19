"""One-sentence continuation with seeded draws and optional Emperor selection."""
import argparse
from collections import Counter
from functools import lru_cache
from heapq import nlargest
from math import log2
from pathlib import Path
import random
import sys

import choice
from data import ROOT, WORD, grams
from model import Model, DEFAULT, MASS, START, END, UNK, span

ORDER, K = 4, 4
CAP = 20
DRAWS = 64


def native():
    return choice.Selector(ROOT/"out"/("emperor.dll" if sys.platform == "win32" else "emperor.so"))


def reference(ws, total, t):
    if not 0 <= t < total or sum(ws) != total:
        raise ValueError("invalid distribution")
    for i, w in enumerate(ws):
        if t < w:
            return i
        t -= w
    raise ValueError("no selection")


def predicate_ids(m):
    """Weak supervision from contrasting left contexts, not a grammar."""
    def followers(keys):
        out = Counter()
        for key in keys.split():
            row = m.rows.get((m.lookup.get(key,-2),))
            if row:
                for i, token in enumerate(row.ids):
                    out[token] += row.sums[i+1]-row.sums[i]
        return out
    p = followers("he she they it we")
    q = followers("a the his her their")
    closed = set("all both and or but because then just only too so still there always never to".split())
    u = m.rows[()]
    freqs = dict(zip(u.ids, (b-a for a,b in zip(u.sums, u.sums[1:]))))
    return {i for i,n in p.items() if i > UNK and n >= 10 and n > 2*q[i]
            and n*14 >= freqs[i] and m.forms[i] not in closed and not m.forms[i].endswith("ly")}


class Writer:
    def __init__(self, model, engine=None, frames=None, archive=False):
        self.archive=archive
        self.frames = frames
        self.m = model
        self.predicates = predicate_ids(model)
        self.select = engine.select if engine else reference
        self.candidates = lru_cache(maxsize=4096)(self._candidates)

    def _candidates(self, hist):
        all_weights = self.m.weights(hist, ORDER, K)
        # Keep likely continuations. Reweighting belongs only to decoding.
        ids = nlargest(40, (i for i in range(len(all_weights)) if i != UNK),
                       key=all_weights.__getitem__)
        return tuple((i, all_weights[i]) for i in ids)

    def draw(self, prompt, seed, raw=False, drafts=DRAWS):
        words = WORD.findall(prompt)
        if not words or len(words) > 64:
            raise ValueError("give a prefix of 1 to 64 English words")
        if not self.archive and " ".join(words)!=" ".join(prompt.split()):
            raise ValueError("use space-separated words with optional internal apostrophes")
        initial = [START]+self.m.encode(words)
        rng = random.Random(seed)
        best, selected = -float("inf"), None
        for _ in range(1 if raw else drafts):
            hist = tuple(initial[-ORDER:])
            tail, loss, closed = [], 0., False
            for step in range(CAP):
                if raw:
                    ws = tuple(self.m.weights(hist, ORDER, K))
                    token = self.select(ws, MASS, rng.randrange(MASS))
                    mass = ws[token]
                else:
                    past=tail if self.archive else [initial[-1],*tail]
                    pool = self.candidates(hist)
                    options = [(i,p) for i,p in pool if
                               (i != END or step >= 3) and i != hist[-1] and
                               (hist[-1],i) not in zip(past,past[1:])]
                    if not options:
                        break
                    ws = tuple(p for _,p in options)
                    total = sum(ws)
                    token, mass = options[self.select(ws, total, rng.randrange(total))]
                loss += 24 - log2(mass)
                if token == END:
                    closed = True
                    break
                tail.append(token)
                hist = (*hist[-(ORDER-1):],token)
            extra = [self.m.forms[i] for i in tail]
            full = words + extra
            text = " ".join(full)+("." if closed else " …")
            if raw:
                return text
            low = [w.lower() for w in full]
            if not closed or span(["<sentence>"]+low) in self.m.spans:
                continue
            if any(span(x) in self.m.spans for x in grams(low,8)):
                continue
            # Penalize repeated words and runaway sentences, including the prefix.
            repeat = len(full) - len({w.lower() for w in full})
            sentence = initial[1:]+tail
            positions = [i for i,t in enumerate(sentence) if i and t in self.predicates]
            if not positions:
                continue
            if self.frames and not self.archive and not self.frames.subject(low,positions[0]):
                continue
            score = -loss/(len(tail)+1) - 0.36*repeat - 0.08*abs(len(tail)-6)
            score -= 0.24*max(positions[0]-3, 0)
            if self.frames:
                score += self.frames.adjust(low,self.archive)
            if score > best:
                best, selected = score, text
        return selected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", help="English words at the start of a sentence")
    ap.add_argument("--model", type=Path, default=DEFAULT)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--emperor", action="store_true", help="use the local native engine for draws")
    ap.add_argument("--frames", action="store_true", help="enable the optional sentence ranker")
    ap.add_argument("--drafts", type=int, default=DRAWS, choices=range(1,257), metavar="1..256")
    args = ap.parse_args()
    if args.frames and args.raw:
        ap.error("choose --raw or --frames")
    from frames import Frames
    aux = Frames(args.model.with_suffix(".rbf"),args.model) if args.frames else None
    result = Writer(Model.load(args.model), native() if args.emperor else None, aux).draw(
        args.prompt, args.seed, raw=args.raw, drafts=args.drafts)
    if not result:
        raise SystemExit("No eligible continuation within the draw budget.")
    print(result)
