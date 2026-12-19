"""Local inference for Puffin. The optional tools and training environment are independent."""
import argparse
import json
from pathlib import Path
import sys

from transformer.inference import BOS, choose, verified

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT/"transformer/checkpoints/span"


def load():
    """Return the pretrained 256-position model. No network or code loading from weights."""
    return verified(CHECKPOINT)


def identity(model):
    """Checkpoint identifiers for comparing traces made in different runtimes."""
    return dict(context=model.context, weights_sha256=model.weights_sha256,
                merges_sha256=model.merges_sha256)


def compare_context(model, data, history):
    """Score the same suffix with intact or rolling history. No sampling or editing."""
    import numpy as np
    if not isinstance(data, bytes) or len(data)>4096:
        raise ValueError("expected at most 4096 bytes")
    if type(history)!=int or not 1<=history<=model.context-2:
        raise ValueError("invalid history length")
    ids = model.codec.encode(data)
    if not history+2<=len(ids)<=model.context:
        raise ValueError(f"need {history+2} to {model.context} tokens, got {len(ids)}")

    def bits(logits, target):
        z = logits.astype(np.float64)
        z -= z.max()
        return float((np.log(np.exp(z).sum())-z[target])/np.log(2))

    full = model.forward([BOS]+ids[:-1])
    rows = []
    # At least one actual text token must be removed for every target.
    for i in range(history+1,len(ids)):
        short = model.forward(ids[i-history:i],last=True)[0]
        rows.append(dict(index=i,id=ids[i],size=len(model.codec.raw[ids[i]]),
                         intact=bits(full[i],ids[i]),reset=bits(short,ids[i])))
    size = sum(r["size"] for r in rows)
    intact = sum(r["intact"] for r in rows)/size
    reset = sum(r["reset"] for r in rows)/size
    return dict(**identity(model),text_hex=data.hex(),ids=ids,history=history,
                scored_bytes=size,intact_bpb=intact,reset_bpb=reset,
                reset_minus_intact=reset-intact,targets=rows)


def completion(model, prompt, *, seed=1001, max_tokens=None, selector=choose):
    """Return a replayable trace. 'hex' is authoritative for arbitrary byte outputs."""
    raw, ids, stop = model.sample(prompt, seed, max_tokens, selector)
    return dict(prompt_hex=prompt.hex(), seed=seed, max_tokens=max_tokens,
                **identity(model), ids=ids, hex=raw.hex(), stop=stop,
                text=raw.decode("utf8", errors="backslashreplace"))


def main():
    ap = argparse.ArgumentParser(description="Puffin · local causal byte completion")
    ap.add_argument("prompt", help="UTF-8 text (use an empty string to start from BOS)")
    ap.add_argument("--seed", type=int, help="sampling seed, default 1001")
    ap.add_argument("--tokens", type=int, help="maximum new tokens within the model window")
    ap.add_argument("--json", action="store_true", help="include exact bytes, IDs and stop cause")
    ap.add_argument("--emperor", action="store_true", help="use a locally built Emperor ticket selector")
    ap.add_argument("--compare-context",type=int,metavar="N",
                    help="score input using full history and the last N tokens")
    a = ap.parse_args()
    if a.compare_context is not None:
        if a.seed is not None or a.tokens is not None or a.emperor:
            ap.error("sampling options cannot be used with --compare-context")
        try:
            r = compare_context(load(),a.prompt.encode(),a.compare_context)
        except ValueError as exc:
            ap.error(str(exc))
        if a.json:
            print(json.dumps(r,allow_nan=False))
        else:
            print(f"{len(r['targets'])} targets, {r['scored_bytes']} bytes")
            print(f"Full history        {r['intact_bpb']:.5f} bits/byte")
            label = f"Last {r['history']} tokens"
            print(f"{label:<20}{r['reset_bpb']:.5f} bits/byte")
            print(f"Reset minus full    {r['reset_minus_intact']:+.5f} bits/byte")
        return
    selector = choose
    if a.emperor:
        from workshop.english.choice import Selector
        selector = Selector(ROOT/"workshop/out"/("emperor.dll" if sys.platform=="win32" else "emperor.so")).select
    try:
        result = completion(load(), a.prompt.encode(), seed=1001 if a.seed is None else a.seed,
                            max_tokens=a.tokens, selector=selector)
    except ValueError as e:
        ap.error(str(e))
    if a.json:
        print(json.dumps(result, ensure_ascii=True))
    else:
        display = a.prompt + result["text"]
        # Suppress terminal control characters only for display.
        safe = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in display)
        sys.stdout.buffer.write(safe.encode("utf8")+b"\n")


if __name__ == "__main__":
    main()
