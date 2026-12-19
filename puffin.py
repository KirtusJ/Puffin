"""Local inference for Puffin. The optional tools and training environment are independent."""
import argparse
import json
from pathlib import Path
import sys

from transformer.inference import BOS, choose, verified

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT/"transformer/checkpoints/span"


WEIGHTS = "57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82"
MERGES = "85036be6d50250f4cfdb4c8466875d724dd893cde3e4da2a6e856c961161d9c7"


def load(device="cpu"):
    """Return the pretrained 256-position model. No network or code loading from weights."""
    if device=="cpu":
        model = verified(CHECKPOINT)
    else:
        from transformer.devices import load_device
        model = load_device(CHECKPOINT,device)
    if (model.weights_sha256,model.merges_sha256)!=(WEIGHTS,MERGES):
        raise ValueError("unexpected default checkpoint")
    return model


def identity(model):
    """Checkpoint identifiers for comparing traces made in different runtimes."""
    return dict(device=getattr(model,"device","cpu"), context=model.context, weights_sha256=model.weights_sha256,
                merges_sha256=model.merges_sha256)


def compare_context(model, data, history, *, cancel=None, progress=None):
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

    def check():
        if cancel is not None and cancel():
            raise InterruptedError("scoring stopped")
    check()
    full = model.forward([BOS]+ids[:-1])
    rows = []
    # At least one actual text token must be removed for every target.
    for i in range(history+1,len(ids)):
        check()
        short = model.forward(ids[i-history:i],last=True)[0]
        rows.append(dict(index=i,id=ids[i],size=len(model.codec.raw[ids[i]]),
                         intact=bits(full[i],ids[i]),reset=bits(short,ids[i])))
        if progress is not None:
            progress(len(rows),len(ids)-history-1)
    check()
    size = sum(r["size"] for r in rows)
    intact = sum(r["intact"] for r in rows)/size
    reset = sum(r["reset"] for r in rows)/size
    return dict(**identity(model),text_hex=data.hex(),ids=ids,history=history,
                scored_bytes=size,intact_bpb=intact,reset_bpb=reset,
                reset_minus_intact=reset-intact,targets=rows)


def completion(model, prompt, *, seed=1001, max_tokens=None, selector=choose, cancel=None, progress=None):
    """Return a replayable trace. 'hex' is authoritative for arbitrary byte outputs."""
    raw, ids, stop = model.sample(prompt, seed, max_tokens, selector, cancel=cancel, progress=progress)
    return dict(prompt_hex=prompt.hex(), seed=seed, max_tokens=max_tokens,
                **identity(model), ids=ids, hex=raw.hex(), stop=stop,
                text=raw.decode("utf8", errors="backslashreplace"))


def main():
    ap = argparse.ArgumentParser(description="Puffin 853K · offline language model",allow_abbrev=False)
    ap.add_argument("prompt", nargs="?", help="UTF-8 text (use an empty string for a fresh start)")
    ap.add_argument("--stdin",action="store_true",help="read up to 4096 bytes verbatim")
    ap.add_argument("--info",action="store_true",help="verify and identify the model without sampling")
    ap.add_argument("--device",default="cpu",help="cpu (NumPy), torch-cpu, cuda, or cuda:N")
    ap.add_argument("--seed",type=int,help="sampling seed, default 1001")
    ap.add_argument("--tokens",type=int,help="maximum new tokens within the model window")
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--json",action="store_true",help="machine-readable evidence including exact bytes")
    output.add_argument("--raw",action="store_true",help="write only continuation bytes to a pipe or file")
    ap.add_argument("--emperor",action="store_true",help="use a locally built Emperor ticket selector")
    ap.add_argument("--compare-context",type=int,metavar="N",
                    help="score input with full history and with the last N tokens")
    a = ap.parse_args()
    if sum([a.stdin,a.info,a.prompt is not None])!=1:
        ap.error("choose exactly one of a prompt, --stdin or --info")
    if a.info and a.compare_context is not None:
        ap.error("scoring requires input")
    if a.info or a.compare_context is not None:
        if a.seed is not None or a.tokens is not None or a.emperor or a.raw:
            ap.error("sampling options require completion mode")
    if a.raw and sys.stdout.isatty():
        ap.error("redirect raw output into a file or pipe")
    try:
        model = load(a.device)
        if a.info:
            info = dict(**identity(model),model="Puffin 853K",checkpoint="span",
                        parameters=853120,vocabulary=len(model.codec.raw))
            print(json.dumps(info,indent=None if a.json else 2))
            return
        prompt = sys.stdin.buffer.read(4097) if a.stdin else a.prompt.encode()
        if a.compare_context is not None:
            r = compare_context(model,prompt,a.compare_context)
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
            plugin = ROOT/"workshop/out"/("emperor.dll" if sys.platform=="win32" else "emperor.so")
            if not plugin.is_file():
                ap.error("--emperor requires the full checkout and workshop/tools/build.py")
            from workshop.english.choice import Selector
            selector = Selector(plugin).select
        result = completion(model,prompt,seed=1001 if a.seed is None else a.seed,
                            max_tokens=a.tokens,selector=selector)
    except (ValueError,RuntimeError,OSError,ImportError,KeyError,TypeError,OverflowError) as e:
        ap.error(str(e))
    if a.json:
        print(json.dumps(result,ensure_ascii=True,allow_nan=False))
    elif a.raw:
        sys.stdout.buffer.write(bytes.fromhex(result["hex"]))
    else:
        display = prompt.decode("utf8","backslashreplace")+result["text"]
        safe = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in display)
        sys.stdout.buffer.write(safe.encode("utf8")+b"\n")


if __name__ == "__main__":
    main()
