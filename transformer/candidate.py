"""Run a named experimental reader. No teacher, network or auto-selection."""
import argparse
import json
from inference import HERE,verified


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=("guided","random","local","long","span"))
    ap.add_argument("prompt")
    ap.add_argument("--tokens",type=int,default=128)
    ap.add_argument("--seed",type=int,default=1001)
    args=ap.parse_args()
    p=HERE/"checkpoints/span" if args.model=="span" else HERE/"experimental/longform"/args.model
    m=verified(p)
    raw,ids,stop=m.sample(args.prompt.encode(),args.seed,args.tokens)
    print(json.dumps(dict(model=args.model,sha256=m.weights_sha256,context=m.context,segment=m.segment,
        seed=args.seed,stop=stop,tokens=len(ids),text=raw.decode(errors="backslashreplace"),hex=raw.hex())))


if __name__=="__main__":
    main()
