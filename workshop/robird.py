"""RoBird English. Train once, then generate locally with no network requests."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/"english"))
from data import training
from frames import AUX, Frames, train
from generate import Writer, native
from model import DEFAULT, Model, fit


def main():
    if len(sys.argv)>1 and sys.argv[1] in {"story","continue"}:
        import runpy
        module={"story":"paragraph/story.py","continue":"../transformer/inference.py"}[sys.argv.pop(1)]
        path=Path(__file__).parent/module
        sys.path.insert(0,str(path.parent))
        runpy.run_path(str(path),run_name="__main__")
        return 0
    parser = argparse.ArgumentParser(description="RoBird English generation")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("story",help="guided story from a topic, name and seed")
    subs.add_parser("continue",help="direct transformer completion of a quoted prompt")
    subs.add_parser("train", help="fetch a pinned 4 MB training prefix and train both files")
    p = subs.add_parser("write", help="complete a prefix, or read prefixes from standard input")
    p.add_argument("prefix", nargs="?")
    p.add_argument("--seed", type=int, default=17, help="initial seed (default 17)")
    p.add_argument("--count", type=int, default=1, choices=range(1,11), metavar="1..10")
    p.add_argument("--emperor", action="store_true", help="use the trusted local Emperor build")
    p.add_argument("--word-only", action="store_true", help="disable the companion class ranker")
    args = parser.parse_args()
    if args.action == "train":
        docs,_ = training()
        m = fit(docs)
        m.save(DEFAULT)
        train(m,docs)
        print(f"Trained on {len(docs):,} stories. Wrote {DEFAULT.name} and {AUX.name} in out/.")
        return 0
    if not DEFAULT.is_file() or (not args.word_only and not AUX.is_file()):
        parser.error("Missing model. Run python robird.py train or use the offline package.")
    if args.emperor:
        engine = native()
    else:
        engine = None
    writer = Writer(Model.load(DEFAULT),engine,None if args.word_only else Frames())
    if args.prefix is None and sys.stdin.isatty():
        print("Enter one English sentence opening per line. A blank line stops.",file=sys.stderr)
    failures = 0
    for line in sys.stdin if args.prefix is None else [args.prefix]:
        if not line.strip():
            if args.prefix is None:
                break
            parser.error("Empty prefix")
        for seed in range(args.seed,args.seed+args.count):
            try:
                result = writer.draw(line,seed,drafts=64)
            except ValueError as exc:
                parser.error(str(exc))
            if result:
                print(result,flush=True)
            else:
                failures += 1
                print(f"No eligible sentence for seed {seed}.",file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
