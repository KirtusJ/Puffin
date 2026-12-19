"""Additional training with architecture, loss, row count and sampler held fixed."""
import argparse
from pathlib import Path

from windows import RUN, HERE, make

EXTRA = RUN/"duration"
PRIOR = HERE/"checkpoints/span"
DIGEST = "57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=["prepare","fit","measure"])
    mode = parser.parse_args().step
    if mode=="prepare":
        make(EXTRA,more=True)
    elif mode=="fit":
        from span import train, load, torch
        torch.set_num_interop_threads(1)
        a, j = load(EXTRA)
        train(256,3,a,j,output=EXTRA,base=PRIOR,digest=DIGEST)
    else:
        from context_test import run
        run(EXTRA/"evaluation",False,replication=True)


if __name__=="__main__":
    main()
