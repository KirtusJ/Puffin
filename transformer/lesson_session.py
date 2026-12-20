"""Two teachers, one student. The live adapter is user-supplied trusted code."""
import argparse
from pathlib import Path
import subprocess
import sys

import lesson


def run(folder,exchange):
    folder.mkdir(parents=True,exist_ok=False)
    lesson.WORK=folder

    def turn(stage,request,validate):
        responses=[]
        for teacher in ("openai","fable"):
            data=exchange(teacher,stage,request)
            validate(data)
            path=folder/f"{teacher}-{stage}.json"
            path.write_bytes(data)
            responses.append(path)
        return responses

    initial=lesson.request()
    (folder/"request.txt").write_bytes(initial)
    answers=turn("select",initial,lesson.vote)
    lesson.train(lesson.collect(answers))
    reviews=turn("grade",(folder/"grade.txt").read_bytes(),lesson.grade)
    lesson.report(reviews)
    print(folder/"grades.json")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path,help="new private session directory outside the source tree")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replies",type=Path,help="offline replay directory with four raw replies and two requests")
    mode.add_argument("--adapter",type=Path,help="trusted local Python bridge, explicitly authorizes four live requests")
    args=p.parse_args()
    if args.replies:
        def exchange(teacher,stage,request):
            key="request.txt" if stage=="select" else "grade.txt"
            if (args.replies/key).read_bytes()!=request:
                raise ValueError("wrong request or non-identical generation")
            with (args.replies/f"{teacher}-{stage}.json").open("rb") as f:
                return f.read(16385)
    else:
        adapter=args.adapter.resolve(strict=True)
        if not adapter.is_file() or adapter.suffix.lower()!=".py":
            p.error("expected trusted adapter.py")
        def exchange(teacher,stage,request):
            # Only constant role and stage identifiers enter argv. No generated shell text.
            return subprocess.run([sys.executable,str(adapter),teacher,stage],input=request,
                stdout=subprocess.PIPE,timeout=660,check=True).stdout
    run(args.folder.resolve(),exchange)


if __name__=="__main__":
    main()
