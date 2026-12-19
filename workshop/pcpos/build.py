"""Link the offline application and install it in a copy of the PCP-OS disk."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/"out"/"paragraph"
sys.path.insert(0,str(ROOT/"paragraph"))
import emit
from panel import cases
from story import TOPICS,MODS,Story

BASE="3bb422053c4a5265e5bfdc8e191d8080234c77220bbfa1936af13b2ee599cf65"
MODEL="06af6d99a64ec24a01ade7156d6a681c441b570c2169f14677f204a4a25337f9"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def header():
    need(sha(ROOT/"paragraph/rook.rbn")==MODEL,"network digest mismatch")
    s=Story()
    m=s.net
    parts=[]
    def array(name,data):
        parts.append("static const B "+name+"[]={"+",".join(map(str,data))+"};")
    def mat(name,rows):
        array(name,[x+128 for row in rows for x in row])
    def strings(name,words,limit):
        need(all(0<len(w.encode("ascii"))<=limit for w in words),name)
        parts.append("static const char *const "+name+"[]={"+",".join(map(json.dumps,words))+"};")
    for name,ref in emit.programs().items():
        need(ref==(HERE/"images"/(name+".emp")).read_bytes(),name+" image mismatch")
    for name in ["state","weight","line","pick","parse","write"]:
        b=(HERE/"images"/(name+".emp")).read_bytes()
        need(16<len(b)<=8208 and b[:6]==b"\xa7CR\x1a\x01\x01","image header")
        array("img_"+name,b)
    mat("emb",m.words)
    mat("cue",m.topics)
    mat("recur",m.rec)
    mat("readout",m.out)
    array("bias",struct.pack("<32H",*(x+32768 for x in m.bias)))
    strings("topics",TOPICS,9)
    strings("noun",[a+" "+t for t,row in zip(TOPICS,MODS,strict=True) for a in row],32)
    mods=[v for row in s.mod for v in row]
    need(len(s.mod)==16 and all(len(row)==4 for row in s.mod) and
         all(0<v<2**24 for v in mods),"modifier weight")
    array("mod",struct.pack("<64I",*mods))
    pairs=[pair for topic in s.grammar for phase in topic for pair in phase]
    array("label",[a for a,_ in pairs])
    strings("clause",[w for _,w in pairs],96)
    strings("tests",[f"{TOPICS[t]} {n} {seed}" for t,n,seed,_ in cases()],32)
    array("uniform",[u for *_,u in cases()])
    atlas=(HERE/"fonts/atlas.bin").read_bytes()
    start=6*95*12
    for pos in range(0,start,12):
        off,x,y,w,h,adv=struct.unpack_from("<IbbBBB3x",atlas,pos)
        p=start+off
        rem=w*h
        while rem>0:
            need(p+2<=len(atlas) and atlas[p]>0,"glyph range")
            rem-=atlas[p]
            p+=2
        need(rem==0 and 0<adv<96,"glyph metrics")
    array("atlas",atlas)
    (OUT/"model.h").write_text("\n".join(parts)+"\n",encoding="ascii",newline="\n")


def link():
    OUT.mkdir(parents=True,exist_ok=True)
    header()
    clang=os.getenv("CLANG","clang")
    lld=os.getenv("LLD","lld")
    subprocess.run([sys.executable,ROOT/"tools/build.py"],check=True)
    opts=[clang,"-c","--target=x86_64-unknown-none-elf"]
    subprocess.run(opts+[ROOT/"tools/sysv.s","-o",OUT/"sysv.o"],check=True)
    subprocess.run(opts+["-std=c11","-Wall","-Wextra","-Werror","-ffreestanding","-fno-builtin",
                    "-fno-stack-protector","-fno-pic","-mno-red-zone","-mcmodel=large",
                    "-mno-sse","-mno-sse2","-O2","-I",OUT,HERE/"app.c","-o",OUT/"app.o"],check=True)
    elf=OUT/"ROBIRD.ELF"
    subprocess.run([lld,"-flavor","gnu","-m","elf_x86_64","-T",HERE/"guest.ld",OUT/"app.o",
                    OUT/"sysv.o",ROOT/"out/emperor.o","-o",elf],check=True)
    for file in [ROOT/"out/compact.bin",*sorted((HERE/"images").glob("*.emp"))]:
        need(elf.read_bytes().count(file.read_bytes())==1,"payload mismatch "+file.name)
    print(elf.name,elf.stat().st_size,sha(elf))
    return elf


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--work",type=Path,help="folder with vm/ and tools/qemu/")
    ap.add_argument("--elf-only",action="store_true")
    args=ap.parse_args()
    elf=link()
    if args.elf_only:
        return
    from pyfatfs.PyFatFS import PyFatFS
    vm=args.work/"vm" if args.work else Path(os.environ["PCP_VM"])
    src=vm/"pcp-research.raw"
    need(sha(src)==BASE,"unexpected PCP-OS base")
    disk=OUT/"RoBird.raw"
    shutil.copyfile(src,disk)
    with PyFatFS(str(disk),offset=2048*512,preserve_case=True) as fs:
        cfg=next(f for f in fs.walk.files() if f.upper()=="/EFI/BOOT/GRUB.CFG")
        text=fs.readtext(cfg)
        need(text.count("auto=WalkCheck")==1 and text.count("WALK.ELF WalkCheck")==1,"menu")
        fs.writebytes("/PCPOS/ROBIRD.ELF",elf.read_bytes())
        fs.writetext(cfg,text.replace("auto=WalkCheck","auto=RoBird").replace(
                          "WALK.ELF WalkCheck","ROBIRD.ELF RoBird"))
    need(sha(src)==BASE,"base changed")
    image=dict(base=BASE,kernel=json.loads((vm/"disk.json").read_bytes())["kernel"],
               disk=sha(disk),program=sha(elf),model=MODEL,engine=sha(ROOT/"out/compact.bin"),
               images={p.name:sha(p) for p in sorted((HERE/"images").glob("*.emp"))})
    (OUT/"image.json").write_text(json.dumps(image,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    main()
