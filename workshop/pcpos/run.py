"""Launch the same PCP-OS disk interactively or run a keyboard/display acceptance test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
import uuid

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DEFAULT=ROOT/"out/paragraph"


def need(test,message):
    if not test:
        raise RuntimeError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--work",type=Path,help="folder containing vm/ and tools/qemu/")
    ap.add_argument("--disk-dir",type=Path,default=DEFAULT)
    ap.add_argument("--cli",action="store_true",help="switch to the console after boot")
    ap.add_argument("--check",action="store_true")
    a=ap.parse_args()
    vm=(a.work/"vm" if a.work else Path(os.environ["PCP_VM"])).resolve()
    fw=vm/"firmware"
    exe=Path(os.getenv("PCP_QEMU",vm.parent/"tools/qemu/qemu-system-x86_64.exe")).resolve()
    folder=a.disk_dir.resolve()
    disk=folder/"RoBird.raw"
    info=json.loads((folder/"image.json").read_bytes())
    need(sha(disk)==info["disk"],"unexpected disk")
    if a.check:
        sys.path.insert(0,str(ROOT/"paragraph"))
        from panel import grid
        from story import Story,TOPICS
        from PIL import Image
        model=Story()
        reference=[row["text"] for row in grid()]
        def expected(topic,name,seed):
            return model.paragraph(TOPICS.index(topic),name,seed)[0]
    uid=str(uuid.uuid4())
    with tempfile.TemporaryDirectory(prefix="RoBird-") as tmp:
        session=Path(tmp)
        shutil.copyfile(fw/"edk2-i386-vars.fd",session/"vars.fd")
        cmd=[str(exe),"-name","RoBird  /  PCP-OS","-uuid",uid,"-L",str(fw),"-machine","q35",
             "-accel","tcg","-cpu","max","-m","768","-nic","none","-boot","order=c",
             "-drive",f"if=pflash,unit=0,format=raw,readonly=on,file={fw/'edk2-x86_64-code.fd'}",
             "-drive","if=pflash,unit=1,format=raw,file=vars.fd",
             "-drive",f"if=ide,media=disk,format=raw,snapshot=on,file={disk}",
             "-no-reboot","-display","none" if a.check else "sdl",
             "-vga","none","-device","VGA,xres=1920,yres=1080","-serial","file:serial.log"]
        if a.check or a.cli:
            sys.path.insert(0,str(vm))
            from desktop import qmp
            with socket.socket() as s:
                s.bind(("127.0.0.1",0))
                port=s.getsockname()[1]
            state=dict(uuid=uid,port=port)
            cmd+=["-qmp",f"tcp:127.0.0.1:{port},server=on,wait=off"]
        serial=session/"serial.log"
        err=session/"qemu.log"
        def log():
            return serial.read_text(errors="replace") if serial.exists() else ""
        with err.open("wb") as f:
            proc=sp.Popen(cmd,cwd=tmp,stdin=sp.DEVNULL,stdout=f,stderr=f,
                          creationflags=getattr(sp,"CREATE_NO_WINDOW",0))
            def waitfor(ok,timeout=70):
                deadline=time.monotonic()+timeout
                while True:
                    s=log()
                    if ok(s):
                        return s
                    if (proc.poll()!=None or time.monotonic()>deadline or
                        any(tag in s for tag in ("KERNEL STOPPED:","ended FAULT","RB fault","ended FAIL"))):
                        raise RuntimeError(s[-1100:]+err.read_text(errors="replace")[-420:])
                    time.sleep(.04)
            def key(k,tag="RB cli",timeout=10):
                count=log().count(tag)
                qmp(state,"send-key",dict(keys=[dict(type="qcode",data=k)],**{"hold-time":36}))
                waitfor(lambda s:s.count(tag)>count,timeout)
                time.sleep(.045)
            def enter(keys,tag="RB cli"):
                for k in keys:
                    key("spc" if k==" " else k,tag)
            def snap(name):
                time.sleep(.24)
                dst=session/(name+".ppm")
                qmp(state,"screendump",{"filename":str(dst)})
                with Image.open(dst) as im:
                    need(im.size==(1920,1080),"resolution")
                    im.save(folder/(name+".png"))
            def last(want):
                seen=[x.split("RB text ",1)[1] for x in log().splitlines() if "RB text " in x]
                need(seen and seen[-1]==want,(seen[-1:] or ["no text"],want))
            try:
                ready=waitfor(lambda s:"RB gui" in s)
                need(info["kernel"]+" (measured; equal" in ready and info["program"] in ready,
                     "guest identity\n"+ready[-700:])
                print("RoBird ready",flush=True)
                if not a.check:
                    if a.cli:
                        key("f2")
                    while proc.poll() is None:
                        if "RoBird ended DONE: exit 0" in log():
                            break
                        time.sleep(.3)
                    return
                last(expected("kite","Mira",17))
                snap("reading")
                key("down","RB gui")
                key("ret","RB gui")
                last(expected("boat","Mira",17))
                key("f2")
                enter("cax")
                key("backspace")
                enter("t neri 42")
                key("ret")
                last(expected("cat","Neri",42))
                snap("console")
                key("ret")
                last(expected("cat","Neri",42))
                key("tab")
                last(expected("cat","Neri",43))
                enter("fish ari 0")
                key("ret")
                need("RB rejected" in log(),"zero seed accepted")
                last(expected("cat","Neri",43))
                key("left")
                key("7")
                key("ret")
                last(expected("fish","Ari",70))
                key("f1")
                snap("help")
                key("f2","RB gui")
                enter("book elin 4","RB gui")
                key("ret","RB gui")
                last(expected("book","Elin",4))
                snap("second")
                print("keyboard replay passed",flush=True)
                key("f10","RB panel 5440",90)
                cases=[l.split("RB case ",1)[1] for l in log().splitlines() if "RB case " in l]
                need(cases==reference,("guest mismatch",len(cases),next(
                   ((i,x,y) for i,(x,y) in enumerate(zip(cases,reference)) if x!=y),None)))
                key("esc","RB exit")
                waitfor(lambda s:"RoBird ended DONE: exit 0" in s and "desktop: 1920x1080" in s)
                qmp(state,"quit")
                proc.wait(timeout=10)
                need(proc.returncode==0,"QEMU status")
                need(sha(vm/"pcp-research.raw")==info["base"] and sha(disk)==info["disk"],"disk changed")
                result=dict(**{k:v for k,v in info.items() if k!="disk"},bytes=(folder/"ROBIRD.ELF").stat().st_size,
                    qemu=sha(exe),resolution=[1920,1080],panel=len(cases),panel_calls=len(cases)*34,
                    outputs=hashlib.sha256(("\n".join(cases)+"\n").encode()).hexdigest(),
                    rejected=log().count("RB rejected"),replay=[s for s in log().splitlines() if s.startswith("RB text ")],
                    exit=0)
                (folder/"guest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="ascii",newline="\n")
                print("PCP-OS complete",len(cases),result["outputs"])
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)


if __name__=="__main__":
    main()
