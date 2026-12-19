"""Transient PCP-OS trials on a verified disposable image. The base is never mounted writable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
import uuid

from pyfatfs.PyFatFS import PyFatFS

ROOT = Path(__file__).resolve().parents[1]
DISK = "3bb422053c4a5265e5bfdc8e191d8080234c77220bbfa1936af13b2ee599cf65"
KERNEL_ELF = "c362b3b54846f865c28b3e75a8d6875281b8f62f4e9930aa36a74f1818fb9c7a"
KERNEL = "52f8ab52fbb216fc765c845988a827635b3a1e351de36345b2e39ef0df485550"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(vm, root, art):
    disk = root/"scratch.raw"
    shutil.copyfile(vm/"pcp-research.raw",disk)
    if sha(disk.read_bytes()) != DISK:
        raise RuntimeError("unexpected PCP-OS image")
    with PyFatFS(str(disk), offset=2048*512, preserve_case=True) as fs:
        files = {p.upper():p for p in fs.walk.files()}
        grub = files["/EFI/BOOT/GRUB.CFG"]
        cfg = fs.readbytes(grub).decode()
        if cfg.count("auto=WalkCheck")!=1 or sha(fs.readbytes(files["/PCPOS/KERNEL.ELF"])) != KERNEL_ELF:
            raise RuntimeError("boot preconditions")
        if art:
            blob = (ROOT/"out/brand/PUFFIN.ELF").read_bytes()
            fs.writebytes("/PCPOS/PUFFIN.ELF",blob)
            cfg = cfg.replace("WALK.ELF WalkCheck","PUFFIN.ELF Artwork")
        else:
            blob = fs.readbytes(files["/PCPOS/TAILOR.ELF"])
        app = "Artwork" if art else "Tailorbird"
        fs.writebytes(grub,cfg.replace("auto=WalkCheck","auto="+app).encode())
    return disk, app, sha(blob)


def trial(vm, art):
    sys.path.insert(0,str(vm))
    from desktop import qmp
    fw = vm/"firmware"
    exe = os.getenv("PCP_QEMU", str(vm.parent/"tools/qemu/qemu-system-x86_64.exe"))
    out = ROOT/"out"/("brand" if art else "tailorbird")
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix="puffin-") as tmp:
        root = Path(tmp)
        disk, app, digest = prepare(vm,root,art)
        shutil.copyfile(fw/"edk2-i386-vars.fd",root/"vars.fd")
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port = s.getsockname()[1]
        state = dict(port=port,uuid=str(uuid.uuid4()))
        cmd = [exe,"-L",str(fw),"-machine","q35","-accel","tcg","-cpu","max","-m","768",
               "-nic","none","-boot","order=c","-uuid",state["uuid"],
               "-drive",f"if=pflash,unit=0,format=raw,readonly=on,file={fw/'edk2-x86_64-code.fd'}",
               "-drive","if=pflash,unit=1,format=raw,file=vars.fd",
               "-drive",f"if=ide,media=disk,format=raw,snapshot=on,file={disk}",
               "-no-reboot","-display","none","-vga","none","-device","VGA,xres=1920,yres=1080",
               "-serial","file:serial.log","-qmp",f"tcp:127.0.0.1:{port},server=on,wait=off"]
        serial = root/"serial.log"
        p = sp.Popen(cmd,cwd=tmp,stdin=sp.DEVNULL,stdout=sp.DEVNULL,creationflags=getattr(sp,"CREATE_NO_WINDOW",0))
        start = time.monotonic()
        launch = None
        planes = []
        log = ""
        result = dict(disk=DISK,kernel=KERNEL,kernel_elf=KERNEL_ELF,app=app,elf=digest)
        try:
            while p.poll() is None:
                now = time.monotonic()
                if serial.exists():
                    log = serial.read_text(errors="replace")
                if launch is None:
                    if "starting "+app+" (" in log:
                        launch = now
                        result["boot_s"] = round(now-start,3)
                    elif now-start > 70 or "desktop:" in log:
                        raise RuntimeError("boot failed")
                elif not art:
                    if "no model service channel" in log or now-launch >= 2.5:
                        result["trial_s"] = round(now-launch,3)
                        result["lines"] = [s for s in log.splitlines() if "tailorbird:" in s.lower()][-6:]
                        result["stop"] = "no service" if "no model service channel" in log else "deadline"
                        break
                else:
                    frames = re.findall(r'IMAGE (\d+) (\d+)\s',log)
                    if len(frames)>len(planes):
                        i,expected = map(int,frames[-1])
                        if i!=len(planes):
                            raise RuntimeError("frame order")
                        path = out/f"{i}.ppm"
                        for attempt in range(5):
                            time.sleep(.1)
                            qmp(state,"screendump",dict(filename=str(path)))
                            test = sp.run(["node",str(ROOT/"branding/png.cjs"),str(path),str(i),str(expected)])
                            if test.returncode == 0:
                                break
                        else:
                            raise RuntimeError("transport")
                        planes.append(expected)
                        qmp(state,"send-key",{"keys":[{"type":"qcode","data":"spc"}],"hold-time":25})
                    if app+" ended DONE: exit 0" in log and len(planes)==2:
                        result.update(checksums=planes,elapsed_s=round(now-launch,3))
                        break
                    if now-launch>160 or app+" ended" in log:
                        raise RuntimeError("artwork failed")
                time.sleep(.025)
            else:
                raise RuntimeError("VM stopped")
            if KERNEL+" (measured; equal" not in log or digest not in log:
                raise RuntimeError("unconfirmed image")
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=5)
            (out/"serial.log").write_text(log,encoding="utf8")
        result["vm_stopped"] = p.poll() is not None
        (out/"trial.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("vm",type=Path)
    parser.add_argument("--art",action="store_true")
    args = parser.parse_args()
    trial(args.vm.resolve(), args.art)
