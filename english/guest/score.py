"""Link a sampled allocation test with the upstream PCP-OS guest suite."""
from pathlib import Path
import json
import sys

src, work, file = map(Path, sys.argv[1:])
here = Path(__file__).resolve().parent
sys.path[:0] = [str(src/"tests"), str(src/"tools")]
import guest

buf = file.read_bytes()
image = (here.parent/"share.emp").read_bytes()
flat = guest.OUT/"compact.bin"
guest.need(flat.read_bytes() == (here.parents[1]/"out/compact.bin").read_bytes(),"engine mismatch")
guest.need(buf and len(buf)%456 == 0,"packet length")
guest.need(image == (src/"library/apportion/share.emp").read_bytes(),"image mismatch")
rows = [(str(i),image,buf[i:i+168],123,buf[i+168:i+456]) for i in range(0,len(buf),456)]
total = guest.fixtures(True,rows)
elf = guest.link("story", "pcpos/compact.s", flat)
info = guest.boot(work,elf,label="AL3 GCD8 SORTBITS PAIRS")
print(json.dumps(dict(sampled=len(rows),total=total,elf=guest.digest(elf),
                      **{k:info[k] for k in ("kernel","serial_sha256","application_exit","emulator_exit")})))
