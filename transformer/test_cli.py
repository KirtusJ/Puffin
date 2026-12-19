"""Black-box CLI, corrupted inputs and cooperative cancellation."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import puffin
from transformer.inference import V,nucleus,verified


class Commands(unittest.TestCase):
    def launch(self,*args,data=b"",error=False):
        with tempfile.TemporaryDirectory() as directory:
            r=subprocess.run([sys.executable,"-O",str(ROOT/"puffin.py"),*args],
                             capture_output=True,input=data,cwd=directory,timeout=45)
        self.assertEqual(r.returncode,2 if error else 0,r.stderr)
        if error:
            self.assertEqual(r.stdout,b"")
            self.assertIn(b"error:",r.stderr)
            self.assertNotIn(b"Traceback",r.stderr)
        return r.stdout

    def test_trace(self):
        p=b"\0\xff\t\r\n \xe6\x98\x9f\n"
        args=("--stdin","--tokens","9","--seed","-2")
        trace=json.loads(self.launch(*args,"--json",data=p))
        self.assertEqual(bytes.fromhex(trace["prompt_hex"]),p)
        self.assertEqual(trace["device"],"cpu")
        self.assertEqual(self.launch(*args,"--raw",data=p),bytes.fromhex(trace["hex"]))
        self.assertEqual(trace,puffin.completion(puffin.load(),p,max_tokens=9,seed=-2))
        safe=self.launch("--stdin","--tokens","1",data=b"\x1b[2J\x00\n")
        self.assertNotIn(b"\x1b",safe)
        self.assertNotIn(b"\x00",safe)
        self.assertEqual(safe.count(b"\n"),1)

    def test_info(self):
        d=json.loads(self.launch("--info","--json"))
        self.assertEqual(d["weights_sha256"],puffin.WEIGHTS)
        self.assertEqual(d["merges_sha256"],puffin.MERGES)
        self.assertEqual(d["context"],256)
        score=json.loads(self.launch("--stdin","--compare-context","4","--json",data=bytes(256)))
        self.assertEqual(len(score["targets"]),251)
        self.assertEqual(score["text_hex"],bytes(256).hex())

    def test_errors(self):
        for args in [(),("--stdin","foo"),("--info","--tokens","2"),("--info","--raw"),
                     ("a","--tokens","0"),("x","--compare-context","2"),
                     ("a","--device","autodetect"),("--info","--device","cuda:-1"),
                     ("a","--raw","--json"),("--info","--compare-context","8")]:
            with self.subTest(args=args):
                self.launch(*args,error=True)
        for n in (256,4096,4097,32768):
            self.launch("--stdin",data=bytes(n),error=True)

    def test_denied(self):
        with patch("puffin.WEIGHTS","0"*64):
            self.assertRaises(ValueError,puffin.load)
        for v in (np.inf,-np.inf,np.nan):
            x=np.zeros(V)
            x[-1]=v
            self.assertRaises(ValueError,nucleus,x,random.Random(1))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for b in [b"[]",b"{}",b"0",b"null",b'{"architecture":[],"architecture":[]}',
                      b" "*4097,b'{"architecture":[1280,128,4,4,256.0]}']:
                (p/"manifest.json").write_bytes(b)
                self.assertRaises(ValueError,verified,p)

    def test_abort(self):
        model=puffin.load()
        for action in (lambda **kw:puffin.completion(model,b" The",max_tokens=8,**kw),
                       lambda **kw:puffin.compare_context(model,bytes(25),5,**kw)):
            steps=[]
            with self.assertRaises(InterruptedError):
                action(cancel=lambda:bool(steps),progress=lambda i,n:steps.append(i))
            self.assertEqual(steps,[1])
            with self.assertRaises(InterruptedError):
                action(cancel=lambda:True)
            self.assertEqual(action(),action())


if __name__=="__main__":
    unittest.main()
