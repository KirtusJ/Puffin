"""Offline tests of the model, the direct byte API and causal window boundaries."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import puffin
from transformer.inference import BOS,EOS,V,KV,Model,verified


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=puffin.load()

    def test_external_surface(self):
        # Other suites in this process can legitimately import torch.
        subprocess.run([sys.executable,"-c",
                        "import sys,puffin; puffin.load(); "
                        "sys.exit(int(any(m.startswith(('workshop','paragraph','english','torch')) "
                        "for m in sys.modules)))"],cwd=puffin.ROOT,check=True)
        c=self.model.codec
        for text in ["école", "المطر", "雨", "puḟfin 🐧", "a\\0b"]:
            self.assertEqual(c.decode(c.encode(text.encode())),text.encode())
        raw=bytes(range(256))
        self.assertEqual(c.decode(c.encode(raw)),raw)
        out=puffin.completion(self.model,b"\0\xff",seed=2,max_tokens=8)
        self.assertEqual(c.decode(out["ids"]),bytes.fromhex(out["hex"]))

    def test_context_score(self):
        m=self.model
        ids=list(range(0,12))
        result=puffin.compare_context(m,bytes(ids),5)
        self.assertEqual(result["scored_bytes"],6)
        self.assertEqual(result["ids"],ids)
        self.assertEqual(result["targets"][0]["index"],6)
        self.assertEqual(result["weights_sha256"],m.weights_sha256)
        for r in result["targets"]:
            i=r["index"]
            for key,prefix in (("intact",[BOS]+ids[:i]),("reset",ids[i-5:i])):
                z=m.forward(prefix)[-1].astype(float)
                self.assertAlmostEqual(r[key],(np.logaddexp.reduce(z)-z[ids[i]])/np.log(2),places=4)
        for data,n in ((b"a",1),(b"b"*5000,4),(bytes(ids),False),
                       (bytes(ids),0),(bytes(257),2),(bytes(ids),11)):
            self.assertRaises(ValueError,puffin.compare_context,m,data,n)

    def test_limits(self):
        m=self.model
        self.assertEqual(m.context,256)
        self.assertEqual(len(m.codec.encode(b"\x00"*255)),255)
        self.assertIn(m.sample(b"\0"*255,1)[2],("eos","window"))
        for prompt in (b"\x00"*256,b"b"*4097,"not bytes"):
            self.assertRaises(ValueError,m.sample,prompt)
        for budget in (False,0,-1,4.5):
            self.assertRaises(ValueError,m.sample,b"a",1,budget)
        self.assertRaises(ValueError,m.forward,[BOS]*257)
        self.assertRaises(ValueError,m.forward,[V])
        self.assertRaises(ValueError,m.forward,[-1])
        self.assertRaises(ValueError,m.forward,[BOS]*256,skip_after_bos=1)
        self.assertRaises(ValueError,m.forward,[5],skip_after_bos=2)

    def test_stop_policy(self):
        # Force model predictions, never bypass the actual sampler or stopping logic.
        class Script:
            context=256
            codec=self.model.codec
            def __init__(self,ids):
                self.ids=iter(ids)
            def forward(self,ids,cache,last):
                logits=np.full((1,V),-100.)
                logits[0,next(self.ids)]=100.
                return logits
        example=b'Mr. X? Yes! "Dr. Y."'
        raw,ids,reason=Model.sample(Script([*example,EOS]),b"")
        self.assertEqual((raw,ids,reason),(example,list(example),"eos"))
        self.assertEqual(Model.sample(Script([65]*3),b"",1,3),(b"AAA",[65]*3,"limit"))

    def test_cache_and_position(self):
        ids=np.random.default_rng(433).integers(0,V,size=256).tolist()
        ids[0]=BOS
        m=self.model
        full=m.forward(ids)
        altered=m.forward(ids[:178]+[5]*78)
        np.testing.assert_array_equal(full[:178],altered[:178])
        cache=[]
        m.forward(ids[:128],cache,last=True)
        np.testing.assert_allclose(m.forward(ids[128:],cache,last=True),full[-1:],
                                   rtol=0,atol=5e-5)
        self.assertRaises(ValueError,m.forward,[BOS],cache)
        self.assertEqual(m.forward([BOS]+ids[113:],skip_after_bos=112).shape,(144,V))

    def test_fixed_cache(self):
        m=self.model
        cache=KV(m,256)
        self.assertEqual(cache.buffer.nbytes,1048576)
        ids=[BOS]+list(range(255))
        y=m.forward(ids)
        results=[]
        for start,end in [(0,11),(11,128),(128,255),(255,256)]:
            results.append(m.forward(ids[start:end],cache))
        np.testing.assert_allclose(np.concatenate(results),y,rtol=0,atol=5e-5)
        self.assertRaises(ValueError,m.forward,[BOS],cache)
        self.assertRaises(ValueError,m.forward,[BOS],KV(puffin.load(),5))
        for n in [0,257,False,2.2]:
            self.assertRaises(ValueError,KV,m,n)
        self.assertEqual(cache.size,256)

    def test_invalid_weights(self):
        d=puffin.CHECKPOINT
        body=(d/"direct.rbt").read_bytes()
        pairs=(d/"pairs.json").read_bytes()
        for bad in (body[:-4],body+b"xxxx",b"RBT1"+body[4:],b"PFN1"+b"\0\0\xc0\x7f"+body[8:]):
            self.assertRaises(ValueError,Model,bad,pairs)
        with tempfile.TemporaryDirectory() as tmp:
            test=Path(tmp)
            (test/"pairs.json").write_bytes(pairs)
            (test/"direct.rbt").write_bytes(body)
            meta=json.loads((d/"manifest.json").read_bytes())
            meta["architecture"][-1]=128
            (test/"manifest.json").write_text(json.dumps(meta))
            self.assertRaises(ValueError,verified,test)
            (test/"manifest.json").write_bytes((d/"manifest.json").read_bytes())
            (test/"direct.rbt").write_bytes(body[:-1]+bytes([body[-1]^1]))
            self.assertRaises(ValueError,verified,test)


if __name__=="__main__":
    unittest.main()
