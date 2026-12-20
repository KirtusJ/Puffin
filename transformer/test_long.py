"""Run from repository root. No network, no teacher account and no corpus required."""
from pathlib import Path
import sys
import json
import unittest
import importlib.util
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference import BOS,HERE,KV,verified
from lesson import vote,grade
from review03 import witness,temperatures

BASE=HERE/"experimental/longform"
EVID=HERE/"evidence/longform"


class TestStudent(unittest.TestCase):
    def test_ballot(self):
        item=dict(essay=["E0","E1"],story=["S1","S5"],critique="any words",risk="j")
        self.assertEqual(vote(json.dumps(item).encode()),["E0","E1","S1","S5"])
        for attr in ({"story":["S0","S0"]},{"story":["S0","E1"]},{"story":["S0","S8"]},
                     {"essay":[True,"E2"]},{"risk":None},{"critique":" "},{"script":"x"}):
            with self.assertRaises(ValueError):
                vote(json.dumps(item|attr).encode())
        for b in (b"",b"{}",b"[]"*4500,b'{"story":1,"story":2}'):
            with self.assertRaises(ValueError):
                vote(b)
        grading=[{"pass":[],"prefer":0,"critique":"short"}]*4
        grade(json.dumps(grading).encode())
        for invalid in ([1,1],[True],[4],""):
            with self.assertRaises(ValueError):
                grade(json.dumps([grading[0]|{"pass":invalid}]*4).encode())

    def test_calibration(self):
        data=json.loads((EVID/"review.json").read_bytes())
        self.assertEqual(data["multiplicity"],witness())
        v=temperatures()
        self.assertEqual(v["disagreements"],5)
        for k in ("raw","common","refit","exchanged"):
            np.testing.assert_allclose(v[k],data["calibration"][k],atol=1e-10,rtol=0)
        self.assertGreater(v["raw"][1],0)
        self.assertLess(v["refit"][0],0)
        self.assertGreater(v["refit"][1],0)

    def test_lesson_outputs(self):
        r=json.loads((EVID/"students.json").read_bytes())
        for arm in ("guided","random"):
            m=verified(BASE/arm)
            self.assertEqual(m.weights_sha256,r["models"][arm]["sha256"])
        self.assertEqual([x[0] for x in r["labels"]["guided"]],[x[0] for x in r["labels"]["random"]])
        self.assertEqual(len(set(r["labels"]["guided"])),len(set(r["labels"]["random"])))


class TestContext(unittest.TestCase):
    ids=[BOS]+np.random.default_rng(18).integers(259,1280,1023).tolist()

    def test_numpy_barrier(self):
        for arm in ("local","long"):
            m=verified(BASE/arm)
            self.assertEqual(m.context,1024)
            ref=m.forward(self.ids)
            changed=self.ids.copy()
            changed[:768]=[45]*768
            altered=m.forward(changed)
            self.assertEqual(np.array_equal(ref[768:],altered[768:]),arm=="local")
            future=self.ids.copy()
            future[-1]=55
            np.testing.assert_array_equal(ref[:-1],m.forward(future)[:-1])
            for cache in (KV(m,1024),[]):
                start=0
                for end in (255,256,257,271,511,514,768,769,1023,1024):
                    logits=m.forward(self.ids[start:end],cache,last=True)
                    np.testing.assert_allclose(logits[0],ref[end-1],rtol=0,atol=.00015)
                    start=end
            if arm=="local":
                with self.assertRaises(ValueError):
                    m.forward([BOS,0],skip_after_bos=1)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"optional PyTorch")
    def test_torch_barrier(self):
        import torch
        from rolling import reader
        from long_fit import score
        from transformer.devices import load_device
        torch.set_num_threads(1)
        with self.assertRaises(ValueError):
            reader(BASE/"local")
        for arm in ("long","local"):
            p=BASE/arm
            m=verified(p)
            ref=m.forward(self.ids)
            model=reader(p,explicit_mask=True)
            with torch.no_grad():
                z=score(model,torch.tensor([self.ids]),arm)[0].numpy()
            np.testing.assert_allclose(z,ref,rtol=0,atol=.00015)
            other=load_device(p,"torch-cpu")
            np.testing.assert_allclose(other.forward(self.ids),ref,rtol=0,atol=.00015)
            cache=[]
            for i,j in ((0,256),(256,257),(257,768),(768,769),(769,1024)):
                output=other.forward(self.ids[i:j],cache,last=True)[0]
                np.testing.assert_allclose(output,ref[j-1],rtol=0,atol=.00015)


if __name__=="__main__":
    unittest.main()
