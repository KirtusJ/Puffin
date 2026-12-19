"""Offline checks for the optional inference backends. Use --require-cuda on a GPU host."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import puffin
from transformer.devices import load_device
from transformer.inference import BOS, HERE, V, KV, Model, verified

REQUIRE_CUDA = False
ATOL = 1e-4


class Selection(unittest.TestCase):
    def test_invalid_device(self):
        for device in (None, "", "cpu", "gpu", "auto", "cuda:-1", "cuda:0x0", "cuda:01"):
            self.assertRaises(ValueError, load_device, puffin.CHECKPOINT, device)

    def test_torch_optional(self):
        with patch.dict(sys.modules, {"torch": None}):
            self.assertIsInstance(puffin.load(), Model)
            for device in ("torch-cpu", "cuda"):
                self.assertRaisesRegex(RuntimeError, "PyTorch", load_device, puffin.CHECKPOINT, device)


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec("torch") is None and not REQUIRE_CUDA:
            raise unittest.SkipTest("optional PyTorch installation unavailable")
        import torch

        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_verified_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("manifest.json", "pairs.json", "direct.rbt"):
                data = (puffin.CHECKPOINT / name).read_bytes()
                if name == "direct.rbt":
                    data = data[:-1] + bytes([data[-1] ^ 1])
                (folder / name).write_bytes(data)
            self.assertRaisesRegex(ValueError, "direct.rbt", load_device, folder, "torch-cpu")

    def test_no_fallback(self):
        with patch.object(self.torch.cuda, "is_available", return_value=False):
            self.assertRaisesRegex(RuntimeError, "CUDA", load_device, puffin.CHECKPOINT, "cuda")
        unavailable = f"cuda:{self.torch.cuda.device_count()}"
        self.assertRaisesRegex(RuntimeError, "CUDA", load_device, puffin.CHECKPOINT, unavailable)

    def test_precision_guard(self):
        model = puffin.load("torch-cpu")
        reduced = SimpleNamespace(matmul=SimpleNamespace(fp32_precision="bf16"))
        with patch.object(self.torch.backends, "mkldnn", reduced):
            self.assertRaisesRegex(RuntimeError, "float32", model.forward, [BOS])
            self.assertRaisesRegex(RuntimeError, "float32", puffin.load, "torch-cpu")

    def check_device(self, device):
        target = self.torch.device("cpu" if device == "torch-cpu" else device)
        rng = np.random.default_rng(1901)
        for folder in (HERE, puffin.CHECKPOINT):
            ref = verified(folder)
            model = puffin.load(device) if folder == puffin.CHECKPOINT else load_device(folder, device)
            self.assertEqual(model.words.device, target)
            self.assertEqual(model.device, device)
            self.assertEqual(model.context, ref.context)
            self.assertEqual(model.weights_sha256, ref.weights_sha256)
            self.assertEqual(model.merges_sha256, ref.merges_sha256)
            ids = [BOS] + rng.integers(V, size=model.context - 1).tolist()
            expected = ref.forward(ids)
            full = model.forward(ids)
            self.assertIsInstance(full, np.ndarray)
            self.assertEqual(full.dtype, np.float32)
            np.testing.assert_allclose(full, expected, rtol=0, atol=ATOL)
            changed = ids[:81] + [0] * (len(ids) - 81)
            np.testing.assert_array_equal(model.forward(changed)[:81], full[:81])
            with self.torch.autocast(target.type):
                last = model.forward(ids, last=True)
            np.testing.assert_allclose(last, expected[-1:], rtol=0, atol=ATOL)
            suffix = [BOS] + ids[79:]
            np.testing.assert_allclose(model.forward(suffix, skip_after_bos=78),
                                       ref.forward(suffix, skip_after_bos=78), rtol=0, atol=ATOL)

            cache = []
            cuts = (0, 1, 11, 73, model.context - 1, model.context)
            pieces = [model.forward(ids[a:b], cache) for a, b in zip(cuts, cuts[1:])]
            self.assertEqual(cache[0].buffer.device, target)
            np.testing.assert_allclose(np.concatenate(pieces), expected, rtol=0, atol=ATOL)
            self.assertRaises(ValueError, model.forward, [BOS], cache)

        prompt = b"A little bird flew through the hills."
        trace = model.sample(prompt, 1001, 16)
        self.assertEqual(trace, model.sample(prompt, 1001, 16))
        self.assertEqual(trace[0], model.codec.decode(trace[1]))
        steps = []
        with self.assertRaises(InterruptedError):
            puffin.completion(model, prompt, max_tokens=3, cancel=lambda: bool(steps),
                              progress=lambda done, total: steps.append((done, total)))
        self.assertEqual(steps, [(1, 3)])
        actual = puffin.compare_context(model, prompt, 4)
        expected = puffin.compare_context(ref, prompt, 4)
        self.assertEqual(actual["device"], device)
        self.assertEqual(actual["ids"], expected["ids"])
        for key in ("intact", "reset"):
            np.testing.assert_allclose([r[key] for r in actual["targets"]],
                                       [r[key] for r in expected["targets"]], rtol=0, atol=ATOL)

    def test_validation(self):
        model = load_device(puffin.CHECKPOINT, "torch-cpu")
        for ids in ([], [V], [-1], [1.5], [BOS] * 257):
            self.assertRaises(ValueError, model.forward, ids)
        for ids, skip in (([0], 2), ([BOS], True), ([BOS], -1), ([BOS], 256)):
            self.assertRaises(ValueError, model.forward, ids, skip_after_bos=skip)
        self.assertRaises(ValueError, model.forward, [BOS], [], skip_after_bos=1)
        self.assertRaises(ValueError, model.forward, [BOS], KV(model, 1))
        cache = []
        model.forward([BOS], cache)
        other = load_device(puffin.CHECKPOINT, "torch-cpu")
        self.assertRaises(ValueError, other.forward, [1], cache)

    def test_cpu(self):
        self.check_device("torch-cpu")

    def test_cuda(self):
        if self.torch.version.cuda is None or not self.torch.cuda.is_available():
            if REQUIRE_CUDA:
                self.fail("CUDA validation requested but CUDA is unavailable")
            self.skipTest("CUDA unavailable")
        device = f"cuda:{self.torch.cuda.current_device()}"
        model = load_device(puffin.CHECKPOINT, "cuda")
        self.assertEqual(model.device, device)
        self.check_device(device)


if __name__ == "__main__":
    if "--require-cuda" in sys.argv:
        REQUIRE_CUDA = True
        sys.argv.remove("--require-cuda")
        import torch

        torch.use_deterministic_algorithms(True)
    unittest.main()
