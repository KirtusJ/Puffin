"""Tk integration checks with the local checkpoints. No network or display capture."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import json
import numpy as np
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import puffin
from gui import network_data
from gui.desktop import PuffinWindow
from gui.network import open_network, SAMPLE


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.errors = []
        cls.root.report_callback_exception = lambda _, exc, tb: cls.errors.append(exc)
        cls.addClassCleanup(cls.root.destroy)

    def wait(self, done):
        deadline = time.monotonic() + 10
        while True:
            self.root.update()
            if self.errors:
                raise self.errors.pop(0)
            if done():
                return
            if time.monotonic() > deadline:
                self.fail("Network map timed out")
            time.sleep(.005)

    def open(self, prompt=None):
        win = open_network(self.root, prompt)
        win.withdraw()
        self.addCleanup(win.destroy)
        return win

    def test_direct_launcher(self):
        import puffin_gui
        import sys
        from gui import network
        def inspect(root):
            win = open_network(root)
            win.withdraw()
            def verify():
                if win.result is None:
                    win.after(20, verify)
                    return
                result.append(win.result["right"]["id"])
                win.destroy()
            win.after(10, verify)
            win.after(8000, win.destroy)
            return win
        result = []
        with patch.object(sys, "argv", ["puffin_gui.py", "--map"]), \
                patch.object(network, "open_network", side_effect=inspect):
            puffin_gui.main()
        self.assertEqual(result, ["mixed"])

    def test_score_identity(self):
        model = network_data.compare("span", "mixed", b"x")["left"]
        self.assertEqual(network_data.scorecard(model)["balanced"], 311/384)
        self.assertIsNone(network_data.scorecard(dict(model, sha256="0"*64)))
        self.assertIsNone(network_data.scorecard(dict(model, id="other")))

    def test_snapshot(self):
        win = self.open(b"shared")
        self.wait(lambda: win.result)
        previous = win.result
        popup = win.identity()
        popup.withdraw()
        win.swap()
        self.wait(lambda: win.result)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"snapshot.json"
            with patch("gui.network.filedialog.asksaveasfilename", return_value=str(path)):
                win.save_measurements(popup, previous)
            receipt = json.loads(path.read_bytes())
            self.assertEqual(receipt, previous)
            self.assertEqual(bytes.fromhex(receipt["prompt_hex"]), b"shared")
        popup.destroy()

    def test_observation(self):
        for key in network_data.choices():
            with self.subTest(checkpoint=key):
                model = network_data.load(key)
                for ids in ([256], [256, 255, 79], [256]+[65]*255):
                    z = model.forward(ids, last=True)[0]
                    log = []
                    observed = model.forward(ids, last=True,
                        observe=lambda *record: log.append(record))[0]
                    np.testing.assert_array_equal(z, observed)
                    self.assertEqual(len(log), len(model.blocks))
                    for _, heads, before, att, mlp, after in log:
                        self.assertEqual(heads.shape, (4, len(ids)))
                        np.testing.assert_allclose(heads.sum(-1), 1, atol=2e-6)
                        np.testing.assert_array_equal(before+att+mlp, after)
                record = network_data.compare(key, "span", b"abc")
                self.assertAlmostEqual(sum(record["left"]["probabilities"]), 1, places=12)
                self.assertEqual(record["token_ids"], [256]+model.codec.encode(b"abc"))
                other = network_data.compare("span", key, b"abc")
                self.assertAlmostEqual(record["js_bits"], other["js_bits"], places=12)
                self.assertTrue(0 <= record["js_bits"] <= 1)

    def test_compare_and_swap(self):
        win = self.open()
        self.wait(lambda: win.result)
        self.assertEqual(win.result, network_data.compare("span", "mixed", SAMPLE))
        popup = win.identity()
        popup.withdraw()
        entries = [w for w in popup.winfo_children() if isinstance(w, tk.Entry)]
        self.assertEqual([e.get() for e in entries],
                         [win.result[s]["sha256"] for s in ("left", "right")])
        popup.destroy()
        self.assertEqual(len(win.lanes[0].boxes), 4)
        self.assertEqual(len(win.lanes[1].boxes), 2)
        a = win.lanes[0]
        x0, x1 = a.boxes[3]
        win.pick(SimpleNamespace(x=a.x((x0+x1)/2), y=a.y(72)))
        self.assertEqual(win.blocks, [3, 0])
        self.assertEqual(a.block, win.result["left"]["blocks"][3])
        win.pick(SimpleNamespace(x=a.x(a.start + 2.5*a.step), y=a.y(294)))
        self.assertEqual((win.head, win.key), (3, 2))
        labels = [win.canvas.itemcget(i, "text") for i in win.canvas.find_withtag("cursor")
                  if win.canvas.type(i) == "text"]
        self.assertIn(f"#2    {a.block['attention'][3][2]:.2%}", labels)
        win.navigate(SimpleNamespace(keysym="Down"))
        self.assertEqual((win.head, win.key), (0, 2))
        win.swap_button.invoke()
        self.wait(lambda: win.result)
        self.assertEqual(win.blocks, [0, 3])
        self.assertEqual(win.result, network_data.compare("mixed", "span", SAMPLE))
        self.assertEqual(win.key, 2)
        win.hover(SimpleNamespace(x=a.x(50), y=a.y(377)))
        token = win.result["left"]["top"][0]
        self.assertIn(f"Token {token['id']}", win.note["text"])
        self.assertIn(f"{token['other_p']:.3%}", win.note["text"])
        self.assertTrue(win.canvas.find_withtag("match"))
        win.leave()
        self.assertFalse(win.canvas.find_withtag("match"))

    def test_baselines_and_identical_models(self):
        win = self.open(b"")
        self.wait(lambda: win.result)
        for index, checkpoint in enumerate(network_data.choices()):
            win.select[1].current(index)
            win.select[1].event_generate("<<ComboboxSelected>>")
            self.wait(lambda: win.result and win.result["right"]["id"] == checkpoint)
            self.assertEqual(win.result["tokens"], ["[start]"])
            if checkpoint == "span":
                self.assertAlmostEqual(win.result["js_bits"], 0.0)
                for item in win.result["left"]["top"]:
                    self.assertEqual(item["p"], item["other_p"])

    def test_long_attention(self):
        models = list(network_data.choices())
        if not {"local", "long"} <= set(models):
            self.skipTest("optional long-form checkpoints")
        win = self.open(b"\x00")
        self.wait(lambda: win.result)
        for index, model in enumerate(("long","local")):
            win.select[index].current(models.index(model))
            win.change(index)
        win.prompt.replace("1.0","end-1c","00"*1023)
        win.run()
        self.wait(lambda: win.result and len(win.result["token_ids"]) == 1024)
        self.assertGreater(win.lanes[0].bin_size, 1)
        self.assertEqual(win.count["text"], "1023 / 1023 tokens")
        self.assertEqual(win.result["right"]["segment"], 256)
        self.assertEqual(sum(win.lanes[1].block["attention"][0][:768]), 0)
        self.assertGreater(sum(win.lanes[0].block["attention"][0][:768]), 0)
        win.navigate(SimpleNamespace(keysym="End"))
        self.assertEqual(win.key, 1023)
        win.navigate(SimpleNamespace(keysym="Left"))
        self.assertEqual(win.key, 1022)

    def test_bad_input_and_recovery(self):
        win = self.open(b"\x00\xffA")
        self.wait(lambda: win.result)
        self.assertTrue(win.hex_input)
        self.assertEqual(win.read(), b"\x00\xffA")
        win.prompt.replace("1.0", "end-1c", "aa 0")
        self.wait(lambda: "hexadecimal" in win.distance["text"])
        self.assertIsNone(win.result)
        self.assertFalse(win.canvas.find_all())
        win.prompt.replace("1.0", "end-1c", "00" * 256)
        self.wait(lambda: "context" in win.distance["text"])
        self.assertIsNone(win.result)
        win.prompt.replace("1.0", "end-1c", "00" * 255)
        self.wait(lambda: win.result)
        win.navigate(SimpleNamespace(keysym="End"))
        self.assertEqual(win.key, 255)
        self.assertEqual(win.count["text"], "255 / 255 tokens")
        win.prompt.replace("1.0", "end-1c", "41 42")
        win.toggle.invoke()
        self.wait(lambda: win.result and not win.hex_input)
        self.assertEqual(win.read(), b"AB")

    def test_superseded_job(self):
        first, release = Event(), Event()
        compare = network_data.compare

        def held(a, b, raw):
            if raw == b"first":
                first.set()
                release.wait(5)
            return compare(a, b, raw)

        with patch.object(network_data, "compare", side_effect=held):
            try:
                win = self.open(b"first")
                self.wait(first.is_set)
                win.prompt.replace("1.0", "end-1c", "second")
                self.wait(lambda: win.read() == b"second")
            finally:
                release.set()
            self.wait(lambda: win.result)
        self.assertEqual(win.result, compare("span", "mixed", b"second"))

    def test_desktop_without_images_and_reopen(self):
        shell = tk.Toplevel(self.root)
        shell.withdraw()
        with TemporaryDirectory() as empty, patch.object(puffin, "ROOT", Path(empty)):
            desktop = PuffinWindow(shell)
        self.addCleanup(desktop.close)
        self.wait(lambda: not desktop.busy)
        desktop.input.insert("1.0", "The bird\n雪")
        desktop.network_button.invoke()
        first = desktop.network
        first.withdraw()
        self.wait(lambda: first.result)
        self.assertEqual(first.read(), desktop.read())
        first.prompt.replace("1.0", "end-1c", "other")
        desktop.network_button.invoke()
        desktop.network.withdraw()
        self.assertIs(desktop.network, first)
        self.assertEqual(first.read(), b"other")
        self.assertEqual(desktop.read(), "The bird\n雪".encode())
        first.destroy()
        desktop.network_button.invoke()
        desktop.network.withdraw()
        self.assertIsNot(desktop.network, first)
        self.wait(lambda: desktop.network.result)


if __name__ == "__main__":
    unittest.main()
