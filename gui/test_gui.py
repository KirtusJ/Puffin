"""Run with python -m unittest gui.test_gui on a desktop with Tk installed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import puffin
from gui.desktop import PuffinWindow, preview


def enter(entry, value):
    entry.delete(0, "end")
    entry.insert(0, value)


class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.errors = []
        cls.root.report_callback_exception = lambda _, exc, tb: cls.errors.append(exc)
        cls.app = PuffinWindow(cls.root)
        cls.addClassCleanup(cls.app.close)

    def wait_for(self, ready):
        deadline = time.monotonic() + 5
        while True:
            self.root.update()
            if self.errors:
                raise self.errors.pop(0)
            if ready():
                return
            if time.monotonic() > deadline:
                self.fail("Tk action did not finish within five seconds")
            time.sleep(0.005)

    def finish(self):
        self.wait_for(lambda: not self.app.busy)

    def setUp(self):
        self.finish()
        app = self.app
        self.assertIsNotNone(app.model)
        app.clear.invoke()
        self.root.update()
        if app.hex_input:
            app.input_view.invoke()
        app.tabs[0][0].invoke()
        enter(app.budget, 12)
        enter(app.seed, 1001)
        enter(app.history, 8)

    def test_completion_and_save(self):
        app = self.app
        prompt = "  After the rain,\n雪 ☃ café\t "
        app.input.insert("1.0", prompt)
        self.root.update()
        app.action.invoke()
        self.finish()
        expected = puffin.completion(app.model, prompt.encode(), max_tokens=12)
        self.assertEqual(app.result, expected)
        self.assertEqual(app.input.get("1.0", "end-1c"), prompt)
        self.assertEqual(app.output.get("1.0", "end-1c"), preview(bytes.fromhex(expected["hex"])))
        app.output_view.invoke()
        self.assertEqual(bytes.fromhex(app.output.get("1.0", "end-1c")).hex(), expected["hex"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            with patch("gui.desktop.filedialog.asksaveasfilename", return_value=str(path)):
                app.save_button.invoke()
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), expected)
        app.input_view.invoke()
        self.root.update()
        self.assertEqual(app.read(), prompt.encode())
        app.input_view.invoke()
        self.root.update()
        self.assertEqual(app.result, expected)
        app.input.insert("end", "x")
        self.root.update()
        self.assertIsNone(app.result)

    def test_raw_bytes(self):
        app = self.app
        app.input_view.invoke()
        app.input.insert("1.0", "00 ff 0a c3")
        self.root.update()
        app.input_view.invoke()
        self.assertTrue(app.hex_input)
        app.action.invoke()
        self.finish()
        self.assertEqual(app.result["prompt_hex"], "00ff0ac3")
        self.assertEqual(app.model.codec.decode(app.result["ids"]), bytes.fromhex(app.result["hex"]))
        self.assertEqual(preview(b"\x00\n\\\xff\xe2"), "\\x00\n\\\\xff\\xe2")

    def test_comparison(self):
        app = self.app
        text = "The bird landed beside the stream. A red feather fell into the stream."
        app.input.insert("1.0", text)
        app.tabs[1][0].invoke()
        self.root.update()
        app.action.invoke()
        self.finish()
        expected = puffin.compare_context(app.model, text.encode(), 8)
        self.assertEqual(app.result, expected)
        self.assertIn(f"{expected['reset_minus_intact']:+.5f}", app.output.get("1.0", "end"))

    def test_validation_and_recovery(self):
        app = self.app
        enter(app.seed, "NaN")
        app.action.invoke()
        self.assertIn("seed", app.message["text"])
        enter(app.seed, 2)
        app.input_view.invoke()
        app.input.insert("1.0", "ff a")
        self.root.update()
        app.action.invoke()
        self.assertIn("hex", app.message["text"])
        app.input.replace("1.0", "end-1c", "00" * 256)
        self.root.update()
        app.action.invoke()
        self.finish()
        self.assertIsNone(app.result)
        self.assertIn("255", app.message["text"])
        app.clear.invoke()
        self.root.update()
        app.action.invoke()
        self.finish()
        self.assertEqual(app.result["prompt_hex"], "")

    def test_progress_and_stop(self):
        app = self.app
        app.input.insert("1.0", "The bird landed beside the stream.")
        self.root.update()
        original = app.model.forward
        release = Event()

        def delayed(*args, **kwargs):
            if forward.call_count == 2:
                release.wait(5)
            return original(*args, **kwargs)

        with patch.object(app.model, "forward", side_effect=delayed) as forward:
            try:
                app.action.invoke()
                self.wait_for(lambda: app.message["text"].startswith("1 / "))
                self.assertEqual(app.action["text"], "Stop")
                app.action.invoke()
            finally:
                release.set()
            self.finish()
        self.assertEqual(app.message["text"], "Stopped.")
        self.assertIsNone(app.result)
        self.assertEqual(forward.call_count, 2)

    def test_load_error_and_retry(self):
        shell = tk.Toplevel(self.root)
        shell.withdraw()
        with patch.object(puffin, "load", side_effect=ValueError("wrong weights")):
            app = PuffinWindow(shell)
            self.addCleanup(app.close)
            self.wait_for(lambda: not app.busy)
        self.assertEqual(app.message["text"], "wrong weights")
        self.assertEqual(app.action["text"], "Retry")
        app.action.invoke()
        self.wait_for(lambda: not app.busy)
        self.assertEqual(app.model.weights_sha256, self.app.model.weights_sha256)


if __name__ == "__main__":
    unittest.main()
