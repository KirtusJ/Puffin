"""Puffin's desktop client. Inference never calls Tk."""
from functools import partial
import json
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk

import puffin

NAVY = "#0a111b"
INK = "#142539"
MUTED = "#50647a"
LINE = "#d5dfe8"
WHITE = "#ffffff"
PAPER = "#f4f7fa"
GOLD = "#ffae4c"
LINK = "#175784"
ERROR = "#a12715"
UI = ("Segoe UI", 10)
BOLD = ("Segoe UI Semibold", 10)
HEADING = ("Segoe UI Semibold", 15)
PROSE = ("Georgia", 13)
MONO = ("Consolas", 12)
DEVICES = {"cpu": "NumPy CPU", "torch-cpu": "PyTorch CPU", "cuda": "CUDA"}
STOP = {"eos": "End token", "window": "Context full", "limit": "Token limit"}


def artwork(root, path, factor):
    """Display the local PNG with area averaging in place of Tk nearest-neighbor scaling."""
    import numpy as np
    source = tk.PhotoImage(master=root, file=str(path))
    raw = root.tk.call(str(source), "data", "-format", "ppm")
    h, w = source.height(), source.width()
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=len(raw) - h*w*3).reshape(h, w, 3)
    rows, cols = h // factor, w // factor
    blocks = pixels[:rows*factor, :cols*factor].reshape(rows, factor, cols, factor, 3)
    header = f"P6\n{cols} {rows}\n255\n".encode()
    image = header + blocks.mean(axis=(1, 3)).round().astype(np.uint8).tobytes()
    return tk.PhotoImage(master=root, data=image, format="ppm")


def scrolling(text):
    """Leave the writing area clear until there is more than one screen of text."""
    scrollbar = ttk.Scrollbar(text.master, command=text.yview)

    def update(first, last):
        if float(first) <= 0 and float(last) >= 1:
            scrollbar.pack_forget()
        elif not scrollbar.winfo_manager():
            scrollbar.pack(side="right", fill="y", before=text, padx=(6, 0))
        scrollbar.set(first, last)

    text.configure(yscrollcommand=update)


def move_focus(event):
    target = event.widget.tk_focusPrev() if event.state & 1 else event.widget.tk_focusNext()
    target.focus_set()
    return "break"


def preview(raw):
    """Escape invalid UTF-8 and nonprinting characters only in the readable view."""
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1]
                   for c in raw.decode("utf-8", errors="backslashreplace"))


def comparison(result):
    n = result["history"]
    delta = result["reset_minus_intact"]
    short = f"Last {n} token" + ("s" if n != 1 else "")
    return (f"Full history\t{result['intact_bpb']:.5f}\n"
            f"{short}\t{result['reset_bpb']:.5f}\n"
            f"Short − full\t{delta:+.5f}\n\n"
            "Lower bits per byte means better prediction on this ending. "
            "A positive difference favors full history. "
            "The shorter window also resets token positions.")


def worker(messages, stop, call, loading):
    """Send only data across threads. Leave progress and cancellation to the API."""
    def progress(count, total):
        messages.put(("progress", (count, total)))

    try:
        result = call() if loading else call(progress=progress, cancel=stop.is_set)
        messages.put(("success", result))
    except InterruptedError:
        messages.put(("stopped", None))
    except Exception as error:
        messages.put(("error", str(error) or type(error).__name__))


def label(parent, text="", *, color=INK, font=UI, **options):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, font=font,
                    bd=0, padx=0, pady=0, **options)


def button(parent, text, command, **options):
    style = dict(bg=parent["bg"], fg=LINK, font=BOLD, activebackground="#ddeaf3",
                 activeforeground=INK, disabledforeground="#808d99", highlightcolor=LINK,
                 highlightbackground=parent["bg"], highlightthickness=1, relief="flat",
                 cursor="hand2", bd=0, padx=6, pady=5)
    control = tk.Button(parent, text=text, command=command, **(style | options))
    control.bind("<Return>", lambda _: control.invoke())
    # A modified Return belongs to the window-wide run shortcut.
    control.bind("<Control-Return>", lambda _: None)
    return control


class PuffinWindow:
    def __init__(self, root, device="cpu"):
        self.root = root
        self.device = device
        self.model = self.result = None
        self.network = None
        self.compare = None
        self.hex_input = self.hex_output = self.busy = False
        self.stop = Event()
        self.messages = SimpleQueue()
        self.timer = None

        # Tk dimensions are pixels. Scale spacing along with point-sized fonts.
        self.scale = float(root.tk.call("tk", "scaling")) * 72 / 96
        root.title("Puffin")
        root.minsize(self.px(760), self.px(475))
        root.geometry(f"{min(self.px(1020), root.winfo_screenwidth()-48)}x"
                      f"{min(self.px(700), root.winfo_screenheight()-116)}")
        root.configure(bg=LINE)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.header()
        self.controls()
        self.panes()
        root.bind("<Control-Return>", self.run_shortcut)
        root.bind("<Control-s>", lambda _: self.save())
        root.bind("<Escape>", lambda _: self.cancel())
        self.input.focus_set()
        self.set_mode(False)
        self.launch()

    def px(self, value):
        return round(value * self.scale)

    def header(self):
        bar = tk.Frame(self.root, bg=NAVY)
        bar.pack(fill="x")
        art = puffin.ROOT / "branding"
        if (art / "emblem.png").is_file():
            self.icon = artwork(self.root, art / "emblem.png", 15)
            self.root.iconphoto(True, self.icon)
        if (art / "puffin.png").is_file():
            self.logo = artwork(self.root, art / "puffin.png", max(1, round(8 / self.scale)))
            label(bar, image=self.logo).pack(side="left", padx=(0, self.px(12)))
        else:
            label(bar, "Puffin", color=WHITE, font=HEADING).pack(
                side="left", padx=self.px(24), pady=self.px(14))
        self.tabs = []
        for index, title in enumerate(("Complete text", "Compare context")):
            tab = tk.Frame(bar, bg=NAVY)
            tab.pack(side="left", fill="y", padx=self.px(6))
            line = tk.Frame(tab, height=self.px(3))
            line.pack(side="bottom", fill="x")
            action = button(tab, title, partial(self.set_mode, bool(index)),
                            font=("Segoe UI Semibold", 11), activebackground=NAVY,
                            activeforeground=GOLD, highlightcolor=GOLD)
            action.pack(expand=True, fill="both", pady=(self.px(3), 0))
            self.tabs.append((action, line))
        self.network_button = button(bar, "Network map", self.open_network,
                                     font=("Segoe UI Semibold", 11), fg=GOLD,
                                     activebackground=NAVY, activeforeground=WHITE,
                                     highlightcolor=GOLD)
        self.network_button.pack(side="left", fill="y", padx=self.px(6))
        device = label(bar, color="#c8d8e6")
        device.pack(side="right", padx=self.px(16))
        bar.bind("<Configure>", lambda e: device.configure(
            text=("853K   /   " if e.width >= self.px(850) else "") + DEVICES[self.device]))

    def open_network(self):
        if self.network is not None and self.network.winfo_exists():
            self.network.deiconify()
            self.network.lift()
            self.network.prompt.focus_set()
            return
        from .network import open_network
        try:
            prompt = self.read()
        except ValueError as error:
            return self.status(str(error), True)
        self.network = open_network(self.root, prompt or None)

    def controls(self):
        foot = tk.Frame(self.root, bg=PAPER, padx=self.px(24), pady=self.px(10))
        foot.pack(side="bottom", fill="x")
        label(foot, "Experimental text can be inconsistent.", color=MUTED,
              font=("Segoe UI", 9)).pack(side="right")
        self.message = label(foot, color=MUTED, font=("Segoe UI", 9),
                             anchor="w", justify="left")
        self.message.pack(side="left", fill="x", expand=True, padx=(0, 12))
        self.message.bind("<Configure>", lambda e: self.message.configure(wraplength=e.width))
        bar = tk.Frame(self.root, bg=PAPER, padx=self.px(24), pady=self.px(17))
        bar.pack(side="bottom", fill="x", pady=(0, 1))
        rail = tk.Frame(self.root, bg=LINE, height=self.px(2))
        rail.pack(side="bottom", fill="x")
        self.progress = tk.Frame(rail, bg=GOLD)
        self.action = button(bar, "Generate", self.run, width=13, pady=self.px(9),
                             font=("Segoe UI Semibold", 11), bg=GOLD, fg=NAVY,
                             activebackground="#ffc17d")
        self.action.pack(side="right")
        self.shortcut = label(bar, "Ctrl + Enter", color=MUTED)
        self.shortcut.pack(side="right", padx=self.px(16))
        self.fields = [tk.Frame(bar, bg=PAPER) for _ in self.tabs]
        self.budget = self.field(0, "New tokens", 96, 5)
        self.seed = self.field(0, "Seed", 1001, 10)
        self.history = self.field(1, "Short history in tokens", 8, 5)

    def field(self, mode, name, default, width):
        parent = self.fields[mode]
        label(parent, name, font=BOLD).pack(side="left", padx=(0, self.px(10)))
        box = tk.Frame(parent, bg=WHITE, highlightbackground="#bfceda",
                       highlightthickness=1, highlightcolor=LINK, padx=9, pady=7)
        box.pack(side="left", padx=(0, self.px(22)))
        entry = tk.Entry(box, bg=WHITE, fg=INK, width=width, bd=0, font=MONO,
                         relief="flat", highlightthickness=0)
        entry.insert(0, default)
        entry.pack()
        entry.bind("<FocusIn>", lambda _: box.configure(highlightbackground=LINK))
        entry.bind("<FocusOut>", lambda _: box.configure(highlightbackground="#bfceda"))
        return entry

    def panes(self):
        body = tk.Frame(self.root, bg=LINE)
        body.pack(expand=True, fill="both")
        body.columnconfigure((0, 1), uniform="panes", weight=1)
        body.rowconfigure(0, weight=1)
        for col, bg in enumerate((WHITE, PAPER)):
            pane = tk.Frame(body, bg=bg, padx=self.px(24), pady=self.px(16))
            pane.grid(row=0, column=col, sticky="nsew", padx=(col, 0))
            top = tk.Frame(pane, bg=bg, height=self.px(35))
            top.pack(fill="x")
            top.pack_propagate(False)
            title = label(top, font=HEADING)
            title.pack(side="left")
            bottom = tk.Frame(pane, bg=bg)
            bottom.pack(side="bottom", fill="x")
            count = label(bottom, color=MUTED, font=("Segoe UI", 9))
            count.pack(side="left")
            area = tk.Frame(pane, bg=bg)
            area.pack(fill="both", expand=True, pady=self.px(18))
            text = tk.Text(area, font=PROSE, fg=INK, bg=bg, width=1, height=1,
                           wrap="word", relief="flat", highlightthickness=0, bd=0,
                           padx=0, pady=0, spacing2=self.px(6), spacing3=self.px(6),
                           insertbackground=INK, selectbackground="#cbdfee",
                           selectforeground=NAVY, undo=not col, maxundo=100)
            text.pack(fill="both", expand=True)
            scrolling(text)
            # Stop the Text class binding from appending a newline before inference.
            text.bind("<Control-Return>", self.run_shortcut)
            text.bind("<Tab>", move_focus)
            if col == 0:
                self.input, self.in_title, self.in_count = text, title, count
                self.input_view = button(top, "Show hex", self.toggle_input)
                self.input_view.pack(side="right")
                self.clear = button(bottom, "Clear", self.reset)
                self.clear.pack(side="right")
                self.hint = label(text, color=MUTED, justify="left", font=("Georgia", 12))
                self.hint.bind("<Button-1>", lambda _: self.input.focus_set())
                text.bind("<Configure>", lambda e: self.hint.configure(wraplength=e.width - 6))
                text.bind("<<Modified>>", self.changed)
                text.bind("<FocusIn>", self.update_hint)
                text.bind("<FocusOut>", self.update_hint)
            else:
                self.output, self.out_title, self.out_count = text, title, count
                self.output_view = button(top, "Show hex", self.toggle_output)
                self.copy_button = button(bottom, "Copy", self.copy)
                self.save_button = button(bottom, "Save JSON", self.save)
                self.save_button.pack(side="right")
                self.copy_button.pack(side="right", padx=(0, self.px(8)))
                text.tag_configure("scores", font=("Segoe UI Semibold", 13),
                                   tabs=(self.px(160),), spacing3=self.px(10))

    def set_mode(self, compare):
        if self.busy or compare == self.compare:
            return
        self.compare = compare
        for index, (tab, line) in enumerate(self.tabs):
            tab.configure(fg=WHITE if index == compare else "#afc2d4")
            line.configure(bg=GOLD if index == compare else NAVY)
        self.fields[not compare].pack_forget()
        self.fields[compare].pack(side="left")
        self.in_title.configure(text="Passage" if compare else "Prefix")
        self.out_title.configure(text="Prediction cost" if compare else "Continuation")
        self.controls_state()
        self.result = None
        self.refresh()
        self.render()
        self.status()

    def reset(self):
        self.input.delete("1.0", "end")
        self.input.focus_set()
        self.result = None
        self.render()
        self.status()

    def update_hint(self, _=None):
        if self.input.compare("1.0", "==", "end-1c"):
            hint = "Enter pairs of hexadecimal digits." if self.hex_input else (
                "Enter a passage to score its ending." if self.compare else
                "Start a passage, or leave this blank to let Puffin begin.")
            self.hint.configure(text=hint)
            self.hint.place(x=4, y=1)
        else:
            self.hint.place_forget()

    def changed(self, _):
        if not self.input.edit_modified():
            return
        self.input.edit_modified(False)
        if self.result:
            self.result = None
            self.render()
        error = self.refresh()
        if not self.busy and self.model:
            self.status(error, bool(error))

    def read(self):
        source = self.input.get("1.0", "end-1c")
        if self.hex_input:
            try:
                raw = bytes.fromhex(source)
            except ValueError:
                raise ValueError("Enter hex pairs such as 41 20 ff.") from None
        else:
            raw = source.encode("utf-8")
        if len(raw) > 4096:
            raise ValueError("Input exceeds 4,096 bytes. Shorten it to continue.")
        return raw

    def refresh(self):
        self.update_hint()
        try:
            data = self.read()
        except ValueError as error:
            self.in_count.configure(text="Invalid input", fg=ERROR)
            return str(error)
        if self.model:
            limit = self.model.context - int(not self.compare)
            n = len(self.model.codec.encode(data))
            self.in_count.configure(text=f"{n} / {limit} tokens    ·    {len(data)} bytes",
                                    fg=ERROR if n > limit else MUTED)
        return ""

    def toggle_input(self):
        try:
            raw = self.read()
            value = raw.decode("utf-8") if self.hex_input else raw.hex(" ")
        except UnicodeDecodeError:
            return self.status("These bytes cannot be displayed as UTF-8. Keep hex view.", True)
        except ValueError as error:
            return self.status(str(error), True)
        if self.hex_input and preview(raw) != value:
            return self.status("This input contains control characters. Keep hex view.", True)
        self.hex_input = not self.hex_input
        self.input_view.configure(text="Show text" if self.hex_input else "Show hex")
        self.input.configure(font=MONO if self.hex_input else PROSE)
        self.input.replace("1.0", "end-1c", value)
        self.input.edit_modified(False)
        self.input.edit_reset()
        self.refresh()
        self.status()

    def toggle_output(self):
        self.hex_output = not self.hex_output
        self.render()

    def render(self):
        result = self.result
        state = "normal" if result else "disabled"
        self.copy_button.configure(state=state)
        self.save_button.configure(state=state)
        self.output_view.pack_forget()
        self.output.configure(state="normal", font=PROSE, fg=INK)
        self.output.delete("1.0", "end")
        summary = ""
        if not result:
            self.output.configure(font=("Georgia", 12), fg=MUTED)
            text = ("Compare the same ending using the whole passage and a shorter history."
                    if self.compare else "Generated text will appear here, separate from your prefix.")
        elif self.compare:
            summary = f"{len(result['targets'])} targets    ·    {result['scored_bytes']} bytes"
            self.output.configure(font=UI)
            text = comparison(result)
        else:
            self.output_view.configure(text="Show text" if self.hex_output else "Show hex")
            self.output_view.pack(side="right")
            data = bytes.fromhex(result["hex"])
            self.output.configure(font=MONO if self.hex_output else PROSE)
            text = data.hex(" ") if self.hex_output else preview(data)
            summary = f"{len(result['ids'])} tokens    ·    {len(data)} bytes"
        self.output.insert("1.0", text)
        if result and self.compare:
            self.output.tag_add("scores", "1.0", "4.0")
        self.output.configure(state="disabled")
        self.out_count.configure(text=summary)

    def controls_state(self):
        state = "disabled" if self.busy or self.model is None else "normal"
        for widget in (self.input, self.input_view, self.budget, self.seed, self.history,
                       self.clear, self.tabs[0][0], self.tabs[1][0]):
            widget.configure(state=state)
        self.shortcut.configure(text=("Esc" if self.model else "") if self.busy else "Ctrl + Enter")
        title = "Compare" if self.compare else "Generate"
        if self.model is None:
            title = "Loading…" if self.busy else "Retry"
        elif self.busy:
            title = "Stop"
        self.action.configure(text=title, state="disabled" if self.busy and not self.model else "normal")

    def status(self, message="", error=False):
        if not message and self.model:
            if self.compare:
                message = "Prediction cost in bits per byte"
            elif self.result:
                message = f"{STOP[self.result['stop']]}    ·    Seed {self.result['seed']}"
            else:
                message = f"Local completion    ·    {self.model.context}-token window"
        # A long exception or seed should not push the editors off the screen.
        text = " ".join(message.splitlines())
        self.message.configure(text=text if len(text) <= 180 else text[:179] + "…",
                               fg=ERROR if error else MUTED)

    def request(self):
        raw = self.read()
        if self.compare:
            history = self.history.get().strip()
            if not history.isdecimal() or not 1 <= int(history) <= self.model.context - 2:
                raise ValueError(f"Enter a history from 1 to {self.model.context - 2} tokens.")
            return partial(puffin.compare_context, self.model, raw, int(history))
        try:
            seed = int(self.seed.get())
        except ValueError:
            raise ValueError("Enter a whole number for the seed.") from None
        tokens = self.budget.get().strip()
        if not tokens.isdecimal() or not 1 <= int(tokens) <= self.model.context:
            raise ValueError(f"Enter 1 to {self.model.context} new tokens.")
        return partial(puffin.completion, self.model, raw, seed=seed, max_tokens=int(tokens))

    def run_shortcut(self, _):
        if not self.busy:
            self.run()
        return "break"

    def run(self):
        if self.busy:
            self.cancel()
        else:
            self.launch()

    def launch(self):
        loading = self.model is None
        try:
            call = partial(puffin.load, device=self.device) if loading else self.request()
        except ValueError as error:
            return self.status(str(error), True)
        self.busy = True
        self.stop.clear()
        self.controls_state()
        self.status("Loading local model…" if loading else
                    "Scoring the passage…" if self.compare else "Generating…")
        Thread(target=worker, args=(self.messages, self.stop, call, loading)).start()
        self.timer = self.root.after(20, self.poll)

    def poll(self):
        try:
            while True:
                event, value = self.messages.get_nowait()
                if event != "progress":
                    break
                count, total = value
                self.progress.place(relheight=1, relwidth=count / total)
                if not self.stop.is_set():
                    self.status(f"{count} / {total} " + ("targets" if self.compare else "tokens"))
        except Empty:
            self.timer = self.root.after(20, self.poll)
            return

        self.timer = None
        self.busy = False
        self.progress.place_forget()
        if self.stop.is_set() or event == "stopped":
            self.status("Stopped. Previous result unchanged." if self.result else "Stopped.")
        elif event == "error":
            self.status(value, True)
        elif self.model is None:
            self.model = value
            self.refresh()
            self.status()
        else:
            self.result = value
            self.hex_output = False
            self.render()
            self.status()
        self.controls_state()

    def cancel(self):
        if self.busy and self.model:
            self.stop.set()
            self.action.configure(state="disabled")
            self.status("Stopping…")

    def copy(self):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.output.get("1.0", "end-1c"))
        except tk.TclError as error:
            return self.status(f"Could not copy output. {error}", True)
        self.status("Copied the displayed result.")

    def save(self):
        result = self.result
        if result is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save JSON including the input and result",
            initialfile="puffin-comparison.json" if self.compare else "puffin-completion.json",
            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            try:
                text = json.dumps(result, indent=2, allow_nan=False) + "\n"
                with open(path, "w", encoding="utf-8") as target:
                    target.write(text)
            except (OSError, ValueError) as error:
                return self.status(f"Could not save. {error}", True)
            self.status("Saved the input and result as JSON.")

    def close(self):
        self.stop.set()
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.root.destroy()
