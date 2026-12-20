"""Inspect two independent forward passes on the same bytes in a Tk toplevel."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import network_data
from .desktop import (BOLD, ERROR, GOLD, HEADING, INK, LINE, MUTED, NAVY, PAPER,
                      UI, WHITE, button, label, move_focus, preview, scrolling)

SAMPLE = b"The little bird flew over the"
SMALL = ("Segoe UI", 9)
CAPTION = ("Segoe UI Semibold", 9)
NUMBER = ("Consolas", 10)
TITLE = ("Segoe UI Semibold", 12)
SIDES = ("left", "right")
ACCENTS = ("#105c99", "#007369")
TINTS = ("#e8f2fd", "#e1f5f1")
NOTE = "NumPy CPU    ·    Block numbers do not imply matching roles. Attention alone cannot show cause."


def open_network(root, prompt=None):
    """Open a separate editable copy. An explicit b"" inspects just the start token."""
    return NetworkWindow(root, SAMPLE if prompt is None else prompt)


def shades(accent):
    """Use the same absolute square-root scale in both attention maps."""
    rgb = bytes.fromhex(accent[1:])
    return ["#%02x%02x%02x" % tuple(round(255 + (v - 255) * (.06 + .94 * math.sqrt(i / 1000)))
                                    for v in rgb) for i in range(1001)]


class NetworkWindow(tk.Toplevel):
    def __init__(self, root, raw):
        super().__init__(root, bg=WHITE)
        self.title("Puffin  /  Network map")
        self.scale = float(self.tk.call("tk", "scaling")) * 72 / 96
        self.minsize(self.px(760), self.px(475))
        self.geometry(f"{min(self.px(1240), self.winfo_screenwidth()-40)}x"
                      f"{min(self.px(800), self.winfo_screenheight()-96)}")
        self.names = network_data.choices()
        self.experiment = ThreadPoolExecutor(max_workers=1)
        self.timer = self.future = self.result = None
        self.blocks = [0, 0]
        self.head, self.key = 0, None
        self.header(raw)
        self.selectors()
        self.footer = tk.Frame(self, bg=PAPER, padx=self.px(16), pady=self.px(7))
        self.footer.pack(side="bottom", fill="x")
        self.distance = label(self.footer, font=BOLD)
        self.distance.pack(side="left")
        self.note = label(self.footer, color=MUTED, font=SMALL)
        self.note.pack(side="right")
        self.scroll = ttk.Scrollbar(self)
        self.canvas = tk.Canvas(self, bd=0, bg=WHITE, highlightthickness=0, takefocus=True,
                                yscrollcommand=self.scroll.set)
        self.scroll.configure(command=self.canvas.yview)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.lanes = [Lane(self, i) for i in range(2)]
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.leave())
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"))
        for key in ("Left", "Right", "Up", "Down", "Home", "End", "a", "b"):
            self.canvas.bind(f"<{key}>", self.navigate)
        self.bind("<Control-Return>", self.run)
        self.bind("<Escape>", lambda _: self.destroy())
        self.prompt.focus_set()
        self.request()

    def px(self, n):
        return round(n * self.scale)

    def header(self, raw):
        row = tk.Frame(self, bg=NAVY, padx=self.px(18), pady=self.px(9))
        row.pack(fill="x")
        label(row, "Network map", font=HEADING, color=WHITE).pack(side="left")
        label(row, "Shared prompt", font=BOLD, color="#c8d8e6").pack(
            side="left", padx=(self.px(24), self.px(10)))
        button(row, "Guide", self.guide, fg=GOLD, highlightcolor=GOLD).pack(side="right")
        self.weights = button(row, "Details", self.identity, fg=WHITE, highlightcolor=GOLD)
        self.weights.pack(side="right")
        self.toggle = button(row, "Show hex", self.toggle_hex, fg=WHITE, highlightcolor=GOLD)
        self.toggle.pack(side="right", padx=self.px(6))
        self.count = label(row, color="#c8d8e6", font=SMALL)
        self.count.pack(side="right", padx=(self.px(10), 0))
        field = tk.Frame(row, bg=WHITE, padx=self.px(9), pady=self.px(3))
        field.pack(fill="x", expand=True)
        self.prompt = tk.Text(field, height=2, width=1, wrap="word", bg=WHITE, fg=INK,
                              font=("Consolas", 11), undo=True, bd=0, highlightthickness=0)
        # A newly visible scrollbar must not resize the map below.
        field.configure(height=self.prompt.winfo_reqheight() + self.px(6))
        field.pack_propagate(False)
        self.prompt.pack(fill="x", expand=True)
        scrolling(self.prompt)
        self.prompt.bind("<Tab>", move_focus)
        self.prompt.bind("<Control-Return>", self.run)
        self.show_bytes(raw, preview(raw).encode() != raw)
        self.prompt.bind("<<Modified>>", self.edited)

    def show_bytes(self, raw, use_hex):
        self.hex_input = use_hex
        self.toggle.configure(text="Show text" if use_hex else "Show hex")
        self.prompt.replace("1.0", "end-1c", raw.hex(" ") if use_hex else raw.decode())
        self.prompt.edit_modified(False)
        self.prompt.edit_reset()

    def read(self):
        text = self.prompt.get("1.0", "end-1c")
        if not self.hex_input:
            return text.encode()
        try:
            return bytes.fromhex(text)
        except ValueError:
            raise ValueError("Enter hexadecimal byte pairs such as 41 20 ff.") from None

    def toggle_hex(self):
        try:
            raw = self.read()
        except ValueError as exc:
            return self.failed(str(exc))
        if self.hex_input and preview(raw).encode() != raw:
            return messagebox.showinfo("Puffin", "These bytes require hex view.", parent=self)
        self.show_bytes(raw, not self.hex_input)
        self.request()

    def selectors(self):
        row = tk.Frame(self, bg=PAPER, padx=self.px(16), pady=self.px(11))
        row.pack(fill="x")
        row.columnconfigure((0, 2), weight=1, uniform="models")
        self.select, self.stats = [], []
        for i, key in enumerate(("span", "mixed")):
            box = tk.Frame(row, bg=PAPER)
            box.grid(row=0, column=i * 2, sticky="ew")
            tk.Label(box, text="AB"[i], font=BOLD, fg=WHITE, width=3,
                     bg=ACCENTS[i]).pack(side="left")
            choice = ttk.Combobox(box, values=list(self.names.values()), font=BOLD,
                                  state="readonly", width=19, exportselection=False)
            if self.names:
                choice.current(list(self.names).index(key) if key in self.names else 0)
            choice.pack(side="left", padx=self.px(9))
            choice.bind("<<ComboboxSelected>>", lambda _, side=i: self.change(side))
            self.select.append(choice)
            stat = label(box, color=MUTED, font=SMALL)
            stat.pack(side="left")
            self.stats.append(stat)
        self.swap_button = button(row, "⇄  Swap", self.swap, pady=2)
        self.swap_button.grid(row=0, column=1, padx=self.px(12))

    def change(self, side):
        self.blocks[side] = 0
        self.request()

    def swap(self):
        a, b = self.select
        left = a.get()
        a.set(b.get())
        b.set(left)
        self.blocks.reverse()
        self.request()

    def edited(self, _):
        if self.prompt.edit_modified():
            self.prompt.edit_modified(False)
            self.key = None
            self.request(220)

    def request(self, delay=0):
        # Only the latest edit can publish a result. The worker never touches Tk.
        if self.timer:
            self.after_cancel(self.timer)
        if self.future:
            self.future.cancel()
        self.result = None
        self.weights.configure(state="disabled")
        self.count.configure(text="Updating…")
        for stat in self.stats:
            stat.configure(text="")
        self.distance.configure(text="Reading local checkpoints…", fg=MUTED)
        self.note.configure(text="")
        self.canvas.delete("all")
        self.timer = self.after(delay, self.run)

    def run(self, _=None):
        if self.timer:
            self.after_cancel(self.timer)
        if self.future:
            self.future.cancel()
        if not self.names:
            return self.failed("No checkpoints found.")
        try:
            prefix = self.read()
        except ValueError as exc:
            return self.failed(str(exc))
        ids = [list(self.names)[box.current()] for box in self.select]
        self.future = self.experiment.submit(network_data.compare, *ids, prefix)
        self.timer = self.after(16, self.poll)
        return "break"

    def poll(self):
        if not self.future.done():
            self.timer = self.after(16, self.poll)
            return
        self.timer = None
        try:
            self.result = self.future.result()
        except Exception as exc:
            return self.failed(str(exc) or type(exc).__name__)
        size = len(self.result["tokens"]) - 1
        if self.key is None or self.key > size:
            weights = self.result["left"]["blocks"][self.blocks[0]]["attention"][self.head]
            self.key = weights.index(max(weights))
        limit = min(self.result[k]["context"] for k in SIDES) - 1
        self.count.configure(text=f"{size} / {limit} tokens")
        self.weights.configure(state="normal")
        self.distance.configure(text=f"JS divergence   {self.result['js_bits']:.5f} bits", fg=INK)
        self.draw()

    def failed(self, message):
        self.result = None
        self.weights.configure(state="disabled")
        self.count.configure(text="")
        self.canvas.delete("all")
        self.distance.configure(text=" ".join(message.splitlines())[:90], fg=ERROR)
        self.note.configure(text="")

    def draw(self, _=None):
        if not self.result:
            return
        # Tk reports a one-pixel canvas until the top-level is mapped.
        w = max(self.px(735), self.canvas.winfo_width())
        h = self.canvas.winfo_height()
        minimum = self.px(476)
        if h < minimum:
            self.scroll.pack(side="right", fill="y", before=self.canvas)
        else:
            self.scroll.pack_forget()
        h = max(h, minimum)
        self.canvas.configure(scrollregion=(0, 0, w, h))
        self.canvas.delete("all")
        self.canvas.create_line(w / 2, 0, w / 2, h, fill=LINE)
        self.note.configure(text=NOTE)
        for i, lane in enumerate(self.lanes):
            data = self.result[SIDES[i]]
            depth = len(data["blocks"])
            self.stats[i].configure(text=f"{data['parameters']:,} parameters    ·    {depth} blocks"
                                    if w >= self.px(900) else f"{depth} blocks")
            lane.draw(w / (2 * self.scale), h / self.scale, data)
        self.inspect(self.head, self.key)

    def inspect(self, head, key):
        if self.result:
            self.canvas.delete("cursor")
            for lane in self.lanes:
                lane.cursor(head, key)

    def hit(self, event):
        x = event.x / self.scale
        y = self.canvas.canvasy(event.y) / self.scale
        lane = self.lanes[int(x >= self.lanes[0].width)]
        return lane, lane.target(x - lane.offset, y)

    def hover(self, event):
        if not self.result:
            return
        lane, target = self.hit(event)
        self.canvas.configure(cursor="hand2" if target else "")
        self.canvas.delete("match")
        y = self.canvas.canvasy(event.y) / (self.scale * lane.stretch)
        if 367 <= y < 472:
            item = self.result[SIDES[lane.side]]["top"][int((y-367) // 21)]
            a, b = (item["other_p"], item["p"]) if lane.side else (item["p"], item["other_p"])
            self.note.configure(text=f"Token {item['id']}    {item['token']}      A   {a:.3%}      "
                                f"B   {b:.3%}      A − B   {100*(a-b):+.3f} pp")
            for side in self.lanes:
                side.highlight(item["id"])
        else:
            self.note.configure(text=NOTE)
        self.inspect(*(target if isinstance(target, tuple) else (self.head, self.key)))

    def leave(self):
        if self.result:
            self.canvas.delete("match")
            self.note.configure(text=NOTE)
            self.inspect(self.head, self.key)

    def pick(self, event):
        if not self.result:
            return
        self.canvas.focus_set()
        lane, target = self.hit(event)
        if isinstance(target, tuple):
            self.head, self.key = target
            self.inspect(*target)
        elif target:
            self.blocks[lane.side] = target - 1
            self.draw()

    def navigate(self, event):
        if not self.result:
            return
        key = event.keysym
        if key in ("a", "b"):
            side = "ab".index(key)
            depth = len(self.result[SIDES[side]]["blocks"])
            self.blocks[side] = (self.blocks[side] + 1) % depth
            self.draw()
            return "break"
        end = len(self.result["tokens"]) - 1
        self.key = {"Home": 0, "End": end, "Left": max(0, self.key-1),
                    "Right": min(end, self.key+1)}.get(key, self.key)
        self.head = (self.head + (key == "Down") - (key == "Up")) % 4
        self.inspect(self.head, self.key)
        return "break"

    def save_measurements(self, popup, snapshot):
        name = filedialog.asksaveasfilename(
            parent=popup, title="Save network comparison", defaultextension=".json",
            initialfile=f"puffin-{snapshot['left']['id']}-{snapshot['right']['id']}.json",
            filetypes=[("JSON", "*.json")])
        if not name:
            return
        try:
            Path(name).write_text(json.dumps(snapshot, allow_nan=False, indent=2) + "\n",
                                  encoding="utf-8", newline="\n")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save comparison", str(exc), parent=popup)

    def identity(self):
        snapshot = self.result
        if snapshot is None:
            return
        popup = tk.Toplevel(self, bg=WHITE, padx=self.px(20), pady=self.px(16))
        popup.title("Puffin  /  Checkpoint weights")
        popup.transient(self)
        label(popup, "Weight file SHA-256", font=TITLE).pack(anchor="w")
        for i, key in enumerate(SIDES):
            model = snapshot[key]
            label(popup, f"{'AB'[i]}    {model['name']}    ·    {model['parameters']:,} parameters",
                  color=ACCENTS[i], font=BOLD).pack(anchor="w", pady=(self.px(15), self.px(4)))
            digest = tk.Entry(popup, width=66, relief="flat", font=("Consolas", 11),
                              fg=INK, readonlybackground=PAPER)
            digest.insert(0, model["sha256"])
            digest.configure(state="readonly")
            digest.pack()
        cards = [network_data.scorecard(snapshot[key]) for key in SIDES]
        if any(cards):
            label(popup, "Recorded tests   ·   768 name choices   /   512 text windows",
                  color=MUTED, font=BOLD).pack(anchor="w", pady=(self.px(14), self.px(6)))
            table = tk.Frame(popup, bg=PAPER, padx=self.px(8), pady=self.px(6))
            table.pack(fill="x")
            table.columnconfigure(0, weight=1)
            for i, name in enumerate(("Measure", "A", "B")):
                label(table, name, font=BOLD, color=INK if i == 0 else ACCENTS[i-1]).grid(
                    row=0, column=i, sticky="w" if i == 0 else "e", padx=self.px(10))
            measures = [("Name loss  ↓  bits", "bits", ".3f"),
                        ("Two choices  ↑", "forced", ".1%"),
                        ("Balanced, 384 cases  ↑", "balanced", ".1%"),
                        ("All tokens, top 1  ↑", "first", ".1%"),
                        ("Text cost  ↓  bits per byte", "plain_bpb", ".3f")]
            for j, (title, name, fmt) in enumerate(measures, 1):
                label(table, title, font=SMALL).grid(row=j, column=0, sticky="w", padx=self.px(10))
                for i, row in enumerate(cards):
                    value = format(row[name], fmt) if row else "—"
                    label(table, value, font=NUMBER, color=ACCENTS[i]).grid(
                        row=j, column=i+1, sticky="e", padx=self.px(10))
        label(popup, "The saved comparison includes the exact prompt and both forward passes.",
              color=MUTED, font=SMALL).pack(anchor="w", pady=(self.px(13), 0))
        controls = tk.Frame(popup, bg=WHITE)
        controls.pack(fill="x", pady=(self.px(8), 0))
        button(controls, "Save comparison…",
               lambda: self.save_measurements(popup, snapshot)).pack(side="left")
        button(controls, "Close", popup.destroy).pack(side="right")
        popup.bind("<Escape>", lambda _: popup.destroy())
        popup.focus_set()
        return popup

    def guide(self):
        messagebox.showinfo("Reading the network map",
            "Each side runs independently on the same bytes using NumPy CPU. Edit the prompt "
            "to update both. A blank prompt uses only the start token. ␣ marks a space.\n\n"
            "Select a block on each path. Token and position embeddings add together. Each "
            "block adds a four-head attention update and then an MLP update. Normalization "
            "precedes the output projection, which reuses the token embedding weights. "
            "RMS means root mean square. Weight RMS covers the block. All activations are "
            "at the final position.\n\n"
            "Hover or click a cell to compare one source position. Arrow keys move the "
            "selection. A and B cycle through blocks. Darker cells mean more attention on "
            "a common square-root scale. For long prompts, Σ shows total attention per group "
            "of adjacent tokens. The cursor always reads a single token. "

            "Equal block or head numbers do not imply equal roles across models. Attention "
            "does not identify what caused a prediction.\n\n"
            "The top five use softmax over all logits before sampling. Hover a row to match "
            "it across panels. Bars scale to the largest probability. Differences use the "
            "same token in both models, in percentage points. Jensen–Shannon divergence "
            "compares the full distributions, from zero for identical to one bit for disjoint.",
            parent=self)

    def destroy(self):
        if self.timer:
            self.after_cancel(self.timer)
        self.experiment.shutdown(wait=False, cancel_futures=True)
        super().destroy()


class Lane:
    """One side of the map. Coordinates are in 96-dpi units before scaling."""

    def __init__(self, window, side):
        self.app, self.side = window, side
        self.canvas = window.canvas
        self.accent, self.tint = ACCENTS[side], TINTS[side]
        self.palette = shades(self.accent)

    def x(self, n):
        return self.app.px(self.offset + n)

    def y(self, n):
        return self.app.px(n * self.stretch)

    def text(self, x, y, value, face=UI, color=INK, anchor="w", limit=None, tag=""):
        if limit is not None:
            available = self.app.px(limit)
            def measure(s):
                return self.canvas.tk.call("font", "measure", face, s)
            if measure(value) > available:
                while value and measure(value + "…") > available:
                    value = value[:-1]
                value += "…"
        self.canvas.create_text(self.x(x), self.y(y), text=value, font=face,
                                anchor=anchor, fill=color, tags=tag)

    def rect(self, x, y, r, b, fill, outline="", **options):
        self.canvas.create_rectangle(self.x(x), self.y(y), self.x(r), self.y(b),
                                     fill=fill, outline=outline, **options)

    def line(self, x, y, r, b, fill=LINE, **options):
        self.canvas.create_line(self.x(x), self.y(y), self.x(r), self.y(b), fill=fill, **options)

    def draw(self, width, height, data):
        self.width, self.offset = width, width * self.side
        self.stretch = height / 476
        self.compact = width < 480
        self.left = 14 if self.compact else 21
        self.right = width - self.left
        self.tokens = self.app.result["tokens"]
        self.block = data["blocks"][self.app.blocks[self.side]]
        self.flow(data)
        self.attention()
        self.outputs(data)

    def flow(self, data):
        l, r = self.left, self.right
        self.text(l, 18, "Forward path", TITLE)
        self.text(r, 18, f"Width {data['width']}    ·    Select a block", SMALL, MUTED, "e")
        gap = 11 if self.compact else 16
        self.boxes = []
        depth = len(data["blocks"])
        step = (r - l + gap) / 6
        box = step - gap
        for i in range(depth + 2):
            a = l + i * step * 5 / (depth + 1)
            b = a + box
            mid = (a + b) / 2
            if i:
                self.line(prev, 72, a - 2, 72, "#7b93aa", arrow="last", arrowshape=(5, 6, 3))
            prev = b
            if i in (0, depth + 1):
                self.rect(a, 37, b, 107, PAPER, LINE)
                words = (("Token", "+ pos.", f"{data['embedding_rms']:.3f}") if not i
                         else ("Norm", "Tied", f"{data['vocab']:,}"))
                for j, word in enumerate(words):
                    self.text(mid, 51 + 21*j, word, (CAPTION, SMALL, NUMBER)[j],
                              INK if not j else MUTED, "center")
                continue
            self.boxes.append((a, b))
            selected = i == self.block["index"]
            color, bg = (WHITE, self.accent) if selected else (self.accent, self.tint)
            self.rect(a, 37, b, 107, bg)
            self.text(mid, 50, f"B{i}" if self.compact else f"Block {i}", CAPTION,
                      color, "center")
            # A four-way fan shows the parallel heads, not individual weights.
            span = min(15, box / 2 - 7)
            for j in range(4):
                yy = 61 + 7*j
                self.line(mid-span, 71.5, mid, yy, color)
                self.line(mid, yy, mid+span, 71.5, color)
                radius = self.app.px(2.5)
                x, y = self.x(mid), self.y(yy)
                self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline="")
            value = data["blocks"][i-1]["output_rms"]
            self.text(mid, 95, f"{value:.3f}", NUMBER, color, "center")
        self.text(l, 126, f"Block {self.block['index']}   /   RMS", BOLD, self.accent)
        self.text(r, 126, "Last token activations", SMALL, MUTED, "e")
        self.rect(l, 141, r, 187, PAPER)
        for i, (name, key) in enumerate((("Weights", "weight"), ("Input", "input"),
                                         ("Attention", "attention"), ("MLP", "mlp"),
                                         ("Output", "output"))):
            x = l + (i+.5) * (r-l) / 5
            self.text(x, 153, name, SMALL, MUTED, "center")
            self.text(x, 173, f"{self.block[key+'_rms']:.4f}", NUMBER, INK, "center")

    def attention(self):
        self.start = self.left + 32
        width = self.right - self.start
        self.bin_size = max(1, math.ceil(len(self.tokens) * 2 / width))
        self.step = width / len(self.tokens)
        heading = "Attention" if self.bin_size == 1 else f"Σ / {self.bin_size} tokens"
        self.text(self.left, 207, heading, TITLE)
        for h, weights in enumerate(self.block["attention"]):
            self.text(self.left, 234 + 20*h, f"H{h+1}", CAPTION, MUTED)
            for k in range(0, len(weights), self.bin_size):
                end = min(len(weights), k + self.bin_size)
                mass = sum(weights[k:end])
                shade = self.palette[min(1000, round(1000 * mass))]
                a = self.start + k * self.step
                b = self.start + end * self.step
                self.rect(a, 225+20*h, b-int(self.step >= 6), 243+20*h, shade)
        if self.step >= 27:
            for k, token in enumerate(self.tokens):
                self.text(self.start+(k+.5)*self.step, 317, token, SMALL, MUTED, "center",
                          self.step - 3)
        else:
            stride = math.ceil(36 / self.step)
            for i in range(0, len(self.tokens), stride):
                self.text(self.start+(i+.5)*self.step, 317, str(i), SMALL, MUTED, "center")
        self.line(self.left, 334, self.right, 334)

    def cursor(self, h, k):
        x, y = self.start + k*self.step, 225 + h*20
        self.rect(x, y, x+max(2,self.step), y+18, "", NAVY, width=self.app.px(2), tags="cursor")
        if self.step > 8:
            self.rect(x+1, y+1, x+self.step-1, y+17, "", GOLD, tags="cursor")
        p = self.block["attention"][h][k]
        self.text(self.right-118, 207, f"H{h+1}    {self.tokens[-1]}  →  {self.tokens[k]}",
                  BOLD, self.accent, "e", self.right-self.left-212, "cursor")
        self.text(self.right, 207, f"#{k}    {100*p:.2f}%", BOLD, self.accent, "e", tag="cursor")

    def target(self, x, y):
        y /= self.stretch
        if 37 <= y <= 107:
            for i, (a, b) in enumerate(self.boxes):
                if a <= x <= b:
                    return i + 1
        if self.start <= x < self.right and 224 <= y < 304:
            return int((y - 224) // 20), min(len(self.tokens)-1, int((x - self.start) / self.step))
        return None

    def outputs(self, data):
        l, r = self.left, self.right
        other = "BA"[self.side]
        self.text(l, 353, "Next token", TITLE)
        self.text(r-94, 353, "Probability", SMALL, MUTED, "e")
        self.text(r, 353, f"Δ vs {other} (pp)", SMALL, MUTED, "e")
        a, b = l + (r-l)*.28, r-164
        peak = max(self.app.result[k]["top"][0]["p"] for k in SIDES)
        for i, item in enumerate(data["top"]):
            y = 377 + i*21
            self.text(l, y, item["token"], BOLD if i == 0 else UI, INK, "w", a-l-4)
            self.rect(a, y-3, b, y+3, "#e8edf3")
            self.rect(a, y-3, a+(b-a)*item["p"]/peak, y+3, self.accent)
            self.text(r-94, y, f"{item['p']:.2%}", NUMBER, INK, "e")
            delta = 100 * (item["p"] - item["other_p"])
            self.text(r, y, f"{delta:+.2f}", NUMBER, self.accent, "e")

    def highlight(self, token_id):
        for i, item in enumerate(self.app.result[SIDES[self.side]]["top"]):
            if item["id"] == token_id:
                y = 377 + i*21
                self.rect(self.left-6, y-10, self.right+5, y+10, self.tint, tags="match")
                self.canvas.tag_lower("match")
