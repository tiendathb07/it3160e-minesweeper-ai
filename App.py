"""Minesweeper: play, train the CNN, and watch the AI solvers in one window.

Run:  python app.py
Optional images: assets/mine.png, assets/flag.png (square, transparent background).
"""
import csv
import os
import random
import re
import shutil
import time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import queue
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "training_results"
sys.path[:0] = [str(ROOT), str(ROOT / "ui"), str(ROOT / "ai")]

from env.minesweeper import FLAGGED, HAS_MINE, MODES, UNOPENED, MinesweeperGame, get_neighbors
from ui_common import Board, Replay, make_ai, record_game, scroll_area, weight_files

# torch is imported only when needed, so playing and CSP work without it.
GRAY, LIGHT, DARK, BLUE = "#C0C0C0", "#FFFFFF", "#808080", "#000080"
NUMBERS = {1: "#0000FF", 2: "#008000", 3: "#FF0000", 4: "#000080",
           5: "#800000", 6: "#008080", 7: "#000000", 8: "#808080"}
FONT = ("Tahoma", 10)
BOLD = ("Tahoma", 10, "bold")
def button(parent, text, command, width=26, **kw):
    return tk.Button(parent, text=text, command=command, width=width, font=BOLD, bg=GRAY,
                     activebackground="#D4D0C8", relief="raised", bd=3, pady=3, **kw)


def label(parent, text, font=FONT, **kw):
    return tk.Label(parent, text=text, font=font, bg=GRAY, **kw)


def section(parent, title):
    box = tk.LabelFrame(parent, text=f" {title} ", font=BOLD, bg=GRAY, bd=2,
                        relief="groove", padx=10, pady=6)
    box.pack(fill="x", pady=(8, 0))
    return box


def seed_bar(parent, on_new):
    """One row to replay the typed seed or start a random game."""
    row, var = tk.Frame(parent, bg=GRAY), tk.StringVar()
    row.pack(pady=2)
    label(row, "Seed:").pack(side="left")
    entry = tk.Entry(row, textvariable=var, width=11, font=FONT)
    entry.pack(side="left", padx=6)

    def load():
        if var.get().strip().isdigit():
            on_new(int(var.get()))

    entry.bind("<Return>", lambda _e: load())
    button(row, "Play seed", load, width=10).pack(side="left", padx=2)
    button(row, "Random game", on_new, width=13).pack(side="left", padx=2)
    return var


class App:
    def __init__(self, root):
        self.root = root
        root.title("Minesweeper")
        root.configure(bg=GRAY)
        root.resizable(True, True)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.bind("<Escape>", lambda _e: self.back and self.back())
        root.bind("<F1>", lambda _e: self.help())
        root.bind("<F2>", lambda _e: self.new_game and self.new_game())
        self.viewer = None
        self.job = self.body = None
        self.build_menu()
        self.content = scroll_area(root)
        self.main_menu()

    def build_menu(self):
        bar = tk.Menu(self.root)
        game = tk.Menu(bar, tearoff=False)
        game.add_command(label="New (F2)", command=lambda: self.new_game and self.new_game())
        game.add_command(label="Main menu", command=self.main_menu)
        game.add_separator()
        game.add_command(label="Quit", command=self.quit)
        bar.add_cascade(label="Game", menu=game)
        bar.add_command(label="Help", command=self.help)
        self.root.config(menu=bar)

    # ---------- screens ----------
    def screen(self, title, back=None):
        """Replace the window contents. Returns None if the person stays put."""
        if self.training():
            if not messagebox.askyesno("Stop training?", "Stop training? The best saved weights are kept."):
                return None
            self.viewer.stop.set()
        if self.job:
            self.root.after_cancel(self.job)
        if self.body:
            self.body.destroy()
        self.job, self.back, self.new_game = None, back, None
        self.body = tk.Frame(self.content, bg=GRAY, padx=16, pady=8)
        self.body.pack()
        head = tk.Frame(self.body, bg=BLUE, padx=4, pady=3)
        head.pack(fill="x", pady=(0, 8))
        if back:  # packed first with side="bottom", so it stays below everything else
            button(self.body, "Back", back, width=12).pack(side="bottom", pady=(12, 0))
        tk.Label(head, text=title, font=("Tahoma", 14, "bold"), bg=BLUE,
                 fg="white").pack(side="left", padx=4)
        self.root.geometry("")
        self.content.master.yview_moveto(0)
        return self.body

    def choices(self, title, options, back):
        body = self.screen(title, back)
        if body:
            for text, command in options:
                button(body, text, command).pack(pady=3)

    def main_menu(self):
        self.choices("Minesweeper", [
            ("Play game", self.play_menu), ("AI Autoplay", self.watch),
            ("Train CNN", self.train_menu), ("Training results", self.results),
            ("Help", self.help), ("Quit", self.quit)], None)

    def play_menu(self):
        options = [(f"{n}  ({r}x{c}, {m} mines)", lambda md=(r, c, m): self.play(md))
                   for n, (r, c, m) in MODES.items()]
        self.choices("Play game: Choose board", options + [("Custom...", self.custom_menu)], self.main_menu)

    def custom_menu(self):
        body = self.screen("Play game: Custom board", self.play_menu)
        if not body:
            return
        fields = []
        for text, default in (("Rows (5-24)", 12), ("Columns (8-40)", 12), ("Mines", 20)):
            row = tk.Frame(body, bg=GRAY)
            row.pack(fill="x", pady=2)
            label(row, text).pack(side="left")
            entry = tk.Entry(row, width=6, font=FONT)
            entry.insert(0, default)
            entry.pack(side="right")
            fields.append(entry)

        def start():
            try:
                r, c, m = (int(e.get()) for e in fields)
                if not (5 <= r <= 24 and 8 <= c <= 40 and 1 <= m <= r * c - 9):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Custom board", "Use 5-24 rows, 8-40 columns, "
                                     "and 1 to (rows x columns - 9) mines.")
                return
            self.play((r, c, m))

        button(body, "Play", start).pack(pady=(10, 0))

    def play(self, mode):
        board_name = next((n for n, md in MODES.items() if md == mode), "Custom")
        body = self.screen(f"Play game: {board_name}", self.play_menu)
        if not body:
            return
        state = {}

        def new(seed=None):
            seed = random.randrange(10**6) if seed is None else seed
            seed_var.set(str(seed))
            if self.job:
                self.root.after_cancel(self.job)
                self.job = None
            state.update(game=MinesweeperGame(mode, seed=seed), boom=None, seconds=0)
            board.draw(state["game"])

        def redraw():
            board.draw(state["game"], boom=state["boom"], seconds=state["seconds"])

        def tick():
            if state["game"].done:
                self.job = None
                return
            state["seconds"] += 1
            board.clock.config(text=f"{min(state['seconds'], 999):03d}")
            self.job = self.root.after(1000, tick)

        def click(cell, kind):
            game = state["game"]
            if game.done:
                return
            value = game.visible[cell]
            if kind == "flag":
                game.toggle_flag(cell)
            else:
                targets = [cell]
                if 1 <= value <= 8:  # classic chord on a satisfied number
                    near = get_neighbors(cell, game.rows, game.cols)
                    if sum(game.visible[n] == FLAGGED for n in near) == value:
                        targets = near
                for t in targets:
                    if game.visible[t] == UNOPENED:
                        game.step(t)
                        if game.done:
                            state["boom"] = None if game.won else t
                            break
                if not game.first_click and self.job is None and not game.done:
                    self.job = self.root.after(1000, tick)
            redraw()

        board = Board(body, mode, new, click)
        board.pack()
        label(body, "Left click: open.  Right click: flag.").pack(pady=(6, 0))
        seed_var = seed_bar(body, new)
        new()
        self.new_game = new

    # ---------- AI ----------
    def watch(self):
        body = self.screen("AI Autoplay", self.main_menu)
        if not body:
            return
        row = tk.Frame(body, bg=GRAY)
        row.pack()
        files, state = {}, {"replay": None}

        def combo(parent, text, values, width):
            label(parent, text).pack(side="left", padx=(8, 3))
            box = ttk.Combobox(parent, values=values, state="readonly", width=width)
            box.pack(side="left")
            if values:
                box.current(0)
            return box

        ai_box = combo(row, "AI:", ["CSP", "CNN", "Hybrid"], 8)
        board_box = combo(row, "Board:", list(MODES), 13)
        second = tk.Frame(body, bg=GRAY)
        second.pack(pady=4)
        weight_box = combo(second, "Weights:", [], 42)
        holder = tk.Frame(body, bg=GRAY)
        holder.pack()

        def selection():
            return ai_box.get(), MODES[board_box.get()], files.get(weight_box.get())

        def new(seed=None):
            kind, mode, weights = selection()
            seed = random.randrange(10**6) if seed is None else seed
            seed_var.set(str(seed))
            random.seed(seed)
            try:
                choose, flags, safes, _, probs_of = make_ai(kind, mode, weights)
                record = record_game(mode, seed, choose, flags, safes, probs_of)
            except FileNotFoundError:
                state["replay"].load(None)
                if messagebox.askyesno("Train first", f"{kind} has no trained weights for this "
                                       "board.\nOpen the training screen?"):
                    self.train_menu()
                return
            except Exception as exc:
                traceback.print_exc()
                messagebox.showerror(kind, f"Could not run the AI:\n{exc}")
                return
            state["replay"].load(record)

        def changed(_event=None):
            kind, mode, _ = selection()
            if kind == "CSP":
                second.pack_forget()  # CSP has no weights
            else:
                second.pack(before=holder, pady=4)
            files.clear()
            if kind != "CSP":
                files.update({p.relative_to(RESULTS).as_posix(): p for p in weight_files(mode, kind)})
            weight_box.config(values=list(files), state="readonly" if kind != "CSP" else "disabled")
            weight_box.set(next(iter(files), "not needed" if kind == "CSP" else "none"))
            if state["replay"]:
                state["replay"].destroy()
            state["replay"] = Replay(holder, mode, new)
            state["replay"].pack()
            new()

        for box in (ai_box, board_box):
            box.bind("<<ComboboxSelected>>", changed)
        weight_box.bind("<<ComboboxSelected>>", lambda _e: new())
        seed_var = seed_bar(section(body, "Game"), new)
        self.new_game = new
        testing = section(body, "Win rate test")
        about = label(testing, "")
        about.pack()

        def describe(*_):
            about.config(text=f"Test 500 games from seed {seed_var.get()}")

        seed_var.trace_add("write", describe)
        describe()
        result = tk.StringVar()

        def evaluate():
            if not seed_var.get().strip().isdigit() or str(test_btn["state"]) == "disabled":
                return
            start, out, wins = int(seed_var.get()), queue.Queue(), 0
            kind, mode, weights = selection()
            try:
                choose, _, _, reset, _ = make_ai(kind, mode, weights)
            except Exception as exc:
                result.set(f"Cannot test: {exc}")
                return
            test_btn.config(state="disabled")

            def work():
                nonlocal wins
                try:
                    for i in range(500):
                        if not test_btn.alive:
                            return
                        reset()
                        random.seed(start + i)
                        game = MinesweeperGame(mode, seed=start + i)
                        game.step((mode[0] // 2, mode[1] // 2))
                        while not game.done:
                            move = choose(game.visible)
                            if move is None:
                                break
                            game.step(move[0])
                        wins += game.won
                        out.put(f"{i + 1}/500 games, win rate {100 * wins / (i + 1):.1f}% (seeds from {start})")
                except Exception as exc:
                    traceback.print_exc()
                    out.put(f"Test failed: {exc}")

            thread = threading.Thread(target=work, daemon=True)
            thread.start()

            def poll():
                if not test_btn.winfo_exists():
                    test_btn.alive = False
                    return
                done = not thread.is_alive()
                while not out.empty():
                    result.set(out.get())
                if done:
                    test_btn.config(state="normal")
                else:
                    test_btn.after(200, poll)

            poll()

        test_btn = button(testing, "Test win rate", evaluate, width=16)
        test_btn.alive = True
        test_btn.bind("<Destroy>", lambda _e: setattr(test_btn, "alive", False))
        test_btn.pack(pady=4)
        shown = tk.Label(testing, textvariable=result, font=BOLD, bg=GRAY)
        result.trace_add("write", lambda *_: shown.winfo_exists() and shown.pack())
        changed()

    # ---------- training ----------
    def training(self):
        v = self.viewer
        return bool(v and v.thread and v.thread.is_alive() and not v.stop.is_set())

    def train_menu(self):
        self.choices("Train CNN: Choose board", [(n, lambda n=n: self.train_screen(n))
                                               for n in MODES], self.main_menu)

    def train_screen(self, name):
        if self.viewer and self.viewer.thread and self.viewer.thread.is_alive() and self.viewer.stop.is_set():
            messagebox.showinfo("Training", "The last run is still stopping. Try again shortly.")
            return
        try:
            from cnn_visualizer import CNNTrainingVisualizer
        except ImportError as exc:
            messagebox.showerror("Training", f"Could not load the trainer:\n{exc}")
            return
        body = self.screen(f"Train CNN: {name}", self.train_menu)
        if not body:
            return
        row = tk.Frame(body, bg=GRAY)
        row.pack()
        fields = {}

        def add_field(parent, text, default):
            label(parent, text).pack(side="left", padx=(6, 2))
            fields[text] = tk.Entry(parent, width=7, font=FONT)
            fields[text].insert(0, default)
            fields[text].pack(side="left")

        add_field(row, "Updates", 300)
        add_field(row, "Evaluate every", 10)
        advanced = tk.Frame(body, bg=GRAY)
        for text, default in (("Eval seed", 10000), ("Test seed", 20000), ("Replay seed", 101)):
            add_field(advanced, text, default)
        show_advanced = tk.BooleanVar(value=False)

        def toggle_advanced():
            if show_advanced.get():
                advanced.pack(after=row, pady=(4, 0))
            else:
                advanced.pack_forget()

        tk.Checkbutton(row, text="Advanced settings", variable=show_advanced, command=toggle_advanced,
                       bg=GRAY, activebackground=GRAY, font=FONT).pack(side="left", padx=8)
        buttons = tk.Frame(body, bg=GRAY)
        buttons.pack(pady=4)
        source_row = tk.Frame(body, bg=GRAY)
        label(source_row, "Weights:").pack(side="left", padx=4)
        r, c, m = MODES[name]
        tag = f"{r}x{c}_{m}"
        keep = tk.BooleanVar(value=False)

        def refresh():
            files = [p for p in RESULTS.rglob("*.pt") if re.search(rf"_{tag}(_previous)?\.pt$", p.name)]
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)  # newest first
            names = [p.relative_to(RESULTS).as_posix() for p in files]
            source.config(values=names)
            if source.get() not in names:
                source.set(names[0] if names else "")

        source = ttk.Combobox(source_row, state="readonly", width=44, postcommand=refresh)
        source.pack(side="left")
        refresh()

        def toggle_source():
            if keep.get():
                source_row.pack(after=buttons, pady=(0, 4))
            else:
                source_row.pack_forget()

        from cnn_ai import latest_weights
        latest_label = label(body, "", BOLD)
        latest_label.pack()

        def show_latest():  # repeats, because training creates and updates files
            if latest_label.winfo_exists():
                path = latest_weights(MODES[name])
                shown = path.relative_to(RESULTS).as_posix() if path else "none"
                latest_label.config(text=f"Latest weights: {shown}")
                latest_label.after(1000, show_latest)

        show_latest()
        holder = tk.Frame(body, bg=GRAY)
        holder.pack()
        viewer = self.viewer = CNNTrainingVisualizer(holder, MODES[name], autostart=False)

        def start():
            if viewer.thread and viewer.thread.is_alive():
                return
            try:
                n = {k: int(e.get()) for k, e in fields.items()}
                if n["Updates"] < 1 or n["Evaluate every"] < 1 or min(n.values()) < 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Training", "Use whole numbers. Updates and Evaluate every start at 1.")
                return
            viewer.updates, viewer.snapshot_every = n["Updates"], n["Evaluate every"]
            if keep.get():
                if not source.get():
                    messagebox.showinfo("Training", "No saved weights for this board. Untick to start a new model.")
                    return
                target = RESULTS / source.get()
            else:
                target = self.ask_weights_path(MODES[name], "New model")
                if not target:
                    return
                source.set(target.relative_to(RESULTS).as_posix())
            viewer.weights_path = target
            original = target == RESULTS / f"minesweeper_cnn_{tag}.pt"
            viewer.log_path = RESULTS / f"training_log_{tag}.csv" if original else target.with_suffix(".csv")
            viewer.resume = keep.get()
            viewer.eval_seeds = {"val_seed": n["Eval seed"], "test_seed": n["Test seed"]}
            viewer.example_seeds = tuple(range(n["Replay seed"], n["Replay seed"] + 5))
            viewer.start()

        for text, command in (("Start", start), ("Stop", lambda: viewer.stop.set())):
            button(buttons, text, command, width=11).pack(side="left", padx=3)
        tk.Checkbutton(buttons, text="Continue from saved weights", variable=keep,
                       command=toggle_source, bg=GRAY, activebackground=GRAY,
                       font=FONT).pack(side="left", padx=4)

    def ask_weights_path(self, mode, title):
        """Ask for a name and return an unused file in training_results/saved, or None."""
        tag, stamp = "{}x{}_{}".format(*mode), time.strftime("%Y%m%d_%H%M")
        mode_name = next((n for n, md in MODES.items() if md == mode), None)
        default = f"{mode_name}_{stamp}" if mode_name else f"Custom_{stamp}_{tag}"
        while True:
            name = simpledialog.askstring(title, "Name for the weights file:", initialvalue=default)
            if not name:
                return None
            clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name).removesuffix(f"_{tag}")
            target = RESULTS / "saved" / f"{clean}_{tag}.pt"  # the tag identifies the board
            if not target.exists() and not target.with_suffix(".csv").exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                return target
            messagebox.showinfo(title, f"{target.name} already exists. Choose another name.")

    # ---------- results ----------
    def results(self):
        body = self.screen("Training results", self.main_menu)
        if not body:
            return
        logs = {p.relative_to(RESULTS).as_posix(): p for p in sorted(RESULTS.rglob("*.csv"))}
        rows, view = [], tk.StringVar(value="graph")

        top = tk.Frame(body, bg=GRAY)
        top.pack(fill="x")
        label(top, "Log:").pack(side="left")
        picker = ttk.Combobox(top, values=list(logs), state="readonly", width=34)
        picker.pack(side="left", padx=6)
        content = tk.Frame(body, bg=GRAY, bd=2, relief="sunken")

        def show():
            for child in content.winfo_children():
                child.destroy()
            if not rows:
                label(content, "No data. Train CNN or open a CSV file.", width=70, height=18).pack()
            elif view.get() == "table":
                self.table(content, rows)
            else:
                self.graph(content, rows)

        def load(path):
            try:
                with open(path, newline="") as f:
                    data = list(csv.DictReader(f))
                parsed = [{k: float(v) if v else None for k, v in row.items()} for row in data]
                if parsed and not {"update", "loss", "val_win_rate", "best_val_win_rate"} <= parsed[0].keys():
                    raise ValueError("this is not a training log")
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                messagebox.showerror("Open log", f"Could not read {Path(path).name}:\n{exc}")
                return
            rows[:] = parsed
            picker.set(Path(path).name)
            show()

        def browse():
            path = filedialog.askopenfilename(initialdir=RESULTS if RESULTS.exists() else ROOT,
                                              filetypes=[("CSV files", "*.csv")])
            if path:
                load(path)

        picker.bind("<<ComboboxSelected>>", lambda _e: load(logs[picker.get()]))
        button(top, "Open CSV...", browse, width=11).pack(side="left")
        for text in ("Graph", "Table"):
            tk.Radiobutton(top, text=text, value=text.lower(), variable=view, command=show,
                           bg=GRAY, activebackground=GRAY, font=FONT).pack(side="left", padx=4)
        content.pack(pady=8)

        if logs:
            load(next(iter(logs.values())))
        else:
            show()

    def table(self, parent, rows):
        columns = list(rows[0])
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=17)
        for col in columns:
            tree.heading(col, text=col.replace("val_", "").replace("_", " "))
            tree.column(col, width=130, anchor="e")
        for row in rows:
            tree.insert("", "end", values=["" if row[c] is None else f"{row[c]:g}" for c in columns])
        scroll = ttk.Scrollbar(parent, command=tree.yview)
        tree.config(yscrollcommand=scroll.set)
        tree.pack(side="left")
        scroll.pack(side="left", fill="y")

    def graph(self, parent, rows):
        cv = tk.Canvas(parent, width=670, height=370, bg="white", highlightthickness=0)
        cv.pack()
        first, last = rows[0]["update"], rows[-1]["update"]

        def chart(top, title, series, low, high):
            left, right, height = 55, 650, 130
            cv.create_text(left, top - 12, text=title, anchor="w", font=BOLD)
            for i in range(5):
                y = top + height * i / 4
                cv.create_line(left, y, right, y, fill="#D0D0D0")
                cv.create_text(left - 6, y, text=f"{high - (high - low) * i / 4:.3g}", anchor="e", font=("Tahoma", 8))
            for key, color in series:
                points = [(left + (r["update"] - first) / max(last - first, 1) * (right - left),
                           top + (high - r[key]) / max(high - low, 1e-9) * height)
                          for r in rows if r[key] is not None]
                if len(points) > 1:
                    cv.create_line(*points, fill=color, width=2)
                elif points:
                    x, y = points[0]
                    cv.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color)
            for x, value, anchor in ((left, first, "w"), (right, last, "e")):
                cv.create_text(x, top + height + 10, text=f"update {value:g}", anchor=anchor, font=("Tahoma", 8))

        best, plotted = None, []
        for r in rows:
            if r["val_win_rate"] is not None:
                best = max(r["val_win_rate"], best or 0)
            plotted.append({**r, "best_val_win_rate": best})
        rows = plotted
        chart(28, "Win rate %  (blue: each check, red: best)",
              (("val_win_rate", BLUE), ("best_val_win_rate", "#FF0000")), 0, 100)
        losses = [r["loss"] for r in rows if r["loss"] is not None]
        if losses:
            chart(210, "Training loss", (("loss", "#008000"),), min(losses), max(losses))

    # ---------- dialogs ----------
    def help(self):
        messagebox.showinfo("How to play", (
            "Open every square that has no mine.\n"
            "A number counts the mines in the 8 squares around it.\n\n"
            "Left click: open\nRight click: flag\n"
            "Left click a number with enough flags: open its neighbours\n\n"
            "F2 or the face: new game\nEsc: back\nF1: help\n\n"
            "CSP works at once. Train CNN before using CNN or Hybrid in AI Autoplay.\n"
            "Hybrid can reuse Beginner weights on larger boards."))

    def quit(self):
        warning = " Training will stop." if self.training() else ""
        if messagebox.askyesno("Quit", f"Quit Minesweeper?{warning}"):
            if self.viewer:
                self.viewer.stop.set()
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
