"""Classic Minesweeper style shared by the app's visualizers."""

import sys
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "training_results"
sys.path[:0] = [str(ROOT), str(ROOT / "ai")]

from assets.icons import draw_flag, draw_mine
from env.minesweeper import FLAGGED, HAS_MINE, MODES, UNOPENED, MinesweeperGame

GRAY, LIGHT, DARK = "#C0C0C0", "#FFFFFF", "#808080"
NUM_COLORS = {1: "#0000FF", 2: "#008000", 3: "#FF0000", 4: "#000080",
              5: "#800000", 6: "#008080", 7: "#000000", 8: "#808080"}


def risk_to_hex(prob):
    """Map a mine probability to a soft green -> yellow -> red."""
    p = max(0.0, min(1.0, float(prob)))
    low, high, t = ((150, 200, 150), (235, 220, 130), p * 2) if p < 0.5 else (
        (235, 220, 130), (225, 120, 110), p * 2 - 1)
    return "#" + "".join(f"{int(a + (b - a) * t):02x}" for a, b in zip(low, high))


def draw_tile(canvas, x, y, s, fill=GRAY):
    """Raised, unopened square."""
    canvas.create_rectangle(x, y, x + s, y + s, fill=fill, width=0)
    canvas.create_polygon(x, y, x + s, y, x + s - 3, y + 3, x + 3, y + 3,
                          x + 3, y + s - 3, x, y + s, fill=LIGHT)
    canvas.create_polygon(x + s, y, x + s, y + s, x, y + s, x + 3, y + s - 3,
                          x + s - 3, y + s - 3, x + s - 3, y + 3, fill=DARK)


def scroll_area(window):
    """A frame that scrolls when its content is taller than the screen."""
    canvas = tk.Canvas(window, bg=GRAY, highlightthickness=0)
    bar = tk.Scrollbar(window, command=canvas.yview)
    canvas.config(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(canvas, bg=GRAY)
    item = canvas.create_window(0, 0, window=inner, anchor="n")

    def place(_event=None):
        width = max(canvas.winfo_width(), inner.winfo_reqwidth())
        canvas.coords(item, width // 2, 0)
        canvas.config(scrollregion=(0, 0, width, inner.winfo_reqheight()))

    def fit(_event=None):
        canvas.config(width=inner.winfo_reqwidth(),
                      height=min(inner.winfo_reqheight(), window.winfo_screenheight() - 140))
        place()

    def wheel(event):
        if canvas.yview() != (0.0, 1.0):
            up = event.num == 4 or event.delta > 0
            canvas.yview_scroll(-3 if up else 3, "units")

    inner.bind("<Configure>", fit)
    canvas.bind("<Configure>", place)
    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        window.bind_all(sequence, wheel)
    return inner


class Board(tk.Frame):
    """Classic header (mine counter, face, timer) above the minefield."""

    def __init__(self, parent, mode, on_new=None, on_click=None):
        super().__init__(parent, bg=GRAY, bd=3, relief="raised", padx=6, pady=6)
        self.rows, self.cols, self.mines = mode
        self.on_click = on_click
        self.cs = max(16, min(32, (self.winfo_screenwidth() - 80) // self.cols,
                              (self.winfo_screenheight() - 430) // self.rows))
        self.images = {n: self.load_image(n) for n in ("mine", "flag")}
        self.faded = self.load_image("mine", alpha=0.35)

        head = tk.Frame(self, bg=GRAY, bd=2, relief="sunken", padx=5, pady=4)
        head.pack(fill="x", pady=(0, 6))
        lcd = dict(font=("Consolas", 18, "bold"), bg="black", fg="#FF0000", width=3)
        self.counter = tk.Label(head, **lcd)
        self.counter.pack(side="left")
        self.clock = tk.Label(head, **lcd)
        self.clock.pack(side="right")
        self.face = tk.Canvas(head, width=30, height=30, bg=GRAY, bd=3, relief="raised",
                              highlightthickness=0, cursor="hand2")
        self.face.pack()
        if on_new:
            self.face.bind("<Button-1>", lambda _e: on_new())
        self.canvas = tk.Canvas(self, width=self.cols * self.cs, height=self.rows * self.cs,
                                bg=GRAY, highlightthickness=0)
        self.canvas.pack()
        right = ("<Button-2>", "<Button-3>") if sys.platform == "darwin" else ("<Button-3>",)
        self.canvas.bind("<Button-1>", lambda e: self.clicked(e, "open"))
        for sequence in right:
            self.canvas.bind(sequence, lambda e: self.clicked(e, "flag"))

    def load_image(self, name, alpha=1.0):
        path = ROOT / "assets" / f"{name}.png"
        if not path.exists():
            return None
        size = self.cs - 6
        try:
            from PIL import Image, ImageTk
            img = Image.open(path).convert("RGBA").resize((size, size))
            img.putalpha(img.getchannel("A").point(lambda a: int(a * alpha)))
            return ImageTk.PhotoImage(img)
        except ImportError:
            if alpha < 1:
                return None
            img = tk.PhotoImage(file=str(path))
            return img.subsample(max(1, -(-max(img.width(), img.height()) // size)))

    def clicked(self, event, kind):
        r, c = event.y // self.cs, event.x // self.cs
        if self.on_click and 0 <= r < self.rows and 0 <= c < self.cols:
            self.on_click((r, c), kind)

    def draw(self, game, ai_flags=(), boom=None, seconds=0, probs=None,
             safes=(), action=None, xray=False):
        cv, s = self.canvas, self.cs
        cv.delete("all")
        flags = 0
        for r in range(self.rows):
            for c in range(self.cols):
                v = int(game.visible[r, c])
                x, y = c * s, r * s
                has_mine = game.true_board is not None and game.true_board[r, c] == HAS_MINE
                mine = game.done and has_mine
                flagged = (r, c) != boom and (
                    v == FLAGGED or (v in (UNOPENED, HAS_MINE) and (r, c) in ai_flags)
                    or (game.won and v == UNOPENED))
                flags += flagged
                if flagged or (v == UNOPENED and not mine):
                    risk = None if probs is None or flagged else float(probs[r, c])
                    draw_tile(cv, x, y, s, GRAY if risk is None else risk_to_hex(risk))
                    if flagged:
                        self.icon("flag", x, y)
                        if game.done and not has_mine:
                            cv.create_line(x + 4, y + 4, x + s - 4, y + s - 4, width=2)
                            cv.create_line(x + s - 4, y + 4, x + 4, y + s - 4, width=2)
                        continue
                    if xray and has_mine:  # always faded, so percentages stay readable
                        self.icon("mine", x, y, faded=True)
                    if risk is not None:
                        cv.create_text(x + s / 2, y + s / 2, text=f"{risk * 100:.0f}%",
                                       font=("Tahoma", -max(8, int(s * 0.34)), "bold"))
                    if (r, c) in safes:
                        cv.create_rectangle(x + 3, y + 3, x + s - 3, y + s - 3,
                                            outline="#006400", width=2)
                    continue
                cv.create_rectangle(x, y, x + s, y + s, outline=DARK,
                                    fill="#FF0000" if (r, c) == boom else GRAY)
                if mine:
                    self.icon("mine", x, y)
                elif 1 <= v <= 8:
                    cv.create_text(x + s / 2, y + s / 2, text=v, fill=NUM_COLORS[v],
                                   font=("Tahoma", -int(s * 0.65), "bold"))
        if action is not None:
            r, c = action
            cv.create_rectangle(c * s + 1, r * s + 1, c * s + s - 1, r * s + s - 1,
                                outline="#0000FF", width=3)
        self.counter.config(text=f"{self.mines - flags:03d}")
        self.clock.config(text=f"{min(seconds, 999):03d}")
        self.draw_face(game)

    def icon(self, name, x, y, faded=False):
        cv, s = self.canvas, self.cs
        mid = (x + s / 2, y + s / 2)
        image = self.faded if faded else self.images[name]
        if image:
            cv.create_image(*mid, image=image)
        elif name == "flag":
            draw_flag(cv, x, y, s)
        else:
            draw_mine(cv, x, y, s, faded)

    def draw_face(self, game):
        f = self.face
        f.delete("all")
        f.create_oval(7, 7, 29, 29, fill="#FFFF00")
        lost = game.done and not game.won
        for x in (14, 22):
            if lost:
                f.create_text(x, 15, text="x", font=("Tahoma", -8, "bold"))
            elif game.won:
                f.create_rectangle(x - 3, 13, x + 3, 17, fill="black")
            else:
                f.create_oval(x - 1, 14, x + 2, 17, fill="black")
        f.create_arc(12, 22 if lost else 14, 24, 30 if lost else 25,
                     start=0 if lost else 180, extent=180, style="arc", width=2)


def record_game(mode, seed, choose, flags=(), safes=(), probs_of=None):
    """Let an AI play one seeded game and keep every step for replaying."""
    game = MinesweeperGame(mode, seed=seed)
    frames, probs, move = [], None, None

    def frame(note, action=None, boom=None):
        view = SimpleNamespace(visible=game.visible.copy(), true_board=None,
                               done=game.done, won=game.won)
        frames.append(dict(game=view, probs=probs, ai_flags=set(flags),
                           safes=set() if game.done else set(safes),
                           action=action, boom=boom, note=note))

    while not game.done:
        if game.first_click:
            move, note = (game.rows // 2, game.cols // 2), "opening move"
            if probs_of:
                probs = np.full((game.rows, game.cols), game.mines / game.size)
        else:
            result = choose(game.visible)
            if result is None:
                break
            move, note = result
            if probs_of:
                probs = probs_of(game.visible)
        frame(note, action=move)
        game.step(move)
    frame("WON" if game.won else "HIT A MINE" if game.done else "No move left",
          boom=move if game.done and not game.won else None)
    for f in frames:
        f["game"].true_board = game.true_board
    return dict(seed=seed, won=game.won, frames=frames)


class Replay(tk.Frame):
    """Board with step slider, arrows, play button, speed and x-ray."""

    def __init__(self, parent, mode, on_new=None):
        super().__init__(parent, bg=GRAY)
        self.board = Board(self, mode, on_new)
        self.board.pack()
        self.frames, self.index, self.job = [], 0, None
        self.info = tk.Label(self, bg=GRAY, font=("Tahoma", 10, "bold"))
        self.info.pack(pady=4)
        box = tk.LabelFrame(self, text=" Playback ", font=("Tahoma", 10, "bold"), bg=GRAY,
                            bd=2, relief="groove", padx=10, pady=6)
        box.pack(fill="x")
        row = tk.Frame(box, bg=GRAY)
        row.pack()
        style = dict(bg=GRAY, highlightthickness=0, orient="horizontal")
        tk.Button(row, text="<", width=3, bg=GRAY, command=lambda: self.move(-1)).pack(side="left")
        self.slider = tk.Scale(row, from_=0, to=0, length=220, showvalue=False,
                               command=lambda v: self.show(int(float(v))), **style)
        self.slider.pack(side="left", padx=2)
        tk.Button(row, text=">", width=3, bg=GRAY, command=lambda: self.move(1)).pack(side="left")
        play_row = tk.Frame(box, bg=GRAY)
        play_row.pack(pady=(6, 0))
        self.play_button = tk.Button(play_row, text="Play", width=10, bg=GRAY, bd=3,
                                     font=("Tahoma", 10, "bold"), command=self.toggle)
        self.play_button.pack(side="left", padx=(0, 10))
        tk.Label(play_row, text="Speed", bg=GRAY, font=("Tahoma", 10)).pack(side="left", padx=(0, 6))
        self.speed = tk.Scale(play_row, from_=1, to=10, length=80, showvalue=False, **style)
        self.speed.set(5)
        self.speed.pack(side="left")
        self.xray = tk.BooleanVar(value=False)
        tk.Checkbutton(play_row, text="X-ray mines", variable=self.xray, command=self.redraw, bg=GRAY,
                       activebackground=GRAY, fg="#B00000", activeforeground="#B00000",
                       font=("Tahoma", 10)).pack(side="left", padx=(12, 0))
        self.load(None)

    def load(self, record):
        self.pause()
        self.frames = record["frames"] if record else []
        self.index = 0
        self.slider.config(to=max(len(self.frames) - 1, 0))
        self.slider.set(0)
        self.redraw()

    def show(self, index):
        if index != self.index and 0 <= index < len(self.frames):
            self.index = index
            self.redraw()

    def redraw(self):
        if not self.frames:
            shape = (self.board.rows, self.board.cols)
            self.board.draw(SimpleNamespace(visible=np.full(shape, UNOPENED), true_board=None,
                                            done=False, won=False))
            self.info.config(text="")
            return
        frame = dict(self.frames[self.index])
        note = frame.pop("note")
        self.board.draw(seconds=self.index, xray=self.xray.get(), **frame)
        self.info.config(text=f"Step {self.index + 1}/{len(self.frames)}: {note}")

    def move(self, delta):
        self.pause()
        target = self.index + delta
        if 0 <= target < len(self.frames):
            self.slider.set(target)
            self.show(target)

    def pause(self):
        if self.job:
            self.after_cancel(self.job)
            self.job = None
        self.play_button.config(text="Play")

    def toggle(self):
        if self.job:
            return self.pause()
        if not self.frames:
            return
        if self.index >= len(self.frames) - 1:
            self.slider.set(0)
            self.show(0)
        self.play_button.config(text="Pause")
        self.tick()

    def tick(self):
        if not self.winfo_exists():
            return
        if self.index >= len(self.frames) - 1:
            return self.pause()
        self.slider.set(self.index + 1)
        self.show(self.index + 1)
        self.job = self.after(550 - self.speed.get() * 50, self.tick)


def weight_files(mode, kind="CNN"):
    """Weights usable on this board, newest first."""
    def find(md):
        rows, cols, mines = md
        files = RESULTS.rglob(f"*_{rows}x{cols}_{mines}.pt")
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    return find(mode) or (find(MODES["Beginner"]) if kind == "Hybrid" else [])


def make_ai(kind, mode, weights=None):
    """Return (choose, flags, safes, reset, probs_of) for CSP, CNN or Hybrid."""
    if kind == "CSP":
        from csp_ai import MinesweeperCSP
        ai = MinesweeperCSP(mode)
        return ai.choose_move, ai.flagged, ai.safes, ai.reset, None
    if kind == "Hybrid":
        from hybrid_ai import MinesweeperAIHybrid
        ai = MinesweeperAIHybrid(mode, weights_path=weights)
        return ai.choose_move, ai.flagged, ai.safes, ai.reset, ai.predict_probs
    from cnn_ai import get_device, load_model
    device = get_device()
    return cnn_player(load_model(mode, path=weights, device=device), mode, device)


def cnn_player(model, mode, device):
    from cnn_ai import predict_mine_probs

    def probs_of(visible):
        return predict_mine_probs(model, visible, device, mines=mode[2])

    def choose(visible):
        probs = np.where(visible == UNOPENED, probs_of(visible), np.inf)
        move = divmod(int(probs.argmin()), mode[1])
        return move, f"CNN pick, mine risk {probs[move] * 100:.1f}%"

    return choose, set(), set(), lambda: None, probs_of
