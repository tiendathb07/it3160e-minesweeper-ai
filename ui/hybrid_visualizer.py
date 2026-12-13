"""Standalone replay of the Hybrid (CSP + CNN) AI."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
import tkinter as tk
from tkinter import messagebox, ttk

from ui_common import GRAY, MODES, Replay, make_ai, record_game, scroll_area

window = tk.Tk()
window.title("Minesweeper Hybrid AI (CSP + CNN)")
body = scroll_area(window)
top = tk.Frame(body, bg=GRAY, pady=6)
top.pack()
board_name = ttk.Combobox(top, values=list(MODES), state="readonly", width=13)
board_name.set("Beginner")
board_name.pack(side="left", padx=4)
seed = tk.StringVar()
entry = tk.Entry(top, textvariable=seed, width=10)
entry.pack(side="left", padx=4)
replay = None


def play(number=None):
    global replay
    mode = MODES[board_name.get()]
    number = random.randrange(10**6) if number is None else number
    seed.set(str(number))
    random.seed(number)
    try:
        choose, flags, safes, _, probs_of = make_ai("Hybrid", mode)
    except FileNotFoundError as exc:
        messagebox.showerror("Hybrid", str(exc))
        return
    if replay is None or (replay.board.rows, replay.board.cols) != mode[:2]:
        if replay:
            replay.destroy()
        replay = Replay(body, mode, play)
        replay.pack(padx=12, pady=8)
    replay.load(record_game(mode, number, choose, flags, safes, probs_of))


def load_seed(_event=None):
    if seed.get().isdigit():
        play(int(seed.get()))


tk.Button(top, text="Load seed", command=load_seed, bg=GRAY).pack(side="left")
tk.Button(top, text="New game", command=play, bg=GRAY).pack(side="left", padx=4)
entry.bind("<Return>", load_seed)
board_name.bind("<<ComboboxSelected>>", lambda _e: play())
play()
window.mainloop()
