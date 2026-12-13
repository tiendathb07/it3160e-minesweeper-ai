import copy
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import queue
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import ttk


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "ui"), str(ROOT_DIR / "ai")]

from cnn_ai import train_agent
from env.minesweeper import MODES
from ui_common import Replay, cnn_player, record_game, scroll_area


def record_example_game(model, mode, seed, device):
    choose, flags, safes, _, probs_of = cnn_player(model, mode, device)
    return record_game(mode, seed, choose, flags, safes, probs_of)


class CNNTrainingVisualizer:
    def __init__(
        self,
        root,
        mode,
        updates=300,
        snapshot_every=10,
        example_seeds=(101, 102, 103, 104, 105),
        num_filters=64,
        weights_path=None,
        log_path=None,
        resume=True,
        autostart=True,
    ):
        self.root = root
        self.mode = mode
        self.rows, self.cols, self.mines = mode
        self.updates = updates
        self.snapshot_every = snapshot_every
        self.example_seeds = example_seeds
        self.num_filters = num_filters
        self.weights_path = weights_path
        self.log_path = log_path
        self.resume = resume
        self.eval_seeds = {}
        self.stop = threading.Event()
        self.thread = None

        self.checkpoints = []
        self.current_cp_idx = 0
        self.current_game_idx = 0
        self.msg_queue = queue.Queue()

        if isinstance(root, tk.Tk):
            root.title(f"Minesweeper CNN Live Inspector ({self.rows}x{self.cols}, {self.mines} mines)")
        self.root.configure(bg="#C0C0C0")
        self._build_ui()

        if autostart:
            self.start()
        else:
            self.status_var.set("Set the options, then press Start.")
        self.root.after(150, self._poll_queue)

    def start(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._train_worker, daemon=True)
        self.thread.start()

    def _status(self, msg):
        if self.stop.is_set():
            raise InterruptedError
        self.msg_queue.put(("status", msg))

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        top_frame = tk.Frame(self.root, bg="#C0C0C0", pady=8, padx=12)
        top_frame.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Initializing PyTorch & training thread...")
        self.status_label = tk.Label(
            top_frame, textvariable=self.status_var, fg="black", bg="#C0C0C0",
            font=("Tahoma", 10, "bold"),
        )
        self.status_label.pack(side=tk.LEFT)

        select_frame = tk.Frame(self.root, bg="#C0C0C0", pady=8, padx=12)
        select_frame.pack(fill=tk.X)

        tk.Label(select_frame, text="Checkpoint:", fg="#000000", bg="#C0C0C0", font=("Tahoma", 10, "bold")).pack(side=tk.LEFT)
        self.cp_var = tk.StringVar()
        self.cp_combo = ttk.Combobox(select_frame, textvariable=self.cp_var, state="readonly", width=36)
        self.cp_combo.pack(side=tk.LEFT, padx=(6, 16))
        self.cp_combo.bind("<<ComboboxSelected>>", self._on_checkpoint_change)

        game_row = tk.Frame(self.root, bg="#C0C0C0", pady=2, padx=12)
        game_row.pack(fill=tk.X)
        tk.Label(game_row, text="View:", bg="#C0C0C0", font=("Tahoma", 10, "bold")).pack(side=tk.LEFT)
        self.source = tk.StringVar(value="example")
        for text, value in (("Example game", "example"), ("Custom seed", "custom")):
            tk.Radiobutton(game_row, text=text, value=value, variable=self.source, command=self._switch_source,
                           bg="#C0C0C0", activebackground="#C0C0C0", font=("Tahoma", 10)).pack(side=tk.LEFT, padx=4)

        self.game_combo = ttk.Combobox(game_row, state="readonly", width=34)
        self.game_combo.bind("<<ComboboxSelected>>", self._on_game_change)
        self.game_combo.pack(side=tk.LEFT, padx=8)

        self.seed_box = tk.Frame(game_row, bg="#C0C0C0")
        self.seed_var = tk.StringVar()
        entry = tk.Entry(self.seed_box, textvariable=self.seed_var, width=12)
        entry.pack(side=tk.LEFT)
        entry.bind("<Return>", lambda _e: self._refresh_game_list())
        tk.Button(self.seed_box, text="Show", bg="#C0C0C0",
                  command=self._refresh_game_list).pack(side=tk.LEFT, padx=4)

        self.replay = Replay(self.root, self.mode)
        self.replay.pack(padx=16, pady=6)

    def _train_worker(self):
        def handle_snapshot(model, update, loss, win_rate, device):
            examples = [record_example_game(model, self.mode, s, device) for s in self.example_seeds]
            self.msg_queue.put(("checkpoint", {
                "update": update,
                "loss": loss,
                "win_rate": win_rate,
                "examples": examples,
                "model": copy.deepcopy(model).eval(),
                "device": device,
            }))

        try:
            train_agent(
                mode=self.mode,
                updates=self.updates,
                num_filters=self.num_filters,
                eval_every=self.snapshot_every,
                weights_path=self.weights_path,
                log_path=self.log_path,
                resume=self.resume,
                on_status=self._status,
                **self.eval_seeds,
                on_snapshot=handle_snapshot,
            )
        except InterruptedError:
            self.msg_queue.put(("status", "Stopped. Best weights are kept."))
        except Exception as exc:
            traceback.print_exc()
            self.msg_queue.put(("error", f"Worker error ({type(exc).__name__}): {exc}"))

    def _poll_queue(self):
        if not self.replay.winfo_exists():
            return
        while not self.msg_queue.empty():
            kind, payload = self.msg_queue.get_nowait()
            if kind == "status":
                self.status_var.set(payload)
            elif kind == "error":
                self.status_var.set(payload)
                self.status_label.config(fg="#800000")
            elif kind == "checkpoint":
                self.checkpoints.append(payload)
                labels = [
                    f"Update {cp['update']} | Loss {cp['loss']:.3f} | Win rate {cp['win_rate']:.1f}%"
                    for cp in self.checkpoints
                ]
                self.cp_combo["values"] = labels
                if len(self.checkpoints) == 1:  # never pull the viewer off their replay
                    self.current_cp_idx = 0
                    self.cp_combo.current(self.current_cp_idx)
                    self._refresh_game_list()

        self.root.after(150, self._poll_queue)

    def _refresh_game_list(self):
        if not self.checkpoints:
            return
        cp = self.checkpoints[self.current_cp_idx]
        game_labels = [
            f"Game {i + 1} (Seed {g['seed']}) - {'WON' if g['won'] else 'LOST'} ({len(g['frames']) - 1} moves)"
            for i, g in enumerate(cp["examples"])
        ]
        self.game_combo["values"] = game_labels
        self.current_game_idx = min(self.current_game_idx, len(game_labels) - 1)
        self.game_combo.current(self.current_game_idx)
        record = cp["examples"][self.current_game_idx]
        text = self.seed_var.get().strip()
        if self.source.get() == "custom" and text.isdigit():
            custom, seed = cp.setdefault("custom", {}), int(text)
            if seed not in custom:
                custom[seed] = record_example_game(cp["model"], self.mode, seed, cp["device"])
            record = custom[seed]
        self.replay.load(record)

    def _switch_source(self):
        """Show the example list or the seed box, whichever is selected."""
        custom = self.source.get() == "custom"
        shown, hidden = (self.seed_box, self.game_combo) if custom else (self.game_combo, self.seed_box)
        hidden.pack_forget()
        shown.pack(side=tk.LEFT, padx=8)
        self._refresh_game_list()

    def _on_checkpoint_change(self, _event=None):
        self.current_cp_idx = self.cp_combo.current()
        self._refresh_game_list()

    def _on_game_change(self, _event=None):
        self.current_game_idx = self.game_combo.current()
        self._refresh_game_list()


if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg="#C0C0C0")
    body = scroll_area(root)
    tk.Label(body, text="CNN training replay", font=("Tahoma", 14, "bold"), bg="#000080",
             fg="white", anchor="w", padx=8, pady=3).pack(fill="x", padx=16, pady=8)
    app = CNNTrainingVisualizer(
        root=body,
        mode=MODES["Beginner"],
        updates=300,
        snapshot_every=10,
        resume=True,
    )
    root.title("Minesweeper CNN Live Inspector")
    root.mainloop()