"""Hybrid Minesweeper AI: exact CSP deduction first, trained FCN for forced guesses."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
import sys
import time
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR if (SCRIPT_DIR / "env").exists() else SCRIPT_DIR.parent
for _p in (ROOT_DIR, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from csp_ai import MinesweeperCSP
from cnn_ai import TEST_SEED_START, default_weights_path, get_device, latest_weights, load_model, predict_mine_probs
from env.minesweeper import FLAGGED, MODES, UNOPENED, MinesweeperGame



class MinesweeperAIHybrid(MinesweeperCSP):
    def __init__(self, mode, weights_path=None):
        super().__init__(mode)
        self.device = get_device()
        path = Path(weights_path or latest_weights(mode) or default_weights_path(mode))
        fallback = latest_weights(MODES["Beginner"])
        self.using_fallback = not path.exists() and fallback is not None
        if self.using_fallback:
            path = fallback
        self.model = load_model(mode, path, self.device)

    def predict_probs(self, visible):
        """CNN mine probabilities, with CSP-proven mines marked as flags."""
        board = visible.copy()
        for r, c in self.flagged:
            if board[r, c] == UNOPENED:
                board[r, c] = FLAGGED
        # load_model sets the mine count from `mode`, so the density is already
        # correct even when the 9x9 weights are reused on a larger board.
        return predict_mine_probs(self.model, board, self.device)

    def guess(self, visible, probs, interior, p_interior):
        """Forced guess: take the CNN's lowest-risk cell instead of the CSP's."""
        valid = visible == UNOPENED
        for r, c in self.flagged:
            valid[r, c] = False
        if not np.any(valid):
            return None

        risk = self.predict_probs(visible)
        masked = np.where(valid, risk, np.inf)
        r, c = np.unravel_index(np.argmin(masked), masked.shape)
        move = (int(r), int(c))
        self.moves.add(move)
        return move, f"GUESS (CNN risk: {risk[move] * 100:.1f}%)"


def benchmark(mode_name="Beginner", attempts=1000, seed_start=TEST_SEED_START):
    mode = MODES[mode_name]
    ai = MinesweeperAIHybrid(mode)
    t0 = time.perf_counter()
    wins = 0

    for i in range(attempts):
        random.seed(seed_start + i)
        env = MinesweeperGame(mode, seed=seed_start + i)
        ai.reset()

        first = (mode[0] // 2, mode[1] // 2)
        visible, _, _, _ = env.step(first)
        ai.moves.add(first)

        while not env.done:
            res = ai.choose_move(visible)
            if res is None:
                break
            visible, _, _, _ = env.step(res[0])

        wins += int(env.won)

    dt = time.perf_counter() - t0
    tag = " [using 9x9 weights]" if ai.using_fallback else ""
    print(f"Hybrid {mode_name}{tag} ({attempts} test seeds): {wins}/{attempts} ({wins / attempts * 100:.2f}%) in {dt:.2f}s")


if __name__ == "__main__":
    mode_name = sys.argv[1] if len(sys.argv) > 1 else "Beginner"
    benchmark(mode_name, 1000)