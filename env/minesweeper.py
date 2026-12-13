import random
from collections import deque
import numpy as np

MODES = {
    "Beginner": (9, 9, 10),
    "Intermediate": (16, 16, 40),
    "Expert": (16, 30, 99),
}

UNOPENED = -1
FLAGGED = 9
HAS_MINE = 10


def get_neighbors(coord, rows, cols):
    r, c = coord
    return [
        (nr, nc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr != 0 or dc != 0) and 0 <= (nr := r + dr) < rows and 0 <= (nc := c + dc) < cols
    ]


class BoardGenerator:
    def __init__(self, mode, seed=None):
        self.rows, self.cols, self.mines = mode
        self.size = self.rows * self.cols
        self.rng = random.Random(seed)

    def generate(self, first_click):
        safe_tiles = {first_click, *get_neighbors(first_click, self.rows, self.cols)}
        if self.size - len(safe_tiles) < self.mines:
            safe_tiles = {first_click}

        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in safe_tiles
        ]
        k = len(candidates)

        for i in range(self.mines):
            j = self.rng.randint(i, k - 1)
            candidates[i], candidates[j] = candidates[j], candidates[i]

        board = np.zeros((self.rows, self.cols), dtype=np.int8)
        for r, c in candidates[:self.mines]:
            board[r, c] = HAS_MINE

        for r in range(self.rows):
            for c in range(self.cols):
                if board[r, c] != HAS_MINE:
                    board[r, c] = sum(
                        board[nr, nc] == HAS_MINE
                        for nr, nc in get_neighbors((r, c), self.rows, self.cols)
                    )
        return board


class MinesweeperGame:
    def __init__(self, mode, seed=None):
        self.mode = tuple(mode)
        self.rows, self.cols, self.mines = self.mode
        self.size = self.rows * self.cols
        self.generator = BoardGenerator(self.mode, seed=seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.generator.rng = random.Random(seed)
        self.visible = np.full((self.rows, self.cols), UNOPENED, dtype=np.int8)
        self.true_board = None
        self.first_click = True
        self.done = False
        self.won = False

    def toggle_flag(self, coord):
        r, c = coord
        if self.done or not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        if self.visible[r, c] == UNOPENED:
            self.visible[r, c] = FLAGGED
            return True
        if self.visible[r, c] == FLAGGED:
            self.visible[r, c] = UNOPENED
            return True
        return False

    def step(self, coord):
        r, c = coord
        if (
            self.done
            or not (0 <= r < self.rows and 0 <= c < self.cols)
            or self.visible[r, c] != UNOPENED
        ):
            return self.visible.copy(), 0.0, self.done, self.won

        if self.first_click:
            self.true_board = self.generator.generate(coord)
            self.first_click = False

        if self.true_board[r, c] == HAS_MINE:
            self.visible[(self.true_board == HAS_MINE) & (self.visible != FLAGGED)] = HAS_MINE
            self.done = True
            self.won = False
            return self.visible.copy(), -float(self.size), True, False

        revealed_now = 0
        queue = deque([(r, c)])
        while queue:
            cr, cc = queue.popleft()
            if self.visible[cr, cc] != UNOPENED:
                continue
            self.visible[cr, cc] = self.true_board[cr, cc]
            revealed_now += 1
            if self.true_board[cr, cc] == 0:
                for nr, nc in get_neighbors((cr, cc), self.rows, self.cols):
                    if self.visible[nr, nc] == UNOPENED:
                        queue.append((nr, nc))

        open_safe = int(np.sum((self.visible >= 0) & (self.visible <= 8)))
        if open_safe == self.size - self.mines:
            self.done = True
            self.won = True
            return self.visible.copy(), float(self.size), True, True

        return self.visible.copy(), float(revealed_now), False, False

    def print_board(self):
        print("\n   " + " ".join(f"{c:2}" for c in range(self.cols)))
        print("  +" + "---" * self.cols + "+")
        for r in range(self.rows):
            row_str = f"{r:2}|"
            for c in range(self.cols):
                val = int(self.visible[r, c])
                if val == FLAGGED:
                    row_str += " F "
                elif val == UNOPENED:
                    row_str += " . "
                elif val == HAS_MINE:
                    row_str += " * "
                elif val > 0:
                    row_str += f" {val} "
                else:
                    row_str += "   "
            print(row_str + "|")
        print("  +" + "---" * self.cols + "+")