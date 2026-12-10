import random
import numpy as np
from collections import deque

# "Difficulty": [#col, #row, #mines]
MODES = {
    "Beginner": [9, 9, 10],
    "Intermediate": [16, 16, 40],
    "Expert": [30, 16, 99]
}

UNOPENED = -1
FLAGGED = 9
HAS_MINE = 10

class BoardGenerator:
    def __init__(self, mode, seed=None):
        self.COL = mode[0]
        self.ROW = mode[1]
        self.SIZE = self.ROW * self.COL
        self.MINES = mode[2]
        self.rng = random.Random(seed)

    def get_neighbors(self, coord):
        r, c = coord
        result = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.ROW and 0 <= nc < self.COL:
                    result.append((nr, nc))
        return result

    def generate(self, first_click):
        safe_tiles = {first_click, *self.get_neighbors(first_click)}
        candidates = [(r, c) for r in range(self.ROW) for c in range(self.COL) if (r, c) not in safe_tiles]
        k = len(candidates)

        # Partial Fisher-Yates shuffle
        for i in range(self.MINES):
            j = self.rng.randint(i, k - 1)
            candidates[i], candidates[j] = candidates[j], candidates[i]

        board = np.zeros((self.ROW, self.COL), dtype=np.int8)

        for r, c in candidates[:self.MINES]:
            board[r, c] = HAS_MINE

        for r in range(self.ROW):
            for c in range(self.COL):
                if board[r, c] == HAS_MINE:
                    continue
                mine_neighbors = 0
                for nr, nc in self.get_neighbors((r, c)):
                    if board[nr, nc] == HAS_MINE:
                        mine_neighbors += 1
                board[r, c] = mine_neighbors
        return board

class MinesweeperGame:
    def __init__(self, mode, seed=None):
        self.mode = mode
        self.COL = mode[0]
        self.ROW = mode[1]
        self.SIZE = self.ROW * self.COL
        self.MINES = mode[2]
        self.generator = BoardGenerator(mode, seed=seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.generator.rng = random.Random(seed)

        self.visible = np.full((self.ROW, self.COL), UNOPENED, dtype=np.int8)
        self.true_board = None
        self.first_click = True
        self.done = False
        self.won = False

    # Right-click
    def toggle_flag(self, coord):
        r, c = coord
        if self.done or not (0 <= r < self.ROW and 0 <= c < self.COL):
            return False
        if self.visible[r, c] == UNOPENED:
            self.visible[r, c] = FLAGGED
            return True
        if self.visible[r, c] == FLAGGED:
            self.visible[r, c] = UNOPENED
            return True
        return False

    # Left-click
    def step(self, coord):
        r, c = coord
        if self.done or not (0 <= r < self.ROW and 0 <= c < self.COL) or self.visible[r, c] != UNOPENED:
            return self.visible.copy(), 0.0, self.done, self.won

        # First click
        if self.first_click:
            self.true_board = self.generator.generate(coord)
            self.first_click = False

        # Loss: reveal unflagged mines
        if self.true_board[r, c] == HAS_MINE:
            self.visible[(self.true_board == HAS_MINE) & (self.visible != FLAGGED)] = HAS_MINE
            self.done = True
            self.won = False
            return self.visible.copy(), -float(self.SIZE), True, False
        
        # Flood fill
        revealed_now = 0
        queue = deque([(r, c)])
        while queue:
            cr, cc = queue.popleft()
            if self.visible[cr, cc] != UNOPENED:
                continue
            self.visible[cr, cc] = self.true_board[cr, cc]
            revealed_now += 1
            if self.true_board[cr, cc] == 0:
                for nr, nc in self.generator.get_neighbors((cr, cc)):
                    if self.visible[nr, nc] == UNOPENED:
                        queue.append((nr, nc))

        # Win: check winning condition
        open_safe = int(np.sum((self.visible >= 0) & (self.visible <= 8)))
        if open_safe == self.SIZE - self.MINES:
            self.done = True
            self.won = True
            return self.visible.copy(), float(self.SIZE), True, True

        return self.visible.copy(), float(revealed_now), False, False

    def print_board(self):
        print("\n   " + " ".join(f"{c:2}" for c in range(self.COL)))
        print("  +" + "---" * self.COL + "+")
        for r in range(self.ROW):
            row_str = f"{r:2}|"
            for c in range(self.COL):
                val = int(self.visible[r, c])
                if val == FLAGGED:
                    row_str += " F "
                elif val == UNOPENED:
                    row_str += " . "
                elif val == HAS_MINE:
                    row_str += " * "
                elif val > 0:
                    row_str += f" {val} "
                else:  # val == 0
                    row_str += "   "
            print(row_str + "|")
        print("  +" + "---" * self.COL + "+")