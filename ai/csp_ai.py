import random
import sys
import time
from collections import deque
from math import comb
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.minesweeper import FLAGGED, MODES, UNOPENED, MinesweeperGame, get_neighbors


def ways(n, k):
    return comb(n, k) if 0 <= k <= n else 0


class MinesweeperCSP:
    """
    Pipeline:
      1. make_constraints       : every opened number -> (unknown cells, mines left)
      2. reduce                 : fixpoint of trivial rules + subset subtraction
      3. split_components       : independent groups of frontier cells (BFS)
      4. enumerate_component    : backtracking per group, counted by number of mines used
      5. calculate_probabilities: combine groups (convolution) and weight the
                                  interior with C(interior, mines left), so the TOTAL mine count is used
      6. pick the safest cell, break ties with the fewest unopened neighbors
    """

    def __init__(self, mode, max_nodes=200_000):
        self.rows, self.cols, self.mines = mode
        self.max_nodes = max_nodes
        self.moves = set()
        self.flagged = set()
        self.safes = set()
        self.fallbacks = 0
        self._nb_cache = {}

    def reset(self):
        """Forget everything learned about the previous board."""
        self.moves.clear()
        self.flagged.clear()
        self.safes.clear()

    def get_neighbors(self, coord):
        cached = self._nb_cache.get(coord)
        if cached is None:
            cached = get_neighbors(coord, self.rows, self.cols)
            self._nb_cache[coord] = cached
        return cached

    # ------------------------------------------------------------------ 1
    def make_constraints(self, visible):
        constraints = {}
        for r in range(self.rows):
            for c in range(self.cols):
                val = int(visible[r, c])
                if not (1 <= val <= 8):
                    continue
                unknown = set()
                flags = 0
                for nb in self.get_neighbors((r, c)):
                    nb_val = visible[nb[0], nb[1]]
                    if nb in self.flagged or nb_val == FLAGGED:
                        flags += 1
                    elif nb_val == UNOPENED and nb not in self.safes:
                        unknown.add(nb)
                if unknown:
                    constraints[frozenset(unknown)] = val - flags
        return constraints

    # ------------------------------------------------------------------ 2
    def reduce(self, constraints):
        cons = dict(constraints)
        for _ in range(100):
            changed = False
            cleaned = {}
            for cells, k in cons.items():
                k -= len(cells & self.flagged)
                cells = cells - self.flagged - self.safes
                if not cells or k < 0 or k > len(cells):
                    continue
                if k == 0:
                    self.safes |= cells
                    changed = True
                elif k == len(cells):
                    self.flagged |= cells
                    changed = True
                else:
                    cleaned[cells] = k
            cons = cleaned
            if changed:
                continue

            index = {}
            for cells in cons:
                for x in cells:
                    index.setdefault(x, []).append(cells)

            derived, redundant = {}, set()
            for small, k_small in cons.items():
                for big in index[next(iter(small))]:
                    if len(big) > len(small) and small < big:
                        derived[big - small] = cons[big] - k_small
                        redundant.add(big)
            if not derived:
                break
            for big in redundant:
                del cons[big]
            for diff, k in derived.items():
                cons.setdefault(diff, k)

        return list(cons.items())

    # ------------------------------------------------------------------ 3
    def split_components(self, constraints):
        cell_to_cons = {}
        for i, (cells, _) in enumerate(constraints):
            for x in cells:
                cell_to_cons.setdefault(x, []).append(i)

        seen = set()
        components = []
        for start in cell_to_cons:
            if start in seen:
                continue
            comp_cells, comp_ids = [], set()
            queue = deque([start])
            seen.add(start)
            while queue:
                u = queue.popleft()
                comp_cells.append(u)
                for ci in cell_to_cons[u]:
                    if ci in comp_ids:
                        continue
                    comp_ids.add(ci)
                    for v in constraints[ci][0]:
                        if v not in seen:
                            seen.add(v)
                            queue.append(v)
            components.append((comp_cells, [constraints[ci] for ci in sorted(comp_ids)]))
        return components

    # ------------------------------------------------------------------ 4
    def enumerate_component(self, cells, cons, rem_mines):
        n = len(cells)
        index = {c: i for i, c in enumerate(cells)}
        need = [k for _, k in cons]
        free = [len(cs) for cs, _ in cons]
        got = [0] * len(cons)
        touch = [[] for _ in range(n)]
        for ci, (cs, _) in enumerate(cons):
            for x in cs:
                touch[index[x]].append(ci)

        dist = {}
        hits = [{} for _ in range(n)]
        mine_stack = []
        nodes = 0
        aborted = False

        def backtrack(i, used):
            nonlocal nodes, aborted
            nodes += 1
            if nodes > self.max_nodes:
                aborted = True
                return
            if i == n:
                dist[used] = dist.get(used, 0) + 1
                for j in mine_stack:
                    hits[j][used] = hits[j].get(used, 0) + 1
                return

            for val in (0, 1):
                if used + val > rem_mines:
                    continue
                for ci in touch[i]:
                    got[ci] += val
                    free[ci] -= 1
                ok = True
                for ci in touch[i]:
                    if got[ci] > need[ci] or got[ci] + free[ci] < need[ci]:
                        ok = False
                        break
                if ok:
                    if val:
                        mine_stack.append(i)
                    backtrack(i + 1, used + val)
                    if val:
                        mine_stack.pop()
                for ci in touch[i]:
                    got[ci] -= val
                    free[ci] += 1
                if aborted:
                    return

        backtrack(0, 0)
        return dist, {cells[i]: hits[i] for i in range(n)}, aborted

    # ------------------------------------------------------------------ 5
    @staticmethod
    def convolve(a, b, limit):
        res = {}
        for k1, w1 in a.items():
            for k2, w2 in b.items():
                if k1 + k2 <= limit:
                    res[k1 + k2] = res.get(k1 + k2, 0) + w1 * w2
        return res

    def calculate_probabilities(self, results, n_interior, rem_mines):
        dists = [d for d, _ in results]
        m = len(dists)
        prefix = [{0: 1}]
        for d in dists:
            prefix.append(self.convolve(prefix[-1], d, rem_mines))
        suffix = [{0: 1}] * (m + 1)
        for i in range(m - 1, -1, -1):
            suffix[i] = self.convolve(suffix[i + 1], dists[i], rem_mines)

        def rest(other, left):
            return sum(w * ways(n_interior, left - j) for j, w in other.items())

        total = rest(prefix[m], rem_mines)
        if total == 0:
            return None

        probs, safe_cells, mine_cells = {}, [], []
        for i, (dist, cell_ways) in enumerate(results):
            others = self.convolve(prefix[i], suffix[i + 1], rem_mines)
            rest_for_k = {k: rest(others, rem_mines - k) for k in dist}
            for cell, per_k in cell_ways.items():
                mine_layouts = sum(w * rest_for_k[k] for k, w in per_k.items())
                probs[cell] = mine_layouts / total
                if mine_layouts == 0:
                    safe_cells.append(cell)
                elif mine_layouts == total:
                    mine_cells.append(cell)

        p_interior, interior_state = None, None
        if n_interior:
            expected = sum(
                w * ways(n_interior, rem_mines - j) * (rem_mines - j)
                for j, w in prefix[m].items()
            )
            p_interior = expected / (n_interior * total)
            if expected == 0:
                interior_state = "safe"
            elif expected == n_interior * total:
                interior_state = "mine"
        return probs, p_interior, safe_cells, mine_cells, interior_state

    # ------------------------------------------------------------------ 6
    def open_neighbors_count(self, cell, visible):
        return sum(1 for nb in self.get_neighbors(cell) if visible[nb[0], nb[1]] == UNOPENED)

    def pick_safe(self, visible, reason):
        candidates = [
            c for c in self.safes if c not in self.moves and visible[c[0], c[1]] == UNOPENED
        ]
        if not candidates:
            return None
        move = random.choice(candidates)
        self.moves.add(move)
        return move, reason

    def choose_move(self, visible):
        unopened, board_flags = [], set()
        for r in range(self.rows):
            for c in range(self.cols):
                if visible[r, c] == UNOPENED:
                    unopened.append((r, c))
                elif visible[r, c] == FLAGGED:
                    board_flags.add((r, c))
        self.flagged |= board_flags

        while True:
            known_before = (len(self.safes), len(self.flagged))

            constraints = self.reduce(self.make_constraints(visible))
            result = self.pick_safe(visible, "SAFE after constraint reduction")
            if result:
                return result

            components = self.split_components(constraints)
            frontier = {x for cells, _ in components for x in cells}
            interior = [
                c for c in unopened
                if c not in frontier and c not in self.flagged and c not in self.safes
            ]
            rem_mines = max(0, self.mines - len(self.flagged))

            solved, too_big = [], []
            for cells, cons in components:
                dist, cell_ways, aborted = self.enumerate_component(cells, cons, rem_mines)
                if aborted:
                    too_big.append((cells, cons))
                    continue
                solved.append((dist, cell_ways))
                local_total = sum(dist.values())
                for cell, per_k in cell_ways.items():
                    hit = sum(per_k.values())
                    if hit == 0:
                        self.safes.add(cell)
                    elif hit == local_total:
                        self.flagged.add(cell)
            result = self.pick_safe(visible, "SAFE after component backtracking")
            if result:
                return result

            if not too_big:
                exact = self.calculate_probabilities(solved, len(interior), rem_mines)
                if exact is None:
                    cell = random.choice(unopened)
                    self.moves.add(cell)
                    return cell, "inconsistent state, random cell"
                probs, p_interior, safe_cells, mine_cells, interior_state = exact
                self.safes.update(safe_cells)
                self.flagged.update(mine_cells)
                if interior_state == "safe":
                    self.safes.update(interior)
                elif interior_state == "mine":
                    self.flagged.update(interior)
                result = self.pick_safe(visible, "SAFE after exact probability")
                if result:
                    return result
            else:
                self.fallbacks += 1
                probs = {}
                for dist, cell_ways in solved:
                    local_total = sum(dist.values())
                    for cell, per_k in cell_ways.items():
                        probs[cell] = sum(per_k.values()) / local_total
                for _, cons in too_big:
                    for cs, k in cons:
                        for x in cs:
                            probs[x] = max(probs.get(x, 0.0), k / len(cs))
                pool = len(frontier) + len(interior)
                p_interior = rem_mines / pool if pool else None

            if (len(self.safes), len(self.flagged)) != known_before:
                continue
            break

        return self.guess(visible, probs, interior, p_interior)

    def guess(self, visible, probs, interior, p_interior):
        """Called only when nothing is provably safe. Subclasses may override."""
        candidates = [
            (round(p, 9), self.open_neighbors_count(cell, visible), cell, "frontier")
            for cell, p in probs.items()
            if cell not in self.flagged
        ]
        if interior and p_interior is not None:
            fewest = min(self.open_neighbors_count(c, visible) for c in interior)
            corner_like = [c for c in interior if self.open_neighbors_count(c, visible) == fewest]
            candidates.append((round(p_interior, 9), fewest, random.choice(corner_like), "interior"))

        if not candidates:
            return None
        p, _, move, kind = min(candidates, key=lambda x: (x[0], x[1]))
        self.moves.add(move)
        return move, f"guess {kind} cell, mine prob = {p:.3f}"

    def select_action(self, visible):
        result = self.choose_move(visible)
        return result[0] if result is not None else None


def playgame(mode, seed=1, render=True):
    random.seed(seed)
    env = MinesweeperGame(mode, seed)
    ai = MinesweeperCSP(mode)

    rows, cols, _ = mode
    first_move = (rows // 2, cols // 2)
    visible, _, _, _ = env.step(first_move)
    ai.moves.add(first_move)

    if render:
        env.print_board()
        print("First move:", first_move)

    while not env.done:
        result = ai.choose_move(visible)
        if result is None:
            break
        move, reason = result
        visible, _, _, _ = env.step(move)
        if render:
            env.print_board()
            print(f"Move: {move} | {reason}")

    if render:
        print("Result:", "WIN!" if env.won else "GAME OVER")
    return env.won


if __name__ == "__main__":
    def run(mode_name, attempts):
        t0 = time.time()
        wins = sum(playgame(MODES[mode_name], s, render=False) for s in range(attempts))
        dt = time.time() - t0
        print(f"{mode_name} win rate ({attempts} seeds): {wins}/{attempts} ({wins / attempts * 100:.2f}%) : {dt:.2f} s")

    run("Beginner", 1000)
    run("Intermediate", 600)
    run("Expert", 300)