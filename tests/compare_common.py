"""Shared helpers for the CSP vs Hybrid tests."""
import argparse
import csv
import random
import sys
import time
from math import comb
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "tests" / "results"
sys.path[:0] = [str(ROOT), str(ROOT / "ai")]

from env.minesweeper import MODES, MinesweeperGame  # noqa: E402

TEST_SEED = 20_000
AIS = ("CSP", "Hybrid")
COLORS = {"CSP": "#1f77b4", "Hybrid": "#2ca02c"}
GAMES_CSV = RESULTS / "csp_vs_hybrid_games.csv"


def make_player(kind, mode, weights=None):
    if kind == "CSP":
        from csp_ai import MinesweeperCSP
        ai = MinesweeperCSP(mode)
    else:
        from hybrid_ai import MinesweeperAIHybrid
        ai = MinesweeperAIHybrid(mode, weights_path=weights)

    def choose(visible):
        result = ai.choose_move(visible)
        return result[0] if result else None

    return SimpleNamespace(ai=ai, choose=choose)


def play_game(mode, seed, player):
    """One seeded game with a center first move. Only the AI's thinking time is counted."""
    random.seed(seed)
    player.ai.reset()
    env = MinesweeperGame(mode, seed=seed)
    first = (mode[0] // 2, mode[1] // 2)
    visible = env.step(first)[0]
    player.ai.moves.add(first)
    seconds, moves = 0.0, 0
    while not env.done:
        start = time.perf_counter()
        move = player.choose(visible)
        seconds += time.perf_counter() - start
        if move is None:
            break
        moves += 1
        visible = env.step(move)[0]
    return dict(won=int(env.won), time=seconds, moves=moves)


def collect(modes, games, seed, weights=None, boards=None, save_as="csp_vs_hybrid_games"):
    """Play the same seeded boards with both AIs and save every game."""
    boards = boards or MODES
    rows = []
    for name in modes:
        mode = boards[name]
        for kind in AIS:
            player = make_player(kind, mode, weights)
            wins = 0
            for i in range(games):
                result = play_game(mode, seed + i, player)
                wins += result["won"]
                rows.append(dict(board=name, ai=kind, seed=seed + i, **result))
                if (i + 1) % max(1, games // 5) == 0:
                    print(f"  {name} {kind}: {i + 1}/{games} boards, win rate {100 * wins / (i + 1):.1f}%", flush=True)
    save_csv(save_as, rows)
    return rows


def load_games(modes, games, seed):
    """Reuse saved games if they cover exactly these boards, else None."""
    if not GAMES_CSV.exists():
        return None
    with open(GAMES_CSV, newline="") as f:
        rows = [dict(board=r["board"], ai=r["ai"], seed=int(r["seed"]), won=int(r["won"]),
                     time=float(r["time"]), moves=int(r["moves"])) for r in csv.DictReader(f)]
    wanted = set(range(seed, seed + games))
    for name in modes:
        for kind in AIS:
            if {r["seed"] for r in rows if r["board"] == name and r["ai"] == kind} != wanted:
                return None
    return [r for r in rows if r["board"] in modes]


def wilson(wins, n, z=1.96):
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def sign_test(only_a, only_b):
    """Two-sided exact p-value for boards where exactly one AI won."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def compare(rows):
    """Paired CSP vs Hybrid statistics over the given rows."""
    by = {ai: {(r["board"], r["seed"]): r for r in rows if r["ai"] == ai} for ai in AIS}
    keys = sorted(by["CSP"].keys() & by["Hybrid"].keys())
    out = {}
    for ai in AIS:
        sub = [by[ai][k] for k in keys]
        n, wins = len(sub), sum(r["won"] for r in sub)
        seconds, moves = sum(r["time"] for r in sub), sum(r["moves"] for r in sub)
        lo, hi = wilson(wins, n)
        out[ai] = dict(games=n, wins=wins, win_rate=100 * wins / n, ci_lo=100 * lo, ci_hi=100 * hi,
                       sec_per_game=seconds / n, ms_per_move=1000 * seconds / max(moves, 1),
                       moves_per_game=moves / n)
    only_csp = sum(1 for k in keys if by["CSP"][k]["won"] and not by["Hybrid"][k]["won"])
    only_hybrid = sum(1 for k in keys if by["Hybrid"][k]["won"] and not by["CSP"][k]["won"])
    out["paired"] = dict(only_csp=only_csp, only_hybrid=only_hybrid, p_value=sign_test(only_csp, only_hybrid))
    both = [k for k in keys if by["CSP"][k]["won"] and by["Hybrid"][k]["won"]]
    csp_sec = sum(by["CSP"][k]["time"] for k in both) / max(len(both), 1)
    hybrid_sec = sum(by["Hybrid"][k]["time"] for k in both) / max(len(both), 1)
    out["both_won"] = dict(n=len(both), csp_sec=csp_sec, hybrid_sec=hybrid_sec,
                           ratio=hybrid_sec / csp_sec if len(both) >= 5 and csp_sec > 0 else None)
    return out


def verdicts(stats):
    """Accuracy and speed summary lines. Speed is time per move, since game length differs."""
    pair = stats["paired"]
    if pair["p_value"] < 0.05:
        winner = "Hybrid" if pair["only_hybrid"] > pair["only_csp"] else "CSP"
        accuracy = f"{winner} is more accurate (p={pair['p_value']:.3f})"
    else:
        accuracy = (f"no clear difference (p={pair['p_value']:.2f}; "
                    f"only CSP won {pair['only_csp']}, only Hybrid won {pair['only_hybrid']})")
    csp, hybrid = stats["CSP"]["ms_per_move"], stats["Hybrid"]["ms_per_move"]
    speed = f"CSP {csp:.2f} ms per move, Hybrid {hybrid:.2f} ms per move ({'CSP' if csp <= hybrid else 'Hybrid'} is faster)"
    return accuracy, speed


def make_parser(doc, games, modes=True):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--games", type=int, default=games, help="boards per AI and mode")
    parser.add_argument("--seed", type=int, default=TEST_SEED, help="first board seed")
    if modes:
        parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--weights", type=Path, default=None, help="CNN weights (.pt) for Hybrid")
    return parser


def save_csv(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", path.relative_to(ROOT))


def save_plot(fig, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Wrote", path.relative_to(ROOT))
