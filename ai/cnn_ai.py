import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.minesweeper import FLAGGED, HAS_MINE, MODES, UNOPENED, MinesweeperGame

RESULTS_DIR = ROOT_DIR / "training_results"

TRAIN_SEED_START = 1_000_000
VAL_SEED_START = 10_000
TEST_SEED_START = 20_000
MAX_SEED = 2**31 - 1

IN_CHANNELS = 13
UNOPENED_CHANNEL = 9
DENSITY_CHANNEL = 12


def default_weights_path(mode):
    rows, cols, mines = mode
    return RESULTS_DIR / f"minesweeper_cnn_{rows}x{cols}_{mines}.pt"


def default_log_path(mode):
    rows, cols, mines = mode
    return RESULTS_DIR / f"training_log_{rows}x{cols}_{mines}.csv"


def latest_weights(mode):
    """Most recently written weights for this board, or None."""
    rows, cols, mines = mode
    files = list(RESULTS_DIR.rglob(f"*_{rows}x{cols}_{mines}.pt"))
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode_batch(visibles, mines=None):
    batch_size, rows, cols = visibles.shape
    if mines is None:
        mines = max(1, round(rows * cols * 0.15))

    unopened = (visibles == UNOPENED)
    flagged = (visibles == FLAGGED)

    unopened_count = unopened.sum(axis=(1, 2)).astype(np.float32)
    flagged_count = flagged.sum(axis=(1, 2)).astype(np.float32)
    remaining_mines = np.clip(float(mines) - flagged_count, 0.0, unopened_count)
    mine_density = np.where(
        unopened_count > 0,
        remaining_mines / np.maximum(unopened_count, 1.0),
        0.0,
    )

    channels = [(visibles == n) for n in range(9)]
    channels.append(unopened)
    channels.append(flagged)
    channels.append(np.ones((batch_size, rows, cols), dtype=np.float32))
    channels.append(np.broadcast_to(mine_density[:, None, None], (batch_size, rows, cols)))
    return np.stack(channels, axis=1).astype(np.float32)


def encode_state(visible, mines=None):
    return encode_batch(visible[None], mines)[0]


class MinesweeperCNN(nn.Module):
    def __init__(self, num_filters=64, default_mines=10):
        super().__init__()
        self.num_filters = num_filters
        self.default_mines = int(default_mines)
        self.net = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(num_filters, 1, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        p_rem = x[:, DENSITY_CHANNEL].flatten(1).clamp(1e-5, 1.0 - 1e-5)
        prior_logit = torch.log(p_rem / (1.0 - p_rem))
        return prior_logit + self.net(x).flatten(1)


def save_checkpoint(path, model, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "num_filters": model.num_filters, "mode": list(mode)},
        path,
    )


def load_model(mode, path=None, device=None):
    path = Path(path or latest_weights(mode) or default_weights_path(mode))
    device = device or get_device()
    if not path.exists():
        raise FileNotFoundError(f"No trained weights found at {path}.\nTrain first with: python ai/cnn_ai.py")

    _, _, mines = mode
    ckpt = torch.load(path, map_location=device, weights_only=True)
    is_checkpoint = isinstance(ckpt, dict) and "state_dict" in ckpt
    state = ckpt["state_dict"] if is_checkpoint else ckpt
    num_filters = ckpt.get("num_filters", 64) if is_checkpoint else 64

    model = MinesweeperCNN(num_filters=num_filters, default_mines=mines).to(device)
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        raise RuntimeError(
            f"{path.name} uses an older incompatible architecture. "
            f"Retrain once with: python ai/cnn_ai.py"
        ) from err
    model.eval()
    return model


def predict_batch_probs(model, visibles, device, mines=None):
    if mines is None:
        mines = getattr(model, "default_mines", None)
    x = encode_batch(visibles, mines)
    with torch.inference_mode():
        probs = torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()
    return x, probs.reshape(visibles.shape)


def predict_mine_probs(model, visible, device, mines=None):
    _, probs = predict_batch_probs(model, visible[None], device, mines)
    return probs[0]


def best_moves(model, visibles, device, mines=None):
    x, probs = predict_batch_probs(model, visibles, device, mines)
    masked = np.where(visibles == UNOPENED, probs, np.inf).reshape(len(visibles), -1)
    return x, np.argmin(masked, axis=1)


def select_action(model, visible, device, mines=None):
    _, best = best_moves(model, visible[None], device, mines)
    idx = int(best[0])
    cols = visible.shape[1]
    return idx // cols, idx % cols


def _train_seed(rng):
    return rng.randrange(TRAIN_SEED_START, MAX_SEED)


def collect_samples(
    model,
    mode,
    sample_size,
    device,
    rng,
    num_envs=32,
    eps=0.10,
    max_steps_per_game=2,
):
    model.eval()
    rows, cols, mines = mode
    games = [MinesweeperGame(mode, seed=_train_seed(rng)) for _ in range(num_envs)]
    ep_buffers = [[] for _ in range(num_envs)]
    states, targets = [], []

    while len(states) < sample_size:
        for g in games:
            # A first click can win instantly. Keep restarting until the game is
            # in progress, because a freshly reset game has true_board = None.
            while g.first_click:
                g.step((rng.randrange(rows), rng.randrange(cols)))
                if g.done:
                    g.reset(seed=_train_seed(rng))

        visibles = np.array([g.visible for g in games])
        x, best = best_moves(model, visibles, device, mines)

        for i, g in enumerate(games):
            target = (g.true_board == HAS_MINE).astype(np.float32).ravel()
            ep_buffers[i].append((x[i], target))

            if rng.random() < eps:
                unopened = np.flatnonzero(g.visible.ravel() == UNOPENED)
                idx = int(unopened[rng.randrange(len(unopened))])
            else:
                idx = int(best[i])

            g.step((idx // cols, idx % cols))
            if g.done:
                chosen = rng.sample(ep_buffers[i], min(len(ep_buffers[i]), max_steps_per_game))
                for s_item, t_item in chosen:
                    states.append(s_item)
                    targets.append(t_item)
                ep_buffers[i].clear()
                g.reset(seed=_train_seed(rng))

    return np.array(states[:sample_size]), np.array(targets[:sample_size])


def masked_bce(logits, targets, unopened):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (loss * unopened).sum() / unopened.sum().clamp(min=1.0)


def fit_on_samples(model, optimizer, states, targets, batch_size, epochs, device):
    model.train()
    x = torch.from_numpy(states).to(device)
    y = torch.from_numpy(targets).to(device)
    total, batches = 0.0, 0
    for _ in range(epochs):
        order = torch.randperm(len(x), device=device)
        for i in range(0, len(x), batch_size):
            idx = order[i:i + batch_size]
            batch_x = x[idx]
            loss = masked_bce(model(batch_x), y[idx], batch_x[:, UNOPENED_CHANNEL].flatten(1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
            batches += 1
    return total / batches


def evaluate_agent(model, mode, device=None, games=500, seed_start=VAL_SEED_START):
    device = device or get_device()
    rows, cols, mines = mode
    first_move = (rows // 2, cols // 2)

    envs = [MinesweeperGame(mode, seed=seed_start + i) for i in range(games)]
    for g in envs:
        g.step(first_move)

    model.eval()
    while True:
        active = [g for g in envs if not g.done]
        if not active:
            break
        visibles = np.array([g.visible for g in active])
        _, best = best_moves(model, visibles, device, mines)
        for g, idx in zip(active, best):
            g.step((int(idx) // cols, int(idx) % cols))

    return 100.0 * sum(g.won for g in envs) / games


def _start_log(log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["update", "elapsed_sec", "loss", "val_win_rate", "best_val_win_rate"])


def _append_log(log_path, update, elapsed, loss, win_rate, best):
    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([
            update,
            round(elapsed, 2),
            round(loss, 5),
            "" if win_rate is None else round(win_rate, 2),
            "" if best < 0 else round(best, 2),
        ])


def _read_progress(log_path):
    if not Path(log_path).exists():
        return 0, 0.0
    with open(log_path, "r") as f:
        rows = list(csv.reader(f))
    return (int(rows[-1][0]), float(rows[-1][1])) if len(rows) > 1 else (0, 0.0)


def train_agent(
    mode,
    updates=300,
    sample_size=2048,
    buffer_size=16384,
    train_samples=4096,
    batch_size=64,
    epochs=2,
    lr=5e-4,
    num_filters=64,
    eval_every=10,
    val_games=500,
    test_games=1000,
    weights_path=None,
    log_path=None,
    resume=False,
    on_status=None,
    on_snapshot=None,
    val_seed=VAL_SEED_START,
    test_seed=TEST_SEED_START,
):
    _, _, mines = mode
    weights_path = Path(weights_path or default_weights_path(mode))
    log_path = Path(log_path or default_log_path(mode))
    device = get_device()
    rng = random.Random()
    report = on_status or (lambda msg: print(msg, flush=True))

    if resume and weights_path.exists():
        model = load_model(mode, weights_path, device)
        best_win_rate = evaluate_agent(model, mode, device, val_games, val_seed)
        start_update, time_offset = _read_progress(log_path)
        if not log_path.exists():
            _start_log(log_path)
        lr = min(lr, 2e-4)
        report(f"Resumed at update {start_update} | Win rate: {best_win_rate:.1f}%")
        if on_snapshot:
            on_snapshot(model, start_update, 0.0, best_win_rate, device)
    else:
        model = MinesweeperCNN(num_filters=num_filters, default_mines=mines).to(device)
        best_win_rate, start_update, time_offset = -1.0, 0, 0.0
        _start_log(log_path)
        report(f"Training Fully Convolutional MinesweeperCNN (filters={num_filters}) on {device} -> {RESULTS_DIR}...")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    replay_states = deque(maxlen=buffer_size)
    replay_targets = deque(maxlen=buffer_size)
    t0 = time.perf_counter()

    for step in range(1, updates + 1):
        update = start_update + step

        new_s, new_t = collect_samples(model, mode, sample_size, device, rng)
        replay_states.extend(new_s)
        replay_targets.extend(new_t)

        draw = min(len(replay_states), train_samples)
        idxs = rng.sample(range(len(replay_states)), draw)
        states = np.array([replay_states[i] for i in idxs])
        targets = np.array([replay_targets[i] for i in idxs])

        avg_loss = fit_on_samples(model, optimizer, states, targets, batch_size, epochs, device)
        elapsed = time_offset + (time.perf_counter() - t0)

        win_rate = None
        if step == 1 or step % eval_every == 0 or step == updates:
            win_rate = evaluate_agent(model, mode, device, val_games, val_seed)
            note = ""
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                save_checkpoint(weights_path, model, mode)
                note = "   Saved"
            report(
                f"Update {update}   |   {elapsed:.1f} s   |   Loss {avg_loss:.4f}   |   "
                f"Win rate {win_rate:.1f}% (best {best_win_rate:.1f}%){note}"
            )
            if on_snapshot:
                on_snapshot(model, update, avg_loss, win_rate, device)
        elif on_status or step % 10 == 0:
            report(f"Update {update}   |   {elapsed:.1f} s   |   Loss {avg_loss:.4f}   |   Best win rate {best_win_rate:.1f}%")

        _append_log(log_path, update, elapsed, avg_loss, win_rate, best_win_rate)

    model = load_model(mode, weights_path, device)
    test_win_rate = evaluate_agent(model, mode, device, test_games, test_seed)
    report(
        f"Done ({updates} updates in {time.perf_counter() - t0:.1f}s) | "
        f"Best win rate: {best_win_rate:.1f}% | Test win rate: {test_win_rate:.1f}%"
    )
    return model


if __name__ == "__main__":
    mode_name = sys.argv[1] if len(sys.argv) > 1 else "Beginner"
    train_agent(mode=MODES[mode_name], updates=300, eval_every=10, resume=True)