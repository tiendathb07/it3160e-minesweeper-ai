# Exact Constraint Search and Convolutional Neural Networks for Solving Minesweeper

[![Course](https://img.shields.io/badge/Course-IT3160E%20Intro%20to%20AI-000080.svg)](#course--team-information)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](#installation)
[![Report](https://img.shields.io/badge/Report-PDF-B31B1B.svg)](https://drive.google.com/file/d/14B0Tc62Wwm7t-hW1lszy-KB7dC9sMKGw/view?usp=drivesdk)
[![Slides](https://img.shields.io/badge/Slides-PPTX%20%7C%20PDF-D24726.svg)](https://drive.google.com/file/d/18qiKtya9w5FJ0N68nj9f69pYSVBx1Bqp/view?usp=drivesdk)

A comparative study and desktop application evaluating symbolic constraint satisfaction, convolutional neural networks, and a neuro-symbolic hybrid for solving Minesweeper under partial observability.

- Project report: [Group11_Report.pdf](https://drive.google.com/file/d/14B0Tc62Wwm7t-hW1lszy-KB7dC9sMKGw/view?usp=drivesdk)
- Presentation slides: [Group11_Slides.pptx](https://drive.google.com/file/d/18qiKtya9w5FJ0N68nj9f69pYSVBx1Bqp/view?usp=drivesdk) | [Group11_Slides.pdf](https://drive.google.com/file/d/1kczxqoJizerjtctb1NV5N03Sx5Yt3hLD/view?usp=drivesdk)

---

## Course & Team Information

- Institution: Hanoi University of Science and Technology (HUST), School of Information and Communication Technology (SoICT)
- Course: IT3160E: Introduction to Artificial Intelligence (Class ID: `176273`, Semester `20261`)
- Lecturer: Dr. Đàm Quang Tuấn

### Group 11 Members

| No. | Full Name | Student ID |
| :-: | :--- | :---: |
| 1 | Lại Tiến Đạt | 202516535 |
| 2 | Hoàng Quang Bách | 202516642 |
| 3 | Nguyễn Minh Bảo | 202516644 |
| 4 | Nguyễn Hoàng Bảo | 202516643 |
| 5 | Nguyễn Ngọc Minh Châu | 202516529 |

---

## Overview

Minesweeper is modeled as a finite-horizon partially observable Markov decision process (POMDP) on an $H \times W$ grid containing $M$ hidden mines, with a guaranteed $3 \times 3$ safe zone around the first click. When local clues uniquely constrain neighboring tiles, logical deduction can find safe moves with certainty; when multiple hidden mine layouts remain consistent with all revealed clues, the agent must estimate mine probabilities and choose the lowest-risk cell.

This repository implements three decision-making agents and a `tkinter` desktop interface:

1. Exact Constraint Search (`MinesweeperCSP` in `ai/csp_ai.py`)
   - Extracts linear equality constraints from revealed clue tiles and simplifies them to a fixpoint using single-point elimination and strict subset subtraction ($A \subset B$).
   - Partitions the active frontier into independent connected components via breadth-first search and enumerates valid mine assignments per component using node-bounded backtracking (`max_nodes = 200,000`).
   - Computes exact posterior mine probabilities across both frontier and unobserved interior cells by convolving component mine-count distributions and weighting each configuration by $\binom{I}{M - F - k}$.
   - Selects provably safe tiles ($p_{r,c} = 0$) whenever available, and breaks probability ties toward cells with the fewest unopened neighbors.

2. Fully Convolutional Neural Network (`MinesweeperCNN` in `ai/cnn_ai.py`)
   - Encodes the visible board state into a 13-channel tensor $X \in [0, 1]^{13 \times H \times W}$ containing 9 one-hot channels for revealed clues `0–8`, an unopened tile mask, a flag mask, a constant valid-board indicator for edge detection, and a global remaining mine-density plane $p_{\text{rem}}$.
   - Processes the input with 6 resolution-preserving $3 \times 3$ convolutional layers (`64` filters, ReLU activations) followed by a zero-initialized $1 \times 1$ output layer (`192,257` parameters total) added as a residual correction to the global log-odds prior $\log\frac{p_{\text{rem}}}{1 - p_{\text{rem}}}$. Because there are no dense flattening layers, a single model runs on any board size.
   - Trains online against ground-truth mine maps from the simulator using AdamW and masked binary cross-entropy loss across disjoint random seed intervals (`train >= 1,000,000`, `val = 10,000..10,499`, `test = 20,000+`).

3. Hybrid (`MinesweeperAIHybrid` in `ai/hybrid_ai.py`)
   - Subclasses `MinesweeperCSP` to execute exact constraint reduction and component enumeration first, preserving 100% logical soundness whenever a deterministic safe move exists.
   - Delegates only underdetermined board states to `MinesweeperCNN` to pick the unopened, unflagged tile with the lowest predicted mine risk.

4. Desktop GUI and Live Inspector (`App.py`, `ui/ui_common.py`, `ui/cnn_visualizer.py`)
   - Provides a classic Windows-style Minesweeper interface supporting manual play (`F2` reset, deterministic seed replay, and custom board dimensions), AI autoplay with continuous risk heatmaps (`green` to `red`) and translucent ground-truth mine overlays, live CNN training inspection with periodic checkpoint game replays, and training log charts and tables.

---

## Installation

1. Clone the repository and enter the project directory:
   ```bash
   git clone [https://github.com/tiendathb07/it3160e-minesweeper-ai.git](https://github.com/tiendathb07/it3160e-minesweeper-ai.git)
   cd it3160e-minesweeper-ai
   ```

2. Install the required Python packages (Python 3.10 or newer):
   ```bash
   pip install torch numpy matplotlib
   ```
   On Linux distributions where `tkinter` is packaged separately from Python, also install `python3-tk` (for example, `sudo apt install python3-tk`).

---

## Usage

### Launching the Desktop Application

Start the main menu from the repository root:
```bash
python App.py
```

The main menu opens four tools:
- Play: Play Minesweeper manually on Beginner (`9x9`, 10 mines), Intermediate (`16x16`, 40 mines), Expert (`16x30`, 99 mines), or a custom grid size. You can press `F2` to reset at any time or specify a numeric seed to replay an exact board.
- Autoplay: Choose `MinesweeperCSP`, `MinesweeperCNN`, or `MinesweeperAIHybrid` and step through or autoplay an episode while inspecting per-cell mine probabilities, safe-cell highlights, and the hidden mine overlay.
- Train CNN: Launch online oracle-supervised training for a chosen difficulty preset and watch checkpoint snapshots play sample boards in real time as the predicted risk heatmap converges.
- Results: Open any training log (`.csv`) from `training_results/` to plot validation win rate and masked binary cross-entropy loss across updates or browse the logged metrics in a table.

### Running Evaluation Benchmarks

Run the paired comparison scripts from the repository root to reproduce the experimental tables and figures:
```bash
# Paired comparison of CSP vs. Hybrid across Beginner, Intermediate, and Expert (1,000 seeds per mode)
python -m tests.test_csp_vs_hybrid_modes

# Board-size scaling benchmark from 9x9 to 32x32 at 15% mine density
python -m tests.test_csp_vs_hybrid_large

# Aggregate benchmark results into cross-mode summary tables and plots
python -m tests.test_csp_vs_hybrid_summary
```

Saved model weights (`.pt`), training telemetry logs (`.csv`), and generated benchmark figures are written to `training_results/`.

---

## Repository Structure

```text
it3160e-minesweeper-ai/
├── App.py                            # Main Tkinter GUI launcher (Play, Autoplay, Train CNN, Results)
├── env/
│   └── minesweeper.py                # Difficulty presets (MODES), BoardGenerator, and MinesweeperGame POMDP
├── ai/
│   ├── csp_ai.py                     # MinesweeperCSP exact constraint reduction, enumeration, and probability solver
│   ├── cnn_ai.py                     # MinesweeperCNN 13-channel encoder, model, training loop, and evaluation
│   └── hybrid_ai.py                  # MinesweeperAIHybrid combining CSP deduction with CNN risk guessing
├── ui/
│   ├── ui_common.py                  # Beveled board canvas, step-by-step replay widget, and AI wrappers
│   └── cnn_visualizer.py             # Live CNN training visualizer with periodic checkpoint game replays
├── assets/
│   └── icons.py                      # Procedural vector flag and mine renderers
├── tests/
│   ├── compare_common.py             # Paired evaluation harness, Wilson confidence intervals, McNemar tests, and plotting
│   ├── test_csp_vs_hybrid_modes.py   # Paired CSP vs. Hybrid benchmark on Beginner, Intermediate, and Expert
│   ├── test_csp_vs_hybrid_large.py   # Board-size scaling benchmark (9x9 to 32x32 at 15% mine density)
│   └── test_csp_vs_hybrid_summary.py # Aggregated cross-mode comparison table and charts
└── training_results/                 # Saved model checkpoints (.pt), training logs (.csv), and figures
```
