# Exact Constraint Search and Convolutional Neural Networks for Solving Minesweeper

[![Course](https://img.shields.io/badge/Course-IT3160E%20Intro%20to%20AI-000080.svg)](#course--team-information)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](#installation)
[![Report](https://img.shields.io/badge/Report-PDF-B31B1B.svg)](https://drive.google.com/file/d/14B0Tc62Wwm7t-hW1lszy-KB7dC9sMKGw/view?usp=drivesdk)
[![Slides](https://img.shields.io/badge/Slides-PPTX%20%7C%20PDF-D24726.svg)](https://drive.google.com/file/d/18qiKtya9w5FJ0N68nj9f69pYSVBx1Bqp/view?usp=drivesdk)

A comparative study and interactive desktop suite evaluating **symbolic constraint satisfaction**, **deep convolutional neural networks**, and **neuro-symbolic hybridization** for solving Minesweeper under partial observability.

- **Project Report:** [Group11_Report.pdf](https://drive.google.com/file/d/14B0Tc62Wwm7t-hW1lszy-KB7dC9sMKGw/view?usp=drivesdk)
- **Presentation Slides:** [Group11_Slides.pptx](https://drive.google.com/file/d/18qiKtya9w5FJ0N68nj9f69pYSVBx1Bqp/view?usp=drivesdk) | [Group11_Slides.pdf](https://drive.google.com/file/d/1kczxqoJizerjtctb1NV5N03Sx5Yt3hLD/view?usp=drivesdk)

---

## Course & Team Information

- **Institution:** Hanoi University of Science and Technology (HUST) — School of Information and Communication Technology (SoICT)
- **Course:** IT3160E — Introduction to Artificial Intelligence (Class ID: `176273`, Semester `20261`)
- **Lecturer:** Dr. Đàm Quang Tuấn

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

Minesweeper is formulated as a finite-horizon **Partially Observable Markov Decision Process (POMDP)** on an $H \times W$ grid with $M$ hidden mines and guaranteed $3 \times 3$ first-click safety. This repository implements and benchmarks three distinct decision-making paradigms alongside a classic `tkinter` visualization suite:

1. **Exact Constraint Search (`MinesweeperCSP` in `ai/csp_ai.py`)**
   - Extracts local frontier constraints from revealed clue tiles and simplifies them to a fixpoint using trivial rules and subset subtraction ($A \subset B$).
   - Decomposes the frontier into independent connected components via BFS and enumerates valid mine assignments per component with node-bounded backtracking (`max_nodes = 200,000`).
   - Computes exact marginal mine probabilities across the entire board—including unobserved interior cells—by convolving component mine-count polynomials and weighting configurations by $\binom{I}{M - F - k}$.
   - Selects provably safe cells ($p_{r,c} = 0$) first, breaking ties toward cells with the fewest unopened neighbors.

2. **Fully Convolutional Neural Network (`MinesweeperCNN` in `ai/cnn_ai.py`)**
   - Encodes the visible board state into a **13-channel tensor** $X \in [0, 1]^{13 \times H \times W}$: 9 one-hot channels for revealed clues `0–8`, an unopened mask, a flag mask, a constant border/bias plane, and a global remaining mine-density plane $p_{\text{rem}}$.
   - Uses a translation-equivariant **6-layer $3 \times 3$ Conv2d + ReLU backbone** (`64` filters) followed by a zero-initialized $1 \times 1$ output head (`192,257` parameters) added as a residual correction to the global log-odds prior $\log\frac{p_{\text{rem}}}{1 - p_{\text{rem}}}$.
   - Trained via online oracle-supervised replay (`AdamW`, masked binary cross-entropy loss) with disjoint seed partitions (`train >= 1,000,000`, `val = 10,000..10,499`, `test = 20,000+`).

3. **Neuro-Symbolic Hybrid (`MinesweeperAIHybrid` in `ai/hybrid_ai.py`)**
   - Subclasses `MinesweeperCSP` to preserve $100\%$ logical soundness whenever deterministic deductions exist, while replacing the hand-crafted tie-breaking/guessing heuristic with `MinesweeperCNN` risk predictions on ambiguous states.

4. **Desktop GUI & Live Inspector (`App.py`, `ui/ui_common.py`, `ui/cnn_visualizer.py`)**
   - Classic beveled Windows-style Minesweeper interface supporting human play (`F2` reset, deterministic seed replay, custom board dimensions), AI Autoplay with continuous risk heatmaps (`green -> yellow -> red`) and X-ray mine overlays, real-time CNN training inspection, and training log plots/tables.

---

## Repository Structure

```text
it3160e-minesweeper-ai/
├── App.py                            # Main Tkinter GUI launcher (Play, Autoplay, Train CNN, Results)
├── env/
│   └── minesweeper.py                # Difficulty presets (MODES), BoardGenerator, MinesweeperGame POMDP
├── ai/
│   ├── csp_ai.py                     # MinesweeperCSP exact constraint reduction, enumeration & probability solver
│   ├── cnn_ai.py                     # MinesweeperCNN 13-channel encoder, model, training loop & evaluation
│   └── hybrid_ai.py                  # MinesweeperAIHybrid combining CSP deduction with CNN risk guessing
├── ui/
│   ├── ui_common.py                  # Beveled board canvas, step-by-step Replay widget & AI wrappers
│   └── cnn_visualizer.py             # Live CNN training visualizer with periodic checkpoint game replays
├── assets/
│   └── icons.py                      # Procedural vector flag and mine renderers
├── tests/
│   ├── compare_common.py             # Paired evaluation harness, Wilson CIs, McNemar tests & plotting
│   ├── test_csp_vs_hybrid_modes.py   # Paired CSP vs. Hybrid benchmark on Beginner, Intermediate & Expert
│   ├── test_csp_vs_hybrid_large.py   # Board-size scaling benchmark (9x9 to 32x32 at 15% mine density)
│   └── test_csp_vs_hybrid_summary.py # Aggregated cross-mode comparison table and charts
└── training_results/                 # Saved model checkpoints (.pt), training logs (.csv), and figures
