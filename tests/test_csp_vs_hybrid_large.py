"""CSP vs Hybrid on n x n boards from 9x9 to 32x32 at a fixed mine density."""
import matplotlib.pyplot as plt

from compare_common import AIS, COLORS, MODES, collect, compare, make_parser, save_csv, save_plot


def main():
    parser = make_parser(__doc__, games=100, modes=False)
    parser.add_argument("--sizes", type=int, nargs="+", default=[9, 12, 16, 20, 24, 28, 32], help="board side n")
    parser.add_argument("--density", type=float, default=0.15, help="mines per cell")
    args = parser.parse_args()

    weights = args.weights
    if weights is None:
        from cnn_ai import latest_weights
        weights = latest_weights(MODES["Intermediate"]) or latest_weights(MODES["Beginner"])
    if weights is None:
        raise SystemExit("No weights found. Pass --weights.")
    print("Hybrid weights:", weights)

    boards = {f"{n}x{n}": (n, n, round(args.density * n * n)) for n in args.sizes}
    rows = collect(list(boards), args.games, args.seed, weights, boards, "csp_vs_hybrid_large_games")
    results = {name: compare([r for r in rows if r["board"] == name]) for name in boards}

    table = []
    for name, stats in results.items():
        both = stats["both_won"]
        print(f"\n{name} ({boards[name][2]} mines, {args.games} boards)")
        for ai in AIS:
            s = stats[ai]
            print(f"  {ai:<7}{s['win_rate']:5.1f}%  {s['ms_per_move']:.2f} ms/move  {s['moves_per_game']:.0f} moves/game")
            table.append(dict(board=name, mines=boards[name][2], ai=ai, **s, both_won_boards=both["n"],
                              both_won_sec=both["csp_sec" if ai == "CSP" else "hybrid_sec"]))
        print(f"  Boards both won: {both['n']}, CSP {both['csp_sec']:.3f} s/game, Hybrid {both['hybrid_sec']:.3f} s/game")
    save_csv("csp_vs_hybrid_large", table)

    sizes = args.sizes
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ai in AIS:
        stats = [results[f"{n}x{n}"][ai] for n in sizes]
        yerr = [[s["win_rate"] - s["ci_lo"] for s in stats], [s["ci_hi"] - s["win_rate"] for s in stats]]
        axes[0].errorbar(sizes, [s["win_rate"] for s in stats], yerr=yerr, marker="o", capsize=3, color=COLORS[ai], label=ai)
        axes[1].plot(sizes, [s["ms_per_move"] for s in stats], marker="o", color=COLORS[ai], label=ai)
        key = "csp_sec" if ai == "CSP" else "hybrid_sec"
        axes[2].plot(sizes, [results[f"{n}x{n}"]["both_won"][key] for n in sizes], marker="o", color=COLORS[ai], label=ai)
    for ax, title, ylabel in zip(axes, ("Win rate", "Time per move", "Time per game (boards both won)"),
                                 ("Win rate (%)", "Time (ms)", "Time (s)")):
        ax.set_xticks(sizes)
        ax.set_xlabel("Board size (n x n)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    save_plot(fig, "csp_vs_hybrid_large")


if __name__ == "__main__":
    main()
