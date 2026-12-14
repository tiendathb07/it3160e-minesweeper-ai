"""CSP vs Hybrid on each board: accuracy and speed on the same seeded boards."""
import matplotlib.pyplot as plt

from compare_common import AIS, COLORS, collect, compare, make_parser, save_csv, save_plot, verdicts


def main():
    args = make_parser(__doc__, games=500).parse_args()
    rows = collect(args.modes, args.games, args.seed, args.weights)
    results = {m: compare([r for r in rows if r["board"] == m]) for m in args.modes}

    table = []
    for mode, stats in results.items():
        accuracy, speed = verdicts(stats)
        print(f"\n{mode} ({args.games} boards)")
        for ai in AIS:
            s = stats[ai]
            print(f"  {ai:<7}{s['win_rate']:5.1f}% ({s['wins']}/{s['games']})  "
                  f"{s['sec_per_game']:.4f} s/game  {s['ms_per_move']:.2f} ms/move")
            table.append(dict(board=mode, ai=ai, **s, **stats["paired"]))
        print(f"  Accuracy: {accuracy}\n  Speed: {speed}")
    save_csv("csp_vs_hybrid_modes", table)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    width = 0.38
    only = {"CSP": "only_csp", "Hybrid": "only_hybrid"}
    for j, ai in enumerate(AIS):
        xs = [i + (j - 0.5) * width for i in range(len(args.modes))]
        stats = [results[m][ai] for m in args.modes]
        yerr = [[s["win_rate"] - s["ci_lo"] for s in stats], [s["ci_hi"] - s["win_rate"] for s in stats]]
        axes[0].bar(xs, [s["win_rate"] for s in stats], width, yerr=yerr, capsize=3, color=COLORS[ai], label=ai)
        axes[1].bar(xs, [s["ms_per_move"] for s in stats], width, color=COLORS[ai], label=ai)
        axes[2].bar(xs, [results[m]["paired"][only[ai]] for m in args.modes], width, color=COLORS[ai], label=ai)
    for ax, title, ylabel in zip(axes, ("Win rate", "Time per move", "Boards won by only one AI"),
                                 ("Win rate (%)", "Time (ms)", "Boards")):
        ax.set_xticks(range(len(args.modes)), args.modes)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    save_plot(fig, "csp_vs_hybrid_modes")


if __name__ == "__main__":
    main()
