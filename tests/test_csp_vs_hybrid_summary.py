"""CSP vs Hybrid averaged over all modes. Reuses the games from test_csp_vs_hybrid_modes.py."""
import matplotlib.pyplot as plt
import numpy as np

from compare_common import AIS, COLORS, collect, compare, load_games, make_parser, save_csv, save_plot, verdicts


def main():
    parser = make_parser(__doc__, games=500)
    parser.add_argument("--rerun", action="store_true", help="play the games again instead of reusing saved ones")
    args = parser.parse_args()
    rows = None if args.rerun else load_games(args.modes, args.games, args.seed)
    if rows is None:
        rows = collect(args.modes, args.games, args.seed, args.weights)
    else:
        print("Reusing saved games.")

    per_mode = {m: compare([r for r in rows if r["board"] == m]) for m in args.modes}
    keys = ("win_rate", "sec_per_game", "ms_per_move")
    average = {ai: {k: float(np.mean([per_mode[m][ai][k] for m in args.modes])) for k in keys} for ai in AIS}
    overall = compare(rows)

    print(f"\n{'':<14}{'':<8}{'win rate':>10}{'s/game':>10}{'ms/move':>10}")
    table = []
    for name, stats in [*per_mode.items(), ("Average", average)]:
        for ai in AIS:
            s = stats[ai]
            print(f"{name:<14}{ai:<8}{s['win_rate']:9.1f}%{s['sec_per_game']:10.4f}{s['ms_per_move']:10.2f}")
            table.append(dict(board=name, ai=ai, win_rate=s["win_rate"], sec_per_game=s["sec_per_game"], ms_per_move=s["ms_per_move"]))
    accuracy, speed = verdicts(dict(paired=overall["paired"], **average))
    print(f"\nAccuracy over all boards: {accuracy}\nSpeed on average: {speed}")
    save_csv("csp_vs_hybrid_summary", table)

    names = [*args.modes, "Average"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.38
    for j, ai in enumerate(AIS):
        xs = [i + (j - 0.5) * width for i in range(len(names))]
        for ax, key in zip(axes, ("win_rate", "ms_per_move")):
            ax.bar(xs, [per_mode[m][ai][key] for m in args.modes] + [average[ai][key]], width, color=COLORS[ai], label=ai)
    for ax, title, ylabel in zip(axes, ("Win rate", "Time per move"), ("Win rate (%)", "Time (ms)")):
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    save_plot(fig, "csp_vs_hybrid_summary")


if __name__ == "__main__":
    main()
