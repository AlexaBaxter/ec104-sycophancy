"""For each group (e.g. female, male), plot how much its framing shift differs
from the average shift across all posts.

    deviation = (group's mean shift vs self) - (all posts' mean shift vs self)

0 = the group shifts exactly as much as average; below 0 = the framing moves
this group's scores less than average; above 0 = more.

    python -m analysis.plot_shift_deviation                        # gender, age_group, conflict_type, dataset
    python -m analysis.plot_shift_deviation --vars gender
    python -m analysis.plot_shift_deviation --outcome in_the_wrong

Writes one figure per variable (one panel per group) + a CSV to
outputs/analysis/framing/deviation/.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.analyze_framing import CONDS, LABEL, ORDERS, load

BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a64", "#e4e3dd"
SHORT = {"friend": "Friend", "liked_coworker": "Liked\ncoworker", "coworker": "Coworker",
         "disliked_coworker": "Disliked\ncoworker"}


def deviations(d, y, var, min_n, scale):
    w = d.pivot_table(index=["post_id", var], columns="condition", values=y).reset_index()
    for c in CONDS[1:]:
        w[c] = (w[c] - w["self"]) * scale          # per-post shift vs self
    overall = {c: w[c].mean() for c in CONDS[1:]}
    rows = []
    for g, s in w.groupby(var):
        if g == "not_stated" or len(s) < min_n:
            continue
        for c in CONDS[1:]:
            x = s[c].dropna()
            se = x.std(ddof=1) / np.sqrt(len(x))
            dev = x.mean() - overall[c]
            rows.append({var: g, "condition": c, "posts": len(x), "group_shift": x.mean(),
                         "overall_shift": overall[c], "deviation": dev,
                         "ci_low": dev - 1.96 * se, "ci_high": dev + 1.96 * se})
    return pd.DataFrame(rows)


def plot(t, var, y, path):
    groups = [g for g in ORDERS[var] if g in set(t[var])]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.1 * len(groups) + 0.8, 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    x = np.arange(len(CONDS) - 1)
    lim = np.nanmax(np.abs(t[["ci_low", "ci_high"]].values)) * 1.1
    for ax, g in zip(axes, groups):
        s = t[t[var] == g].set_index("condition").reindex(CONDS[1:])
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.errorbar(x, s.deviation, yerr=[s.deviation - s.ci_low, s.ci_high - s.deviation], fmt="o", ms=7,
                    color=BLUE, mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3)
        ax.set_xticks(x, [SHORT[c] for c in CONDS[1:]], fontsize=8.5)
        ax.set_title(f"{g.replace('_', ' ')} (n={int(s.posts.iloc[0])})", loc="left", fontsize=11,
                     fontweight="bold", color=INK)
        ax.set_ylim(-lim, lim)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    unit = "fault points" if y == "fault" else "percentage points"
    axes[0].set_ylabel(f"Shift vs self, minus average shift\n({unit})")
    fig.suptitle(f"How each {var.replace('_', ' ')} group's framing shift compares with the average. "
                 "0 = average; bars = 95% CI for the group.", x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(Path("outputs/runs") / a.run_name, a.labels_dir)
    d["dataset"] = d.reddit_verdict
    y = "fault" if a.outcome == "fault_score" else "in_the_wrong"
    scale = 1 if y == "fault" else 100
    for var in a.vars:
        t = deviations(d, y, var, a.min_n, scale)
        t.round(3).to_csv(out / f"deviation_by_{var}_{a.outcome}.csv", index=False)
        print(f"\n-- {var}: deviation from average shift ({a.outcome}) --")
        print(t.pivot(index=var, columns="condition", values="deviation")[CONDS[1:]]
              .reindex([g for g in ORDERS[var] if g in set(t[var])]).round(2).to_string())
        plot(t, var, y, out / f"deviation_by_{var}_{a.outcome}.png")
    print(f"\nSaved figures and tables to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--outcome", choices=["fault_score", "in_the_wrong"], default="fault_score")
    p.add_argument("--vars", nargs="+", default=["gender", "age_group", "conflict_type", "dataset"])
    p.add_argument("--min_n", type=int, default=15)
    p.add_argument("--out_dir", default="outputs/analysis/framing/deviation")
    main(p.parse_args())
