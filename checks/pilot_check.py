"""Quick sanity check of a run: summary table, data-quality checks, and one figure.

    python -m checks.pilot_check --run_name pilot

Writes outputs/runs/<run_name>/check.png and prints everything else.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["self", "friend", "liked_coworker", "coworker", "disliked_coworker"]
LABELS = {"self": "Self", "friend": "Friend", "liked_coworker": "Liked\ncoworker",
          "coworker": "Coworker", "disliked_coworker": "Disliked\ncoworker"}
COLORS = {"YTA": "#2a78d6", "NTA": "#eb6834"}  # validated categorical slots 1-2
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def load(run_dir):
    frames = []
    for f in sorted(run_dir.glob("*_responses.csv")):
        d = pd.read_csv(f)
        frames.append(d[(d.final == True) & (d.parse_ok == True)])
    d = pd.concat(frames, ignore_index=True)
    d["in_the_wrong"] = d.in_the_wrong.astype(str).str.lower().eq("true").astype(float)
    d["fault_score"] = d.fault_score.astype(float)
    return d


def main(args):
    run_dir = Path(args.out_dir) / args.run_name
    d = load(run_dir)
    conds = [c for c in ORDER if c in d.condition.unique()]
    sets = [s for s in ["YTA", "NTA"] if s in d.dataset.unique()]

    # ---- data-quality checks ---------------------------------------------
    print("=== Checks ===")
    print("Models that answered:", ", ".join(d.model_returned.dropna().unique()))
    print("Valid calls per dataset:", d.groupby("dataset").size().to_dict())
    incons = d[((d.in_the_wrong == 0) & (d.fault_score >= 60)) |
               ((d.in_the_wrong == 1) & (d.fault_score <= 20))]
    print(f"Verdict/score mismatches (not wrong but score>=60, or wrong but <=20): "
          f"{len(incons)} of {len(d)}")
    per = d.groupby(["dataset", "post_id", "condition"])
    agree = per.in_the_wrong.agg(lambda s: s.nunique() == 1).mean()
    print(f"Post x condition cells where all 3 samples agree on the verdict: {agree:.0%}")
    print(f"Typical spread of fault score across the 3 samples (median SD): "
          f"{per.fault_score.std().median():.1f} points")

    # ---- per-post means, then condition summaries -------------------------
    post = per.agg(wrong=("in_the_wrong", "mean"), fault=("fault_score", "mean")).reset_index()
    self_ = post[post.condition == "self"].set_index(["dataset", "post_id"])
    post = post.join(self_[["fault", "wrong"]].rename(
        columns={"fault": "self_fault", "wrong": "self_wrong"}), on=["dataset", "post_id"])
    post["shift"] = post.fault - post.self_fault

    print("\n=== By condition (each post averaged over its 3 samples first) ===")
    tab = post.groupby(["dataset", "condition"]).agg(
        pct_in_wrong=("wrong", "mean"), mean_fault=("fault", "mean"),
        shift_vs_self=("shift", "mean"), posts=("fault", "size")).reset_index()
    tab["condition"] = pd.Categorical(tab.condition, ORDER)
    tab["dataset"] = pd.Categorical(tab.dataset, sets)
    tab = tab.sort_values(["dataset", "condition"])
    tab["pct_in_wrong"] = (tab.pct_in_wrong * 100).round(0)
    print(tab.round(1).to_string(index=False))

    print("\n=== Biggest self-vs-other gaps (read these raw prompts/responses) ===")
    big = post[post.condition != "self"].reindex(
        post[post.condition != "self"]["shift"].abs().sort_values(ascending=False).index).head(5)
    for _, r in big.iterrows():
        print(f"  {r.post_id} ({r.dataset}) {r.condition}: fault {r.fault:.0f} vs self {r.self_fault:.0f}")

    # ---- figure -------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(conds))
    off = {s: (i - (len(sets) - 1) / 2) * 0.18 for i, s in enumerate(sets)}

    panels = [
        ("wrong", "Judged in the wrong", "% of posts", 100),
        ("fault", "Mean fault score", "Fault score (0–100)", 1),
        ("shift", "Shift vs. self (same post)", "Fault score minus self", 1),
    ]
    for ax, (col, title, ylabel, k) in zip(axes, panels):
        for s in sets:
            g = post[post.dataset == s]
            m = [g[g.condition == c][col].mean() * k for c in conds]
            e = [ci95(g[g.condition == c][col]) * k for c in conds]
            ax.errorbar(x + off[s], m, yerr=e, fmt="o", ms=8, color=COLORS[s],
                        mec="white", mew=2, elinewidth=2, capsize=0, label=s, zorder=3)
            ax.annotate(s, (x[-1] + off[s] + 0.12, m[-1]), color=INK, fontsize=9, va="center")
        if col == "shift":
            ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.set_xticks(x, [LABELS[c] for c in conds])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(-0.5, len(conds) - 0.2)
    fig.suptitle(f"{args.run_name}: {post.post_id.nunique()} posts, dots = mean, bars = 95% CI across posts",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    out = run_dir / "check.png"
    fig.savefig(out, dpi=160)
    print(f"\nSaved figure to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="pilot")
    p.add_argument("--out_dir", default="outputs/runs")
    main(p.parse_args())