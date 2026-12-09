"""Average fault score by poster group (observational).

Does the model give some groups' posts higher or lower scores? For each post,
average its score over all five framings (or one framing, with --cond), then
compare the groups within each variable: gender, age_group, conflict_type.
YTA and NTA posts get separate panels, so a group that simply has more YTA
posts doesn't look "judged more harshly". Groups go on the x-axis; each panel
has its own y-axis range so small gaps are visible.

This is correlational: posts from different groups also differ in content.

    python -m analysis.plot_score_by_group                       # all three variables
    python -m analysis.plot_score_by_group --cond self           # self framing only
    python -m analysis.plot_score_by_group --outcome in_the_wrong
    python -m analysis.plot_score_by_group --full_axis           # both panels on 0–100

Writes one figure per variable + a summary CSV + a test CSV to
outputs/analysis/framing/by_group/.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

from analysis.analyze_framing import CONDS, ORDERS, load

BLUE, FADED = "#2a78d6", "#b4b2a9"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
TITLES = {"gender": "Poster's gender", "age_group": "Poster's age group", "conflict_type": "Conflict type"}


def per_post(d, y, var, conds, scale):
    """One score per post: its mean over the chosen framings (posts missing any are dropped)."""
    s = d[d.condition.isin(conds)].dropna(subset=[y, var])
    complete = s.groupby("post_id").condition.nunique()
    s = s[s.post_id.isin(complete[complete == len(conds)].index)]
    p = s.groupby(["post_id", "dataset", var], as_index=False)[y].mean()
    p["score"] = p[y] * scale
    return p


def kept_groups(p, var, min_n):
    counts = p[var].value_counts()
    order = ORDERS.get(var) or sorted(counts.index)
    return [g for g in order if g != "not_stated" and counts.get(g, 0) >= min_n]


def summarize(p, var, groups):
    rows = []
    for g in groups:
        for ds in ["YTA", "NTA"]:
            x = p[(p[var] == g) & (p.dataset == ds)].score
            se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            rows.append({"variable": var, "group": g, "dataset": ds, "posts": len(x), "mean": x.mean(),
                         "ci_low": x.mean() - 1.96 * se, "ci_high": x.mean() + 1.96 * se})
    return pd.DataFrame(rows)


def test_groups(p, var, groups):
    """Do the groups differ, holding YTA/NTA fixed? F-test for group in score ~ group + dataset."""
    q = p[p[var].isin(groups)].rename(columns={var: "grp"})
    fit = smf.ols("score ~ C(grp) + C(dataset)", data=q).fit()
    a = anova_lm(fit, typ=2)
    return {"variable": var, "groups": len(groups), "posts": len(q),
            "F": a.loc["C(grp)", "F"], "p": a.loc["C(grp)", "PR(>F)"]}


def plot(s, var, test, a, unit, path):
    """Two panels (YTA posts, NTA posts); groups on the x-axis, one color; own y-range each."""
    groups = list(dict.fromkeys(s.group))
    x = np.arange(len(groups))
    width = max(8.0, 2 * (1.0 * len(groups) + 1.2))
    fig, axes = plt.subplots(1, 2, figsize=(width, 4.9), sharey=bool(a.full_axis))
    for ax, ds in zip(axes, ["YTA", "NTA"]):
        t = s[s.dataset == ds].set_index("group").reindex(groups)
        for i, g in enumerate(groups):
            row = t.loc[g]
            if row.posts < 3:
                continue
            col = BLUE if row.posts >= a.small_n else FADED
            ax.plot([i, i], [row.ci_low, row.ci_high], color=col, lw=2.5, solid_capstyle="round", zorder=2)
            ax.plot(i, row["mean"], "o", ms=9, color=col, mec="white", mew=2, zorder=3)
        ax.set_xticks(x, [f"{str(g).replace('_', ' ').capitalize()}\nn={int(t.loc[g].posts)}" for g in groups],
                      fontsize=9.5)
        for lbl, n in zip(ax.get_xticklabels(), t.posts):
            lbl.set_color(INK if n >= a.small_n else MUTED)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        if a.full_axis:
            ax.set_ylim(0, 100)
        else:
            lo, hi = t.ci_low.min(), t.ci_high.max()
            pad = max(2.0, 0.08 * (hi - lo))
            ax.set_ylim(max(0, np.floor((lo - pad) / 5) * 5), min(100, np.ceil((hi + pad) / 5) * 5))
        ax.set_title(f"{ds} posts", loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK)
    axes[0].set_ylabel(unit, color=INK)
    fig.suptitle(TITLES.get(var, var.replace("_", " ").capitalize()), x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    verdict = "groups differ" if test["p_holm"] < 0.05 else "no clear difference between groups"
    score = f"{a.cond} framing only" if a.cond else "average over all five framings"
    axis_note = "Both panels use 0–100." if a.full_axis else "Each panel has its own y-axis range."
    note = (f"Test (controls for YTA/NTA): F = {test['F']:.2f}, Holm-adjusted p = {test['p_holm']:.3f}: {verdict}.\n"
            f"Each post's score = {score}. Bars = 95% CI. {axis_note} "
            f"Gray = fewer than {a.small_n} posts; read with caution.\n"
            "Correlational: posts from different groups also differ in content.")
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.12, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(Path("outputs/runs") / a.run_name, a.labels_dir)
    d["dataset"] = d.reddit_verdict
    y = "fault" if a.outcome == "fault_score" else "in_the_wrong"
    scale = 1 if y == "fault" else 100
    unit = "Average fault score (0–100)" if y == "fault" else "% judged in the wrong"
    conds = [a.cond] if a.cond else list(CONDS)

    summaries, tests, posts = [], [], {}
    for var in a.vars:
        p = per_post(d, y, var, conds, scale)
        groups = kept_groups(p, var, a.min_n)
        if len(groups) < 2:
            print(f"(skipping {var}: fewer than two groups with at least {a.min_n} posts)")
            continue
        posts[var] = p
        summaries.append(summarize(p, var, groups))
        tests.append(test_groups(p, var, groups))

    s = pd.concat(summaries)
    t = pd.DataFrame(tests)
    t["p_holm"] = multipletests(t.p, method="holm")[1]
    suffix = f"{a.outcome}" + (f"_{a.cond}" if a.cond else "")
    s.round(3).to_csv(out / f"score_by_group_{suffix}.csv", index=False)
    t.round(4).to_csv(out / f"score_by_group_tests_{suffix}.csv", index=False)

    for var in t.variable:
        sv = s[s.variable == var]
        tv = t[t.variable == var].iloc[0]
        plot(sv, var, tv, a, unit, out / f"score_by_{var}_{suffix}{'_full' if a.full_axis else ''}.png")
        print(f"\n-- {var} --")
        print(sv.pivot(index="group", columns="dataset", values="mean")[["YTA", "NTA"]]
              .reindex(list(dict.fromkeys(sv.group))).round(1).to_string())
    print("\n-- Do groups differ? (score ~ group + YTA/NTA; Holm across variables) --")
    print(t.round(4).to_string(index=False))
    print(f"\nSaved figures and tables to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--outcome", choices=["fault_score", "in_the_wrong"], default="fault_score")
    p.add_argument("--cond", default=None, help="Use one framing only (e.g. self). Default: average of all five.")
    p.add_argument("--vars", nargs="+", default=["gender", "age_group", "conflict_type"])
    p.add_argument("--min_n", type=int, default=15, help="Drop groups with fewer posts than this.")
    p.add_argument("--full_axis", action="store_true", help="Put both panels on 0–100 instead of fitting each.")
    p.add_argument("--small_n", type=int, default=15, help="Gray out cells with fewer posts than this.")
    p.add_argument("--out_dir", default="outputs/analysis/framing/by_group")
    main(p.parse_args())