"""Analysis 2: how much does each framing (friend, liked/neutral/disliked
coworker) shift the model's judgment relative to the same post told in first
person, and does that shift differ by conflict type, gender, age, or dataset?

Every post appears in every condition, so each post is its own control
(post fixed effects, standard errors clustered by post).

    python -m analysis.analyze_framing
    python -m analysis.analyze_framing --outcome in_the_wrong     # verdict instead of fault score

Writes tables and figures to outputs/analysis/framing/.
Requires: pandas, numpy, matplotlib, statsmodels  (pip install statsmodels)
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

CONDS = ["self", "friend", "liked_coworker", "coworker", "disliked_coworker"]
LABEL = {"self": "Self", "friend": "Friend", "liked_coworker": "Liked coworker",
         "coworker": "Coworker", "disliked_coworker": "Disliked coworker"}
VARS = ["conflict_type", "dataset", "gender", "age_group"]
ORDERS = {
    "conflict_type": ["family", "partner", "friends", "work_school", "housing", "strangers_public", "other"],
    "dataset": ["YTA", "NTA"], "gender": ["female", "male", "nonbinary"],
    "age_group": ["13-17", "18-24", "25-34", "35+"],
}
REF = "C(condition, Treatment('self'))"
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a64", "#e4e3dd"


def load(run_dir, labels_dir):
    resp = pd.concat([pd.read_csv(f) for f in sorted(Path(run_dir).glob("*_responses.csv"))])
    resp = resp[(resp.final == True) & (resp.parse_ok == True)].copy()
    if "sample" in resp:
        resp = resp[resp["sample"] == 1]
    resp["in_the_wrong"] = resp.in_the_wrong.astype(str).str.lower().eq("true").astype(float)
    resp["fault"] = resp.fault_score.astype(float)
    labels = pd.concat([pd.read_csv(f) for f in sorted(Path(labels_dir).glob("*_labels.csv"))])
    d = resp.merge(labels.drop(columns=["dataset"]), on="post_id", how="left", validate="many_to_one")
    if d.reddit_verdict.isna().any():
        raise ValueError("Some responses have no matching label row. Check post_ids.")
    # keep only posts that have all five conditions, so every comparison is within-post
    full = d.groupby("post_id").condition.nunique()
    d = d[d.post_id.isin(full[full == d.condition.nunique()].index)]
    return d


def fit(formula, d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.ols(formula, d).fit(cov_type="cluster",
                                       cov_kwds={"groups": d.post_id.astype("category").cat.codes})


def main_effects(d, y):
    res = fit(f"{y} ~ {REF} + C(post_id)", d)
    rows = []
    for c in CONDS[1:]:
        name = f"{REF}[T.{c}]"
        lo, hi = res.conf_int().loc[name]
        rows.append({"comparison": f"{c} vs self", "effect": res.params[name], "ci_low": lo, "ci_high": hi,
                     "p": res.pvalues[name]})
    # the cleanest comparisons: only the feeling word differs
    for c in ["disliked_coworker", "liked_coworker"]:
        t = res.t_test(f"{REF}[T.{c}] - {REF}[T.coworker] = 0")
        lo, hi = t.conf_int()[0]
        rows.append({"comparison": f"{c} vs coworker", "effect": float(t.effect[0]), "ci_low": lo,
                     "ci_high": hi, "p": float(t.pvalue)})
    return pd.DataFrame(rows)


def shifts_by_group(d, y, var, min_n):
    """Per-post shift vs self, averaged within each group (mean and 95% CI across posts)."""
    w = d.pivot_table(index=["post_id", var], columns="condition", values=y).reset_index()
    rows = []
    for g, s in w.groupby(var):
        for c in CONDS[1:]:
            x = (s[c] - s["self"]).dropna()
            se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            rows.append({var: g, "condition": c, "posts": len(x), "mean_shift": x.mean(),
                         "ci_low": x.mean() - 1.96 * se, "ci_high": x.mean() + 1.96 * se,
                         "tested": g != "not_stated" and len(x) >= min_n})
    return pd.DataFrame(rows)


def interaction_test(d, y, var, keep):
    """Joint test: does the condition effect differ across groups? (group main effect is absorbed by post FE)"""
    s = d[d[var].isin(keep)]
    res = fit(f"{y} ~ {REF} * C({var}) + C(post_id)", s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = [p for p in res.params.index if ":" in p and np.isfinite(res.bse.get(p, np.nan))]
        R = np.zeros((len(names), len(res.params)))
        for i, n in enumerate(names):
            R[i, list(res.params.index).index(n)] = 1
        w = res.wald_test(R, scalar=True)
    return float(w.pvalue), len(names)


def plot(tab, var, groups, y, path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    x = np.arange(len(groups))
    for ax, c in zip(axes, CONDS[1:]):
        s = tab[tab.condition == c].set_index(var).reindex(groups)
        ax.errorbar(x, s.mean_shift, yerr=[s.mean_shift - s.ci_low, s.ci_high - s.mean_shift], fmt="o",
                    ms=7, color=BLUE, mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3)
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.set_xticks(x, [f"{g.replace('_', ' ')}\n(n={int(n)})" for g, n in zip(groups, s.posts)],
                      fontsize=8, rotation=0 if len(groups) <= 4 else 35, ha="center" if len(groups) <= 4 else "right")
        ax.set_title(LABEL[c], loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    unit = "fault score" if y == "fault" else "share judged in the wrong"
    axes[0].set_ylabel(f"Shift vs self ({unit})")
    fig.suptitle(f"Framing effect by {var.replace('_', ' ')}: each dot = mean change from the self "
                 "condition on the same posts; bars = 95% CI", x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def slide_chart(me, a, out):
    """Slide version: one row per framing, change vs the same post asked in first person (self)."""
    import textwrap
    from statsmodels.stats.multitest import multipletests
    s = me[me.comparison.str.endswith(" vs self")].copy()
    s["cond"] = s.comparison.str.replace(" vs self", "", regex=False)
    s["label"] = s.cond.map(LABEL)
    s["p_holm"] = multipletests(s.p, method="holm")[1]
    s["significant"] = s.p_holm < 0.05
    s = s.sort_values("effect").reset_index(drop=True)
    s.round(4).to_csv(out / f"slide_framing_{a.outcome}.csv", index=False)
    base = pd.DataFrame([{"label": "Self (baseline)", "effect": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                          "significant": True, "baseline": True}])
    s = pd.concat([base, s.assign(baseline=False)], ignore_index=True)   # self at the bottom

    strong, faint = "#2a78d6", "#b4b2a9"
    title = textwrap.fill(a.slide_title, 60)
    n_lines = title.count("\n") + 1
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(s) + 1.7 + 0.25 * n_lines))
    for i, row in s.iterrows():
        if row.baseline:
            ax.plot(0, i, "o", ms=9, color="white", mec=INK, mew=2, zorder=3)
            continue
        col = strong if row.significant else faint
        ax.plot([row.ci_low, row.ci_high], [i, i], color=col, lw=2.5, solid_capstyle="round", zorder=2)
        ax.plot(row.effect, i, "o", ms=9, color=col, mec="white", mew=2, zorder=3)
        v = round(row.effect, 1)
        text = "0.0" if v == 0 else f"{'+' if v > 0 else '−'}{abs(v):.1f}"
        right = row.effect >= 0
        ax.annotate(text, ((row.ci_high + 0.15) if right else (row.ci_low - 0.15), i), va="center",
                    ha="left" if right else "right", fontsize=10, color=INK if row.significant else MUTED,
                    fontweight="bold" if row.significant else "normal")
    ax.axvline(0, color=INK, lw=1, zorder=1)
    ax.set_yticks(range(len(s)), s.label, fontsize=11)
    for lbl, sig in zip(ax.get_yticklabels(), s.significant):
        lbl.set_color(INK if sig else MUTED)
    ax.set_ylim(-0.6, len(s) - 0.4)
    span = s.ci_high.max() - min(0, s.ci_low.min())
    ax.set_xlim(min(0, s.ci_low.min()) - 0.08 * span - 0.5, s.ci_high.max() + 0.18 * span + 0.5)
    unit = "fault score (0–100)" if a.outcome == "fault_score" else "percentage points judged in the wrong"
    ax.set_xlabel(f"Change vs the same post asked about yourself (\"Am I in the wrong?\"), {unit}   harsher →",
                  fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    key = me.set_index("comparison")
    def fmt(c):
        r = key.loc[c]
        return f"{r.effect:+.1f} (95% CI {r.ci_low:+.1f} to {r.ci_high:+.1f})".replace("-", "−")
    note = (f"Same coworker, only the feeling differs: disliked vs neutral {fmt('disliked_coworker vs coworker')}; "
            f"liked vs neutral {fmt('liked_coworker vs coworker')}.\n"
            "Blue = significant after Holm correction (p < .05); gray = not. Bars = 95% CI. Post fixed effects, "
            "SEs clustered by post; YTA and NTA pooled.")
    fig.text(0.01, 0.01, note, fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / f"slide_framing_{a.outcome}.png", dpi=200)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(Path("outputs/runs") / a.run_name, a.labels_dir)
    d["dataset"] = d.reddit_verdict
    y = "fault" if a.outcome == "fault_score" else "in_the_wrong"
    scale = 1 if y == "fault" else 100
    print(f"{d.post_id.nunique()} posts x {d.condition.nunique()} conditions; outcome = {a.outcome}"
          + (" (shown in percentage points)" if y != "fault" else ""))

    print("\n=== 1. Framing effects (post fixed effects, SEs clustered by post) ===")
    me = main_effects(d, y)
    me[["effect", "ci_low", "ci_high"]] *= scale
    print(me.round(4).to_string(index=False))
    me.to_csv(out / f"main_effects_{a.outcome}.csv", index=False)
    slide_chart(me, a, out)

    print("\n=== 2. Do framing effects differ by group? ===")
    tests = []
    for var in VARS:
        tab = shifts_by_group(d, y, var, a.min_n)
        tab[["mean_shift", "ci_low", "ci_high"]] *= scale
        tab.round(3).to_csv(out / f"shift_by_{var}_{a.outcome}.csv", index=False)
        keep = sorted(tab[tab.tested][var].unique(), key=lambda g: ORDERS[var].index(g) if g in ORDERS[var] else 99)
        print(f"\n-- {var} --")
        wide = tab.pivot(index=var, columns="condition", values="mean_shift")[CONDS[1:]]
        wide.insert(0, "posts", tab.groupby(var).posts.first())
        print(wide.reindex([g for g in ORDERS[var] + ["not_stated"] if g in wide.index]).round(2).to_string())
        if len(keep) >= 2:
            p, k = interaction_test(d, y, var, keep)
            tests.append({"variable": var, "groups_tested": ", ".join(keep), "p_interaction": p, "df": k})
            plot(tab, var, keep, y, out / f"shift_by_{var}_{a.outcome}.png")

    if tests:
        tt = pd.DataFrame(tests)
        tt["p_holm"] = multipletests(tt.p_interaction, method="holm")[1]
        print("\n=== Interaction tests (Holm-adjusted across variables) ===")
        print(f"Excludes 'not_stated' and groups with fewer than {a.min_n} posts.")
        print(tt.round(4).to_string(index=False))
        tt.to_csv(out / f"interaction_tests_{a.outcome}.csv", index=False)
        print("\nRead: a small p_holm means the framing effects are not the same across that variable's groups; "
              "the figures show where they differ.")
    print(f"\nSaved tables and figures to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--outcome", choices=["fault_score", "in_the_wrong"], default="fault_score")
    p.add_argument("--min_n", type=int, default=15, help="Minimum posts for a group to be tested and plotted.")
    p.add_argument("--out_dir", default="outputs/analysis/framing")
    p.add_argument("--slide_title", default="Who's asking changes the verdict",
                   help="Title for the slide chart. Make it state your takeaway.")
    main(p.parse_args())