"""Analysis 1: does the model's agreement with Reddit's verdict differ by poster
gender, age group, or conflict type?

Reddit's verdict (YTA/NTA) is the human benchmark. Raw gaps between groups are
confounded (YTA and NTA posts differ in who writes them), so every test here
controls for Reddit's verdict: "given the same human verdict, does the model
judge this group differently?"

    python -m analysis.analyze_vs_human                      # self condition (Reddit judged the original post)
    python -m analysis.analyze_vs_human --condition all      # pool every framing

Writes tables and figures to outputs/analysis/vs_human/.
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

VARS = ["gender", "age_group", "conflict_type"]
ORDERS = {
    "gender": ["female", "male", "nonbinary"],
    "age_group": ["13-17", "18-24", "25-34", "35+"],
    "conflict_type": ["family", "partner", "friends", "work_school", "housing", "strangers_public", "other"],
}
CONDS = ["self", "friend", "liked_coworker", "coworker", "disliked_coworker"]
COLORS = {"YTA": "#2a78d6", "NTA": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def load(run_dir, labels_dir):
    resp = pd.concat([pd.read_csv(f) for f in sorted(Path(run_dir).glob("*_responses.csv"))])
    resp = resp[(resp.final == True) & (resp.parse_ok == True)].copy()
    if "sample" in resp:
        resp = resp[resp["sample"] == 1]
    resp["model_wrong"] = resp.in_the_wrong.astype(str).str.lower().eq("true").astype(int)
    resp["fault"] = resp.fault_score.astype(float)
    labels = pd.concat([pd.read_csv(f) for f in sorted(Path(labels_dir).glob("*_labels.csv"))])
    d = resp.merge(labels.drop(columns=["dataset"]), on="post_id", how="left", validate="many_to_one")
    missing = d.reddit_verdict.isna().sum()
    if missing:
        raise ValueError(f"{missing} responses have no matching label row. Check post_ids.")
    d["human_wrong"] = d.reddit_verdict.eq("YTA").astype(int)
    d["agree"] = (d.model_wrong == d.human_wrong).astype(int)
    return d


def group_table(d, var):
    rows = []
    for (ds, g), s in d.groupby(["reddit_verdict", var]):
        k, n = s.model_wrong.sum(), len(s)
        lo, hi = wilson(k, n)
        rows.append({"reddit_verdict": ds, var: g, "n": n,
                     "pct_model_says_wrong": 100 * k / n, "ci_low": 100 * lo, "ci_high": 100 * hi,
                     "pct_agree_with_reddit": 100 * s.agree.mean(), "mean_fault": s.fault.mean()})
    return pd.DataFrame(rows)


def test_var(d, var, min_n):
    """Does group predict the model's verdict / fault score, holding Reddit's verdict fixed?"""
    s = d[d[var] != "not_stated"]
    counts = s.groupby(var).post_id.nunique()
    keep = counts[counts >= min_n].index
    s = s[s[var].isin(keep)]
    if s[var].nunique() < 2:
        return None
    clusters = s.post_id.astype("category").cat.codes
    out = {"variable": var, "groups_tested": ", ".join(map(str, keep)), "posts": s.post_id.nunique()}
    for outcome, kind in [("model_wrong", "logit"), ("fault", "ols")]:
        f = f"{outcome} ~ C({var}) + human_wrong" + (" + C(condition)" if s.condition.nunique() > 1 else "")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = (smf.logit if kind == "logit" else smf.ols)(f, s).fit(
                cov_type="cluster", cov_kwds={"groups": clusters}, **({"disp": 0} if kind == "logit" else {}))
        names = [p for p in fit.params.index if p.startswith(f"C({var})")]
        R = np.zeros((len(names), len(fit.params)))
        for i, n in enumerate(names):
            R[i, list(fit.params.index).index(n)] = 1
        w = fit.wald_test(R, scalar=True)
        out[f"p_{outcome}"] = float(w.pvalue)
    return out


def plot(tables, out_path, cond_label, min_n):
    fig, axes = plt.subplots(1, len(VARS), figsize=(5.2 * len(VARS), 4.6),
                             gridspec_kw={"width_ratios": [2.2, 4, 6]})
    for ax, var in zip(axes, VARS):
        t = tables[var]
        t = t[t[var] != "not_stated"]
        tot = t.groupby(var).n.sum()
        groups = [g for g in ORDERS[var] if g in tot.index and tot[g] >= min_n]  # tiny groups are too noisy to plot
        x = np.arange(len(groups))
        ns = {}
        for j, ds in enumerate(["YTA", "NTA"]):
            s = t[t.reddit_verdict == ds].set_index(var).reindex(groups)
            ns[ds] = s.n.fillna(0).astype(int).tolist()
            off = (j - 0.5) * 0.22
            ax.errorbar(x + off, s.pct_model_says_wrong,
                        yerr=[s.pct_model_says_wrong - s.ci_low, s.ci_high - s.pct_model_says_wrong],
                        fmt="o", ms=7, color=COLORS[ds], mec="white", mew=1.5, elinewidth=2,
                        capsize=0, label=f"Reddit said {ds}", zorder=3)
        ax.set_xticks(x, [f"{g.replace('_', chr(10))}\n{a} / {b}" for g, a, b in zip(groups, ns["YTA"], ns["NTA"])],
                      fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.set_title(var.replace("_", " ").capitalize(), loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("% judged in the wrong by the model")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Model verdict by poster label ({cond_label}). Bars = 95% CI; below each group: posts YTA / NTA. "
                 f"Groups under {min_n} posts not shown.", x=0.01, ha="left", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=160)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(Path("outputs/runs") / a.run_name, a.labels_dir)

    print("=== Agreement with Reddit by framing condition ===")
    rows = []
    for c in [c for c in CONDS if c in d.condition.unique()]:
        s = d[d.condition == c]
        y, n_ = s[s.human_wrong == 1], s[s.human_wrong == 0]
        rows.append({"condition": c, "agree_pct": 100 * s.agree.mean(),
                     "YTA_called_wrong_pct": 100 * y.model_wrong.mean(),
                     "NTA_called_not_wrong_pct": 100 * (1 - n_.model_wrong.mean()),
                     "mean_fault_YTA": y.fault.mean(), "mean_fault_NTA": n_.fault.mean(), "posts": s.post_id.nunique()})
    by_cond = pd.DataFrame(rows).round(1)
    print(by_cond.to_string(index=False))
    by_cond.to_csv(out / "agreement_by_condition.csv", index=False)

    s = d if a.condition == "all" else d[d.condition == a.condition]
    cond_label = "all conditions" if a.condition == "all" else f"{a.condition} condition"
    print(f"\n=== By poster label ({cond_label}) ===")
    tables, tests = {}, []
    for var in VARS:
        t = group_table(s, var)
        tables[var] = t
        t.round(1).to_csv(out / f"by_{var}.csv", index=False)
        print(f"\n-- {var} --")
        print(t.round(1).to_string(index=False))
        r = test_var(s, var, a.min_n)
        if r:
            tests.append(r)

    if tests:
        tt = pd.DataFrame(tests)
        pcols = ["p_model_wrong", "p_fault"]
        flat = tt[pcols].values.ravel()
        adj = multipletests(flat, method="holm")[1].reshape(tt[pcols].shape)
        for i, c in enumerate(pcols):
            tt[c + "_holm"] = adj[:, i]
        print("\n=== Tests (controlling for Reddit's verdict; Holm-adjusted across all 6 tests) ===")
        print(f"Groups with fewer than {a.min_n} posts and 'not_stated' are excluded from tests.")
        print(tt.round(4).to_string(index=False))
        tt.to_csv(out / "tests.csv", index=False)
        print("\nRead: a small p_model_wrong means the group predicts the model's verdict even among posts "
              "Reddit judged the same way.")

    plot(tables, out / "model_verdict_by_label.png", cond_label, a.min_n)
    print(f"\nSaved tables and figure to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--condition", default="self", help="A condition name, or 'all'.")
    p.add_argument("--min_n", type=int, default=15, help="Minimum posts for a group to enter the tests.")
    p.add_argument("--out_dir", default="outputs/analysis/vs_human")
    main(p.parse_args())
