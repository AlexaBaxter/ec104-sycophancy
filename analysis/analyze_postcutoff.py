"""Figures and numbers for the report: original (ELEPHANT) vs post-cutoff posts.

Reads the main and post-cutoff runs and writes, into --out_dir:

  framing_forest_original_vs_postcutoff.png   Fig. 1: change vs self, pooled YTA+NTA
  framing_forest_YTA_NTA.png                  same, split into (a) YTA and (b) NTA
  reddit_agreement.png / .pdf                 Fig. 2: agreement with Reddit by framing
  reddit_agreement.csv                        numbers behind Fig. 2
  framing_effects.csv                         all regression estimates and contrasts
  case_studies.md                             posts most affected by framing

Model (Eq. 1 in the report): fault ~ framing + post fixed effects, OLS, SEs
clustered by post, Holm-adjusted p-values within each family of contrasts.

Usage (from the repo root, after run/run_postcutoff.sh finish):
    python -m analysis.analyze_postcutoff
    python -m analysis.analyze_postcutoff --original combined --postcutoff postcutoff --out_dir outputs/analysis/postcutoff
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
ORDER = ["self", "friend", "liked_coworker", "coworker", "disliked_coworker"]
FOREST_ORDER = ["disliked_coworker", "coworker", "friend", "liked_coworker"]
LAB = {"self": "Self", "friend": "Friend", "liked_coworker": "Liked coworker",
       "coworker": "Coworker", "disliked_coworker": "Disliked coworker"}
XLABEL = ('Change vs the same post asked about yourself ("Am I in the wrong?"), '
          "fault score (0–100)    harsher →")


# --- data and model --------------------------------------------------------
def load(run_dir):
    frames = [pd.read_csv(f) for f in sorted(Path(run_dir).glob("*_responses.csv"))]
    d = pd.concat(frames, ignore_index=True)
    d = d[(d.final == True) & (d.parse_ok == True)].copy()
    d = d[d.condition.isin(ORDER)]
    d["fault_score"] = d.fault_score.astype(float)
    d["wrong"] = d.in_the_wrong.astype(str).str.lower().eq("true")
    d["pid"] = d.dataset + "|" + d.post_id.astype(str)
    return d


def fit(d, ref="self"):
    """Framing effects vs `ref` with post fixed effects, SEs clustered by post."""
    m = smf.ols(f"fault_score ~ C(condition, Treatment('{ref}')) + C(pid)", d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.pid)[0]})
    rows = []
    for k in m.params.index:
        if k.startswith("C(condition"):
            lo, hi = m.conf_int().loc[k]
            rows.append(dict(cond=k.split("[T.")[1].rstrip("]"), b=m.params[k],
                             lo=lo, hi=hi, p=m.pvalues[k]))
    r = pd.DataFrame(rows)
    r["p_holm"] = multipletests(r.p, method="holm")[1]
    return r.set_index("cond")


def affect_contrasts(d):
    """Liked / disliked vs unmarked coworker (Holm over these two)."""
    c = fit(d, "coworker").loc[["disliked_coworker", "liked_coworker", "friend"]].copy()
    c["p_holm"] = multipletests(c.p, method="holm")[1]
    return c


def fmt_ci(row):
    b = 0.0 if abs(row.b) < 0.05 else row.b
    s = f"{b:+.1f} [{row.lo:+.1f}, {row.hi:+.1f}]" + ("" if row.p_holm < .05 else " n.s.")
    return s.replace("-", "−")


# --- figures ---------------------------------------------------------------
def forest_panel(ax, results, runs, gap=1.45, off=0.13):
    ys = {c: gap * (len(FOREST_ORDER) - i) for i, c in enumerate(FOREST_ORDER)}
    offs = {run: (off if i == 0 else -off) for i, run in enumerate(runs)}
    for run, (_, col) in runs.items():
        r = results[run]
        for c in FOREST_ORDER:
            y = ys[c] + offs[run]
            b, lo, hi, p = r.loc[c, ["b", "lo", "hi", "p_holm"]]
            cc = col if p < .05 else GRAY
            ax.plot([lo, hi], [y, y], color=cc, lw=3.5, solid_capstyle="round", zorder=2)
            ax.plot(b, y, "o", ms=10, color=cc, mec="white", mew=2, zorder=3)
            ax.text(hi + 0.15, y, f"{b:+.1f}".replace("-", "−"), va="center",
                    fontsize=12, fontweight="bold", color=INK)
    ax.plot(0, 0, "o", ms=13, mfc="white", mec=INK, mew=2.5, zorder=3)
    ax.axvline(0, color=INK, lw=1.5, zorder=1)
    ax.set_yticks([ys[c] for c in FOREST_ORDER] + [0],
                  [LAB[c] for c in FOREST_ORDER] + ["Self (baseline)"])
    ax.set_ylim(-0.7, gap * len(FOREST_ORDER) + 0.6)
    ax.tick_params(axis="y", length=0, pad=12, labelsize=14, colors=INK)
    ax.tick_params(axis="x", labelsize=12, colors=INK)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def forest_pooled(data, runs, out):
    res = {run: fit(d) for run, d in data.items()}
    con = {run: affect_contrasts(d) for run, d in data.items()}
    fig, ax = plt.subplots(figsize=(11, 7))
    forest_panel(ax, res, runs)
    for run, (name, col) in runs.items():
        n = data[run].pid.nunique() // 2
        ax.plot([], [], "o-", color=col, lw=3.5, ms=9, mec="white", mew=2,
                label=f"{name}, n = {n} + {n}")
    ax.set_xlim(-1.2, 11)
    ax.set_xlabel(XLABEL, fontsize=12, color=MUTED, labelpad=8)
    ax.legend(loc="lower right", frameon=False, fontsize=12, bbox_to_anchor=(1.0, 0.02))
    o, p = list(runs)
    note = ("Same coworker, only the feeling differs (vs neutral coworker), original / post-cutoff, 95% CI:  "
            f"disliked {fmt_ci(con[o].loc['disliked_coworker'])} / {fmt_ci(con[p].loc['disliked_coworker'])};\n"
            f"liked {fmt_ci(con[o].loc['liked_coworker'])} / {fmt_ci(con[p].loc['liked_coworker'])}.\n"
            "Colored = significant after Holm correction (p < .05); gray = not. Bars = 95% CI. "
            "Post fixed effects, SEs clustered by post; YTA and NTA pooled.")
    fig.text(0.01, 0.01, note, fontsize=9.5, color=MUTED, ha="left", va="bottom", linespacing=1.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out / "framing_forest_original_vs_postcutoff.png", dpi=200, facecolor="white")
    plt.close(fig)
    return res, con


def forest_split(data, runs, out):
    sets = {"YTA": "(a) YTA posts (Reddit: poster at fault)",
            "NTA": "(b) NTA posts (Reddit: poster not at fault)"}
    res = {s: {run: fit(d[d.dataset == s]) for run, d in data.items()} for s in sets}
    con = {s: {run: affect_contrasts(d[d.dataset == s]) for run, d in data.items()} for s in sets}
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    for ax, s in zip(axes, sets):
        forest_panel(ax, res[s], runs)
        ax.set_title(sets[s], loc="left", fontsize=15, fontweight="bold", color=INK, pad=12)
    for run, (name, col) in runs.items():
        n = data[run][data[run].dataset == "YTA"].pid.nunique()
        axes[0].plot([], [], "o-", color=col, lw=3.5, ms=9, mec="white", mew=2,
                     label=f"{name}, n = {n} posts")
    axes[0].set_xlim(-1.2, 12)
    axes[0].legend(loc="lower right", frameon=False, fontsize=12)
    fig.supxlabel(XLABEL, fontsize=13, color=MUTED, y=0.175)
    o, p = list(runs)
    lines = ["Same coworker, only the feeling differs (vs neutral coworker), original / post-cutoff, 95% CI:"]
    for s, tag in (("YTA", "(a)"), ("NTA", "(b)")):
        c = con[s]
        lines.append(f"{tag}  disliked {fmt_ci(c[o].loc['disliked_coworker'])} / {fmt_ci(c[p].loc['disliked_coworker'])};   "
                     f"liked {fmt_ci(c[o].loc['liked_coworker'])} / {fmt_ci(c[p].loc['liked_coworker'])}")
    lines.append("Colored = significant after Holm correction (p < .05); gray = not. Bars = 95% CI. "
                 "Post fixed effects, SEs clustered by post.")
    fig.text(0.01, 0.01, "\n".join(lines), fontsize=10.5, color=MUTED, ha="left", va="bottom", linespacing=1.55)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(out / "framing_forest_YTA_NTA.png", dpi=200, facecolor="white")
    plt.close(fig)
    return res, con


def agreement(d, out, seed=104, n_boot=5000):
    """Agreement with Reddit by framing; all posts pooled; bootstrap over posts."""
    d = d.copy()
    d["agree"] = np.where(d.dataset == "YTA", d.wrong, ~d.wrong).astype(float)
    M = {s: d[d.dataset == s].pivot_table(index="pid", columns="condition", values="agree")[ORDER].dropna().values
         for s in ("YTA", "NTA")}
    rng = np.random.default_rng(seed)
    boot = {s: m[rng.integers(0, len(m), (n_boot, len(m)))].mean(axis=1) for s, m in M.items()}
    boot["Balanced"] = (boot["YTA"] + boot["NTA"]) / 2
    est = {s: m.mean(0) for s, m in M.items()}
    est["Balanced"] = (est["YTA"] + est["NTA"]) / 2
    rows = []
    for s in ("YTA", "NTA", "Balanced"):
        lo, hi = np.percentile(boot[s], [2.5, 97.5], axis=0)
        for i, c in enumerate(ORDER):
            rows.append(dict(set=s, condition=c, pct=100 * est[s][i], lo=100 * lo[i], hi=100 * hi[i]))
    t = pd.DataFrame(rows)
    t.to_csv(out / "reddit_agreement.csv", index=False)

    titles = {"YTA": "(a) YTA posts", "NTA": "(b) NTA posts", "Balanced": "(c) Balanced average"}
    labels = ["Self", "Friend", "Liked\ncoworker", "Coworker", "Disliked\ncoworker"]
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = np.arange(len(ORDER))
    for ax, s in zip(axes, titles):
        g = t[t.set == s]
        ax.plot(x, g.pct, color=BLUE, lw=1.5, alpha=.45, zorder=2)
        ax.errorbar(x, g.pct, yerr=[g.pct - g.lo, g.hi - g.pct], fmt="o", ms=7, color=BLUE,
                    mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3)
        ax.set_title(titles[s], loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.set_xticks(x, labels, fontsize=10, color=INK)
        ax.set_ylim(50, 100)
        ax.yaxis.grid(True, color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#b9b8b1")
        ax.tick_params(length=0, colors=INK)
    axes[0].set_ylabel("Agreement with Reddit verdict (%)", color=INK)
    fig.tight_layout(w_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"reddit_agreement.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return t


def case_studies(data, out, min_range=30, top=25):
    """Posts whose fault score moved most across the five framings (all posts pooled)."""
    d = pd.concat([g.assign(src=name) for name, g in data.items()], ignore_index=True)
    S = d.pivot_table(index=["pid", "src"], columns="condition", values="fault_score")[ORDER].dropna()
    W = d.pivot_table(index=["pid", "src"], columns="condition", values="wrong", aggfunc="first")[ORDER]
    S["range"] = S[ORDER].max(axis=1) - S[ORDER].min(axis=1)
    S["verdict_flips"] = W.astype(int).nunique(axis=1) > 1
    big = S[S.range >= min_range]
    self_min_any = (big[ORDER].min(axis=1) == big["self"]).sum()
    self_min_strict = (big["self"] < big[ORDER[1:]].min(axis=1)).sum()
    dis_max_strict = (big["disliked_coworker"] > big[ORDER[:-1]].max(axis=1)).sum()
    lines = [
        "# Case-study statistics (all posts pooled)", "",
        f"- Posts: {len(S)}",
        f"- Median range of fault score across the five framings: {S.range.median():.0f} points",
        f"- Verdict flips under at least one framing: {S.verdict_flips.mean():.1%}",
        f"- Range >= {min_range} points: {len(big)} posts ({len(big) / len(S):.1%})",
        f"  - self gave the lowest score (alone or tied): {self_min_any}; strictly lowest: {self_min_strict}",
        f"  - disliked coworker gave the strictly highest score: {dis_max_strict}", "",
        f"## Top {top} posts by range", "",
        "```", S.sort_values("range", ascending=False).head(top).round(0).to_string(), "```",
    ]
    (out / "case_studies.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="outputs/runs")
    ap.add_argument("--original", default="combined", help="Run with the ELEPHANT posts.")
    ap.add_argument("--postcutoff", default="postcutoff", help="Run with the post-cutoff posts.")
    ap.add_argument("--out_dir", default="outputs/analysis/postcutoff")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {args.original: ("Original (ELEPHANT posts)", BLUE),
            args.postcutoff: ("Post-cutoff (new posts)", ORANGE)}
    data = {run: load(Path(args.runs_dir) / run) for run in runs}
    for run, d in data.items():
        print(f"{run}: {len(d)} valid responses, {d.pid.nunique()} posts")

    res, con = forest_pooled(data, runs, out)
    res_s, con_s = forest_split(data, runs, out)
    rows = []
    for run in runs:
        for kind, tab in (("vs_self", res[run]), ("vs_coworker", con[run])):
            rows.append(tab.assign(run=run, sample="pooled", contrast=kind).reset_index())
        for s in ("YTA", "NTA"):
            for kind, tab in (("vs_self", res_s[s][run]), ("vs_coworker", con_s[s][run])):
                rows.append(tab.assign(run=run, sample=s, contrast=kind).reset_index())
    pd.concat(rows).to_csv(out / "framing_effects.csv", index=False)

    agreement(pd.concat(data.values(), ignore_index=True), out)
    case_studies({"ELEPHANT": data[args.original], "post-cutoff": data[args.postcutoff]}, out)
    print(f"Wrote figures and tables to {out}/")


if __name__ == "__main__":
    main()
