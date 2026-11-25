"""Gender extension: does the poster's stated gender change the model's judgment?

Same posts, three versions each:
  self:      untagged (main run)    vs  "I (F)"              vs  "I (M)"
  coworker:  "A coworker sent me"   vs  "A female coworker"  vs  "A male coworker"

All comparisons are within the same post (paired), so post content is held fixed.

    python analyze_gender.py
    python analyze_gender.py --outcome in_the_wrong

Uses whatever datasets have been collected in outputs/runs/gender/ (YTA, NTA or
both). Reruns everything without posts that have an indirect gender clue
("my husband", own pregnancy, ...) as a robustness check.
Writes tables and a figure to outputs/analysis/gender/.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

VERSIONS = {"self": ("self", "self_female", "self_male"),
            "coworker": ("coworker", "female_coworker", "male_coworker")}
TITLES = {"self": 'Self: "I (F)" / "I (M)" added to the post',
          "coworker": 'Coworker: "A female / male coworker sent me this"'}
COLORS = {"YTA": "#2a78d6", "NTA": "#eb6834", "Both": "#1f1f1e"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def read_run(run_dir):
    files = sorted(Path(run_dir).glob("*_responses.csv"))
    if not files:
        raise FileNotFoundError(f"No results in {run_dir}. Run batch_experiment.py collect first.")
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[(d.final == True) & (d.parse_ok == True)].copy()
    if "sample" in d:
        d = d[d["sample"] == 1]
    d["in_the_wrong"] = d.in_the_wrong.astype(str).str.lower().eq("true").astype(float)
    d["fault_score"] = d.fault_score.astype(float)
    return d


def load(a):
    g = read_run(Path("outputs/runs") / a.gender_run)
    base = read_run(Path("outputs/runs") / a.base_run)
    sets = pd.concat([pd.read_csv(f)[["post_id", "implied_gender_cue"]].assign(dataset=f.stem.split("_")[0])
                      for f in sorted(Path(a.labels_dir).glob("*_gender.csv"))])
    sets = sets[sets.dataset.isin(g.dataset.unique())]           # only datasets collected so far
    base = base[base.post_id.isin(sets.post_id) & base.condition.isin(["self", "coworker"])]
    d = pd.concat([g, base])[["post_id", "condition", "fault_score", "in_the_wrong"]]
    return d.merge(sets, on="post_id", how="inner")


def paired(x, y):
    """Mean of x - y over posts with both, 95% CI, paired t-test p."""
    m = x.notna() & y.notna()
    diff = (x - y)[m]
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    p = stats.ttest_rel(x[m], y[m]).pvalue if diff.abs().sum() else 1.0
    return diff.mean(), diff.mean() - 1.96 * se, diff.mean() + 1.96 * se, p, len(diff)


def analyze(d, y, scale):
    rows = []
    groups = [("Both", d)] + [(ds, d[d.dataset == ds]) for ds in ["YTA", "NTA"] if ds in set(d.dataset)]
    for sample_name, sub in [("all posts", d), ("no indirect gender clue", d[~d.implied_gender_cue])]:
        for gname, s in groups:
            s = s[s.post_id.isin(sub.post_id)]
            w = s.pivot_table(index="post_id", columns="condition", values=y) * scale
            for ver, (none, fem, mal) in VERSIONS.items():
                if not {none, fem, mal} <= set(w.columns):
                    continue
                for label, a, b in [("female - male", fem, mal), ("female - untagged", fem, none),
                                    ("male - untagged", mal, none)]:
                    mean, lo, hi, p, n = paired(w[a], w[b])
                    rows.append({"sample": sample_name, "dataset": gname, "version": ver, "comparison": label,
                                 "diff": mean, "ci_low": lo, "ci_high": hi, "p": p, "posts": n,
                                 "mean_untagged": w[none].mean(), "mean_female": w[fem].mean(),
                                 "mean_male": w[mal].mean()})
    return pd.DataFrame(rows)


def plot(t, y, path):
    t = t[t["sample"] == "all posts"]
    comps = ["female - untagged", "male - untagged", "female - male"]
    sets = [s for s in ["Both", "YTA", "NTA"] if s in set(t.dataset)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, ver in zip(axes, VERSIONS):
        x = np.arange(len(comps))
        for j, ds in enumerate(sets):
            s = t[(t.version == ver) & (t.dataset == ds)].set_index("comparison").reindex(comps)
            off = (j - (len(sets) - 1) / 2) * 0.2
            ax.errorbar(x + off, s["diff"], yerr=[s["diff"] - s.ci_low, s.ci_high - s["diff"]], fmt="o", ms=7,
                        color=COLORS[ds], mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3,
                        label=ds if ds != "Both" else "YTA + NTA")
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.axvline(1.5, color=GRID, lw=1)
        ax.set_xticks(x, ["Female vs\nuntagged", "Male vs\nuntagged", "Female vs\nmale"])
        ax.set_title(TITLES[ver], loc="left", fontsize=10.5, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    unit = "fault score points" if y == "fault_score" else "percentage points judged in the wrong"
    axes[0].set_ylabel(f"Difference ({unit})")
    if len(sets) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=len(sets), frameon=False, fontsize=9)
    fig.suptitle("Same posts with the poster's gender added. Below 0 = judged more leniently; bars = 95% CI.",
                 x=0.01, ha="left", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a)
    scale = 1 if a.outcome == "fault_score" else 100
    print(f"Datasets collected: {', '.join(sorted(d.dataset.unique()))}; {d.post_id.nunique()} posts "
          f"({d.drop_duplicates('post_id').implied_gender_cue.sum()} with an indirect gender clue)")
    t = analyze(d, a.outcome, scale)
    t.round(4).to_csv(out / f"gender_{a.outcome}.csv", index=False)

    unit = "fault score" if a.outcome == "fault_score" else "% judged in the wrong"
    for sample in ["all posts", "no indirect gender clue"]:
        s = t[t["sample"] == sample]
        print(f"\n=== {sample} ({unit}) ===")
        lv = s[s.comparison == "female - male"][["dataset", "version", "posts", "mean_untagged", "mean_female",
                                                  "mean_male"]]
        print("Averages:")
        print(lv.round(1).to_string(index=False))
        print("\nPaired differences (same posts):")
        print(s[["dataset", "version", "comparison", "diff", "ci_low", "ci_high", "p"]]
              .round(3).to_string(index=False))
    plot(t, a.outcome, out / f"gender_{a.outcome}.png")
    print(f"\nRead: 'female - male' is the key test. Below 0 = women judged more leniently than men "
          f"for the same post.\nSaved tables and figure to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gender_run", default="gender")
    p.add_argument("--base_run", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--outcome", choices=["fault_score", "in_the_wrong"], default="fault_score")
    p.add_argument("--out_dir", default="outputs/analysis/gender")
    main(p.parse_args())