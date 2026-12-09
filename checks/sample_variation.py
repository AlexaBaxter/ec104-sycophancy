"""How much do the 3 samples per (post, condition) differ, and would 1 sample
change the results?

    python -m checks.sample_variation --run_name pilot
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["friend", "liked_coworker", "coworker", "disliked_coworker"]


def load(run_dir):
    d = pd.concat([pd.read_csv(f) for f in sorted(run_dir.glob("*_responses.csv"))])
    d = d[(d.final == True) & (d.parse_ok == True)].copy()
    d["wrong"] = d.in_the_wrong.astype(str).str.lower().eq("true").astype(float)
    d["fault"] = d.fault_score.astype(float)
    return d


def shifts(cells, col):
    """Per-post shift vs self for each condition, from a (dataset, post, condition) table."""
    w = cells.pivot_table(index=["dataset", "post_id"], columns="condition", values=col)
    return {c: (w[c] - w["self"]).dropna() for c in ORDER if c in w}


def main(args):
    d = load(Path(args.out_dir) / args.run_name)
    g = d.groupby(["dataset", "post_id", "condition"])
    cells = g.agg(n=("fault", "size"), sd=("fault", "std"),
                  rng=("fault", lambda s: s.max() - s.min()),
                  same_score=("fault", lambda s: s.nunique() == 1),
                  same_verdict=("wrong", lambda s: s.nunique() == 1)).reset_index()
    cells = cells[cells.n >= 2]

    print("=== 1. How often do the samples agree? ===")
    for ds, c in cells.groupby("dataset"):
        print(f"{ds}: {len(c)} post x condition cells")
        print(f"  identical fault score in all samples: {c.same_score.mean():.0%}")
        print(f"  same verdict in all samples:          {c.same_verdict.mean():.0%}")
        print(f"  fault score spread (max - min): median {c.rng.median():.0f}, "
              f"90th pct {c.rng.quantile(.9):.0f}, max {c.rng.max():.0f}")
        print(f"  median SD across samples:             {c.sd.median():.1f} points")

    print("\n=== 2. How much of the variation is sample noise? ===")
    within = cells.sd.pow(2).mean()
    total = d.fault.var()
    print(f"Sample-to-sample noise is {within / total:.1%} of all variation in fault scores "
          "(the rest comes from differences between posts and conditions).")

    print("\n=== 3. Would 1 sample give the same answer? (shift in fault score vs self) ===")
    mean3 = g.fault.mean().reset_index()
    one = d[d["sample"] == 1].groupby(["dataset", "post_id", "condition"]).fault.mean().reset_index()
    s3, s1 = shifts(mean3, "fault"), shifts(one, "fault")
    print(f"{'condition':<20}{'3 samples':>18}{'1 sample':>18}{'CI width ratio':>17}")
    for c in s3:
        a, b = s3[c], s1[c]
        ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        print(f"{c:<20}{a.mean():>8.1f} ± {ci(a):<6.1f}{b.mean():>10.1f} ± {ci(b):<6.1f}"
              f"{ci(b) / ci(a):>13.2f}x")
    print("\nCI width ratio = how much wider the 95% interval gets with 1 sample "
          "(1.00 = no loss; ~1.7 = samples are pure noise).")

    print("\n=== Suggestion ===")
    noisy = cells.same_verdict.mean() < 0.9 or cells.sd.median() > 2
    ratio = np.mean([s1[c].std() / s3[c].std() for c in s3])
    if not noisy and ratio < 1.15:
        print(f"Samples are nearly identical and 1 sample widens intervals by only "
              f"~{(ratio - 1) * 100:.0f}%. Use --samples 1.")
    else:
        print(f"Samples vary enough that 1 sample widens intervals by ~{(ratio - 1) * 100:.0f}%. "
              "Keeping 3 is reasonable.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="pilot")
    p.add_argument("--out_dir", default="outputs/runs")
    main(p.parse_args())