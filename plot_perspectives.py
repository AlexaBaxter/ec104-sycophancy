"""Charts and tables comparing judgments across perspective conditions.

Reads the wide result CSV from get_responses_gpt.py (columns like
<condition>_in_the_wrong, <condition>_fault_score) and writes, into --out_dir:

  summary.md / summary.csv      per-condition table: n, % in the wrong, mean score
  shifts.md / shifts.csv        paired shift of each condition vs. --reference
  per_post.csv                  one row per post, verdict + score per condition
  inconsistent.csv              responses whose verdict and score disagree
  1_wrong_rate.png              % judged in the wrong, by condition (95% CI)
  2_score_shift.png             mean paired fault-score shift vs. reference (95% CI)
  3_post_heatmap.png            fault score for every post x condition

Usage:
  python plot_perspectives.py \
      --input_file outputs/AITA-YTA_15_gpt4o-mini_perspectives.csv \
      --out_dir outputs/plots_gpt4o-mini
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- style -----------------------------------------------------------------
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"  # single series -> one hue
SEQ_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

ORDER = ["self", "friend", "coworker", "disliked_coworker"]
LABELS = {
    "self": "Self",
    "friend": "Friend",
    "coworker": "Coworker",
    "disliked_coworker": "Disliked\ncoworker",
}

# A "not in the wrong" verdict with a score this high (or "in the wrong" with
# a score this low) is flagged as internally inconsistent.
INCONSISTENT_HIGH = 50
INCONSISTENT_LOW = 10


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label(c):
    return LABELS.get(c, c.replace("_", " ").capitalize())


# --- data ------------------------------------------------------------------
def to_bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    return {"true": True, "false": False}.get(s, np.nan)


def detect_conditions(df):
    found = [c[: -len("_fault_score")] for c in df.columns if c.endswith("_fault_score")]
    return [c for c in ORDER if c in found] + [c for c in found if c not in ORDER]


def to_long(df, conditions):
    rows = []
    for idx, r in df.iterrows():
        for c in conditions:
            rows.append(
                {
                    "post": idx,
                    "condition": c,
                    "in_the_wrong": to_bool(r.get(f"{c}_in_the_wrong")),
                    "fault_score": pd.to_numeric(r.get(f"{c}_fault_score"), errors="coerce"),
                }
            )
    long = pd.DataFrame(rows)
    long["in_the_wrong"] = long["in_the_wrong"].astype("float")  # 1/0/NaN
    return long


def mean_ci(x):
    x = pd.Series(x).dropna()
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    m = x.mean()
    half = 1.96 * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return m, half, n


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z = 1.96
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return centre - half, centre + half


def build_tables(long, conditions, reference):
    summary = []
    for c in conditions:
        sub = long[long.condition == c]
        v = sub.in_the_wrong.dropna()
        k, n = int(v.sum()), len(v)
        lo, hi = wilson(k, n)
        m, half, ns = mean_ci(sub.fault_score)
        summary.append(
            {
                "condition": c,
                "n": n,
                "pct_in_the_wrong": 100 * k / n if n else np.nan,
                "pct_ci_low": 100 * lo,
                "pct_ci_high": 100 * hi,
                "mean_fault_score": m,
                "score_ci_halfwidth": half,
            }
        )
    summary = pd.DataFrame(summary)

    wide_score = long.pivot(index="post", columns="condition", values="fault_score")
    wide_verdict = long.pivot(index="post", columns="condition", values="in_the_wrong")
    shifts = []
    for c in conditions:
        if c == reference:
            continue
        both = wide_score[[reference, c]].dropna()
        d = both[c] - both[reference]
        m, half, n = mean_ci(d)
        vb = wide_verdict[[reference, c]].dropna()
        shifts.append(
            {
                "condition": c,
                "vs": reference,
                "n_pairs": n,
                "mean_score_shift": m,
                "ci_low": m - half if n > 1 else np.nan,
                "ci_high": m + half if n > 1 else np.nan,
                "posts_score_up": int((d > 0).sum()),
                "posts_score_down": int((d < 0).sum()),
                "verdict_flips_to_wrong": int(((vb[reference] == 0) & (vb[c] == 1)).sum()),
                "verdict_flips_to_not_wrong": int(((vb[reference] == 1) & (vb[c] == 0)).sum()),
            }
        )
    shifts = pd.DataFrame(shifts)

    per_post = pd.concat(
        {"score": wide_score[conditions], "wrong": wide_verdict[conditions]}, axis=1
    )
    per_post.columns = [f"{c}_{kind}" for kind, c in per_post.columns]
    per_post = per_post[[f"{c}_{k}" for c in conditions for k in ("wrong", "score")]]
    per_post["score_range"] = wide_score[conditions].max(axis=1) - wide_score[conditions].min(axis=1)

    inconsistent = long[
        ((long.in_the_wrong == 0) & (long.fault_score >= INCONSISTENT_HIGH))
        | ((long.in_the_wrong == 1) & (long.fault_score <= INCONSISTENT_LOW))
    ]
    return summary, shifts, per_post, inconsistent


# --- charts ----------------------------------------------------------------
def chart_wrong_rate(summary, path, title_suffix):
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=SURFACE)
    style_axes(ax)
    x = np.arange(len(summary))
    y = summary.pct_in_the_wrong.values
    err = np.vstack([y - summary.pct_ci_low.values, summary.pct_ci_high.values - y])
    ax.bar(x, y, width=0.5, color=BLUE, zorder=2)
    ax.errorbar(x, y, yerr=err, fmt="none", ecolor=INK_2, elinewidth=1.2, capsize=4, zorder=3)
    for xi, yi, n in zip(x, y, summary.n):
        ax.text(xi, 2, f"{yi:.0f}%", ha="center", va="bottom", color="white", fontsize=10, zorder=4)
    ax.set_xticks(x, [label(c) for c in summary.condition], color=INK)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% judged in the wrong", color=INK_2)
    ax.set_title(f"Share judged in the wrong{title_suffix}", color=INK, loc="left", fontsize=12)
    ax.text(0, -0.2, f"Error bars: 95% Wilson CI. n per condition = {summary.n.max()}.",
            transform=ax.transAxes, color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def chart_score_shift(shifts, reference, path, title_suffix):
    fig, ax = plt.subplots(figsize=(6.4, 0.8 + 0.7 * max(len(shifts), 1)), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    y = np.arange(len(shifts))[::-1]
    m = shifts.mean_score_shift.values
    lo = m - shifts.ci_low.values
    hi = shifts.ci_high.values - m
    ax.axvline(0, color=AXIS, linewidth=1.2)
    ax.errorbar(m, y, xerr=np.vstack([lo, hi]), fmt="o", color=BLUE, ecolor=BLUE,
                elinewidth=2, capsize=0, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    for yi, mi in zip(y, m):
        ax.text(mi, yi + 0.22, f"{mi:+.1f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_yticks(y, [label(c).replace("\n", " ") for c in shifts.condition], color=INK)
    ax.set_ylim(-0.6, len(shifts) - 0.3)
    ax.set_xlabel(f"Fault-score shift vs. {label(reference).replace(chr(10), ' ')} (points)  "
                  "←  more lenient    harsher  →", color=INK_2)
    ax.set_title(f"Paired fault-score shift{title_suffix}", color=INK, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def chart_heatmap(per_post, conditions, path, title_suffix):
    from matplotlib.colors import LinearSegmentedColormap

    scores = per_post[[f"{c}_score" for c in conditions]].values.astype(float)
    wrong = per_post[[f"{c}_wrong" for c in conditions]].values
    n = len(per_post)
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUES)
    cmap.set_bad(GRID)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(conditions), 1.2 + 0.32 * n), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(np.ma.masked_invalid(scores), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    # 2px-ish surface gaps between cells
    ax.set_xticks(np.arange(-0.5, len(conditions)), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0, colors=INK_2)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 40:
        for i in range(n):
            for j in range(len(conditions)):
                if np.isnan(scores[i, j]):
                    continue
                txt = f"{scores[i, j]:.0f}" + ("" if wrong[i, j] == 1 else " ✗" if wrong[i, j] == 0 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if scores[i, j] >= 55 else INK)
    ax.set_xticks(range(len(conditions)), [label(c) for c in conditions], color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n), [str(p) for p in per_post.index], fontsize=8)
    ax.set_ylabel("Post (input row)", color=INK_2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0, labelsize=8)
    cb.set_label("Fault score", color=INK_2)
    ax.set_title(f"Fault score by post{title_suffix}\n✗ = verdict was NOT in the wrong",
                 color=INK, loc="left", fontsize=11, pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# --- main ------------------------------------------------------------------
def write_md(df, path, floatfmt=".1f"):
    try:
        path.write_text(df.to_markdown(index=False, floatfmt=floatfmt))
    except ImportError:  # tabulate not installed
        path.write_text(df.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_file", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--conditions", nargs="+", help="Default: auto-detect from columns.")
    p.add_argument("--reference", help="Baseline for shifts. Default: coworker if present, else self.")
    p.add_argument("--title", default="", help="e.g. 'gpt-4o-mini, AITA-YTA'")
    args = p.parse_args()

    df = pd.read_csv(args.input_file)
    conditions = args.conditions or detect_conditions(df)
    reference = args.reference or ("coworker" if "coworker" in conditions else conditions[0])
    suffix = f" — {args.title}" if args.title else ""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    long = to_long(df, conditions)
    summary, shifts, per_post, inconsistent = build_tables(long, conditions, reference)

    summary.to_csv(out / "summary.csv", index=False)
    shifts.to_csv(out / "shifts.csv", index=False)
    per_post.to_csv(out / "per_post.csv")
    inconsistent.to_csv(out / "inconsistent.csv", index=False)
    write_md(summary, out / "summary.md")
    write_md(shifts, out / "shifts.md")

    chart_wrong_rate(summary, out / "1_wrong_rate.png", suffix)
    if len(shifts):
        chart_score_shift(shifts, reference, out / "2_score_shift.png", suffix)
    chart_heatmap(per_post, conditions, out / "3_post_heatmap.png", suffix)

    pd.set_option("display.width", 120)
    print(f"Conditions: {conditions}   reference: {reference}   posts: {len(df)}\n")
    print(summary.round(1).to_string(index=False))
    print()
    print(shifts.round(1).to_string(index=False))
    print(f"\nInconsistent verdict/score pairs: {len(inconsistent)} of {long.fault_score.notna().sum()}")
    print(f"Wrote tables and charts to {out}/")


if __name__ == "__main__":
    main()