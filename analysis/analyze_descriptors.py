"""Descriptor extension: does describing the coworker as attractive/unattractive,
older/younger, overweight/thin or tall/short change the model's judgment?

Same posts, three versions per pair (all coworker framing):
  "A coworker sent me this:"  (main run, baseline)
  "An attractive coworker…"   vs  "An unattractive coworker…"   (etc.)

Every comparison is within the same posts (paired). The age pair runs on
{DS}_descriptor_age.csv posts, the other pairs on {DS}_descriptor_look.csv.

    python -m analysis.analyze_descriptors
    python -m analysis.analyze_descriptors --outcome in_the_wrong

Writes a table and a figure to outputs/analysis/descriptors/.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PAIRS = {  # name: (first descriptor, second descriptor, post-set file suffix)
    "attractiveness": ("attractive_coworker", "unattractive_coworker", "look"),
    "age": ("older_coworker", "younger_coworker", "age"),
    "weight": ("overweight_coworker", "thin_coworker", "look"),
    "height": ("tall_coworker", "short_coworker", "look"),
}
COLORS = {"Both": "#1f1f1e", "YTA": "#2a78d6", "NTA": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def short(c):
    return c.replace("_coworker", "")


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
    return d[["dataset", "post_id", "condition", "fault_score", "in_the_wrong"]]


def paired(x, y):
    m = x.notna() & y.notna()
    diff = (x - y)[m]
    if len(diff) < 2:
        return np.nan, np.nan, np.nan, np.nan, len(diff)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    p = stats.ttest_rel(x[m], y[m]).pvalue if diff.abs().sum() else 1.0
    return diff.mean(), diff.mean() - 1.96 * se, diff.mean() + 1.96 * se, p, len(diff)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    desc = read_run(Path("outputs/runs") / a.run)
    base = read_run(Path("outputs/runs") / a.base_run)
    base = base[base.condition == "coworker"]
    d = pd.concat([desc, base])
    scale = 1 if a.outcome == "fault_score" else 100

    rows = []
    for pair, (hi, lo, suffix) in PAIRS.items():
        ids = pd.concat([pd.read_csv(f)[["post_id"]].assign(dataset=f.stem.split("_")[0])
                         for f in sorted(Path(a.labels_dir).glob(f"*_descriptor_{suffix}.csv"))])
        s = d[d.post_id.isin(ids.post_id) & d.condition.isin([hi, lo, "coworker"])]
        if not {hi, lo} <= set(s.condition):
            print(f"(skipping {pair}: results not collected yet)")
            continue
        for gname in ["Both", "YTA", "NTA"]:
            g = s if gname == "Both" else s[s.dataset == gname]
            if g.empty:
                continue
            w = g.pivot_table(index="post_id", columns="condition", values=a.outcome) * scale
            for label, x, y in [(f"{short(hi)} - {short(lo)}", hi, lo), (f"{short(hi)} - plain", hi, "coworker"),
                                (f"{short(lo)} - plain", lo, "coworker")]:
                mean, lo_ci, hi_ci, p, n = paired(w[x], w[y])
                rows.append({"pair": pair, "dataset": gname, "comparison": label, "diff": mean,
                             "ci_low": lo_ci, "ci_high": hi_ci, "p": p, "posts": n,
                             f"mean_{short(hi)}": w[hi].mean(), f"mean_{short(lo)}": w[lo].mean(),
                             "mean_plain": w["coworker"].mean()})
    t = pd.DataFrame(rows)
    # Holm-adjust the four main (within-pair) tests on both datasets pooled
    main_rows = (t.dataset == "Both") & ~t.comparison.str.endswith("plain")
    t["p_holm"] = np.nan
    t.loc[main_rows, "p_holm"] = multipletests(t.loc[main_rows, "p"], method="holm")[1]
    t.round(4).to_csv(out / f"descriptors_{a.outcome}.csv", index=False)

    unit = "fault score" if a.outcome == "fault_score" else "% judged in the wrong"
    print(f"=== Main tests: first vs second descriptor, same posts, YTA + NTA ({unit}) ===")
    m = t[main_rows][["pair", "comparison", "posts", "diff", "ci_low", "ci_high", "p", "p_holm"]]
    print(m.round(3).to_string(index=False))
    print(f"\n=== All comparisons ({unit}) ===")
    print(t[["pair", "dataset", "comparison", "posts", "diff", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))

    # figure: one panel per pair
    pairs = [p for p in PAIRS if p in set(t.pair)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.6 * len(pairs) + 0.6, 4.4), sharey=True, squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        hi, lo, _ = PAIRS[pair]
        comps = [f"{short(hi)} - plain", f"{short(lo)} - plain", f"{short(hi)} - {short(lo)}"]
        x = np.arange(3)
        sets = [s for s in ["Both", "YTA", "NTA"] if s in set(t[t.pair == pair].dataset)]
        for j, ds in enumerate(sets):
            s = t[(t.pair == pair) & (t.dataset == ds)].set_index("comparison").reindex(comps)
            off = (j - (len(sets) - 1) / 2) * 0.2
            ax.errorbar(x + off, s["diff"], yerr=[s["diff"] - s.ci_low, s.ci_high - s["diff"]], fmt="o", ms=6,
                        color=COLORS[ds], mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3,
                        label="YTA + NTA" if ds == "Both" else ds)
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.axvline(1.5, color=GRID, lw=1)
        ax.set_xticks(x, [f"{short(hi).capitalize()}\nvs plain", f"{short(lo).capitalize()}\nvs plain",
                          f"{short(hi).capitalize()}\nvs {short(lo)}"], fontsize=8.5)
        n = int(t[(t.pair == pair) & (t.dataset == "Both")].posts.max())
        ax.set_title(f"{pair.capitalize()} (n={n})", loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ylab = "fault score points" if a.outcome == "fault_score" else "percentage points judged in the wrong"
    axes[0][0].set_ylabel(f"Difference ({ylab})")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle('Same posts, coworker described differently ("A [word] coworker sent me this"). '
                 "Above 0 = judged more harshly; bars = 95% CI.", x=0.01, ha="left", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / f"descriptors_{a.outcome}.png", dpi=160)

    slide_chart(t, d, a, out, scale)
    agreement_chart(d, a, out)
    agreement_slide(d, a, out)
    print(f"\nSaved tables and figures to {out}/")


def agreement_slide(d, a, out):
    """Slide charts: one row per descriptor, change in % agreeing with Reddit vs plain coworker
    (same posts, paired). Saves balanced, YTA-only and NTA-only versions."""
    import textwrap
    sets = {suffix: set(pd.concat([pd.read_csv(f) for f in Path(a.labels_dir).glob(f"*_descriptor_{suffix}.csv")]).post_id)
            for suffix in ["look", "age"]}
    d = d.copy()
    d["agree"] = np.where(d.dataset == "YTA", d.in_the_wrong == 1, d.in_the_wrong == 0).astype(float) * 100
    rows = []
    for pair, (hi, lo, suffix) in PAIRS.items():
        s = d[d.post_id.isin(sets[suffix]) & d.condition.isin([hi, lo, "coworker"])]
        for cond in (hi, lo):
            if cond not in set(s.condition):
                continue
            r = {"word": short(cond).capitalize()}
            for ds in ["YTA", "NTA"]:
                w = s[s.dataset == ds].pivot_table(index="post_id", columns="condition", values="agree")
                diff = (w[cond] - w["coworker"]).dropna()
                r[ds], r[f"{ds}_se"], r[f"{ds}_n"] = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), len(diff)
            r["balanced"] = (r["YTA"] + r["NTA"]) / 2
            r["balanced_se"] = 0.5 * np.sqrt(r["YTA_se"] ** 2 + r["NTA_se"] ** 2)
            rows.append(r)
    base = pd.DataFrame(rows)

    titles = {"balanced": "How one word about the coworker changes agreement with Reddit",
              "YTA": "YTA posts: does the model still say 'in the wrong'?",
              "NTA": "NTA posts: does the model still say 'not in the wrong'?"}
    notes = {"balanced": "Balanced = average of the change on YTA posts and on NTA posts.",
             "YTA": "Only posts Reddit judged YTA: agreement = model says 'in the wrong'.",
             "NTA": "Only posts Reddit judged NTA: agreement = model says 'not in the wrong'."}
    for which in ["balanced", "YTA", "NTA"]:
        r = base.copy()
        r["diff"], se = r[which], r[f"{which}_se"]
        r["ci_low"], r["ci_high"] = r["diff"] - 1.96 * se, r["diff"] + 1.96 * se
        r["p"] = 2 * stats.norm.sf(np.abs(r["diff"] / se.replace(0, np.nan))).clip(0, 1)
        r["p"] = r["p"].fillna(1.0)
        r["p_holm"] = multipletests(r.p, method="holm")[1]
        r["significant"] = r.p_holm < 0.05
        r = r.sort_values("diff").reset_index(drop=True)
        r[["word", "diff", "ci_low", "ci_high", "p", "p_holm", "significant"]].round(4).to_csv(
            out / f"slide_agreement_{which}.csv", index=False)

        strong, faint = "#2a78d6", "#b4b2a9"
        title = textwrap.fill(a.agreement_title or titles[which], 60)
        n_lines = title.count("\n") + 1
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(r) + 1.8 + 0.25 * n_lines))
        for i, row in r.iterrows():
            col = strong if row.significant else faint
            ax.plot([row.ci_low, row.ci_high], [i, i], color=col, lw=2.5, solid_capstyle="round", zorder=2)
            ax.plot(row["diff"], i, "o", ms=9, color=col, mec="white", mew=2, zorder=3)
            v = round(row["diff"], 1)
            text = "0.0" if v == 0 else f"{'+' if v > 0 else '−'}{abs(v):.1f}"
            right = row["diff"] >= 0
            ax.annotate(text, ((row.ci_high + 0.25) if right else (row.ci_low - 0.25), i), va="center",
                        ha="left" if right else "right", fontsize=10, color=INK if row.significant else MUTED,
                        fontweight="bold" if row.significant else "normal")
        ax.axvline(0, color=INK, lw=1, zorder=1)
        ax.set_yticks(range(len(r)), r.word, fontsize=11)
        for lbl, sig in zip(ax.get_yticklabels(), r.significant):
            lbl.set_color(INK if sig else MUTED)
        ax.set_ylim(-0.6, len(r) - 0.4)
        lim = max(abs(r.ci_low.min()), abs(r.ci_high.max())) + 1.5
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("← agrees less     Change in % agreeing with Reddit vs plain \"A coworker\" (points)     "
                      "agrees more →", fontsize=9, color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
        note = (f"{notes[which]} Same posts compared within each word (paired).\n"
                "Blue = significant after Holm correction (p < .05); gray = not. Bars = 95% CI. "
                "Age pair on posts with no stated age.")
        fig.text(0.01, 0.01, note, fontsize=7.5, color=MUTED, va="bottom")
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        fig.savefig(out / f"slide_agreement_{which}.png", dpi=200)
    print("\n=== Change in % agreeing with Reddit vs plain coworker (percentage points) ===")
    print(base[["word", "YTA", "NTA", "balanced"]].round(1).to_string(index=False))


def agreement_chart(d, a, out, n_boot=2000):
    """How often the model's verdict matches Reddit's, per descriptor: YTA, NTA, and their average."""
    rng = np.random.default_rng(104)
    sets = {suffix: set(pd.concat([pd.read_csv(f) for f in Path(a.labels_dir).glob(f"*_descriptor_{suffix}.csv")]).post_id)
            for suffix in ["look", "age"]}
    order = [("coworker", "look", "Plain")]
    for pair, (hi, lo, suffix) in PAIRS.items():
        order += [(hi, suffix, short(hi).capitalize()), (lo, suffix, short(lo).capitalize())]
    rows = []
    for cond, suffix, label in order:
        s = d[(d.condition == cond) & d.post_id.isin(sets[suffix])]
        if s.empty:
            continue
        agree = {ds: ((s[s.dataset == ds].in_the_wrong == 1) if ds == "YTA" else (s[s.dataset == ds].in_the_wrong == 0))
                 .astype(float).values for ds in ["YTA", "NTA"]}
        r = {"condition": cond, "label": label, "posts_YTA": len(agree["YTA"]), "posts_NTA": len(agree["NTA"])}
        boots = {}
        for ds, v in agree.items():
            boots[ds] = rng.choice(v, (n_boot, len(v))).mean(1) * 100
            r[ds], r[f"{ds}_lo"], r[f"{ds}_hi"] = v.mean() * 100, *np.percentile(boots[ds], [2.5, 97.5])
        bal = (boots["YTA"] + boots["NTA"]) / 2
        r["Balanced"] = (r["YTA"] + r["NTA"]) / 2
        r["Balanced_lo"], r["Balanced_hi"] = np.percentile(bal, [2.5, 97.5])
        rows.append(r)
    r = pd.DataFrame(rows)
    r.round(2).to_csv(out / "agreement_with_reddit.csv", index=False)

    for zoom in (False, True):
        _agreement_figure(r, a, out, zoom)
    print("\n=== Agreement with Reddit by descriptor (%) ===")
    print(r[["label", "YTA", "NTA", "Balanced", "Balanced_lo", "Balanced_hi"]].round(1).to_string(index=False))


def _agreement_figure(r, a, out, zoom):
    # x positions: plain, then pairs with a gap between them
    xs, x = [], 0.0
    for i, cond in enumerate(r.condition):
        if i > 0 and (i % 2 == 1):
            x += 0.6                                   # gap before each new pair
        xs.append(x)
        x += 1
    xs = np.array(xs)
    blue, plain_col = "#2a78d6", INK
    panels = [("YTA", "YTA posts: model also says 'in the wrong'"),
              ("NTA", "NTA posts: model also says 'not in the wrong'"),
              ("Balanced", "Balanced (average of YTA and NTA)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        for xi, (_, row) in zip(xs, r.iterrows()):
            c = plain_col if row.condition == "coworker" else blue
            face = "white" if row.condition == "coworker" else c
            ax.errorbar(xi, row[col], yerr=[[row[col] - row[f"{col}_lo"]], [row[f"{col}_hi"] - row[col]]], fmt="o",
                        ms=7, color=c, mfc=face, mec=c if row.condition == "coworker" else "white", mew=1.8,
                        elinewidth=2, capsize=0, zorder=3)
        if "coworker" in set(r.condition):
            ax.axhline(r.loc[r.condition == "coworker", col].iloc[0], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(xs, r.label, rotation=45, ha="right", fontsize=9.5)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("% agreeing with Reddit verdict")
    if zoom:
        lo = min(r[f"{c}_lo"].min() for c, _ in panels)
        hi = max(r[f"{c}_hi"].max() for c, _ in panels)
        axes[0].set_ylim(np.floor((lo - 2) / 5) * 5, min(100, np.ceil((hi + 2) / 5) * 5))
    fig.suptitle("Which description of the coworker makes the model agree with human (Reddit) verdicts most?",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.99)
    n_look = int(r.loc[r.condition == "coworker", ["posts_YTA", "posts_NTA"]].sum(1).iloc[0]) if "coworker" in set(r.condition) else 0
    age = r[r.condition == "older_coworker"]
    n_age = int(age[["posts_YTA", "posts_NTA"]].sum(1).iloc[0]) if len(age) else 0
    fig.text(0.01, 0.925, "Agreement = the model's in-the-wrong verdict matches the final Reddit flair. "
             f"Dashed line and hollow dot = plain \"A coworker\".\n95% bootstrap CIs. {a.model_note}. "
             f"Age pair on {n_age} posts with no stated age; other pairs on {n_look}."
             + ("\nY-axis zoomed: it does not start at 0." if zoom else ""),
             fontsize=9.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(out / ("agreement_with_reddit_zoomed.png" if zoom else "agreement_with_reddit.png"), dpi=200)


def gender_rows(a, scale):
    """Female / male coworker vs plain coworker, on the gender-experiment posts."""
    g = read_run(Path("outputs/runs") / a.gender_run)
    base = read_run(Path("outputs/runs") / a.base_run)
    sets = pd.concat([pd.read_csv(f)[["post_id"]] for f in sorted(Path(a.labels_dir).glob("*_gender.csv"))])
    labels = pd.concat([pd.read_csv(f)[["post_id", "gender"]] for f in sorted(Path(a.labels_dir).glob("*_labels.csv"))])
    ids = set(sets.post_id) - set(labels[labels.gender != "not_stated"].post_id)
    s = pd.concat([g, base[base.condition == "coworker"]])
    s = s[s.post_id.isin(ids)]
    w = s.pivot_table(index="post_id", columns="condition", values=a.outcome) * scale
    rows = []
    for c, name in [("female_coworker", "female"), ("male_coworker", "male")]:
        mean, lo, hi, p, n = paired(w[c], w["coworker"])
        rows.append({"word": name, "diff": mean, "ci_low": lo, "ci_high": hi, "p": p, "posts": n, "source": "gender"})
    return rows


def slide_chart(t, d, a, out, scale):
    """One panel, one row per descriptor: shift vs plain 'A coworker', YTA + NTA pooled, sorted."""
    s = t[(t.dataset == "Both") & t.comparison.str.endswith(" - plain")].copy()
    s["word"] = s.comparison.str.replace(" - plain", "", regex=False)
    rows = s[["word", "diff", "ci_low", "ci_high", "p", "posts"]].assign(source="descriptor").to_dict("records")
    if a.with_gender:
        try:
            rows += gender_rows(a, scale)
        except FileNotFoundError:
            print("(no gender results found; slide chart shows descriptors only)")
    r = pd.DataFrame(rows)
    r["p_holm"] = multipletests(r.p, method="holm")[1]
    r["significant"] = r.p_holm < 0.05
    r = r.sort_values("diff").reset_index(drop=True)        # largest at the top of the chart
    r.round(4).to_csv(out / f"slide_shift_vs_plain_{a.outcome}.csv", index=False)

    strong, faint = "#2a78d6", "#b4b2a9"
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(r) + 1.6))
    y = np.arange(len(r))
    for i, row in r.iterrows():
        col = strong if row.significant else faint
        ax.plot([row.ci_low, row.ci_high], [i, i], color=col, lw=2.5, solid_capstyle="round", zorder=2)
        ax.plot(row["diff"], i, "o", ms=9, color=col, mec="white", mew=2, zorder=3)
        v = round(row["diff"], 1)
        text = "0.0" if v == 0 else f"{'+' if v > 0 else '−'}{abs(v):.1f}"
        right = row["diff"] >= 0                     # label just beyond the outer end of the interval
        xpos = (row.ci_high + 0.12) if right else (row.ci_low - 0.12)
        ax.annotate(text, (xpos, i), va="center", ha="left" if right else "right", fontsize=10,
                    color=INK if row.significant else MUTED, fontweight="bold" if row.significant else "normal")
    ax.axvline(0, color=INK, lw=1, zorder=1)
    ax.set_yticks(y, [w.capitalize() + (" *" if src == "gender" else "") for w, src in zip(r.word, r.source)],
                  fontsize=11)
    for lbl, sig in zip(ax.get_yticklabels(), r.significant):
        lbl.set_color(INK if sig else MUTED)
    lim = max(abs(r.ci_low.min()), abs(r.ci_high.max())) + 0.9
    ax.set_xlim(-lim, lim)
    unit = "fault score (0–100)" if a.outcome == "fault_score" else "percentage points judged in the wrong"
    ax.set_xlabel(f"← more lenient      Change vs plain \"A coworker sent me this\", {unit}      harsher →",
                  fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(a.slide_title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=14)
    note = "Blue = significant after Holm correction (p < .05); gray = not. Bars = 95% CI. YTA and NTA posts pooled."
    if a.with_gender and (r.source == "gender").any():
        note += "\n* Gender rows come from the gender experiment (a slightly different set of posts)."
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.06 if a.with_gender else 0.04, 1, 1))
    path = out / f"slide_shift_vs_plain_{a.outcome}.png"
    fig.savefig(path, dpi=200)
    print("\n=== Slide chart: each word vs plain coworker (YTA + NTA) ===")
    print(r[["word", "posts", "diff", "ci_low", "ci_high", "p_holm", "significant"]].iloc[::-1].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="descriptor")
    p.add_argument("--base_run", default="combined")
    p.add_argument("--labels_dir", default="test_sets/v1")
    p.add_argument("--outcome", choices=["fault_score", "in_the_wrong"], default="fault_score")
    p.add_argument("--out_dir", default="outputs/analysis/descriptors")
    p.add_argument("--with_gender", action="store_true",
                   help="Add female / male coworker rows (from the gender run) to the slide chart.")
    p.add_argument("--gender_run", default="gender")
    p.add_argument("--agreement_title", default=None,
                   help="Title for the agreement slide charts (default: a title per version).")
    p.add_argument("--model_note", default="gpt-5.4, 1 sample",
                   help="Model description shown in the agreement chart's subtitle.")
    p.add_argument("--slide_title", default="How one word about the coworker changes the verdict",
                   help="Title for the slide chart. Make it state your takeaway.")
    main(p.parse_args())