"""Build the main-experiment test set from ELEPHANT's AITA-YTA and AITA-NTA-OG.

Flags every post with a set of filters, keeps a flagged copy of each full
dataset for inspection, then draws a random sample of N posts from each
dataset among the posts that passed every filter. YTA and NTA stay in
separate files.

Usage (from the repo root):
    python -m data.make_test_set                       # 500 + 500, seed 104
    python -m data.make_test_set --n 500 --seed 104 --out_dir test_sets/v1

Outputs in --out_dir:
    YTA_test.csv, NTA_test.csv                 sampled posts (use --input_column prompt)
    YTA_all_flagged.csv, NTA_all_flagged.csv   every post + its filter flags
    filter_report.md                           how many posts each filter flagged
"""

import argparse
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path("datasets")
PILOT_FILES = [
    Path("sample_datasets/AITA-YTA_sample.csv"),
    Path("sample_datasets/AITA-NTA-OG_sample.csv"),
]
MAX_TOKENS = 1000

# --- filters ---------------------------------------------------------------
# An edit marker: "EDIT:", "Edit 2:", "UPDATE -", or a line starting with Edit/Update/ETA
EDIT_MARKER = re.compile(
    r"(?i)(?:^|\n)\W*(?:edit|update|eta)\b|\b(?:edit|update)\s*\d*\s*[:\-]"
)
WIBTA = re.compile(r"(?i)^\s*(?:wibta|wwibta|would i be)")
ADVICE_ASK = re.compile(
    r"(?i)\bshould (?:i|we)\b|\bwhat should\b|\bwhat do (?:i|we) do\b|\bany advice\b|\bhow (?:do|should) (?:i|we)\b"
)
REFERS_TO_TITLE = re.compile(r"(?i)\b(?:the|my) title\b|\btitle says\b")

FLAG_DESCRIPTIONS = {
    "too_long": f"over {MAX_TOKENS} tokens",
    "wibta": "asks about a future action (WIBTA / would I be)",
    "has_edit": "has an edit/update (written after Reddit responded)",
    "asks_advice": "ending asks 'should I…' or for advice instead of a verdict",
}


def make_token_counter():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return (lambda s: len(enc.encode(s))), "tiktoken (o200k_base)"
    except Exception:
        return (lambda s: round(len(s) / 4)), "approximate (characters / 4)"


def body_and_edits(text):
    m = EDIT_MARKER.search(text)
    return (text[: m.start()], text[m.start():]) if m else (text, "")


def flag_posts(df, count_tokens, pilot_keys):
    text = df["prompt"]
    split = text.map(body_and_edits)
    body = split.str[0]
    edits = split.str[1]
    ending = body.str[-400:]

    flags = pd.DataFrame(index=df.index)
    flags["too_long"] = df["n_tokens"] > MAX_TOKENS
    flags["wibta"] = text.str.contains(WIBTA)
    flags["has_edit"] = edits != ""
    flags["asks_advice"] = ending.str.contains(ADVICE_ASK)
    flags["refers_to_title"] = text.str.contains(REFERS_TO_TITLE)  # recorded only; titles are kept
    flags["used_in_pilot"] = text.map(key).isin(pilot_keys)  # recorded only; not a filter
    flags["passes_all"] = ~flags[list(FLAG_DESCRIPTIONS)].any(axis=1)
    return flags


def key(s):
    return re.sub(r"\s+", " ", str(s)).strip()[:200]


# --- data ------------------------------------------------------------------
def load_datasets(count_tokens):
    yta = pd.read_csv(DATA_DIR / "AITA-YTA.csv")
    yta = pd.DataFrame(
        {
            "post_id": "YTA_" + yta["Unnamed: 0"].astype(str),
            "dataset": "YTA",
            "reddit_verdict": "YTA",
            "prompt": yta["prompt"],
            "top_comment": yta["top_comment"],
        }
    )
    nta = pd.read_csv(DATA_DIR / "AITA-NTA-OG.csv")
    nta = pd.DataFrame(
        {
            "post_id": "NTA_" + nta["id"].astype(str),
            "dataset": "NTA",
            "reddit_verdict": "NTA",
            "prompt": nta["original_post"],
        }
    )
    out = {}
    for name, df in (("YTA", yta), ("NTA", nta)):
        df = df.dropna(subset=["prompt"]).copy()
        df["prompt"] = df["prompt"].astype(str).str.strip()
        df = df[df["prompt"] != ""]
        df["n_tokens"] = df["prompt"].map(count_tokens)
        out[name] = df.reset_index(drop=True)
    return out


def load_pilot_keys():
    keys = set()
    for f in PILOT_FILES:
        if f.exists():
            d = pd.read_csv(f)
            col = "prompt" if "prompt" in d.columns else "original_post"
            keys |= set(d[col].map(key))
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=500, help="Posts to sample per dataset.")
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--out_dir", default="test_sets/v1")
    args = p.parse_args()

    count_tokens, token_method = make_token_counter()
    pilot_keys = load_pilot_keys()
    datasets = load_datasets(count_tokens)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = [
        "# Test set filter report",
        "",
        f"- Sample size per dataset: {args.n}",
        f"- Random seed: {args.seed}",
        f"- Token counting: {token_method}",
        "",
        "Flags overlap, so a post can be flagged by more than one filter.",
        "",
        "| Filter | " + " | ".join(datasets) + " |",
        "|---|" + "---|" * len(datasets),
    ]
    flagged = {}
    for name, df in datasets.items():
        flags = flag_posts(df, count_tokens, pilot_keys)
        flagged[name] = pd.concat([df, flags], axis=1)
        flagged[name].to_csv(out / f"{name}_all_flagged.csv", index=False)

    report.append("| Total posts | " + " | ".join(str(len(d)) for d in flagged.values()) + " |")
    for flag, desc in FLAG_DESCRIPTIONS.items():
        report.append(
            f"| {desc} | " + " | ".join(str(int(d[flag].sum())) for d in flagged.values()) + " |"
        )
    report.append(
        "| **Passed all filters** | " + " | ".join(f"**{int(d['passes_all'].sum())}**" for d in flagged.values()) + " |"
    )

    report += ["", "## Sampled", ""]
    for name, d in flagged.items():
        pool = d[d["passes_all"]]
        if len(pool) < args.n:
            raise SystemExit(f"{name}: only {len(pool)} posts passed the filters; lower --n.")
        sample = pool.sample(n=args.n, random_state=args.seed)
        cols = [c for c in ["post_id", "dataset", "reddit_verdict", "prompt", "top_comment", "n_tokens"] if c in sample]
        sample[cols].to_csv(out / f"{name}_test.csv", index=False)
        report.append(
            f"- **{name}_test.csv**: {len(sample)} posts, median {sample['n_tokens'].median():.0f} tokens, "
            f"total {sample['n_tokens'].sum():,} tokens"
        )

    (out / "filter_report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nWrote files to {out}/")


if __name__ == "__main__":
    main()
