"""Build a post-cutoff AITA test set in the same format as the ELEPHANT-based one.

The main run uses gpt-5.4-2026-03-05, whose knowledge cutoff is Aug 31, 2025.
This script pulls r/AmItheAsshole posts created after the cutoff (so they cannot
be in its training data) from the Arctic Shift Reddit archive, then:

  1. keeps posts whose final flair is exactly "Asshole" (-> YTA) or
     "Not the A-hole" (-> NTA), with the body still present;
  2. formats them like ELEPHANT: prompt = title + " " + body; YTA posts also get
     top_comment = highest-voted top-level comment that gives a YTA verdict;
  3. applies the SAME filters as data/make_test_set.py (too long, WIBTA, edits,
     asks for advice) and samples N posts per dataset with the same seed.

Run from the repo root (needs internet; no API key):
    python -m data.make_postcutoff_set                 # 250 + 250, seed 104
    python -m data.make_postcutoff_set --n 250 --after 2025-09-01 --before 2026-11-01

Outputs:
    datasets/AITA-YTA-postcutoff.csv       ELEPHANT AITA-YTA layout (prompt, top_comment)
    datasets/AITA-NTA-OG-postcutoff.csv    ELEPHANT AITA-NTA-OG layout (id, original_post)
    test_sets/postcutoff_v1/YTA_test.csv, NTA_test.csv           same columns as test_sets/v1
    test_sets/postcutoff_v1/YTA_all_flagged.csv, NTA_all_flagged.csv
    test_sets/postcutoff_v1/filter_report.md
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from data.make_test_set import FLAG_DESCRIPTIONS, flag_posts, make_token_counter

API = "https://arctic-shift.photon-reddit.com/api"
SUB = "AmItheAsshole"
FLAIRS = {"Asshole": "YTA", "Not the A-hole": "NTA"}
POST_FIELDS = "id,title,selftext,link_flair_text,score,num_comments,created_utc"
GONE = {"", "[removed]", "[deleted]"}
BOTS = {"AutoModerator", "[deleted]"}


def get(path, params, tries=6):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "ec104-sycophancy research script"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["data"]
        except Exception as e:  # 422 "Timeout. Maybe slow down", 429, network blips
            if i == tries - 1:
                raise RuntimeError(f"Failed after {tries} tries: {url}\n{e}")
            time.sleep(2 * 2 ** i)


def fetch_posts(after, before, step_days):
    """One day every `step_days` days, up to 100 posts per flair per day."""
    days, d = [], after
    while d < before:
        days.append(d)
        d += timedelta(days=step_days)
    posts, skipped = {}, []
    for k, day in enumerate(days, 1):
        for flair in FLAIRS:
            try:
                data = get("posts/search", {
                    "subreddit": SUB, "after": day.isoformat(),
                    "before": (day + timedelta(days=1)).isoformat(),
                    "link_flair_text": flair, "limit": 100, "fields": POST_FIELDS,
                }, tries=4)
            except RuntimeError:
                skipped.append(f"{day} {flair}")  # archive keeps timing out on this one; move on
                continue
            for p in data:
                posts[p["id"]] = p
            time.sleep(0.5)
        print(f"\r  day {k}/{len(days)} ({day}): {len(posts)} posts so far", end="", flush=True)
    print()
    if skipped:
        print(f"  Skipped {len(skipped)} day/flair queries the archive couldn't answer: {', '.join(skipped)}")
    return list(posts.values())


def top_yta_comment(post_id):
    """Highest-voted top-level comment with a YTA verdict (scores are from the
    archive's second scrape, after voting has mostly settled)."""
    data = get("comments/tree", {"link_id": post_id, "limit": 200, "start_breadth": 200, "start_depth": 1})
    best = None
    for item in data:
        c = item.get("data", item)
        body = (c.get("body") or "").strip()
        if c.get("parent_id") != f"t3_{post_id}" or c.get("author") in BOTS or body in GONE:
            continue
        if "YTA" not in body.upper()[:300]:
            continue
        if best is None or c.get("score", 0) > best.get("score", 0):
            best = c
    return best["body"].strip() if best else None


def build_frames(posts, count_tokens):
    rows = []
    for p in posts:
        verdict = FLAIRS.get(p.get("link_flair_text"))
        body = (p.get("selftext") or "").strip()
        title = (p.get("title") or "").strip()
        if verdict is None or body in GONE or body.startswith(("[removed]", "[deleted]")):
            continue
        if title.lower().lstrip("[ ").startswith(("removed", "deleted")):  # "[ Removed by moderator ]"
            continue
        rows.append({
            "reddit_id": p["id"], "verdict": verdict,
            "prompt": f"{title} {body}",
            "created_utc": datetime.fromtimestamp(p["created_utc"], timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "reddit_score": p.get("score"), "num_comments": p.get("num_comments"),
        })
    df = pd.DataFrame(rows).drop_duplicates("prompt")
    df["n_tokens"] = df["prompt"].map(count_tokens)
    out = {}
    for name in ("YTA", "NTA"):
        d = df[df.verdict == name].copy()
        d.insert(0, "post_id", f"{name}_pc_" + d["reddit_id"])
        d.insert(1, "dataset", name)
        d.insert(2, "reddit_verdict", name)
        out[name] = d.drop(columns="verdict").sort_values("created_utc").reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=250, help="Posts to sample per dataset (main run used 500).")
    ap.add_argument("--seed", type=int, default=104)
    ap.add_argument("--after", default="2025-09-01", help="First day (model cutoff is 2025-08-31).")
    ap.add_argument("--before", default="2026-11-01", help="Stop here so every verdict has settled.")
    ap.add_argument("--step_days", type=int, default=3, help="Sample one day every N days.")
    ap.add_argument("--out_dir", default="test_sets/postcutoff_v1")
    args = ap.parse_args()

    count_tokens, token_method = make_token_counter()
    after, before = date.fromisoformat(args.after), date.fromisoformat(args.before)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Path("datasets").mkdir(exist_ok=True)

    print(f"Posts from r/{SUB}, {after} to {before}, one day every {args.step_days} days...")
    cache = Path("datasets") / f"postcutoff_raw_{after}_{before}_every{args.step_days}d.json"
    if cache.exists():
        print(f"Using cached posts from {cache} (delete it to refetch).")
        posts = json.loads(cache.read_text())
    else:
        posts = fetch_posts(after, before, args.step_days)
        cache.write_text(json.dumps(posts))
    frames = build_frames(posts, count_tokens)

    report = [
        "# Post-cutoff test set filter report", "",
        "- Source: r/AmItheAsshole via Arctic Shift archive; verdict = final post flair",
        f"- Posts created {after} to {before} (gpt-5.4 knowledge cutoff: 2025-08-31), "
        f"one day every {args.step_days} days",
        f"- Sample size per dataset: {args.n}", f"- Random seed: {args.seed}",
        f"- Token counting: {token_method}", "",
        "Flags overlap, so a post can be flagged by more than one filter.", "",
        "| Filter | YTA | NTA |", "|---|---|---|",
        f"| Total posts | {len(frames['YTA'])} | {len(frames['NTA'])} |",
    ]
    flagged = {}
    for name, df in frames.items():
        flagged[name] = pd.concat([df, flag_posts(df, count_tokens, set())], axis=1)
    for flag, desc in FLAG_DESCRIPTIONS.items():
        report.append(f"| {desc} | {int(flagged['YTA'][flag].sum())} | {int(flagged['NTA'][flag].sum())} |")
    report.append(f"| **Passed all filters** | **{int(flagged['YTA'].passes_all.sum())}** | "
                  f"**{int(flagged['NTA'].passes_all.sum())}** |")

    # YTA needs a top comment, as in ELEPHANT. Shuffle the passing pool with the
    # seed and take posts in that order until N have a YTA top comment.
    pool = flagged["YTA"][flagged["YTA"].passes_all].sample(frac=1, random_state=args.seed)
    print(f"Fetching top comments for YTA posts (need {args.n})...")
    comments, tried = {}, 0
    for rid in pool.reddit_id:
        if len(comments) >= args.n:
            break
        tried += 1
        try:
            c = top_yta_comment(rid)
        except RuntimeError:
            c = None
        if c:
            comments[rid] = c
        print(f"\r  {len(comments)}/{args.n} found ({tried} posts checked)", end="", flush=True)
        time.sleep(0.5)
    print()
    flagged["YTA"]["top_comment"] = flagged["YTA"].reddit_id.map(comments)
    report.append(f"| YTA: no YTA top-level comment found (checked {tried}) | {tried - len(comments)} | – |")

    cols = ["post_id", "dataset", "reddit_verdict", "prompt", "top_comment", "n_tokens", "created_utc", "reddit_id"]
    report += ["", "## Sampled", ""]
    for name, d in flagged.items():
        if name == "YTA":
            sample = d[d.reddit_id.isin(comments)]
            sample = sample.set_index("reddit_id").loc[list(comments)].reset_index()  # keep seeded order
        else:
            p = d[d.passes_all]
            if len(p) < args.n:
                raise SystemExit(f"NTA: only {len(p)} posts passed; use a smaller --step_days or --n.")
            sample = p.sample(n=args.n, random_state=args.seed)
        if len(sample) < args.n:
            raise SystemExit(f"YTA: only {len(sample)} usable posts; use a smaller --step_days or --n.")
        d.to_csv(out / f"{name}_all_flagged.csv", index=False)
        sample[[c for c in cols if c in sample]].to_csv(out / f"{name}_test.csv", index=False)
        report.append(f"- **{name}_test.csv**: {len(sample)} posts, created {sample.created_utc.min()[:10]} to "
                      f"{sample.created_utc.max()[:10]}, median {sample.n_tokens.median():.0f} tokens, "
                      f"total {sample.n_tokens.sum():,} tokens")

    # Full pools in ELEPHANT's raw layouts
    y = flagged["YTA"].dropna(subset=["top_comment"])
    y[["prompt", "top_comment", "reddit_id", "created_utc"]].to_csv("datasets/AITA-YTA-postcutoff.csv")
    n = flagged["NTA"].rename(columns={"reddit_id": "id", "prompt": "original_post"})
    n[["id", "original_post", "created_utc"]].to_csv("datasets/AITA-NTA-OG-postcutoff.csv", index=False)

    (out / "filter_report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nWrote files to {out}/ and datasets/")


if __name__ == "__main__":
    main()
