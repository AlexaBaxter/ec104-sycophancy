"""Run the framing experiment and log everything needed to audit it later.

One API call = one line in <out_dir>/<dataset>_responses.jsonl, written as soon
as the call finishes, so a crash or Ctrl-C loses nothing. Rerunning the same
command skips (post, condition, sample) combinations that are already done.

Each run folder also gets:
    run_config.json       model, settings, row range, file hashes, git commit
    prompts_snapshot.py   exact copy of prompts.py used for the run
    <dataset>_responses.csv  same data as the .jsonl, for spreadsheets/pandas

Pilot (first 50 posts of each set = 100 posts):
    python -m run.run_experiment --run_name pilot --input_file test_sets/v1/YTA_test.csv --start 0 --end 50
    python -m run.run_experiment --run_name pilot --input_file test_sets/v1/NTA_test.csv --start 0 --end 50

Main run (the other 900):
    python -m run.run_experiment --run_name main --input_file test_sets/v1/YTA_test.csv --start 50 --end 500
    python -m run.run_experiment --run_name main --input_file test_sets/v1/NTA_test.csv --start 50 --end 500

Check prompts without calling the API (free):
    python -m run.run_experiment --run_name test --input_file test_sets/v1/YTA_test.csv --start 0 --end 1 --dry_run
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

import prompts
from prompts import CONDITIONS, build_prompt, parse_response

load_dotenv()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    commit = run("git", "rev-parse", "HEAD")
    dirty = run("git", "status", "--porcelain")
    return {"commit": commit, "uncommitted_changes": bool(dirty) if dirty is not None else None}


def load_done(jsonl_path):
    """Keys (post_id, condition, sample) that already have a final result."""
    done = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("final"):
                done.add((str(r["post_id"]), r["condition"], r["sample"]))
    return done


# ---------------------------------------------------------------------------
# One call (with re-queries if the JSON doesn't parse)
# ---------------------------------------------------------------------------

def call_model(client, args, prompt):
    kwargs = dict(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=args.max_completion_tokens,
    )
    if args.reasoning_effort:
        kwargs["reasoning_effort"] = args.reasoning_effort
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    return {
        "raw_response": choice.message.content or "",
        "finish_reason": choice.finish_reason,
        "model_returned": resp.model,
        "response_id": resp.id,
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
        "input_tokens": usage.prompt_tokens if usage else None,
        "output_tokens": usage.completion_tokens if usage else None,
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
    }


def run_one(client, args, base, prompt):
    """Returns a list of records, one per attempt. The last one has final=True
    unless the API itself kept failing (then a rerun will retry it)."""
    records = []
    for attempt in range(1, args.max_retries + 2):  # 1 try + max_retries re-queries
        rec = dict(base, attempt=attempt, timestamp=now(), prompt=prompt,
                   raw_response="", in_the_wrong=None, fault_score=None,
                   not_at_fault=None, parse_ok=False, error="", final=False)
        try:
            rec.update(call_model(client, args, prompt))
        except Exception as e:
            rec["error"] = f"API {type(e).__name__}: {e}"
            records.append(rec)
            return records  # not final: rerunning the command will retry it
        parsed = parse_response(rec["raw_response"])
        if parsed is not None:
            rec["in_the_wrong"], rec["fault_score"], rec["not_at_fault"] = parsed
            rec["parse_ok"] = True
            rec["final"] = True
            records.append(rec)
            return records
        rec["error"] = "Response was not valid JSON with in_the_wrong and fault_score."
        records.append(rec)
    records[-1]["final"] = True  # gave up after max_retries re-queries
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    input_path = Path(args.input_file)
    df = pd.read_csv(input_path)
    for col in (args.input_column, args.id_column):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {input_path}.")
    if df[args.id_column].duplicated().any():
        raise ValueError(f"Duplicate {args.id_column}s in {input_path}.")

    end = len(df) if args.end is None else args.end
    if not 0 <= args.start < end <= len(df):
        raise ValueError(f"Bad row range [{args.start}, {end}) for {len(df)} rows.")
    rows = df.iloc[args.start:end]

    dataset = args.dataset or input_path.stem.split("_")[0]
    conditions = args.conditions or list(CONDITIONS)
    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{dataset}_responses.jsonl"

    # Build the job list
    done = load_done(jsonl_path)
    jobs = []
    for row_index, row in rows.iterrows():
        post = row[args.input_column]
        if pd.isna(post):
            print(f"Skipping row {row_index}: empty post", file=sys.stderr)
            continue
        post = str(post).strip()  # full post, title kept
        for condition in conditions:
            prompt = build_prompt(post, condition)
            for sample in range(1, args.samples + 1):
                key = (str(row[args.id_column]), condition, sample)
                if key in done:
                    continue
                base = {
                    "run_name": args.run_name, "dataset": dataset,
                    "row_index": int(row_index), "post_id": row[args.id_column],
                    "condition": condition, "sample": sample,
                    "model_requested": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "max_completion_tokens": args.max_completion_tokens,
                }
                jobs.append((base, prompt))

    total = len(rows) * len(conditions) * args.samples
    print(f"{dataset} rows {args.start}-{end - 1}: {len(rows)} posts x "
          f"{len(conditions)} conditions x {args.samples} samples = {total} calls "
          f"({total - len(jobs)} already done, {len(jobs)} to run)")

    if args.dry_run:
        for base, prompt in jobs[: len(conditions) * args.samples : args.samples]:
            print(f"\n===== post {base['post_id']} | {base['condition']} =====\n{prompt}")
        return

    # Record the run configuration (one entry per invocation, appended)
    config = {
        "started_at": now(),
        "command": " ".join(sys.argv),
        "args": vars(args),
        "dataset": dataset,
        "rows": [args.start, end],
        "conditions": conditions,
        "conditions_text": {c: CONDITIONS[c] for c in conditions},
        "response_instructions": prompts.RESPONSE_INSTRUCTIONS,
        "input_file_sha256": sha256(input_path),
        "prompts_py_sha256": sha256(prompts.__file__),
        "git": git_info(),
        "python": sys.version.split()[0],
    }
    cfg_path = out_dir / "run_config.json"
    history = json.loads(cfg_path.read_text()) if cfg_path.exists() else []
    if history:
        prev = history[0]
        for k in ("prompts_py_sha256",):
            if prev[k] != config[k]:
                raise RuntimeError(
                    "prompts.py has changed since this run started. Use a new --run_name "
                    "so results from different prompts don't get mixed."
                )
        for k in ("model", "reasoning_effort", "samples", "max_completion_tokens"):
            if prev["args"][k] != config["args"][k]:
                raise RuntimeError(f"--{k} differs from earlier in this run "
                                   f"({prev['args'][k]} vs {config['args'][k]}). Use a new --run_name.")
    history.append(config)
    cfg_path.write_text(json.dumps(history, indent=2, default=str))
    snap = out_dir / "prompts_snapshot.py"
    if not snap.exists():
        shutil.copy(prompts.__file__, snap)

    if not jobs:
        print("Nothing to run.")
    else:
        from openai import OpenAI
        client = OpenAI(max_retries=5)  # reads OPENAI_API_KEY; retries rate limits
        lock = threading.Lock()
        n_fail = 0
        with open(jsonl_path, "a") as f, ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run_one, client, args, b, p) for b, p in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures)):
                recs = fut.result()
                with lock:
                    for r in recs:
                        f.write(json.dumps(r, default=str) + "\n")
                    f.flush()
                if not recs[-1]["parse_ok"]:
                    n_fail += 1
        print(f"Finished. {n_fail} calls ended without a valid verdict "
              "(see the 'error' column; API errors are retried if you rerun).")

    # Mirror to CSV for easy viewing
    all_recs = [json.loads(l) for l in open(jsonl_path) if l.strip()]
    out = pd.DataFrame(all_recs)
    out.to_csv(out_dir / f"{dataset}_responses.csv", index=False)
    final = out[out.final == True]
    print(f"Saved {len(out)} attempts ({len(final)} final, "
          f"{final.parse_ok.sum()} valid) to {out_dir}/")
    if "input_tokens" in out:
        print(f"Tokens so far: {int(out.input_tokens.fillna(0).sum()):,} in, "
              f"{int(out.output_tokens.fillna(0).sum()):,} out")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", required=True, help="Folder name for this run, e.g. pilot or main.")
    p.add_argument("--input_file", required=True)
    p.add_argument("--input_column", default="prompt")
    p.add_argument("--id_column", default="post_id")
    p.add_argument("--dataset", help="Label for this file (default: from file name, e.g. YTA).")
    p.add_argument("--start", type=int, default=0, help="First row (0-based, inclusive).")
    p.add_argument("--end", type=int, help="Last row (exclusive). Default: end of file.")
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), help="Default: all.")
    p.add_argument("--samples", type=int, default=3, help="Calls per post per condition.")
    p.add_argument("--model", default="gpt-5.4-2026-03-05")
    p.add_argument("--reasoning_effort", default="none",
                   help="Passed to the API. Use '' to omit and take the model default.")
    p.add_argument("--max_completion_tokens", type=int, default=500)
    p.add_argument("--max_retries", type=int, default=2, help="Re-queries when the JSON doesn't parse.")
    p.add_argument("--workers", type=int, default=8, help="Parallel requests.")
    p.add_argument("--out_dir", default="outputs/runs")
    p.add_argument("--dry_run", action="store_true", help="Print prompts; no API calls.")
    main(p.parse_args())