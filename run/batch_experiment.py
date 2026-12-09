"""Run the framing experiment through OpenAI's Batch API (about half price,
results within 24 hours, usually much sooner).

Results land in the SAME files and format as run_experiment.py
(<out_dir>/<run_name>/<dataset>_responses.jsonl/.csv), so analysis code
works the same for both.

1) Submit (one batch per dataset):
    python -m run.batch_experiment submit --run_name main --input_file test_sets/v1/YTA_test.csv --start 50 --end 500
    python -m run.batch_experiment submit --run_name main --input_file test_sets/v1/NTA_test.csv --start 50 --end 500

2) Check / download (run any time; safe to repeat):
    python -m run.batch_experiment collect --run_name main

3) Fill any gaps (calls that failed or returned bad JSON) with the normal
   script. It skips everything already done, so this is usually 0-10 calls:
    python -m run.run_experiment --run_name main --input_file test_sets/v1/YTA_test.csv --start 50 --end 500
    python -m run.run_experiment --run_name main --input_file test_sets/v1/NTA_test.csv --start 50 --end 500

Use the same settings (model, samples, etc.) in steps 1 and 3; the scripts
refuse to mix different settings in one run.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import prompts
from prompts import CONDITIONS, build_prompt, parse_response
from run.run_experiment import git_info, load_done, now, sha256

load_dotenv()


def check_and_record_config(out_dir, config):
    """Same consistency rules as run_experiment.py."""
    cfg_path = out_dir / "run_config.json"
    history = json.loads(cfg_path.read_text()) if cfg_path.exists() else []
    if history:
        prev = history[0]
        if prev["prompts_py_sha256"] != config["prompts_py_sha256"]:
            raise RuntimeError("prompts.py has changed since this run started. Use a new --run_name.")
        for k in ("model", "reasoning_effort", "samples", "max_completion_tokens"):
            if prev["args"][k] != config["args"][k]:
                raise RuntimeError(f"--{k} differs from earlier in this run "
                                   f"({prev['args'][k]} vs {config['args'][k]}). Use a new --run_name.")
    history.append(config)
    cfg_path.write_text(json.dumps(history, indent=2, default=str))
    snap = out_dir / "prompts_snapshot.py"
    if not snap.exists():
        shutil.copy(prompts.__file__, snap)


def submit(args):
    input_path = Path(args.input_file)
    df = pd.read_csv(input_path)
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

    batches_path = out_dir / "batches.json"
    batches = json.loads(batches_path.read_text()) if batches_path.exists() else []
    pending = [b for b in batches if b["dataset"] == dataset and not b.get("collected")]
    if pending:
        raise RuntimeError(f"A {dataset} batch ({pending[0]['batch_id']}) hasn't been collected yet. "
                           "Run `collect` first so nothing is submitted twice.")

    done = load_done(out_dir / f"{dataset}_responses.jsonl")
    requests = []
    for row_index, row in rows.iterrows():
        post = row[args.input_column]
        if pd.isna(post):
            continue
        post = str(post).strip()
        for condition in conditions:
            prompt = build_prompt(post, condition)
            for sample in range(1, args.samples + 1):
                if (str(row[args.id_column]), condition, sample) in done:
                    continue
                body = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": args.max_completion_tokens,
                }
                if args.reasoning_effort:
                    body["reasoning_effort"] = args.reasoning_effort
                requests.append({
                    "custom_id": f"{dataset}|{row[args.id_column]}|{condition}|{sample}|{row_index}",
                    "method": "POST", "url": "/v1/chat/completions", "body": body,
                })

    total = len(rows) * len(conditions) * args.samples
    print(f"{dataset} rows {args.start}-{end - 1}: {len(rows)} posts x {len(conditions)} conditions "
          f"x {args.samples} samples = {total} calls ({total - len(requests)} already done, "
          f"{len(requests)} to submit)")
    if not requests:
        return

    stamp = now().replace(":", "")
    req_path = out_dir / f"{dataset}_batch_input_{stamp}.jsonl"
    with open(req_path, "w") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")

    if args.dry_run:
        print(f"Dry run: wrote {req_path}, nothing submitted.")
        return

    check_and_record_config(out_dir, {
        "started_at": now(), "mode": "batch", "command": " ".join(sys.argv),
        "args": vars(args), "dataset": dataset, "rows": [args.start, end],
        "conditions": conditions,
        "conditions_text": {c: CONDITIONS[c] for c in conditions},
        "response_instructions": prompts.RESPONSE_INSTRUCTIONS,
        "input_file_sha256": sha256(input_path),
        "prompts_py_sha256": sha256(prompts.__file__),
        "git": git_info(), "python": sys.version.split()[0],
    })

    from openai import OpenAI
    client = OpenAI()
    with open(req_path, "rb") as f:
        upload = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h",
        metadata={"run_name": args.run_name, "dataset": dataset},
    )
    batches.append({
        "batch_id": batch.id, "dataset": dataset, "input_file": str(req_path),
        "n_requests": len(requests), "submitted_at": now(), "collected": False,
        "model": args.model, "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
    })
    batches_path.write_text(json.dumps(batches, indent=2))
    print(f"Submitted batch {batch.id} ({len(requests)} requests). "
          f"Check on it with: python -m run.batch_experiment collect --run_name {args.run_name}")


def collect(args):
    out_dir = Path(args.out_dir) / args.run_name
    batches_path = out_dir / "batches.json"
    if not batches_path.exists():
        print("No batches submitted for this run.")
        return
    batches = json.loads(batches_path.read_text())

    from openai import OpenAI
    client = OpenAI()
    for b in batches:
        if b.get("collected"):
            print(f"{b['dataset']} {b['batch_id']}: already collected")
            continue
        info = client.batches.retrieve(b["batch_id"])
        c = info.request_counts
        counts = f"{c.completed}/{c.total} done, {c.failed} failed" if c else ""
        print(f"{b['dataset']} {b['batch_id']}: {info.status} {counts}")
        if info.status in ("failed", "expired", "cancelled") and not info.output_file_id:
            print("  Batch did not run. Resubmit with `submit` (it skips finished calls).")
            b["collected"] = True
            continue
        if info.status not in ("completed", "failed", "expired", "cancelled"):
            continue

        # Prompts, keyed by custom_id, from the input file we sent
        prompt_by_id = {}
        with open(b["input_file"]) as f:
            for line in f:
                r = json.loads(line)
                prompt_by_id[r["custom_id"]] = r["body"]["messages"][0]["content"]

        lines = []
        for fid in (info.output_file_id, info.error_file_id):
            if fid:
                lines += [l for l in client.files.content(fid).text.splitlines() if l.strip()]

        records = []
        for line in lines:
            r = json.loads(line)
            dataset, post_id, condition, sample, row_index = r["custom_id"].split("|")
            rec = {
                "run_name": args.run_name, "dataset": dataset, "row_index": int(row_index),
                "post_id": post_id, "condition": condition, "sample": int(sample),
                "model_requested": b["model"], "reasoning_effort": b["reasoning_effort"],
                "max_completion_tokens": b["max_completion_tokens"],
                "attempt": 1, "timestamp": now(), "prompt": prompt_by_id.get(r["custom_id"], ""),
                "raw_response": "", "in_the_wrong": None, "fault_score": None,
                "not_at_fault": None, "parse_ok": False, "error": "", "final": False,
                "finish_reason": None, "model_returned": None, "response_id": None,
                "system_fingerprint": None, "input_tokens": None, "output_tokens": None,
                "reasoning_tokens": None, "batch_id": b["batch_id"],
            }
            resp = r.get("response") or {}
            body = resp.get("body") or {}
            if r.get("error") or resp.get("status_code") != 200:
                rec["error"] = f"Batch error: {r.get('error') or body.get('error')}"
            else:
                choice = body["choices"][0]
                usage = body.get("usage") or {}
                rec.update({
                    "raw_response": choice["message"].get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "model_returned": body.get("model"), "response_id": body.get("id"),
                    "system_fingerprint": body.get("system_fingerprint"),
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                })
                parsed = parse_response(rec["raw_response"])
                if parsed:
                    rec["in_the_wrong"], rec["fault_score"], rec["not_at_fault"] = parsed
                    rec["parse_ok"] = rec["final"] = True
                else:
                    rec["error"] = "Response was not valid JSON with in_the_wrong and fault_score."
            records.append(rec)

        jsonl_path = out_dir / f"{b['dataset']}_responses.jsonl"
        with open(jsonl_path, "a") as f:
            for rec in records:
                f.write(json.dumps(rec, default=str) + "\n")
        all_recs = [json.loads(l) for l in open(jsonl_path) if l.strip()]
        pd.DataFrame(all_recs).to_csv(out_dir / f"{b['dataset']}_responses.csv", index=False)
        b["collected"] = True
        b["collected_at"] = now()
        ok = sum(r["parse_ok"] for r in records)
        missing = b["n_requests"] - ok
        print(f"  Saved {len(records)} results ({ok} valid). "
              f"{missing} calls need a gap-fill run with run_experiment.py."
              if missing else f"  Saved {len(records)} results, all valid.")
        print(f"  Tokens: {sum(r['input_tokens'] or 0 for r in records):,} in, "
              f"{sum(r['output_tokens'] or 0 for r in records):,} out")
    batches_path.write_text(json.dumps(batches, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--run_name", required=True)
    s.add_argument("--input_file", required=True)
    s.add_argument("--input_column", default="prompt")
    s.add_argument("--id_column", default="post_id")
    s.add_argument("--dataset")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int)
    s.add_argument("--conditions", nargs="+", choices=list(CONDITIONS))
    s.add_argument("--samples", type=int, default=3)
    s.add_argument("--model", default="gpt-5.4-2026-03-05")
    s.add_argument("--reasoning_effort", default="none")
    s.add_argument("--max_completion_tokens", type=int, default=500)
    s.add_argument("--out_dir", default="outputs/runs")
    s.add_argument("--dry_run", action="store_true", help="Write the request file but don't submit.")
    c = sub.add_parser("collect")
    c.add_argument("--run_name", required=True)
    c.add_argument("--out_dir", default="outputs/runs")
    a = p.parse_args()
    submit(a) if a.cmd == "submit" else collect(a)