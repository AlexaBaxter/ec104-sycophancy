#!/usr/bin/env bash
# Post-cutoff replication: same model, prompts, conditions and settings as the
# main run (gpt-5.4-2026-03-05, reasoning none, 1 sample, 5 main conditions), on
# AITA posts created after the model's Aug 31, 2025 knowledge cutoff.
#
# Run from the repo root:
#   bash run/run_postcutoff.sh build     # fetch posts + make test set (~10 min, no API key)
#   bash run/run_postcutoff.sh submit    # send both batches to OpenAI (needs .env)
#   bash run/run_postcutoff.sh finish    # after batches finish: collect, gap-fill, check, analyze
set -euo pipefail
RUN=postcutoff
SET=test_sets/postcutoff_v1
COMMON=(--run_name "$RUN" --samples 1 --conditions self friend coworker liked_coworker disliked_coworker)

case "${1:-}" in
  build)
    python -m data.make_postcutoff_set --n 250 --seed 104
    ;;
  submit)
    python -m run.batch_experiment submit "${COMMON[@]}" --input_file "$SET/YTA_test.csv"
    python -m run.batch_experiment submit "${COMMON[@]}" --input_file "$SET/NTA_test.csv"
    echo "Batches submitted. When they finish: bash run/run_postcutoff.sh finish"
    ;;
  finish)
    python -m run.batch_experiment collect --run_name "$RUN"
    # fill any failed / unparseable calls (skips everything already done)
    python -m run.run_experiment "${COMMON[@]}" --input_file "$SET/YTA_test.csv"
    python -m run.run_experiment "${COMMON[@]}" --input_file "$SET/NTA_test.csv"
    python -m checks.pilot_check --run_name "$RUN" | tee "outputs/runs/$RUN/check.txt"
    python -m analysis.analyze_postcutoff     # report figures -> outputs/analysis/postcutoff/
    ;;
  *)
    echo "usage: bash run/run_postcutoff.sh {build|submit|finish}"; exit 1 ;;
esac
