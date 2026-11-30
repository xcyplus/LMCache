#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/mfo/stage7-20261130
BASE=$(dirname "$PWD")
REPO=$BASE/LMCache-99eb7d15
export PYTHONPATH=$REPO:$REPO/examples/blend_kv_v1
PY=$BASE/.venv/bin/python
DATA=$BASE/doccache-step6.iv8Ier/new-env.NIbbvd/hotpot_dev.json
MODEL=$BASE/models/Mistral-7B-Instruct-v0.2
run_stage() {
    local stage=$1 count=$2 output=$3
    local status=0
    "$PY" -u run.py "$stage" --count "$count" --data "$DATA" --model "$MODEL" --output "$output" >"$output.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$output.exit"
    return "$status"
}
run_stage smoke 2 diagnostic
run_stage quality 200 quality || true
run_stage io 1 io || true
python3 summarize.py .
python3 report.py .
