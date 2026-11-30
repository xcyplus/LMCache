#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /root/autodl-tmp/mfo/phase9-20261201
base=$(dirname "$PWD")
repo=$base/LMCache-99eb7d15
py=$base/.venv/bin/python
analysis_python=/root/miniconda3/bin/python3
export PYTHONPATH=$repo:$repo/examples/blend_kv_v1
model=$base/models/Mistral-7B-Instruct-v0.2
cmp -s cohort.json "$base/phase8-20261130/cohort.json"
(date -Is; cat "$repo/SOURCE_COMMIT"; nvidia-smi; sha256sum cohort.json "$model/tokenizer.model") >environment.txt
run() {
    local name=$1 count=$2 code=0
    shift 2
    "$py" -u run_phase9.py --output "$name" --count "$count" --cohort cohort.json --model "$model" "$@" >"$name.log" 2>&1 || code=$?
    echo "$code" >"$name.exit"
    return "$code"
}
if [[ ! -f pilot.exit ]]; then
    run pilot 5 --audit --variants baseline no_commit reuse
fi
test "$(cat pilot.exit)" = 0
"$analysis_python" summarize.py --gate
run p0 35 --variants baseline no_commit reuse
run profile 5 --profile --variants baseline no_commit reuse
run p2 35 --variants reuse score16 score8 early16 early8
"$analysis_python" summarize.py
