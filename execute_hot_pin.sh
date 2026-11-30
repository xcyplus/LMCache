#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /root/autodl-tmp/mfo/phase9-20261201
while [[ ! -f p3.done ]]; do sleep 10; done
base=$(dirname "$PWD")
repo=$base/LMCache-99eb7d15
py=$base/.venv/bin/python
export PYTHONPATH=$repo:$repo/examples/blend_kv_v1
model=$base/models/Mistral-7B-Instruct-v0.2
run() {
    local name=$1 count=$2 code=0
    shift 2
    "$py" -u run_phase9.py --output "$name" --count "$count" --cohort cohort.json --model "$model" "$@" >"$name.log" 2>&1 || code=$?
    echo "$code" >"$name.exit"
    return "$code"
}
run pilot_hot_pin 5 --audit --variants reuse pinned_cache
/root/miniconda3/bin/python3 summarize.py --gate-hot-pin
run hot_pin 35 --variants baseline reuse pinned_cache
/root/miniconda3/bin/python3 summarize.py
touch hot_pin.done
