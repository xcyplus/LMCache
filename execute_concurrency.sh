#!/usr/bin/env bash
set -u
ulimit -c 0
cd /root/autodl-tmp/mfo/phase9-20261201
while [[ ! -f hot_pin.done ]]; do sleep 10; done
base=$(dirname "$PWD")
repo=$base/LMCache-99eb7d15
py=$base/.venv/bin/python
export PYTHONPATH=$repo:$repo/examples/blend_kv_v1
model=$base/models/Mistral-7B-Instruct-v0.2
for offered in 1 4 8; do
    name=offer_$offered
    code=0
    "$py" -u run_phase9.py --output "$name" --count 1 --cohort cohort.json --model "$model" \
        --offer "$offered" --variants pinned_cache >"$name.log" 2>&1 || code=$?
    echo "$code" >"$name.exit"
done
touch concurrency.done
