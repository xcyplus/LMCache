#!/usr/bin/env bash
set -u
ulimit -c 0
cd /root/autodl-tmp/mfo/phase10a_5h
base=$(dirname "$PWD")
phase9=$base/phase9-20261201
repo=$base/LMCache-99eb7d15
py=$base/.venv/bin/python
analysis_python=/root/miniconda3/bin/python3
model=$base/models/Mistral-7B-Instruct-v0.2
export PYTHONPATH=$phase9:$repo:$repo/examples/blend_kv_v1
start=$(cat manifest/start_epoch)
printf '%s\n' "Phase 10A start epoch: $start"
until [[ -f manifest/a0_done ]]; do
    if (( $(date +%s) >= start+1850 )); then echo 'A0 failed to validate in time'; exit 20; fi
    if [[ -f raw/A0_correctness.exit ]] && [[ $(cat raw/A0_correctness.exit) != 0 ]]; then exit 21; fi
    sleep 5
done
test -f manifest/a0_validated || exit 22

run() {
    local label=$1 max_end=$2 code=0
    shift 2
    local seconds=$((max_end - $(date +%s)))
    if (( seconds < 10 )); then echo 124 >"raw/$label.exit"; return; fi
    timeout --kill-after=20s "${seconds}s" "$py" -u "$@" --output "raw/$label" >"raw/$label.log" 2>&1 || code=$?
    echo "$code" >"raw/$label.exit"
    printf '%s\t%s\n' "$label" "$code"
}

q1_end=$((start+9000))
a1_end=$((start+12600))
a4_end=$((start+16200))
a7_end=$((start+17100))
run Q1 "$q1_end" scripts/run_matrix.py --experiment Q1 --cohort manifest/q1.json --model "$model" --methods M0 M4 --deadline "$((q1_end-20))"
for length in 4096 512 2048; do
    cohort=manifest/a1_$length.json
    run "A1_$length" "$a1_end" scripts/run_matrix.py --experiment A1 --cohort "$cohort" --model "$model" --methods M0 M4 --skip 3 --fixed-output --deadline "$((a1_end-20))"
    for method in M1 M2; do
        run "A1_${length}_$method" "$a1_end" scripts/baselines.py --experiment A1 --method "$method" --cohort "$cohort" --model "$model"
    done
done
run A4 "$a4_end" scripts/run_matrix.py --experiment A4 --cohort manifest/a1_4096.json --model "$model" --methods M0 M4-ssd M4 M5 M3 --skip 3 --fixed-output --deadline "$((a4_end-20))"
"$analysis_python" -c 'import json; from pathlib import Path; p=Path("manifest/a1_4096.json"); Path("manifest/a4_profile.json").write_text(json.dumps(json.loads(p.read_text())[:6]))'
run A4_profile "$a4_end" scripts/run_matrix.py --experiment A4 --cohort manifest/a4_profile.json --model "$model" --methods M4-ssd M4 M5 M3 --skip 3 --fixed-output --profile --deadline "$((a4_end-20))"
run A7_M4 "$a7_end" scripts/run_matrix.py --experiment A7 --cohort manifest/a7.json --warm-cohort manifest/a7_warm.json --model "$model" --methods M4 --fixed-output --deadline "$((a7_end-20))"
for method in M1 M2; do
    run "A7_$method" "$a7_end" scripts/baselines.py --experiment A7 --method "$method" --cohort manifest/a7.json --warm-cohort manifest/a7_warm.json --model "$model" --skip 0
done
touch manifest/matrix_done
