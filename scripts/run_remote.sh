#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
base=$(dirname "$PWD")
repo=$base/LMCache-99eb7d15
phase9=$base/phase9-20261201
py=$base/.venv/bin/python
model=$base/models/Mistral-7B-Instruct-v0.2
run_id=${1:?provide a new run ID}
mkdir -p raw
export PYTHONPATH=$repo:$repo/examples/blend_kv_v1:$phase9:$PWD/scripts
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export LMCACHE_ENABLE_BLENDING=true LMCACHE_USE_LAYERWISE=true LMCACHE_MAX_LOCAL_CPU_SIZE=.1
export LMCACHE_FORCE_SKIP_SAVE=1 LMCACHE_TRACK_USAGE=false LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM=1
export LMCACHE_DOCUMENT_KV_FLEX_ATTENTION=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LMCACHE_DOCUMENT_KV_DIR="$PWD/static-$run_id" LMCACHE_DOCUMENT_KV_MODEL_VERSION=mistral-7b-instruct-v0.2-local
export VLLM_LOGGING_LEVEL=WARNING
"$py" -B -m unittest discover -s tests -v >"raw/$run_id.unit.log" 2>&1
identity=$(cd "$model" && sha256sum config.json tokenizer.model tokenizer_config.json pytorch_model.bin.index.json | sha256sum | cut -d' ' -f1)
printf '%s\n' "$identity" >"raw/$run_id.identity"
status=0
"$py" -u scripts/integration.py --cohort "$phase9/cohort.json" --model "$model" \
    --identity "Mistral-7B-Instruct-v0.2:$identity:BF16:layer-KVtokenH:document-position-zero:no added tokens:extent-v2" \
    --output "raw/$run_id" >"raw/$run_id.log" 2>&1 || status=$?
echo "$status" >"raw/$run_id.exit"
exit "$status"
