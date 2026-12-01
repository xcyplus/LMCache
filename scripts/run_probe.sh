#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
base=$(dirname "$PWD")
repo=$base/LMCache-99eb7d15
py=$base/.venv/bin/python
export PYTHONPATH=$repo:$repo/examples/blend_kv_v1
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export LMCACHE_ENABLE_BLENDING=true LMCACHE_USE_LAYERWISE=true LMCACHE_MAX_LOCAL_CPU_SIZE=.1
export LMCACHE_FORCE_SKIP_SAVE=1 LMCACHE_TRACK_USAGE=false
export LMCACHE_DOCUMENT_KV_DIR="$PWD/probe-static-kv" LMCACHE_DOCUMENT_KV_MODEL_VERSION=mistral-7b-instruct-v0.2-local
export LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM=1 LMCACHE_DOCUMENT_KV_FLEX_ATTENTION=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p raw manifest
(date -Is; hostname; cat "$repo/SOURCE_COMMIT"; nvidia-smi; df -h .; findmnt -T .; \
    "$py" -c 'import torch,vllm; print(torch.__version__,torch.version.cuda,vllm.__version__)') >manifest/environment.txt
for length in 512 1024 4096; do
    repeats=1
    if [[ "$length" == 4096 ]]; then repeats=3; fi
    status=0
    "$py" -u scripts/probe.py --cohort "$base/phase9-20261201/cohort.json" \
        --model "$base/models/Mistral-7B-Instruct-v0.2" --length "$length" --repeats "$repeats" \
        --output "raw/probe_$length" >"raw/probe_$length.log" 2>&1 || status=$?
    echo "$status" >"raw/probe_$length.exit"
    (( status == 0 )) || exit "$status"
done
touch manifest/probe_done
