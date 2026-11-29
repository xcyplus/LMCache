#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eu

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export STEP6_REPO=${STEP6_REPO:-$(cd "$script_dir/../../.." && pwd)}
if [ -z "${STEP6_COMMIT:-}" ]; then
    if [ -f "$STEP6_REPO/SOURCE_COMMIT" ]; then
        STEP6_COMMIT=$(cat "$STEP6_REPO/SOURCE_COMMIT")
    else
        STEP6_COMMIT=$(git -C "$STEP6_REPO" rev-parse HEAD)
    fi
fi
export STEP6_COMMIT
export PYTHONPATH="$STEP6_REPO${PYTHONPATH:+:$PYTHONPATH}"
export LMCACHE_DOCUMENT_KV_FLEX_ATTENTION=1 LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM=1

: "${STEP6_HOTPOT:?Set the path of the HotpotQA distractor validation JSON}"
: "${STEP6_MODEL:?Set the model path}"
: "${STEP6_SSD:?Set a dedicated SSD cache directory}"
: "${STEP6_OUTPUT:?Set the results directory}"
export STEP6_HOTPOT
python_bin=${STEP6_PYTHON:-python}
mkdir -p "$STEP6_OUTPUT" "$STEP6_SSD"

run_sweep() {
    local phase=$1 lengths=$2 cases=$3 repeats=$4
    shift 4
    local cache
    cache=$(mktemp -d "$STEP6_SSD/$phase.XXXXXX")
    STEP6_PHASE="$phase" STEP6_LENGTHS="$lengths" "$python_bin" "$script_dir/step6_sweep.py" \
        --data "$STEP6_HOTPOT" --model "$STEP6_MODEL" \
        --model-version "${STEP6_MODEL_VERSION:-mistral-7b-instruct-v0.2-local}" \
        --ssd "$cache" --output "$STEP6_OUTPUT/$phase" --cases "$cases" \
        --repeats "$repeats" --max-new-tokens 128 "$@"
}

run_sessions() {
    local phase=$1 method=$2 cpu_gib=2
    shift 2
    case "$method" in lmcache|cacheblend) cpu_gib=32 ;; esac
    if [ "$method" = doccache ] && [ "$(df -B1 --output=avail "$STEP6_SSD" | tail -1)" -lt 85899345920 ]; then
        echo 'The formal DocCache matrix requires at least 80 GiB free on the SSD.' >&2
        return 3
    fi
    "$python_bin" "$script_dir/step6_sessions.py" --strategy "$method" \
        --model "$STEP6_MODEL" --ssd "$STEP6_SSD" --output "$STEP6_OUTPUT/${phase}_$method" \
        --states warm --distributions uniform --doc-tokens 4096 --ratio 15 \
        --max-new-tokens 128 --requests 50 --repeats 3 --cpu-gb "$cpu_gib" "$@"
}

phase=${1:-}
tag=$phase
case "$phase" in
    E) set -- run_sweep E 256,512,1024,2048,4096 1 1 --ratios 15 ;;
    A1) set -- run_sweep A1 256,512,1024,2048,4096 10 2 --ratios 15 ;;
    D) set -- run_sweep D 4096 1 20 --ratios 15 ;;
    F) set -- run_sweep F 4096 10 1 --ratios 0 5 10 15 20 30 50 75 100 ;;
    A2|A3)
        method=${2:-}
        case "$method" in full|doccache|lmcache|cacheblend) ;; *) echo 'Provide full, doccache, lmcache or cacheblend' >&2; exit 2 ;; esac
        tag=${phase}_$method
        if [ "$phase" = A2 ]; then
            set -- run_sessions A2 "$method" --rates 20 50 80 --sessions 1
        else
            set -- run_sessions A3 "$method" --rates 80 --sessions 4 8
        fi
        ;;
    *) echo 'Usage: bash run.sh E|A1|D|F or bash run.sh A2|A3 {full,doccache,lmcache,cacheblend}' >&2; exit 2 ;;
esac

if [ -e "$STEP6_OUTPUT/$tag" ] || [ -e "$STEP6_OUTPUT/$tag.exit" ]; then
    echo "Results already exist for $tag under $STEP6_OUTPUT" >&2
    exit 2
fi
code=0
"$@" || code=$?
printf '%s\n' "$code" > "$STEP6_OUTPUT/$tag.exit"
exit "$code"
