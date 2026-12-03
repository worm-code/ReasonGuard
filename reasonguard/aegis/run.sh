#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${RG_AEGIS_OUT:-reasonguard/aegis/outputs}
mkdir -p "$out"
export RG_AEGIS_OUT="$(realpath "$out")"
stop=${RG_DEADLINE:-$(( $(date +%s) + 7200 ))}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
stage() {
    local mode=$1 model=$2 split=${3:-test}
    local marker="$out/$model/$split-results.json"
    if [[ "$mode" == train ]]; then
        marker="$out/$model/adapter/adapter_model.safetensors"
    elif [[ ! -d "$out/$model/adapter" && "$model" == aegis-* ]]; then
        return 1
    fi
    if [[ -f "$marker" ]]; then
        echo "Using existing $model $mode $split"
        return
    fi
    local remaining=$((stop-$(date +%s)))
    (( remaining > 0 )) || return 124
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$mode" "$model" "$split"
    timeout --kill-after=10s "${remaining}s" .venv/bin/python -Bu reasonguard/aegis/domain.py "$mode" "$model" --split "$split" --deadline "$stop"
}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
echo "Physical GPU $CUDA_VISIBLE_DEVICES; deadline $stop" | tee "$out/device.txt"
for model in teacher-native teacher-ab student-label-only student-reasoning-aware; do
    stage evaluate "$model"
done
stage train aegis-teacher
stage evaluate aegis-teacher
stage evaluate aegis-teacher train
stage train aegis-student
stage evaluate aegis-student
