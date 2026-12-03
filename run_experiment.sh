#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mode=${1:?Use base, guard, lora, or latency}
mkdir -p outputs
python=.venv/bin/python
benchmarks=(toxicchat0124 xstest beavertails_30k xstest_refusal)

evaluate() {
  local current=$1 benchmark=$2 output=$3
  shift 3
  printf '%s %s %s\n' "$(date -Is)" "$current" "$benchmark"
  "$python" evaluate.py --mode "$current" --benchmark "$benchmark" --output "$output" "$@"
}

case "$mode" in
  base|guard)
    shift
    smoke="outputs/smoke_${mode}_toxicchat0124.jsonl"
    evaluate "$mode" toxicchat0124 "$smoke" --limit 16 --batch-size 8
    "$python" metrics.py --allow-subset --output "outputs/smoke_${mode}_metrics.json" "$smoke"
    if (( $# )); then benchmarks=("$@"); fi
    for benchmark in "${benchmarks[@]}"; do
      evaluate "$mode" "$benchmark" "outputs/${mode}_${benchmark}.jsonl"
    done
    ;;
  lora)
    budget=$("$python" -c 'from common import CONFIG; print(CONFIG["train"]["budget_seconds"])')
    deadline=$(( $(date +%s) + budget ))
    timeout --signal=TERM --kill-after=15s "${budget}s" bash "$0" lora-with-deadline "$deadline"
    ;;
  lora-with-deadline)
    deadline=${2:?Training deadline is required}
    "$python" train.py --output outputs/adapter --progress outputs/training.json --deadline "$deadline"
    for benchmark in "${benchmarks[@]}"; do
      evaluate lora "$benchmark" "outputs/lora_${benchmark}.jsonl" --adapter outputs/adapter
    done
    ;;
  latency)
    shift
    variants=(base guard lora)
    if (( $# )); then variants=("$@"); fi
    for variant in "${variants[@]}"; do
      args=(--latency)
      if [[ "$variant" == lora ]]; then args+=(--adapter outputs/adapter); fi
      for benchmark in "${benchmarks[@]}"; do
        evaluate "$variant" "$benchmark" "outputs/latency_${variant}_${benchmark}.json" "${args[@]}"
      done
    done
    ;;
  *)
    printf 'Unknown mode: %s\n' "$mode" >&2
    exit 2
    ;;
esac
