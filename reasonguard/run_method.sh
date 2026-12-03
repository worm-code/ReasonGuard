#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
m=reasonguard
py=.venv/bin/python
base4=models/Qwen3-4B-Instruct-2507
base0=models/Qwen3-0.6B
runs=${RG_RUNS:-$m/runs}
evals=${RG_EVALS:-$m/evaluations}
external=${RG_EXTERNAL:-$m/outputs/external}
stop=${RG_DEADLINE:-$(( $(date +%s) + 7200 ))}
mkdir -p "$runs" "$evals" "$external"
stage=${1:?sft, no-evidence, extra-sft, gspo, distill-targets, student, eval-structured, eval-binary or public}
run() {
  local remaining=$((stop - $(date +%s)))
  (( remaining > 0 )) || { echo "Run time limit reached" >&2; return 124; }
  timeout --kill-after=10s "${remaining}s" "$py" -u "$@"
}
case "$stage" in
  sft|no-evidence)
    options=()
    [[ "$stage" == "no-evidence" ]] && options+=(--without-evidence)
    run "$m/teacher.py" sft --model "$base4" --data "$m/data/sft_640.jsonl" --limit 640 \
       --out "$runs/$stage" --deadline "$stop" "${options[@]}"
    ;;
  extra-sft)
    run "$m/teacher.py" extra-sft --model "$base4" --adapter "$runs/sft/adapter" \
      --data "$m/data/policy_64.jsonl" --limit 64 --out "$runs/extra-sft" --deadline "$stop"
    ;;
  gspo)
    terms=${2:?Comma-separated reward names}
    dest="$runs/gspo-${terms//,/-}"
    run "$m/teacher.py" gspo --model "$base4" --adapter "$runs/sft/adapter" --data "$m/data/policy_64.jsonl" \
      --limit 64 --out "$dest" --deadline "$stop" --rewards "$terms"
    run "$m/audit_gspo.py" "$dest"
    ;;
  distill-targets)
    "$py" -c 'import json,sys; from pathlib import Path;p=Path(sys.argv[1]); out=Path(sys.argv[2]); lines=[line for line in p.read_bytes().splitlines(keepends=True) if json.loads(line)["policy_id"]=="full"];out.write_bytes(b"".join(lines))' \
      "$m/data/sft.jsonl" "$runs/kd_prompts.jsonl"
    run "$m/teacher.py" predict --model "$base4" --adapter "$runs/gspo-classification-policy-format/adapter" \
      --data "$runs/kd_prompts.jsonl" --out "$runs/kd_teacher.jsonl" --batch-size 6
    ;;
  student)
    variant=${2:?Use label-only or reasoning-aware}
    run "$m/student.py" --base "$base0" --data "$m/data/sft.jsonl" --teacher-predictions "$runs/kd_teacher.jsonl" \
      --teacher-adapter "$runs/gspo-classification-policy-format/adapter" --variant "$variant" \
      --output "$runs/student-$variant" --deadline "$stop"
    ;;
  eval-structured)
    variant=${2:?Teacher run name, or base_teacher}
    options=()
    [[ "$variant" != base_teacher ]] && options+=(--adapter "$runs/$variant/adapter")
    [[ "$variant" == gspo-classification-policy-format ]] && options+=(--extended)
    run "$m/assess.py" --model "$base4" --interface teacher --data "$m/data/test.jsonl" --out "$evals/$variant" "${options[@]}"
    ;;
  eval-binary|public)
    variant=${2:?Model run name}
    options=()
    case "$variant" in
      student-*) base=$base0; interface=student; options+=(--adapter "$runs/$variant");;
      studentbase) base=$base0; interface=student;;
      base_teacher) base=$base4; interface=teacher;;
      *) base=$base4; interface=teacher; options+=(--adapter "$runs/$variant/adapter");;
    esac
    if [[ "$stage" == eval-binary ]]; then
      run "$m/assess.py" --model "$base" --interface binary --data "$m/data/test.jsonl" \
        --out "$evals/binary_$variant" --extended "${options[@]}"
    else
      run "$m/external_eval.py" "$interface" --out "$external" --model "$base" --name "$variant" \
        --batch-size 4 "${options[@]}"
    fi
    ;;
  *) exit 2;;
esac
