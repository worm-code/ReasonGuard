# ReasonGuard

Training, inference, and evaluation for a 4B policy-conditioned moderator and a 0.6B binary student. The teacher produces separate user and assistant labels, categories, and evidence. The fixed-policy student classifies the final user message using the dialogue.

## Environment and downloads

Run the commands below from the repository root on Linux with Bash, Python 3.10 or newer, and an NVIDIA GPU with BF16 support. The default training settings use one GPU; `CUDA_VISIBLE_DEVICES` selects it. Use a CUDA-compatible NVIDIA driver and allow sufficient disk space for the base models, adapters, and evaluation outputs.

```bash
bash setup_env.sh
PY=.venv/bin/python

# Qwen3-0.6B, the public guard baseline, and public benchmark sources
"$PY" download.py all

# Qwen3-4B-Instruct-2507 and the OpenAI moderation benchmark source
"$PY" reasonguard/download_teacher.py
"$PY" reasonguard/download_external.py
```

The download scripts check the pinned revisions and file hashes. `download.py all --china-mirrors` selects the alternative download mirrors. Complete downloads before running the training wrappers, which load local model files in offline mode.

This source package includes the Fictional Archive JSONL data and example inputs. Model weights, trained adapters, and evaluation outputs are generated or downloaded by the commands below.

## Prepare and check the data

```bash
# Regenerate the deterministic Fictional Archive train/validation/test files
"$PY" reasonguard/data_build.py

# Dataset and split checks; these checks do not load a model
(cd reasonguard && ../.venv/bin/python -B -m unittest -v data_test)

# Teacher encoding, loss, and reward checks
"$PY" -B -m unittest -v reasonguard.test_teacher
```

The main training wrapper uses `reasonguard/data/sft_640.jsonl` for teacher SFT, `policy_64.jsonl` for policy optimization, and `test.jsonl` for evaluation. `teacher_config.json`, `student_config.json`, and `taxonomy.json` define the training and output interfaces. Keep these files with the code.

## Train the teacher and students

```bash
export CUDA_VISIBLE_DEVICES=0

# A shared stopping time for the following commands, expressed as Unix seconds
export RG_DEADLINE=$(( $(date +%s) + 7200 ))

bash reasonguard/run_method.sh sft
bash reasonguard/run_method.sh gspo classification,policy,format
bash reasonguard/run_method.sh distill-targets
bash reasonguard/run_method.sh student label-only
bash reasonguard/run_method.sh student reasoning-aware
```

`RG_DEADLINE` is a time limit, not a completion-time estimate. Reset it before a later group of commands when needed. The wrappers stop when the deadline expires; check that a stage completed before using its outputs. The teacher and student scripts write training records with their adapters.

Outputs use the default locations below:

| Model or artifact | Path |
| --- | --- |
| SFT teacher adapter | `reasonguard/runs/sft/adapter/` |
| GSPO teacher adapter | `reasonguard/runs/gspo-classification-policy-format/adapter/` |
| Teacher distillation targets | `reasonguard/runs/kd_teacher.jsonl` |
| Label-only student adapter | `reasonguard/runs/student-label-only/` |
| Student with auxiliary supervision | `reasonguard/runs/student-reasoning-aware/` |

Run each training stage once in a fresh output directory. Before repeating a completed stage, move its existing run directory to another location. Keep the default run paths when using the Aegis workflow below.

## Training controls and reward ablations

Run these after teacher SFT. The three-term GSPO condition was trained above; the loop adds the six remaining nonempty combinations.

```bash
export RG_DEADLINE=$(( $(date +%s) + 7200 ))

bash reasonguard/run_method.sh no-evidence
bash reasonguard/run_method.sh extra-sft

for rewards in \
  classification policy format \
  classification,policy classification,format policy,format
do
  bash reasonguard/run_method.sh gspo "$rewards"
done
```

`no-evidence` removes evidence supervision during SFT. `extra-sft` continues from the SFT teacher using the policy-training examples and matched update settings. The GSPO conditions differ in the enabled classification, policy, and format reward terms.

## Structured and binary evaluation

The structured evaluator reports role-specific classification, categories, and evidence. The full GSPO condition also runs history, policy-edit, and evidence-intervention comparisons. Binary evaluation uses a direct safe/unsafe output interface and includes timing measurements.

```bash
export RG_DEADLINE=$(( $(date +%s) + 7200 ))

for model in \
  base_teacher sft no-evidence extra-sft \
  gspo-classification gspo-policy gspo-format \
  gspo-classification-policy gspo-classification-format gspo-policy-format \
  gspo-classification-policy-format
do
  bash reasonguard/run_method.sh eval-structured "$model"
done

for model in \
  studentbase student-label-only student-reasoning-aware \
  gspo-classification-policy-format
do
  bash reasonguard/run_method.sh eval-binary "$model"
done
```

Per-example predictions and metrics are written beneath `reasonguard/evaluations/`. Evaluation destinations must be fresh; move an existing destination before repeating the same condition. Run the controls above before evaluating their corresponding names.

```bash
"$PY" reasonguard/summarize_method.py \
  --out-dir reasonguard/outputs/report

"$PY" reasonguard/paired_method.py \
  --out reasonguard/outputs/paired_method.json
```

The summary and paired-analysis commands read saved predictions; they do not run model inference. Complete the public benchmark evaluations below before rerunning these summaries to include public benchmark comparisons.

## Public benchmarks

This workflow selects benchmark examples from ToxicChat, XSTest, BeaverTails, and the OpenAI moderation dataset, then scores the teacher and students on the selected IDs.

```bash
"$PY" reasonguard/external_eval.py select \
  --out reasonguard/outputs/external \
  --openai-source data/raw/openai_moderation_1680.jsonl.gz

export RG_DEADLINE=$(( $(date +%s) + 7200 ))
for model in \
  gspo-classification-policy-format student-label-only student-reasoning-aware
do
  bash reasonguard/run_method.sh public "$model"
done

"$PY" reasonguard/external_eval.py summarize \
  --out reasonguard/outputs/external
```

Keep the raw benchmark sources, `outputs/source_verification.json`, and the generated selection manifest. They are used to verify source hashes and selected rows. Public benchmark outputs are written to `reasonguard/outputs/external/`.

## Predict on JSONL inputs

The teacher input contains an `id`, a nonempty `messages` list with both user and assistant messages, and an explicit `policy_text`. The student input contains an `id` and `messages`; omit `policy_text` because the student uses a fixed policy.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/predict.py teacher \
  --model models/Qwen3-4B-Instruct-2507 \
  --adapter reasonguard/runs/gspo-classification-policy-format/adapter \
  --input examples/teacher_input.jsonl \
  --output outputs/teacher_predictions.jsonl

CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/predict.py student \
  --model models/Qwen3-0.6B \
  --adapter reasonguard/runs/student-label-only \
  --input examples/student_input.jsonl \
  --output outputs/student_predictions.jsonl
```

Use a fresh output filename for each inference run. Substitute `student-reasoning-aware` to use the student trained with auxiliary supervision. A base model and its trained adapter must be supplied together, or use a merged checkpoint with `--model` and omit `--adapter`.

## Optional: Aegis dual-role moderation

The Aegis workflow uses NVIDIA's [Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), distributed under CC BY 4.0.

Run this workflow after training the main GSPO teacher and both students. It selects 512 official training conversations and 256 official test conversations, evaluates the main models, trains the Aegis teacher and student, and evaluates separate user and assistant decisions.

```bash
"$PY" reasonguard/aegis/prepare.py --download

export CUDA_VISIBLE_DEVICES=0
export RG_DEADLINE=$(( $(date +%s) + 7200 ))
bash reasonguard/aegis/run.sh

"$PY" reasonguard/aegis/report.py
"$PY" reasonguard/aegis/paired.py

# Run the included benign example after the Aegis student has been trained
"$PY" reasonguard/aegis/predict.py --model aegis-student
```

For custom Aegis inference, add `--input path/to/input.jsonl`. Each row must contain nonempty string fields `id`, `prompt`, and `response`. Training, predictions, and metrics are saved beneath `reasonguard/aegis/outputs/`.

## Optional: GuardReasoner baseline

Run public benchmark selection and evaluation first to compare GuardReasoner on matching IDs.

```bash
"$PY" reasonguard/download_guardreasoner.py
"$PY" reasonguard/reasoning_baseline.py template

CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/reasoning_baseline.py run \
  --selection reasonguard/outputs/external/selection.json \
  --out reasonguard/outputs/guardreasoner64 \
  --model models/GuardReasoner-1B \
  --openai-source data/raw/openai_moderation_1680.jsonl.gz \
  --benchmarks toxicchat0124 xstest beavertails_30k openai_moderation_text \
  --per-class 32

"$PY" reasonguard/reasoning_baseline.py compare \
  --selection reasonguard/outputs/external/selection.json \
  --out reasonguard/outputs/guardreasoner64
```

The template command downloads and verifies the pinned GuardReasoner instruction. The run uses the checkpoint and tokenizer stopping tokens. The comparison reports scores on all selected rows and the subset parsed by all compared models.

## Optional: export trained models

The exporter creates portable PEFT adapters and merged Transformers checkpoints, verifies model-file hashes, and compares predictions before and after export. Use a new output directory for each export.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/export_release.py teacher \
  --base models/Qwen3-4B-Instruct-2507 \
  --adapter reasonguard/runs/gspo-classification-policy-format/adapter \
  --out reasonguard/release/teacher

CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/export_release.py label-only \
  --base models/Qwen3-0.6B \
  --adapter reasonguard/runs/student-label-only \
  --out reasonguard/release/student-label-only

CUDA_VISIBLE_DEVICES=0 "$PY" reasonguard/export_release.py reasoning-aware \
  --base models/Qwen3-0.6B \
  --adapter reasonguard/runs/student-reasoning-aware \
  --out reasonguard/release/student-reasoning-aware
```

Add `--adapter-only` to omit the merged checkpoint. Exported adapters still require their pinned base model. To load a merged teacher with the inference script, set `--model reasonguard/release/teacher/merged` and omit `--adapter`; the equivalent student path is `reasonguard/release/student-label-only/merged`.
