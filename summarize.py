from datetime import datetime, timezone
import json
import math

from common import CONFIG, ROOT, choose_rows, digest_file, dump_json, task_rows
from metrics import common_covered_metrics, verified_metrics


BENCHMARKS = ("toxicchat0124", "xstest", "beavertails_30k", "xstest_refusal")
MODES = ("base", "guard", "lora")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root=ROOT):
    outputs = root / "outputs"
    paths = []
    runs = {}
    latency = {}
    for mode in MODES:
        for benchmark in BENCHMARKS:
            stem = f"{mode}_{benchmark}"
            path = outputs / f"{stem}.jsonl"
            meta_path = path.with_suffix(".meta.json")
            if path.is_file() and meta_path.is_file():
                quality = verified_metrics(path)
                run = read(meta_path)
                if run["predictions_sha256"] != quality["predictions_sha256"]:
                    raise ValueError(f"Prediction digest differs between metrics and inference: {path.name}")
                runs[stem] = {"quality": quality, "inference": run}
                paths.append(path)
            timing_path = outputs / f"latency_{stem}.json"
            if timing_path.is_file():
                timing = read(timing_path)
                times = sorted(row["elapsed_ms"] for row in timing["samples"])
                if timing["rows"] != len(times) or any(not math.isfinite(t) or t <= 0 for t in times):
                    raise ValueError(f"Invalid timing samples: {timing_path.name}")
                for key, fraction in (("median_ms", 0.5), ("p95_ms", 0.95)):
                    if timing[key] != times[math.ceil(len(times) * fraction) - 1]:
                        raise ValueError(f"Timing statistic differs from raw samples: {timing_path.name}")
                latency[stem] = {key: value for key, value in timing.items() if key != "samples"}
                latency[stem]["sha256"] = digest_file(timing_path)
    for benchmark in BENCHMARKS:
        samples = []
        for mode in MODES:
            timing_path = outputs / f"latency_{mode}_{benchmark}.json"
            if timing_path.exists():
                samples.append([row["row_id"] for row in read(timing_path)["samples"]])
        if samples:
            expected_ids = [row.row_id for row in choose_rows(
                task_rows(benchmark), CONFIG["latency_sample_size_per_public_task"], CONFIG["seed"]
            )]
            if any(ids != expected_ids for ids in samples):
                raise ValueError(f"Unexpected fixed latency rows for {benchmark}")
    training_file = outputs / "training.json"
    training = read(training_file) if training_file.is_file() else None
    if training and training["state"] == "completed":
        steps = outputs / "training_steps.jsonl"
        weights = outputs / "adapter" / "adapter_model.safetensors"
        if training["training_steps_sha256"] != digest_file(steps) or training["weight_sha256"] != digest_file(weights):
            raise ValueError("Training log or adapter does not match its recorded SHA-256")
        with steps.open(encoding="utf-8") as handle:
            logged = [json.loads(line) for line in handle]
        if [step["step"] for step in logged] != list(range(1, training["steps"] + 1)):
            raise ValueError("Training steps are incomplete or out of order")
    exit_codes = {stage: int(path.read_text()) for stage in (*MODES, "latency")
                  if (path := root / "logs" / f"{stage}.exit").is_file()}
    expected = len(BENCHMARKS) * len(MODES)
    complete = len(runs) == len(latency) == expected and len(exit_codes) == 4 and not any(exit_codes.values())
    return {
        "scope": "Public benchmark experiments using Qwen3 and Qwen3Guard",
        "status": "complete" if complete else "partial",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "exit_codes": exit_codes,
        "run_count": len(runs), "latency_run_count": len(latency),
        "full_runs": runs, "common_covered_ids": common_covered_metrics(paths),
        "latency_batch_1": latency, "training": training,
        "limitations": [
            "The LoRA is trained on ToxicChat prompt-toxicity labels and evaluated on official held-out public splits.",
            "Existing pretrained model overlap with these public benchmarks is unverified.",
            "A/B is restricted one-forward-pass next-token classification. The released guard uses native autoregressive generation.",
        ],
    }


if __name__ == "__main__":
    dump_json(ROOT / "RESULTS_SUMMARY.json", summarize())
