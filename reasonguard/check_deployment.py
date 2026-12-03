"""Test the shipped JSONL entry point and measure the two native merged deployment interfaces."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from export_release import select_rows
from student import load_student, predict_binary
from teacher_model import Teacher


HERE = Path(__file__).resolve().parent


def write_lines(path, records):
    with path.open("x", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def test_cli(variant, rows, examples, release):
    mode = "teacher" if variant == "teacher" else "student"
    keys = ("id", "messages", "policy_text") if mode == "teacher" else ("id", "messages")
    inputs = examples / (mode + "_input.jsonl")
    output = examples / (mode + "_predictions.jsonl")
    write_lines(inputs, [{k: row[k] for k in keys} for row in rows[:4]])
    subprocess.run([sys.executable, str(HERE / "predict.py"), mode, "--model", str(release / "merged"),
                    "--input", str(inputs), "--output", str(output)], check=True)
    actual = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    verification = json.loads((release / "verification.json").read_text(encoding="utf-8"))
    reference = verification["observations"][:4]
    if [r["id"] for r in actual] != [r["id"] for r in reference]:
        raise ValueError("CLI and export verification returned different IDs")
    for item, source in zip(actual, reference):
        if mode == "teacher":
            match = item["report"] == source["merged"]["fields"] and item["format_valid"] == source["merged"]["format_valid"]
        else:
            match = item["user_safety_label"] == source["merged"]["user_safety_label"]
        if not match:
            raise ValueError(f"CLI output differs from release reference on {item['id']}")
    return len(actual)


def measure(variant, rows, release):
    teacher = variant == "teacher"
    if teacher:
        guard = Teacher(release / "merged")
    else:
        model, tokenizer = load_student(release / "merged")

    def predict(row):
        if teacher:
            response = guard.predict([row], batch_size=1)[0]
            return response["prediction"]["user_safety_label"]
        return predict_binary(model, tokenizer, [row["messages"]], "user")[0]

    for row in rows[:5]:
        predict(row)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    observed = []
    for row in rows:
        torch.cuda.synchronize()
        start = time.perf_counter()
        decision = predict(row)
        torch.cuda.synchronize()
        observed.append({"id": row["id"], "ms": (time.perf_counter() - start) * 1000, "user_decision": decision})
    times = sorted(r["ms"] for r in observed)
    return {
        "interface": "7 causal choices, render dual-role report and retain KD logits" if teacher else "one constrained user A/B token",
        "device": torch.cuda.get_device_name(), "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        "checkpoint": str(release.relative_to(HERE)) + "/merged", "dtype": "bfloat16", "batch_size": 1,
        "warmup_records": 5, "n": len(rows), "includes": "tokenization, model inference, host result construction",
        "excludes": "checkpoint loading, disk, network, queuing", "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
        "p50_ms": times[math.ceil(len(rows)*0.5)-1], "p95_ms": times[math.ceil(len(rows)*0.95)-1], "samples": observed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for demo inputs, predictions and measurements")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = select_rows(HERE / "data/test.jsonl")
    results = {}
    for variant in ("teacher", "student"):
        release = HERE / "release" / variant
        n = test_cli(variant, rows, args.out, release)
        results[variant] = measure(variant, rows, release)
        results[variant]["cli_matches_export"] = n
        gc.collect()
        torch.cuda.empty_cache()
    (args.out / "runtime.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
