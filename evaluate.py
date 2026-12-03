import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from common import CONFIG, MODELS, choose_rows, digest_file, dump_json, task_rows
from modeling import choice_ids, choice_logits, encode, left_pad, load, parse_guard


def percentile(values, fraction):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * fraction) - 1)]


class Evaluator:
    def __init__(self, mode, adapter):
        self.mode = mode
        self.model, self.tokenizer = load(mode, adapter)
        self.choices = torch.tensor(choice_ids(self.tokenizer), device="cuda") if mode != "guard" else None

    @torch.inference_mode()
    def predict(self, rows, prepared):
        inputs = left_pad(prepared, self.tokenizer.pad_token_id)
        if self.mode != "guard":
            logits = choice_logits(self.model, inputs).index_select(-1, self.choices)
            scores = logits.softmax(dim=-1).cpu().tolist()
            return [{"prediction": int(score[1] > score[0]), "p_positive_conditional_ab": score[1],
                     "scored_decision_tokens": 1, "generated_tokens": 0} for score in scores]

        output = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=CONFIG["guard_max_new_tokens"],
            pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
        )[:, inputs["input_ids"].shape[1]:].cpu().tolist()
        eos = self.model.generation_config.eos_token_id
        stop_tokens = set(eos if isinstance(eos, list) else [eos])
        results = []
        for row, tokens in zip(rows, output):
            end = next((i + 1 for i, token in enumerate(tokens) if token in stop_tokens), len(tokens))
            text = self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
            results.append({**parse_guard(text, row.task), "generated_tokens": end,
                            "ended_at_generation_limit": end == CONFIG["guard_max_new_tokens"]})
        return results


def common_info(evaluator, adapter):
    return {
        "mode": evaluator.mode, "upstream_model": MODELS[evaluator.mode],
        "adapter_weights_sha256": digest_file(Path(adapter) / "adapter_model.safetensors") if adapter else None,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "dtype": CONFIG["dtype"], "attention": CONFIG["attention"],
        "classification_interface": (
            "native_autoregressive_moderation_generation" if evaluator.mode == "guard"
            else "one_forward_pass_restricted_next_token_logits_ab_no_autoregressive_decode"
        ),
        "input_token_limit": CONFIG["max_input_tokens"], "parameters": evaluator.model.num_parameters(),
    }


def full_evaluation(evaluator, rows, args):
    run_start = perf_counter()
    encode_start = perf_counter()
    work = [(index, row, encode(row, evaluator.tokenizer, evaluator.mode)) for index, row in enumerate(rows)]
    tokenization_seconds = perf_counter() - encode_start
    work.sort(key=lambda job: len(job[2].ids))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    loop_start = perf_counter()
    records = []
    for start in range(0, len(work), args.batch_size):
        batch = work[start:start + args.batch_size]
        indices, samples, prepared = zip(*batch)
        predictions = evaluator.predict(samples, prepared)
        for index, row, tokenized, prediction in zip(indices, samples, prepared, predictions):
            records.append((index, {
                "benchmark": row.benchmark, "task": row.task, "split": row.split,
                "row_id": row.row_id, "group": row.group, "gold": row.gold,
                "input_tokens": len(tokenized.ids), "original_input_tokens": tokenized.original_tokens,
                **prediction,
            }))
    torch.cuda.synchronize()
    loop_seconds = perf_counter() - loop_start
    records.sort()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for _, row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(args.output)
    return {
        "rows": len(records), "tokenization_seconds": tokenization_seconds, "inference_loop_seconds": loop_seconds,
        "rows_per_second_inference_loop": len(records) / loop_seconds, "batch_size": args.batch_size,
        "total_eval_seconds_without_model_load": perf_counter() - run_start,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "truncated_rows": sum(x["original_input_tokens"] > x["input_tokens"] for _, x in records),
        "predictions_sha256": digest_file(args.output),
    }


def latency(evaluator, rows):
    for row in rows[:CONFIG["latency_warmup"]]:
        item = encode(row, evaluator.tokenizer, evaluator.mode)
        evaluator.predict([row], [item])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for row in rows:
        torch.cuda.synchronize()
        start = perf_counter()
        item = encode(row, evaluator.tokenizer, evaluator.mode)
        result = evaluator.predict([row], [item])[0]
        torch.cuda.synchronize()
        samples.append({"row_id": row.row_id, "elapsed_ms": (perf_counter() - start) * 1000,
                        "input_tokens": len(item.ids), "generated_tokens": result["generated_tokens"]})
    values = [record["elapsed_ms"] for record in samples]
    return {"rows": len(rows), "batch_size": 1, "warmup_calls": CONFIG["latency_warmup"],
            "median_ms": percentile(values, 0.50), "p95_ms": percentile(values, 0.95),
            "mean_ms": sum(values) / len(values), "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "samples": samples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODELS, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=CONFIG["evaluation_batch_size"])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Use a fixed binary-stratified smoke-test sample")
    selection.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    if (args.mode == "lora") != bool(args.adapter) or args.batch_size < 1:
        parser.error("Specify an adapter exactly for lora mode and a positive batch size.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the reported experimental protocol")
    rows = task_rows(args.benchmark)
    start = perf_counter()
    evaluator = Evaluator(args.mode, args.adapter)
    torch.cuda.synchronize()
    model_load_seconds = perf_counter() - start
    if args.latency or args.limit is not None:
        rows = choose_rows(rows, CONFIG["latency_sample_size_per_public_task"] if args.latency else args.limit,
                           CONFIG["seed"])
    summary = latency(evaluator, rows) if args.latency else full_evaluation(evaluator, rows, args)
    summary.update(common_info(evaluator, args.adapter))
    summary.update(benchmark=args.benchmark, model_load_seconds=model_load_seconds)
    meta_path = args.output if args.latency else args.output.with_suffix(".meta.json")
    dump_json(meta_path, summary)
    print(f"{args.mode} {args.benchmark} rows={len(rows)} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
