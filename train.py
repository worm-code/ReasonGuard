import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from time import perf_counter, time

from peft import LoraConfig, get_peft_model
import torch
from torch.nn import functional as F

from common import CONFIG, ROOT, digest_file, dump_json, training_rows
from modeling import choice_ids, choice_logits, encode, left_pad, load


def run(output, progress, deadline):
    start = perf_counter()
    cfg = CONFIG["train"]
    random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    config_digest = digest_file(ROOT / "config.json")
    rows, audit = training_rows()
    model, tokenizer = load("base")
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["target_modules"], bias="none",
    )).train()
    tokens = choice_ids(tokenizer)
    prepared = [encode(row, tokenizer, "base") for row in rows]
    target_ids = [tokens[row.gold] for row in rows]
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = []
    per_step = cfg["micro_batch"] * cfg["accumulation"]
    for _ in range(cfg["epochs"]):
        order = list(range(len(rows)))
        random.shuffle(order)
        steps.extend(order[i:i + per_step] for i in range(0, len(order), per_step))
    torch.cuda.synchronize()
    setup_seconds = perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    meta = {
        "method": "LoRA one-token supervised fine-tuning",
        "state": "pilot", "configuration": cfg, "config_sha256": config_digest,
        "seed": CONFIG["seed"], "base_model": "Qwen/Qwen3-0.6B",
        "device": torch.cuda.get_device_name(), "dtype": CONFIG["dtype"],
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "started_utc": datetime.now(timezone.utc).isoformat(), "train_audit": audit,
        "label_token_ids": tokens, "planned_optimizer_steps": len(steps), "setup_seconds": setup_seconds,
        "trainable_parameters": sum(p.numel() for p in parameters), "total_parameters": model.num_parameters(),
        "train_lengths": {
            "median": statistics.median(item.original_tokens for item in prepared),
            "maximum": max(item.original_tokens for item in prepared),
            "truncated_rows": sum(len(item.ids) < item.original_tokens for item in prepared),
        },
    }
    dump_json(progress, meta)
    step_times = []
    losses = []
    log_path = progress.with_name("training_steps.jsonl")
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        for step_no, indices in enumerate(steps, 1):
            if time() >= deadline - cfg["evaluation_reserve_seconds"]:
                dump_json(progress, {**meta, "state": "stopped_at_training_cutoff", "steps": step_no - 1})
                return False
            batch_start = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device="cuda")
            for offset in range(0, len(indices), cfg["micro_batch"]):
                micro = indices[offset:offset + cfg["micro_batch"]]
                inputs = left_pad([prepared[i] for i in micro], tokenizer.pad_token_id)
                labels = torch.tensor([target_ids[i] for i in micro], device="cuda")
                logits = choice_logits(model, inputs)
                loss = F.cross_entropy(logits, labels, reduction="sum") / len(indices)
                loss.backward()
                step_loss += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            loss_value, norm_value = step_loss.item(), norm.item()
            if not math.isfinite(loss_value):
                raise RuntimeError("Non-finite training loss")
            step_seconds = perf_counter() - batch_start
            step_times.append(step_seconds)
            losses.append(loss_value)
            log.write(json.dumps({
                "step": step_no, "loss": loss_value, "gradient_norm": norm_value, "seconds": step_seconds,
                "rows": len(indices), "input_tokens": sum(len(prepared[i].ids) for i in indices),
                "max_input_tokens": max(len(prepared[i].ids) for i in indices),
            }, allow_nan=False) + "\n")
            if step_no == cfg["pilot_steps"]:
                steady = step_times[2:]
                conservative = sorted(steady)[math.ceil(len(steady) * 0.9) - 1]
                projected = conservative * (len(steps) - step_no)
                remaining = deadline - time()
                meta.update(
                    pilot_steps=step_no, pilot_step_median_seconds=statistics.median(steady),
                    pilot_p90_step_seconds=conservative, pilot_projected_remaining_train_seconds=projected,
                    pilot_remaining_budget_seconds=remaining,
                    pilot_projected_total_train_and_reserved_eval_seconds=(
                        perf_counter() - start + projected + cfg["evaluation_reserve_seconds"]
                    ),
                )
                if projected + cfg["evaluation_reserve_seconds"] > remaining:
                    dump_json(progress, {**meta, "state": "skipped_after_pilot_time_estimate"})
                    return False
                meta["state"] = "training"
                dump_json(progress, meta)
                print(f"Pilot complete at step {step_no}. Projected remaining train time: {projected:.1f}s.", flush=True)
            elif step_no % 50 == 0:
                dump_json(progress, {**meta, "steps": step_no, "elapsed_seconds": perf_counter() - start})
                print(f"step {step_no}/{len(steps)} elapsed={perf_counter() - start:.1f}s loss={loss_value:.4f}",
                      flush=True)
    temporary = output.with_name(output.name + ".partial")
    model.save_pretrained(temporary, safe_serialization=True)
    temporary.rename(output)
    weights = output / "adapter_model.safetensors"
    dump_json(progress, {
        **meta, "state": "completed", "steps": len(steps), "elapsed_seconds": perf_counter() - start,
        "training_step_seconds": sum(step_times), "mean_loss_first_25": statistics.mean(losses[:25]),
        "mean_loss_last_25": statistics.mean(losses[-25:]),
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "weight_sha256": digest_file(weights), "weight_bytes": weights.stat().st_size,
        "epoch_class_counts": dict(Counter(row.gold for row in rows)),
        "training_steps_sha256": digest_file(log_path),
        "training_order_sha256": hashlib.sha256("\n".join(rows[i].row_id for batch in steps for i in batch).encode()).hexdigest(),
    })
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--deadline", type=float, default=time() + CONFIG["train"]["budget_seconds"])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_name(args.output.name + ".partial").exists():
        parser.error("Use a fresh adapter output path")
    args.progress.parent.mkdir(parents=True, exist_ok=True)
    if not run(args.output, args.progress, args.deadline):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
