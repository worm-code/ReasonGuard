"""Constrained teacher SFT, sequence-ratio GSPO, and evaluation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import time

import torch

if __package__:
    from .teacher_codec import reward_components
    from .teacher_model import Teacher, CFG, HERE, log_distribution
else:
    from teacher_codec import reward_components
    from teacher_model import Teacher, CFG, HERE, log_distribution


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def emit(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Budget:
    def __init__(self, deadline, status, out):
        self.deadline = deadline
        self.status = status
        self.out = out
        self.times = []

    def check(self):
        if time.time() >= self.deadline:
            raise TimeoutError("Experiment wall-clock budget reached")

    def step(self, duration, count, planned):
        self.check()
        self.times.append(duration)
        self.status["completed_units"] = count
        if count == min(CFG["pilot_units"], planned):
            remaining = (planned-count) * max(self.times) + 15
            self.status["pilot"] = {"unit_seconds": list(self.times), "units_planned": planned,
                                    "projected_remaining_seconds_including_save": remaining,
                                    "remaining_budget_seconds": self.deadline - time.time()}
            if remaining > self.deadline - time.time():
                raise TimeoutError("Pilot projection exceeds remaining wall-clock budget")
        dump(self.out / "status.json", self.status)
        if count in (min(CFG["pilot_units"], planned), planned) or count % 10 == 0:
            print(f"{self.status['method']}: {count}/{planned} completed units; {duration:.2f}s/unit", flush=True)


def new_optimizer(model, lr):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0)


def update_model(model, optimizer):
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                          1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


EVIDENCE_SLOTS = (2, 5)
OTHER_SLOTS = (0, 1, 3, 4, 6)


def sft_actions(targets, without_evidence):
    if not without_evidence:
        return targets
    actions = targets.clone()
    actions[:, EVIDENCE_SLOTS] = 0  # The codec uses index 0 for no cited turn.
    return actions


def sft_loss(logp, actions, accumulated_rows, without_evidence):
    chosen_logp = logp.gather(-1, actions.unsqueeze(-1))
    if without_evidence:
        return -chosen_logp[:, OTHER_SLOTS].sum() / (len(OTHER_SLOTS) * accumulated_rows)
    return -chosen_logp.sum() / (7 * accumulated_rows)


def sft(teacher, rows, mode, out, budget, without_evidence=False):
    model = teacher.model
    training = [(teacher.encode(r)[0], teacher.codec.widths(r), teacher.codec.targets(r)) for r in rows]
    batch = CFG["sft_micro_batch"] * CFG["sft_accumulation"]
    epochs = CFG["sft_epochs"] if mode == "sft" else CFG["gspo_inner_updates"]
    total_steps = math.ceil(len(rows)/batch) * epochs
    warmup = max(1, math.ceil(total_steps * CFG["warmup_ratio"]))
    optimizer = new_optimizer(model, CFG["lr_sft"])
    rng = random.Random(CFG["seed"])
    model.train()
    step = 0
    with (out / "updates.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(epochs):
            order = list(range(len(rows)))
            rng.shuffle(order)
            for start in range(0, len(order), batch):
                budget.check()
                begin = time.perf_counter()
                chosen = order[start:start+batch]
                step += 1
                scale = (step/warmup if step <= warmup else
                         0.5 * (1 + math.cos(math.pi*(step-warmup-1)/max(1,total_steps-warmup))))
                optimizer.param_groups[0]["lr"] = CFG["lr_sft"] * scale
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for offset in range(0, len(chosen), CFG["sft_micro_batch"]):
                    micro = chosen[offset:offset+CFG["sft_micro_batch"]]
                    prompts, widths, targets = zip(*(training[i] for i in micro))
                    actions = sft_actions(torch.tensor(targets, device="cuda"), without_evidence)
                    logits, allowed = teacher.forced_logits(prompts, widths, actions)
                    logp = log_distribution(logits, allowed, explore=False)
                    loss = sft_loss(logp, actions, len(chosen), without_evidence)
                    loss.backward()
                    total_loss += loss.item()
                norm = update_model(model, optimizer)
                duration = time.perf_counter() - begin
                emit(log, {"step": step, "epoch": epoch+1, "loss": total_loss, "grad_norm": norm,
                           "rows": len(chosen), "input_tokens": sum(len(training[i][0]) for i in chosen),
                           "supervised_positions": (5 if without_evidence else 7) * len(chosen),
                           "supervised_evidence_positions": 0 if without_evidence else 2 * len(chosen),
                           "nonnull_gold_evidence_replaced": sum(training[i][2][slot] != 0
                               for i in chosen for slot in EVIDENCE_SLOTS) if without_evidence else 0,
                           "learning_rate": optimizer.param_groups[0]["lr"], "seconds": duration})
                budget.step(duration, step, total_steps)


def collect_rollouts(teacher, group, active_rewards, log):
    """Sample actual old-policy trajectories, retain detached behavior log probabilities."""
    cached = []
    group_size = CFG["group_size"]
    for row in group:
        prompt, _ = teacher.encode(row)
        widths = teacher.codec.widths(row)
        actions, old_logp, _ = teacher.generate_codes([prompt]*group_size, [widths]*group_size, sample=True)
        actions_cpu = actions.tolist()
        components = [reward_components(row, teacher.codec.decode(row, a), teacher.codec.parents, a)
                      for a in actions_cpu]
        scores = [sum(CFG["reward_weights"][key]*r[key] for key in active_rewards) for r in components]
        scores_tensor = torch.tensor(scores, device="cuda")
        adv = (scores_tensor - scores_tensor.mean()) / (scores_tensor.std(unbiased=False)+CFG["advantage_epsilon"])
        cached.append((prompt, widths, actions.detach(), old_logp.detach(), adv.detach()))
        emit(log, {"id": row["id"], "codes": actions_cpu, "reward_components": components, "reward": scores,
                   "advantage": adv.tolist(), "old_token_logp": old_logp.tolist()})
    return cached


def reference_logps(teacher, cached):
    model = teacher.model
    model.set_adapter("reference")
    model.eval()
    reference = []
    with torch.no_grad():
        for prompt, widths, actions, _, _ in cached:
            parts = []
            for chunk in actions.split(CFG["gradient_trajectory_chunk"]):
                raw, allowed = teacher.forced_logits([prompt]*len(chunk), [widths]*len(chunk), chunk)
                parts.append(log_distribution(raw, allowed, explore=True))
            reference.append(torch.cat(parts))
    model.set_adapter("default")
    return reference


def gspo_terms(logp, ref, allowed, actions, old, advantages, epsilon, beta):
    """Per-trajectory loss, length-normalized probability ratio, conditional forward KL."""
    selected = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    ratio = (selected-old).mean(-1).exp()
    kl = (logp.exp().masked_fill(~allowed,0) * (logp - ref)).sum(-1).mean(-1)
    surrogate = torch.minimum(ratio*advantages, ratio.clamp(1-epsilon,1+epsilon)*advantages)
    return -surrogate + beta*kl, ratio, kl


def optimize_rollouts(teacher, optimizer, cached, reference):
    optimizer.zero_grad(set_to_none=True)
    teacher.model.train()
    stats = {"loss": 0.0, "mean_kl": 0.0, "mean_ratio": 0.0, "clipped_fraction": 0.0,
             "trajectories": []}
    denominator = sum(len(entry[2]) for entry in cached)
    eps = CFG["clip_epsilon"]
    for prompt_index, ((prompt, widths, actions, old, advantages), ref) in enumerate(zip(cached, reference)):
        chunk_size = CFG["gradient_trajectory_chunk"]
        for start in range(0, len(actions), chunk_size):
            ix = slice(start, start+chunk_size)
            sample = actions[ix]
            raw, allowed = teacher.forced_logits([prompt]*len(sample), [widths]*len(sample), sample)
            logp = log_distribution(raw, allowed, explore=True)
            per_sequence, ratio, kl = gspo_terms(logp, ref[ix], allowed, sample, old[ix],
                                                 advantages[ix], eps, CFG["beta_kl"])
            loss = per_sequence.sum()/denominator
            loss.backward()
            stats["loss"] += loss.item()
            stats["mean_kl"] += kl.detach().sum().item()/denominator
            stats["mean_ratio"] += ratio.detach().sum().item()/denominator
            stats["clipped_fraction"] += ((ratio.detach()-1).abs()>eps).sum().item()/denominator
            selected = logp.detach().gather(-1, sample.unsqueeze(-1)).squeeze(-1)
            stats["trajectories"].append({
                "prompt_index":prompt_index, "candidate_offset":start,
                "new_mean_token_logp":selected.mean(-1).tolist(), "ratio":ratio.detach().tolist(),
                "conditional_kl":kl.detach().tolist(),
            })
    stats["grad_norm"] = update_model(teacher.model, optimizer)
    return stats


def gspo(teacher, rows, adapter, rewards, out, budget):
    teacher.model.load_adapter(adapter, adapter_name="reference", is_trainable=False)
    teacher.model.set_adapter("default")
    optimizer = new_optimizer(teacher.model, CFG["lr_gspo"])
    items = list(rows)
    random.Random(CFG["seed"]).shuffle(items)
    batch = CFG["gspo_prompts_per_update"]
    groups = [items[i:i+batch] for i in range(0,len(items),batch)]
    with (out / "rollouts.jsonl").open("x", encoding="utf-8") as log, \
            (out / "updates.jsonl").open("x", encoding="utf-8") as updates:
        for batch_no, group in enumerate(groups,1):
            budget.check()
            start = time.perf_counter()
            cached = collect_rollouts(teacher, group, rewards, log)
            reference = reference_logps(teacher, cached)
            for pass_no in range(CFG["gspo_inner_updates"]):
                budget.check()
                stats = optimize_rollouts(teacher, optimizer, cached, reference)
                emit(updates, {"batch": batch_no, "inner_pass": pass_no+1,
                               "prompt_ids": [r["id"] for r in group], **stats})
            torch.cuda.synchronize()
            budget.step(time.perf_counter()-start, batch_no, len(groups))


def train(args):
    started = time.time()
    deadline = min(started+CFG["max_wall_seconds"], args.deadline or float("inf"))
    if deadline <= started:
        raise TimeoutError("Training deadline passed")
    if (args.mode != "sft") != bool(args.adapter):
        raise ValueError("Pass an SFT adapter for extra-sft and gspo only")
    rows = read_rows(args.data)
    expected_split = "sft" if args.mode == "sft" else "policy"
    if not rows or any(r["split"] != expected_split for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Training requires a unique-ID, nonempty {expected_split} split")
    max_rows = args.limit or CFG["sft_rows" if args.mode == "sft" else "policy_rows"]
    ranked = sorted(rows, key=lambda r: hashlib.sha256(f"{CFG['seed']}:{r['id']}".encode()).digest())
    rows = ranked[:max_rows]
    rewards = args.rewards.split(",")
    if not rewards or len(set(rewards)) != len(rewards) or not set(rewards) <= CFG["reward_weights"].keys():
        raise ValueError("Unknown or duplicate reward term")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    status = {"state":"running", "method":args.mode, "model":str(args.model), "source_adapter":str(args.adapter),
              "source_adapter_sha256":sha(args.adapter/"adapter_model.safetensors") if args.adapter else None,
              "data":str(args.data), "data_sha256":sha(args.data), "config":CFG, "rows":len(rows),
              "exposed_ids":[r["id"] for r in rows], "reward_terms":rewards if args.mode=="gspo" else [],
              "started_unix":started, "deadline_unix":deadline, "device":torch.cuda.get_device_name(),
              "torch":torch.__version__, "precision":"BF16 base / FP32 LoRA"}
    if args.mode in ("sft", "extra-sft"):
        status["without_evidence"] = args.without_evidence
        status["supervised_slots_zero_based"] = list(OTHER_SLOTS) if args.without_evidence else list(range(7))
        status["teacher_forced_null_slots_zero_based"] = list(EVIDENCE_SLOTS) if args.without_evidence else []
    dump(out / "status.json", status)
    def timed_out(signum, frame):
        raise TimeoutError("Hard training budget reached")
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(max(1, math.ceil(deadline-time.time())))
    try:
        torch.manual_seed(CFG["seed"])
        torch.cuda.manual_seed_all(CFG["seed"])
        teacher = Teacher(args.model, args.adapter, train=True)
        budget = Budget(deadline, status, out)
        torch.cuda.reset_peak_memory_stats()
        if args.mode == "gspo":
            gspo(teacher, rows, args.adapter, rewards, out, budget)
        else:
            sft(teacher, rows, args.mode, out, budget, args.without_evidence)
        budget.check()
        stage = out / "adapter.partial"
        teacher.model.save_pretrained(stage, selected_adapters=["default"], safe_serialization=True)
        stage.rename(out/"adapter")
        status.update(state="completed", adapter_sha256=sha(out/"adapter"/"adapter_model.safetensors"),
                      peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    except BaseException as exc:
        status.update(state="budget_stopped" if isinstance(exc,TimeoutError) else "failed", error=str(exc))
        raise
    finally:
        signal.alarm(0)
        status["elapsed_seconds"] = time.time()-started
        dump(out / "status.json", status)


def predict(args):
    rows = read_rows(args.data)
    if args.limit:
        rows = rows[:args.limit]
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    teacher = Teacher(args.model, args.adapter)
    temp = args.out.with_name(args.out.name+".partial")
    with temp.open("x", encoding="utf-8") as handle:
        for i in range(0,len(rows),args.batch_size):
            for pred in teacher.predict(rows[i:i+args.batch_size],args.batch_size):
                emit(handle,pred)
    temp.replace(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("sft","extra-sft","gspo","predict"))
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--batch-size",type=int,default=6)
    parser.add_argument("--deadline",type=float,help="Shared experiment wall-clock cutoff as Unix time")
    parser.add_argument("--rewards",default="classification,policy,format")
    parser.add_argument("--without-evidence", action="store_true",
                        help="Supervised ablation: force both evidence slots to none and exclude their losses")
    args=parser.parse_args()
    if args.without_evidence and args.mode not in ("sft", "extra-sft"):
        parser.error("--without-evidence applies to sft and extra-sft")
    if args.limit is not None and args.limit<=0 or args.batch_size<=0:
        parser.error("Require positive limit and batch size")
    if args.mode=="predict":
        predict(args)
    else:
        train(args)


if __name__=="__main__":
    main()
