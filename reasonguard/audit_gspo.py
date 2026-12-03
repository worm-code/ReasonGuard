"""Recompute the logged sequence-level GSPO updates using only the standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, pstdev


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def agree(a, b):
    if not math.isclose(a, b, rel_tol=3e-5, abs_tol=5e-6):
        raise ValueError(f"Reported value {b} differs from independently recomputed {a}")


def audit(run):
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if (status["state"], status["method"]) != ("completed", "gspo"):
        raise ValueError("Audit requires a completed GSPO run")
    cfg = status["config"]
    eps = cfg["clip_epsilon"]
    groups = read_jsonl(run / "rollouts.jsonl")
    by_id = {g["id"]: g for g in groups}
    if len(by_id) != len(groups) or set(by_id) != set(status["exposed_ids"]):
        raise ValueError("Exposed prompt IDs and stored rollout groups disagree")
    flat = 0
    for group in groups:
        rewards = [sum(cfg["reward_weights"][key] * terms[key] for key in status["reward_terms"])
                   for terms in group["reward_components"]]
        if len(rewards) != cfg["group_size"] or len(group["codes"]) != len(rewards):
            raise ValueError("Incomplete reward group")
        mean, sd = fmean(rewards), pstdev(rewards)
        flat += sd == 0
        for reward, saved, advantage in zip(rewards, group["reward"], group["advantage"]):
            agree(reward, saved)
            agree((reward-mean)/(sd+cfg["advantage_epsilon"]), advantage)
    updates = read_jsonl(run / "updates.jsonl")
    seen = set()
    ratios = []
    clipped = 0
    for update in updates:
        per_sequence = []
        for chunk in update["trajectories"]:
            record = by_id[update["prompt_ids"][chunk["prompt_index"]]]
            for slot, (new_mean, reported_ratio, kl) in enumerate(
                zip(chunk["new_mean_token_logp"], chunk["ratio"], chunk["conditional_kl"])
            ):
                i = chunk["candidate_offset"] + slot
                key = (record["id"],i,update["inner_pass"])
                if key in seen:
                    raise ValueError("Duplicate candidate update")
                seen.add(key)
                old = record["old_token_logp"][i]
                if len(old) != 7:
                    raise ValueError("Expected seven behavior conditional token log probabilities")
                ratio = math.exp(new_mean - fmean(old))
                agree(ratio, reported_ratio)
                adv = record["advantage"][i]
                clipped_ratio = max(1-eps, min(1+eps, ratio))
                loss = -min(ratio*adv, clipped_ratio*adv) + cfg["beta_kl"]*kl
                outside = abs(reported_ratio - 1)>eps
                per_sequence.append((loss,kl,ratio,int(outside)))
                ratios.append(ratio)
                clipped += outside
        for values, metric in zip(zip(*per_sequence), ("loss","mean_kl","mean_ratio","clipped_fraction")):
            agree(fmean(values), update[metric])
    expected = {(rid,i,j) for rid in by_id for i in range(cfg["group_size"])
                for j in range(1,cfg["gspo_inner_updates"]+1)}
    if seen != expected:
        raise ValueError("Missing candidate updates")
    weight_hash = hashlib.sha256((run/"adapter"/"adapter_model.safetensors").read_bytes()).hexdigest()
    if weight_hash != status["adapter_sha256"]:
        raise ValueError("Saved adapter fingerprint differs")
    return {"audit":"passed", "reward_terms":status["reward_terms"], "groups":len(groups),
            "flat_reward_groups":flat, "optimizer_steps":len(updates), "audited_candidate_updates":len(seen),
            "ratio_min":min(ratios),"ratio_max":max(ratios),"outside_clip_interval":clipped,
            "adapter_sha256":weight_hash}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run),indent=2,allow_nan=False))
