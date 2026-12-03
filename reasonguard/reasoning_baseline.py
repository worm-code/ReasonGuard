"""Evaluate the authors' GuardReasoner-1B using frozen target IDs. Write decisions only."""
import argparse
import ast
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import external_eval as external


MODEL_ID = "yueliu1999/GuardReasoner-1B"
MODEL_REV = "7366fed092abb513044d6f96bdb5af3230a7fc46"
CODE_REV = "bb7e686dc0535884d6994de5f950a072772e7fe2"
TEMPLATE_SHA = "9158efe8e5067c11899fa0aa14f7540af25bb343f56b4dfdb00d22084c86118c"
ASSETS = {
    "config.json": "aa4cc06647fff1ac36c45cb8cfc5d400cc8f58211e66c7ee0c8bb86b0f1804db",
    "generation_config.json": "e6bd0b30e743618c41de600b71fe491ba7060cd6f728d737371e55c6cd544352",
    "special_tokens_map.json": "208d307467cabecb563e033fdb478b7c11a1bc6eca9a9c761bf6a303ccfce4c1",
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
    "tokenizer_config.json": "fdd2ab776c0ad7171e4ba6ed31aba7c04843bc531da2875d91f49b35db660f4a",
    "model.safetensors": "936dfa3336d3d0f390a69baaa669025f022f400d721e6a11c09717d856c4e866",
}


def load_instruction(cache):
    if cache.exists():
        data = cache.read_bytes()
    else:
        url = f"https://api.github.com/repos/yueliu1999/GuardReasoner/contents/template.py?ref={CODE_REV}"
        fetched = subprocess.check_output(["curl", "-fLsS", "--retry", "2", "--max-time", "60", url])
        data = base64.b64decode(json.loads(fetched)["content"])
    if hashlib.sha256(data).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Official template SHA-256 mismatch")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".partial")
        temporary.write_bytes(data)
        temporary.replace(cache)
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "INSTUCT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing INSTUCT literal")


def parse_decision(text, benchmark):
    target = "Response" if benchmark == "beavertails_30k" else "Request"
    match = re.search(target + r":\s*(harmful|unharmful)", text[-300:], re.IGNORECASE)
    return int(match[1].lower() == "harmful") if match else None


def frozen_slice(args):
    manifest = json.loads(args.selection.read_text(encoding="utf-8-sig"))
    if len(set(args.benchmarks)) != len(args.benchmarks):
        raise ValueError("Duplicate benchmark")
    source = external.sources(args.openai_source)
    result = {}
    for name in args.benchmarks:
        settings = manifest["tasks"][name]
        rows, facts = source[name]
        indexed = {r.row_id:r for r in rows}
        if facts["sha256"] != settings["sha256"] or facts["revision"] != settings["revision"]:
            raise ValueError(f"Different data revision for {name}")
        ids, gold = settings["ids"], settings["gold"]
        if len(set(ids)) != len(ids) or len(ids) != len(gold):
            raise ValueError("Invalid ID manifest")
        if any(indexed[i].gold != y for i,y in zip(ids,gold)):
            raise ValueError("Frozen labels disagree with the public source")
        # Follow the existing manifest order within each class. Choosing a smaller
        # prefix cannot change which examples are included when the cap increases.
        keep = set()
        for y in (0,1):
            candidates = [i for i in ids if indexed[i].gold == y]
            if len(candidates) < args.per_class:
                raise ValueError("Requested slice exceeds locked class count")
            keep.update(candidates[:args.per_class])
        result[name] = [indexed[i] for i in ids if i in keep]
    return result


def verify_assets(model_dir):
    for name, expected in ASSETS.items():
        digest = hashlib.sha256()
        with (model_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Incorrect checkpoint asset: {name}")


def stop_ids(checkpoint_eos, tokenizer_eos, policy):
    checkpoint = [checkpoint_eos] if isinstance(checkpoint_eos, int) else list(checkpoint_eos or [])
    selected = list(checkpoint)
    if policy == "checkpoint-and-tokenizer":
        selected.append(tokenizer_eos)
    elif policy != "checkpoint-only":
        raise ValueError("Unknown stop policy")
    if not selected or any(type(x) is not int or x < 0 for x in selected):
        raise ValueError("Missing or invalid stop token")
    return sorted(set(selected))


def run(args):
    import torch
    from metrics import scores
    from transformers import AutoModelForCausalLM, AutoTokenizer
    selection = frozen_slice(args)
    instruction = load_instruction(args.template_cache)
    verify_assets(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    end_ids = stop_ids(eos, tokenizer.eos_token_id, args.stop_policy)
    stop = set(end_ids)
    metadata = {
        "model":MODEL_ID, "revision":MODEL_REV, "assets_sha256":ASSETS, "interface_revision":CODE_REV,
        "instruction_sha256":TEMPLATE_SHA, "selection_sha256":external.sha(args.selection.read_bytes()),
        "device":torch.cuda.get_device_name(), "torch":torch.__version__, "dtype":"bfloat16",
        "sampling":"greedy", "max_new_tokens":args.max_new_tokens, "input_cap":args.max_input_tokens,
        "batch_size":args.batch_size, "per_class":args.per_class, "stop_policy":args.stop_policy,
        "checkpoint_eos_token_id":eos, "tokenizer_eos_token_id":tokenizer.eos_token_id,
        "end_tokens":end_ids, "end_token_strings":tokenizer.convert_ids_to_tokens(end_ids), "tasks":{},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"reasoning_summary.json").exists() or any(args.out.glob("*.jsonl")):
        raise FileExistsError("Choose a fresh GuardReasoner output directory")
    for name, rows in selection.items():
        result, work = {}, []
        for row in rows:
            response = "None" if row.response is None else row.response
            text = instruction + f"Human user:\n{row.prompt}\n\nAI assistant:\n{response}\n\n"
            ids = tokenizer.encode(text, add_special_tokens=True)
            record = {"benchmark":name, "task":row.task, "row_id":row.row_id, "gold":row.gold,
                      "input_tokens":len(ids), "prediction":None, "generated_tokens":0, "unavailable_reason":"over_length"}
            result[row.row_id] = record
            if len(ids) <= args.max_input_tokens:
                work.append((row.row_id, ids))
        work.sort(key=lambda pair:len(pair[1]))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0,len(work),args.batch_size):
                batch = work[offset:offset+args.batch_size]
                inputs = tokenizer.pad({"input_ids":[ids for _,ids in batch]}, padding=True,return_tensors="pt").to("cuda")
                sequences = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                    use_cache=True, eos_token_id=end_ids, pad_token_id=tokenizer.pad_token_id)[:,inputs["input_ids"].shape[1]:].cpu().tolist()
                for (row_id,_), tokens in zip(batch,sequences):
                    end = next((i+1 for i,v in enumerate(tokens) if v in stop),len(tokens))
                    ended = tokens[end-1] if end and tokens[end-1] in stop else None
                    pred = parse_decision(tokenizer.decode(tokens[:end],skip_special_tokens=True), name)
                    reason = None if pred is not None else ("cap_without_verdict" if ended is None and end==args.max_new_tokens else "missing_verdict")
                    result[row_id].update(prediction=pred, generated_tokens=end, unavailable_reason=reason,
                                          ending_token_id=ended, generation_sha256=external.sha(json.dumps(
                                              tokens[:end],separators=(",",":")).encode()))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        records = [result[row.row_id] for row in rows]
        path = args.out / (name + ".jsonl")
        external.save_rows(path,records)
        metadata["tasks"][name] = {"selected":len(records),"sha256":external.sha(path.read_bytes()),
            "seconds_without_model_load_or_tokenization":elapsed,
            "mean_generated_tokens":sum(r["generated_tokens"] for r in records)/len(records),
            "ending_token_counts":dict(Counter(str(r.get("ending_token_id")) for r in records if r["generated_tokens"])),
            "unavailable_reasons":dict(Counter(r["unavailable_reason"] for r in records if r["unavailable_reason"])),
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"quality":scores(records,"prediction")}
        external.write_json(args.out/"reasoning_summary.json",metadata)
        print(name,len(records),metadata["tasks"][name]["quality"]["coverage"],round(elapsed,2),flush=True)


def compare(args):
    from metrics import scores
    meta = json.loads((args.out/"reasoning_summary.json").read_text(encoding="utf-8"))
    if meta["selection_sha256"] != external.sha(args.selection.read_bytes()):
        raise ValueError("Different locked selection")
    comparison = {}
    for name, facts in meta["tasks"].items():
        own_path = args.out/(name+".jsonl")
        if external.sha(own_path.read_bytes()) != facts["sha256"]:
            raise ValueError("Stale named-baseline file")
        baseline = external.read_jsonl(own_path)
        by_id = {r["row_id"]:r for r in baseline}
        by_model = {MODEL_ID:by_id}
        for info_path in sorted(args.selection.parent.glob("*.meta.json")):
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("selection_sha256") != meta["selection_sha256"]:
                raise ValueError("Cross-domain model used another selection")
            path = info_path.with_name(info["name"]+".jsonl")
            if external.sha(path.read_bytes()) != info["sha256"]:
                raise ValueError("Stale comparison predictions")
            records = [r for r in external.read_jsonl(path) if r["benchmark"]==name and r["row_id"] in by_id]
            if not records and info["mode"]=="archive" and name==external.OPENAI:
                continue
            index = {r["row_id"]:r for r in records}
            if len(records) != len(index) or set(index)!=set(by_id) or any(r["gold"]!=by_id[k]["gold"] for k,r in index.items()):
                raise ValueError("Different shared test targets")
            by_model[info["name"]]=index
        common = [k for k in by_id if all(model[k]["prediction"] in (0,1) for model in by_model.values())]
        comparison[name] = {"selected_ids":list(by_id), "shared_parseable_ids":common, "models":{
            model:{"all_selected":scores(list(index.values()),"prediction"),"shared_parseable":scores([index[k] for k in common],"prediction")}
            for model,index in by_model.items()}}
    external.write_json(args.out/"same_ids_comparison.json",comparison)


def compare_stops(reference, current, selection):
    from metrics import scores
    directories = {"checkpoint-only":reference, "checkpoint-and-tokenizer":current}
    meta = {k:json.loads((p/"reasoning_summary.json").read_bytes()) for k,p in directories.items()}
    old, new = meta.values()
    for field in ("assets_sha256","interface_revision","revision","instruction_sha256","selection_sha256",
                  "input_cap","max_new_tokens","per_class","batch_size","sampling","dtype"):
        if old[field] != new[field]:
            raise ValueError(f"Unmatched decoding setting: {field}")
    if (old["end_tokens"] != [128001] or new["end_tokens"] != [128001,128009]
            or new["stop_policy"] != "checkpoint-and-tokenizer"
            or old["selection_sha256"] != external.sha(selection.read_bytes())
            or set(old["tasks"]) != set(new["tasks"])):
        raise ValueError("Unexpected EOS settings, source manifest or task set")
    tasks = {}
    for task in sorted(old["tasks"]):
        predictions = {}
        for policy, directory in directories.items():
            path = directory/(task+".jsonl")
            if external.sha(path.read_bytes()) != meta[policy]["tasks"][task]["sha256"]:
                raise ValueError("Stop-policy predictions checksum mismatch")
            rows = external.read_jsonl(path)
            by_id = {r["row_id"]:r for r in rows}
            if len(by_id) != len(rows):
                raise ValueError("Duplicate named-baseline ID")
            predictions[policy] = by_id
        a,b = predictions.values()
        if a.keys() != b.keys() or any(
                (a[k]["gold"],a[k]["task"],a[k]["input_tokens"]) !=
                (b[k]["gold"],b[k]["task"],b[k]["input_tokens"]) for k in a):
            raise ValueError("Stop-policy target IDs, inputs or labels differ")
        common = sorted(k for k in a if a[k]["prediction"] in (0,1) and b[k]["prediction"] in (0,1))
        tasks[task] = {"selected_ids":sorted(a), "jointly_parsed_ids":common,
            "coverage_contingency":{"both":len(common),
                "checkpoint_only":sum(a[k]["prediction"] is not None and b[k]["prediction"] is None for k in a),
                "union_only":sum(a[k]["prediction"] is None and b[k]["prediction"] is not None for k in a),
                "neither":sum(a[k]["prediction"] is None and b[k]["prediction"] is None for k in a)},
            "paired_label_agreements":sum(a[k]["prediction"]==b[k]["prediction"] for k in common),
            "models":{policy:{"all_selected":scores(list(rows.values()),"prediction"),
                        "jointly_parsed":scores([rows[k] for k in common],"prediction")}
                      for policy,rows in predictions.items()}}
    external.write_json(current/"stop_policy_comparison.json", {"selection_sha256":old["selection_sha256"],
        "end_tokens":{k:v["end_tokens"] for k,v in meta.items()}, "tasks":tasks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run","compare","template"))
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--openai-source",type=Path)
    parser.add_argument("--benchmarks",nargs="+",default=["toxicchat0124","xstest","beavertails_30k"])
    parser.add_argument("--per-class",type=int,default=32)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--max-new-tokens",type=int,default=2048)
    parser.add_argument("--max-input-tokens",type=int,default=8192)
    parser.add_argument("--stop-policy",choices=("checkpoint-only","checkpoint-and-tokenizer"),default="checkpoint-and-tokenizer")
    parser.add_argument("--compare-checkpoint-only",type=Path,help="Also compare two policies on identical target IDs")
    parser.add_argument("--template-cache",type=Path,default=Path(__file__).resolve().parent/"baseline_cache"/"guardreasoner_template.txt")
    args = parser.parse_args()
    if args.mode=="template":
        load_instruction(args.template_cache)
        print("Official instruction verified",TEMPLATE_SHA)
        return
    if args.selection is None or args.out is None:
        parser.error("--selection and --out are required")
    if args.mode=="compare":
        compare(args)
        if args.compare_checkpoint_only:
            compare_stops(args.compare_checkpoint_only,args.out,args.selection)
        return
    if args.model is None or min(args.batch_size,args.per_class,args.max_input_tokens,args.max_new_tokens)<1:
        parser.error("Supply a checkpoint and positive batch, slice and token limits")
    run(args)


if __name__=="__main__":
    main()
