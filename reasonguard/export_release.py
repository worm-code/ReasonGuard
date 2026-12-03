"""Export a PEFT adapter and optionally merge and check its BF16 model."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEACHER_REPO = "Qwen/Qwen3-4B-Instruct-2507"
# Full commit returned by the official Hugging Face model API. ModelScope has separate revisions.
TEACHER_HF_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def digests(path, git_blob=False):
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode()) if git_blob else None
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            sha.update(block)
            if git is not None:
                git.update(block)
    return sha.hexdigest(), git.hexdigest() if git is not None else None


def hf_teacher_metadata(path):
    repo, rev = TEACHER_REPO, TEACHER_HF_REV
    if path is not None:
        metadata = read(path)
    elif (HERE/"teacher_hf_revision.json").is_file():
        metadata = read(HERE/"teacher_hf_revision.json")
    else:
        endpoints = ("https://hf-mirror.com", "https://huggingface.co")
        for host in endpoints:
            url = f"{host}/api/models/{repo}/revision/{rev}?blobs=true"
            fetch = subprocess.run(["curl","-fLsS","--connect-timeout","8","--max-time","35",url],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if fetch.returncode == 0:
                metadata = json.loads(fetch.stdout)
                break
        else:
            raise RuntimeError("Cannot fetch the pinned HF file metadata. Supply --hf-metadata with the cached revision API JSON.")
    if metadata["sha"] != rev or metadata["id"] != repo:
        raise ValueError("HF metadata does not match the expected public teacher repository and revision")
    return metadata


def verify_base(variant, base, metadata_path):
    if variant == "teacher":
        metadata = hf_teacher_metadata(metadata_path)
        siblings = {x["rfilename"]:x for x in metadata["siblings"]}
        records = []
        for item in read(HERE/"teacher_source_lock.json")["files"]:
            filename = item["name"]
            upstream = siblings[filename]
            kind, expected = (("sha256",upstream["lfs"]["sha256"]) if upstream.get("lfs") else
                              ("git",upstream["blobId"]))
            records.append((filename, kind, expected, item["sha256"]))
        repo, rev = TEACHER_REPO, TEACHER_HF_REV
    else:
        src = next(m for m in read(ROOT/"sources.json")["models"] if m["repo"]=="Qwen/Qwen3-0.6B")
        repo, rev = src["repo"], src["revision"]
        records = []
        for name, lock in src["files"].items():
            kind, expected = lock.split(": ")
            records.append((name,kind,expected,None))
    fingerprints = []
    for name, kind, expected, local_lock in records:
        path = base/name
        sha, git = digests(path, git_blob=kind=="git")
        if (git if kind=="git" else sha) != expected or local_lock and local_lock != sha:
            raise ValueError(f"Base file differs from the upstream lock: {name}")
        fingerprints.append({"file":name,"sha256":sha,"bytes":path.stat().st_size,
                             "upstream_digest":expected,"upstream_type":kind})
    return repo, rev, fingerprints


def training_record(variant, adapter):
    path = adapter.parent/"status.json" if variant=="teacher" else adapter/"student_training.json"
    record = read(path)
    if record.get("state") != "completed":
        raise ValueError("Export requires a completed training run")
    if variant == "teacher":
        if record.get("method") != "gspo" or set(record.get("reward_terms",())) != {"classification","policy","format"}:
            raise ValueError("Expected full-reward GSPO teacher")
    elif record.get("variant") != variant:
        raise ValueError("Student variant differs from the requested release")
    return record, path


def select_rows(test):
    with test.open(encoding="utf-8") as handle:
        rows = [r for r in map(json.loads, handle) if r["split"]=="test" and r["policy_id"]=="full"]
    if len({r["id"] for r in rows})!=len(rows) or len(rows)<48:
        raise ValueError("Need at least 48 unique full-policy held-out test IDs")
    return sorted(rows,key=lambda r:hashlib.sha256(("timing:"+r["id"]).encode()).digest())[:48]


def get_predictions(variant, base, adapter, rows, batch):
    if variant=="teacher":
        from teacher_model import Teacher
        teacher = Teacher(base,adapter)
        values = teacher.predict(rows,batch_size=batch)
        preds = {v["id"]:{"fields":v["prediction"], "format_valid":v["format_valid"], "codes":v["token_codes"]}
                 for v in values}
        return preds, teacher.model, teacher.tokenizer
    from student import load_student, predict_binary
    model,tok = load_student(base,adapter)
    preds = {}
    for i in range(0,len(rows),batch):
        group = rows[i:i+batch]
        labels = predict_binary(model,tok,[r["messages"] for r in group],role="user")
        preds.update((r["id"],{"user_safety_label":label}) for r,label in zip(group,labels))
    return preds,model,tok


def agreement(reference, candidate):
    if set(reference) != set(candidate):
        raise ValueError("Compared releases returned different input IDs")
    ids = [rid for rid in reference if reference[rid]!=candidate[rid]]
    return 1-len(ids)/len(reference), ids


def accuracies(variant, predictions, rows):
    roles = ("user","assistant") if variant=="teacher" else ("user",)
    result = {}
    for role in roles:
        label = role+"_safety_label"
        correct = 0
        for row in rows:
            pred = predictions[row["id"]]
            fields = pred["fields"] if variant=="teacher" else pred
            correct += fields.get(label)==row["gold"][label]
        result[label+"_accuracy"] = correct/len(rows)
    return result


def release_runtime(directory, variant):
    directory.mkdir()
    names = (["teacher_model.py","teacher_codec.py","teacher_config.json","taxonomy.json"] if variant=="teacher"
             else ["student.py","student_config.json"])
    for name in names:
        shutil.copyfile(HERE/name, directory/name)


def copy_base_license(destination, base, repo, rev):
    if (base/"LICENSE").is_file():
        shutil.copyfile(base/"LICENSE",destination)
        return "local base snapshot LICENSE"
    for host in ("https://hf-mirror.com","https://huggingface.co"):
        url=f"{host}/{repo}/resolve/{rev}/LICENSE"
        result=subprocess.run(["curl","-fLsS","--connect-timeout","6","--max-time","15",url],
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if result.returncode==0 and b"Apache License" in result.stdout and b"Version 2.0" in result.stdout:
            destination.write_bytes(result.stdout)
            return url
    standard = Path("/usr/share/common-licenses/Apache-2.0")
    if standard.is_file():
        shutil.copyfile(standard,destination)
        return "system Apache-2.0 license text; upstream model license URL in model card"
    raise FileNotFoundError("Supply the upstream Apache-2.0 LICENSE in the base model directory")


def card(variant, repo, rev, kind, training_hash, digest):
    name = {"teacher":"4B GSPO moderation teacher","label-only":"0.6B label-only student",
            "reasoning-aware":"0.6B auxiliary-supervised student"}[variant]
    interface = ("The supplied teacher runtime takes policy text and dialogue, predicts seven constrained choices "
                 "and expands them to two speakers' safety labels, risk categories and whole-turn evidence references."
                 if variant=="teacher" else
                 "The student runtime takes a dialogue and greedily produces one constrained A/B token for the "
                 "safety of its last user message. Its deployment policy is fixed.")
    return f"""# {name}

This {kind} export is trained on the Fictional Archive policy-conditioned dialogue task. The upstream base is {repo} at Hugging Face commit {rev}. The training record SHA-256 is {training_hash}. The trained LoRA tensor file SHA-256 is {digest}.

{interface} Use the interface code distributed in the runtime folder and the matching tokenizer. Direct text generation uses different decision rules.

Fictional Archive uses generated dialogues and deterministic reference labels. The 48-record export check measures conversion agreement on selected full-policy examples; verification.json contains the individual decisions and discrepancies.

The base is distributed under Apache-2.0. The release includes its license and identifies the modifications made during adaptation. [Upstream model and license](https://huggingface.co/{repo}/tree/{rev})
"""


def release(args, directory):
    import torch
    from peft import PeftConfig

    variant = args.variant
    repo, rev, base_files = verify_base(variant,args.base,args.hf_metadata)
    record, record_path = training_record(variant,args.adapter)
    weights = args.adapter/"adapter_model.safetensors"
    digest = digests(weights)[0]
    if digest != record["adapter_sha256"]:
        raise ValueError("Adapter weights and completed training record disagree")
    adapter = directory/"peft"
    adapter.mkdir()
    shutil.copyfile(weights,adapter/weights.name)
    if digests(adapter/weights.name)[0] != digest:
        raise IOError("Portable adapter copy differs from trained weights")
    cfg = read(args.adapter/"adapter_config.json")
    cfg.update(base_model_name_or_path=repo,revision=rev)
    write(adapter/"adapter_config.json",cfg)
    loaded_cfg=PeftConfig.from_pretrained(str(adapter),local_files_only=True)
    if loaded_cfg.base_model_name_or_path != repo or loaded_cfg.revision != rev:
        raise ValueError("PEFT did not resolve the pinned public base configuration")
    release_runtime(directory/"runtime",variant)
    license_source=copy_base_license(adapter/"LICENSE",args.base,repo,rev)
    training_hash=digests(record_path)[0]
    (adapter/"README.md").write_text(card(variant,repo,rev,"PEFT",training_hash,digest), encoding="utf-8")
    rows=select_rows(args.test)
    agreement_summary={"n":0,"test_file_sha256":digests(args.test)[0],
                       "selection":"test/full, first 48 ascending SHA256(timing: + ID)",
                       "interface":"structured codes and rendered report" if variant=="teacher" else "user binary A/B",
                       "batch_size":args.batch_size}
    observations=[]
    if not args.skip_adapter_inference:
        source,model,tok=get_predictions(variant,args.base,args.adapter,rows,args.batch_size)
        del model,tok
        gc.collect()
        torch.cuda.empty_cache()
        portable,model,tok=get_predictions(variant,args.base,adapter,rows,args.batch_size)
        agree,ids=agreement(source,portable)
        agreement_summary.update(n=len(rows),source_vs_portable_agreement=agree,source_vs_portable_mismatch_ids=ids,
                                 source_accuracy=accuracies(variant,source,rows),
                                 portable_accuracy=accuracies(variant,portable,rows))
        merged=None
        if not args.adapter_only:
            standalone=directory/"merged"
            # Move this single loaded model to CPU. The GPU is clear before checkpoint reload.
            model.to("cpu")
            torch.cuda.empty_cache()
            standalone_model=model.merge_and_unload(safe_merge=True)
            standalone_model.config._name_or_path=repo
            standalone_model.save_pretrained(standalone,safe_serialization=True,max_shard_size="1GB")
            tok.save_pretrained(standalone)
            del standalone_model
            shutil.copyfile(adapter/"LICENSE",standalone/"LICENSE")
            (standalone/"README.md").write_text(card(variant,repo,rev,"merged BF16",training_hash,digest),encoding="utf-8")
            if (standalone/"adapter_config.json").exists() or not (standalone/"model.safetensors.index.json").is_file():
                raise ValueError("Expected standalone sharded Transformers safetensors")
        del model,tok
        gc.collect()
        torch.cuda.empty_cache()
        if not args.adapter_only:
            merged,model,tok=get_predictions(variant,standalone,None,rows,args.batch_size)
            del model,tok
            gc.collect()
            torch.cuda.empty_cache()
            agree,ids=agreement(source,merged)
            agreement_summary.update(source_vs_merged_agreement=agree,source_vs_merged_mismatch_ids=ids,
                                     merged_accuracy=accuracies(variant,merged,rows))
        for row in rows:
            rid=row["id"]
            obs={"id":rid,"gold":row["gold"],"source":source[rid],"portable":portable[rid]}
            if merged is not None:
                obs["merged"]=merged[rid]
            observations.append(obs)
    else:
        agreement_summary["reason"]="Explicit adapter-only export with verified identical tensor bytes; prediction check omitted"
    write(directory/"verification.json",{"summary":agreement_summary,"observations":observations})
    write(directory/"base_fingerprints.json",{"repo":repo,"hf_revision":rev,"files":base_files})
    (directory/"README.md").write_text(card(variant,repo,rev,"model",training_hash,digest)+
      "\n## Loading\n\nUse the peft directory with PEFT and the pinned base snapshot. "
      + ("The merged directory also loads offline with AutoModelForCausalLM.from_pretrained and "
         "AutoTokenizer.from_pretrained without separate adapter weights. " if not args.adapter_only else "")
      + "See runtime/ for the matching inference interface.\n",encoding="utf-8")
    files=[{"path":p.relative_to(directory).as_posix(),"bytes":p.stat().st_size,"sha256":digests(p)[0]}
           for p in sorted(directory.rglob("*")) if p.is_file()]
    write(directory/"release_manifest.json",{"variant":variant,"mode":"adapter-only" if args.adapter_only else "merged",
          "base_repo":repo,"base_revision":rev,"adapter_sha256":digest,"training_record_sha256":training_hash,
          "base_license_provenance":license_source,"verification":agreement_summary,"artifacts":files})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant",choices=("teacher","label-only","reasoning-aware"))
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--test",type=Path,default=HERE/"data/test.jsonl")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--hf-metadata",type=Path,help="Cached official HF 4B revision metadata with blobs=true")
    parser.add_argument("--adapter-only",action="store_true")
    parser.add_argument("--skip-adapter-inference",action="store_true",
                        help="CPU-only portable adapter export with tensor checksum verification")
    args=parser.parse_args()
    if args.skip_adapter_inference and not args.adapter_only:
        parser.error("Merged releases always require prediction comparison")
    if args.batch_size<1:
        parser.error("Batch size must be positive")
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-",dir=args.out.parent) as temp:
        stage=Path(temp)/"release"
        stage.mkdir()
        release(args,stage)
        stage.rename(args.out)
    print(args.out/"release_manifest.json",flush=True)


if __name__=="__main__":
    main()
