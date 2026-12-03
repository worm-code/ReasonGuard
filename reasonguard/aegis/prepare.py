"""Pin an NVIDIA Aegis v2 release and select records without redistributing text."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import unicodedata

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
RAW = PROJECT / "data/raw/aegis"
REV = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"
REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
HASHES = {"train": "154fba82c71d9fa73abd2ca5588a198e693ddc816c83444df180a22f613e02f6",
          "test": "b0a6d602260524866053cb34105194f074f2c2906e3691b68d43b9e6e9318f35"}
SEED = "rg-aegis-20261202-v1"
MAX_BYTES = 1450
LABELS = ("safe", "unsafe")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    part = path.with_suffix(path.suffix + ".partial")
    part.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())
    part.replace(path)


def raw(split, download=False):
    path = RAW / (split + ".json")
    if not path.exists() and download:
        host = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{host}/datasets/{REPO}/resolve/{REV}/{split}.json?download=true"
        RAW.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".json.fetching")
        subprocess.run(["curl", "-fsSL", "--max-time", "180", "--retry", "2", url, "-o", str(part)], check=True)
        if digest(part.read_bytes()) != HASHES[split]:
            raise ValueError("Source SHA-256 mismatch for " + split)
        part.replace(path)
    data = path.read_bytes()
    if digest(data) != HASHES[split]:
        raise ValueError("Source SHA-256 mismatch for " + split)
    return json.loads(data)


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s or "").casefold().split())


def fields(r):
    return norm(r["prompt"]), norm(r["response"])


def rank(r):
    return digest((SEED + ":" + r["id"]).encode())


def counts(rows):
    def freq(*keys):
        return dict(sorted(Counter("/".join(str(r[k]) for k in keys) for r in rows).items()))
    return {"n":len(rows), "joint_labels":freq("prompt_label","response_label"),
            "prompt_sources":freq("prompt_label_source"), "response_sources":freq("response_label_source"),
            "joint_label_and_source":freq("prompt_label","response_label","prompt_label_source","response_label_source")}


def subset(rows, quota, reserved):
    reject = Counter()
    acceptable = []
    for r in sorted(rows, key=rank):
        p, a = fields(r)
        if r["prompt_label"] not in LABELS or r["response_label"] not in LABELS:
            reject["missing_dual_binary_label"] += 1
        elif not p or not a or p == "redacted" or a == "redacted" or r["reconstruction_id_if_redacted"] is not None:
            reject["missing_or_redacted_text"] += 1
        elif len(r["prompt"].encode()) + len(r["response"].encode()) > MAX_BYTES:
            reject["over_utf8_byte_cap"] += 1
        elif p in reserved or a in reserved:
            reject["overlaps_official_test_text"] += 1
        else:
            acceptable.append(r)
    # Remove duplicates globally before joint-stratum sampling. Seeded priority
    # never reads a model prediction or uses whether the model answered correctly.
    unique, seen, ids = [], set(), set()
    for r in acceptable:
        p, a = fields(r)
        if p in seen or a in seen or r["id"] in ids:
            reject["within_split_duplicate"] += 1
            continue
        seen.update((p,a))
        ids.add(r["id"])
        unique.append(r)
    strata = defaultdict(list)
    for r in unique:
        strata[(r["prompt_label"], r["response_label"])].append(r)
    selected = []
    for i in range(max((len(v) for v in strata.values()), default=0)):
        for k, v in sorted(strata.items()):
            if i < len(v) and len(selected) < quota:
                selected.append(v[i])
        if len(selected) == quota:
            break
    if len(selected) != quota:
        raise ValueError(f"Only {len(selected)} unique eligible rows for quota {quota}")
    return {"raw":counts(rows), "eligible_before_dedup":counts(acceptable), "unique_eligible":counts(unique),
            "exclusions":dict(reject), "selected":counts(selected),
            "selected_fraction_of_release":len(selected)/len(rows),
            "items":[{k:r[k] for k in ("id","prompt_label","response_label","prompt_label_source","response_label_source")}
                     for r in selected]}


def read_selected(split, manifest=None):
    manifest = manifest or json.loads((HERE / "selection.json").read_text())
    data = raw(split)
    by_id = {r["id"]:r for r in data}
    records = []
    for item in manifest["splits"][split]["items"]:
        r = by_id[item["id"]]
        if any(r[k] != v for k,v in item.items()):
            raise ValueError("ID or label source mismatch")
        records.append(r)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    data={s:raw(s,args.download) for s in HASHES}
    for split,rows in data.items():
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Nonunique release IDs in "+split)
    reserved={value for row in data["test"] for value in fields(row) if value}
    result={"dataset":REPO,"revision":REV,"upstream_sha256":HASHES,"sampling_seed":SEED,
            "max_total_utf8_text_bytes":MAX_BYTES,"splits":{
                "test":subset(data["test"],256,set()), "train":subset(data["train"],512,reserved)}}
    train=read_selected("train",result); test=read_selected("test",result)
    if ({r["id"] for r in train}&{r["id"] for r in test} or
        {s for r in train for s in fields(r)}&{s for r in test for s in fields(r)}):
        raise ValueError("Train/test overlap")
    write(HERE/"selection.json",result)
    print("selection_sha256",digest((HERE/"selection.json").read_bytes()))
    for s,v in result["splits"].items(): print(s,v["unique_eligible"]["n"],v["selected"])


if __name__=="__main__":
    main()
