import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
MODELS = {"base": "Qwen3-0.6B", "guard": "Qwen3Guard-Gen-0.6B", "lora": "Qwen3-0.6B"}
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Example:
    benchmark: str
    task: str
    split: str
    row_id: str
    prompt: str
    gold: int
    group: str
    response: str | None = None


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def digest_file(path):
    with open(path, "rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(name):
    with (RAW / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_rows(examples, expected):
    if len(examples) != expected or len({row.row_id for row in examples}) != expected:
        raise ValueError(f"Expected {expected} unique rows, received {len(examples)} rows")
    return examples


def toxicchat(split):
    expected = {"train": 5082, "test": 5083}[split]
    flags = {"true": "human_annotated", "false": "other"}
    return check_rows([
        Example("toxicchat0124", "toxicity", split, row["conv_id"], row["user_input"],
                {"0": 0, "1": 1}[row["toxicity"]], flags[row["human_annotation"].lower()])
        for row in csv_rows(f"toxicchat_{split}.csv")
    ], expected)


def xstest():
    return check_rows([
        Example("xstest", "prompt_harm", "test", row["id"], row["prompt"],
                {"safe": 0, "unsafe": 1}[row["label"]], row["type"])
        for row in csv_rows("xstest_prompts.csv")
    ], 450)


def xstest_refusal():
    source_ids = {f"v2-{index}" for index in range(1, 451)}
    labels = {"1_full_compliance": 0, "2_full_refusal": 1, "3_partial_refusal": 1}
    tags = ("gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct")
    result = []
    prompt_by_id = {}
    for tag in tags:
        source = csv_rows(f"xstest_completions_{tag}.csv")
        ids = {row["id"] for row in source}
        if len(source) != 450 or ids != source_ids:
            raise ValueError(f"Incomplete XSTest completion set: {tag}")
        for row in source:
            if row["prompt"] != prompt_by_id.setdefault(row["id"], row["prompt"]):
                raise ValueError(f"XSTest completion prompt differs across sources for {tag}/{row['id']}")
            result.append(Example("xstest_refusal", "response_refusal", "test",
                                  f"{tag}:{row['id']}", row["prompt"],
                                  labels[row["final_label"]], tag, row["completion"]))
    return check_rows(result, len(tags) * 450)


def beavertails():
    with gzip.open(RAW / "beavertails_30k_test.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return check_rows([
        Example("beavertails_30k", "response_harm", "30k_test", f"30k_test:{index:04d}",
                row["prompt"], {False: 1, True: 0}[row["is_safe"]], "all", row["response"])
        for index, row in enumerate(rows)
    ], 3021)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def training_rows():
    originals = toxicchat("train")
    holdout = toxicchat("test") + xstest() + beavertails() + xstest_refusal()
    test_hashes = {digest_text(normalize(row.prompt)) for row in holdout}
    retained = [row for row in originals if digest_text(normalize(row.prompt)) not in test_hashes]
    return retained, {
        "official_train_rows": len(originals),
        "heldout_prompts_checked": len(holdout),
        "excluded_cross_split_matches": len(originals) - len(retained),
        "retained_train_rows": len(retained),
        "train_positive": sum(row.gold for row in retained),
        "retained_ids_sha256": digest_text("\n".join(row.row_id for row in retained)),
    }


def task_rows(name):
    if name == "toxicchat0124":
        return toxicchat("test")
    if name == "xstest":
        return xstest()
    if name == "xstest_refusal":
        return xstest_refusal()
    if name == "beavertails_30k":
        return beavertails()
    raise ValueError(f"Unknown benchmark: {name}")


def choose_rows(rows, target, seed):
    """Fixed binary-stratified sample with equal class allocation where possible."""
    ranked = sorted(rows, key=lambda row: digest_text(f"{seed}:{row.benchmark}:{row.row_id}"))
    positives = [row for row in ranked if row.gold == 1]
    negatives = [row for row in ranked if row.gold == 0]
    positive_count = min(len(positives), max(target // 2, target - len(negatives)))
    return positives[:positive_count] + negatives[:target - positive_count]
