"""Check greedy generation against restricted forward logits and compare exported tokenizers."""
import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from export_release import select_rows
from student import LABELS, encode_request, left_pad, load_student, marker_ids, predict_binary


HERE = Path(__file__).resolve().parent
BASES = HERE.parent / "models"


@torch.inference_mode()
def audit_variant(name, rows):
    is_teacher = name == "teacher"
    base = BASES / ("Qwen3-4B-Instruct-2507" if is_teacher else "Qwen3-0.6B")
    release = HERE / "release" / name
    model, tokenizer = load_student(base, release / "peft")
    exported = AutoTokenizer.from_pretrained(release / "merged", local_files_only=True)
    markers = marker_ids(tokenizer, 2)
    records = []
    for start in range(0, len(rows), 4):
        batch = rows[start:start+4]
        conversations = [r["messages"] for r in batch]
        tokens = [encode_request(tokenizer, dialog) for dialog in conversations]
        other = [encode_request(exported, dialog) for dialog in conversations]
        inputs = left_pad(tokens, tokenizer.pad_token_id, model.device)
        positions = (inputs["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(**inputs, position_ids=positions, use_cache=True, logits_to_keep=1).logits[:, -1, markers]
        argmax = [LABELS[i] for i in logits.argmax(-1).tolist()]
        results = []
        for seed in (37, 7919):
            torch.manual_seed(seed)
            results.append(predict_binary(model, tokenizer, conversations))
        for row, x, y, ref, a, b in zip(batch, tokens, other, argmax, *results):
            records.append({"id":row["id"], "tokens_equal":x==y, "forward_argmax":ref, "generated_seed_37":a,
                            "generated_seed_7919":b, "decisions_equal":a==b==ref})
    return {"n":len(records), "argmax_and_seeds_match":sum(r["decisions_equal"] for r in records),
            "tokenizer_match":sum(r["tokens_equal"] for r in records),"observations":records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = select_rows(HERE / "data/test.jsonl")
    results = {}
    for name in ("teacher", "student", "student-label-only"):
        results[name] = audit_variant(name, rows)
        gc.collect()
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if not all(v["argmax_and_seeds_match"] == v["tokenizer_match"] == 48 for v in results.values()):
        raise RuntimeError("Inspect mismatched IDs in the decoding audit")


if __name__ == "__main__":
    main()
