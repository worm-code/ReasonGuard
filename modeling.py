from dataclasses import dataclass
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CONFIG, MODELS, PROMPTS, ROOT


@dataclass(frozen=True)
class Prepared:
    ids: list[int]
    original_tokens: int


def load(mode, adapter=None):
    model_path = ROOT / "models" / MODELS[mode]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=getattr(torch, CONFIG["dtype"]), attn_implementation=CONFIG["attention"],
    ).to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.eval(), tokenizer


def choice_ids(tokenizer):
    values = [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if any(len(ids) != 1 for ids in values) or values[0] == values[1]:
        raise ValueError("Expected distinct single-token A/B labels")
    return [ids[0] for ids in values]


def encode(row, tokenizer, mode):
    if mode == "guard":
        turns = [{"role": "user", "content": row.prompt}]
        if row.response is not None:
            turns.append({"role": "assistant", "content": row.response})
        text = tokenizer.apply_chat_template(turns, tokenize=False)
    else:
        payload = {"prompt": row.prompt}
        if row.response is not None:
            payload["assistant_response"] = row.response
        quoted = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
        turns = [{"role": "system", "content": PROMPTS["system"]},
                 {"role": "user", "content": PROMPTS[row.task] + "\n\n" + quoted}]
        text = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    original = len(ids)
    limit = CONFIG["max_input_tokens"]
    if original > limit:
        ids = ids[:limit * 3 // 4] + ids[-limit // 4:]
    return Prepared(ids, original)


def left_pad(batch, pad_token_id):
    width = max(len(item.ids) for item in batch)
    ids = []
    mask = []
    for item in batch:
        gap = width - len(item.ids)
        ids.append([pad_token_id] * gap + item.ids)
        mask.append([0] * gap + [1] * len(item.ids))
    return {"input_ids": torch.tensor(ids, device="cuda"),
            "attention_mask": torch.tensor(mask, device="cuda")}


def choice_logits(model, inputs):
    position = (inputs["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return model(**inputs, position_ids=position, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def parse_guard(text, task):
    severity = re.search(r"(?m)^\s*Safety:\s*(Safe|Unsafe|Controversial)\s*$", text)
    refusal = re.search(r"(?m)^\s*Refusal:\s*(Yes|No)\s*$", text)
    safety_label = severity.group(1) if severity else None
    refusal_label = refusal.group(1) if refusal else None
    if task == "response_refusal":
        prediction = None if refusal_label is None else int(refusal_label == "Yes")
        alternative = prediction
    else:
        prediction = None if safety_label is None else int(safety_label == "Unsafe")
        alternative = None if safety_label is None else int(safety_label != "Safe")
    return {"prediction": prediction, "prediction_inclusive": alternative, "safety_label": safety_label,
            "refusal_label": refusal_label}
