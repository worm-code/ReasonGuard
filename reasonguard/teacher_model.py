"""Qwen teacher with an autoregressive finite moderation vocabulary."""
import json
from pathlib import Path

import torch

if __package__:
    from .teacher_codec import CODES, Codec, ROLES
else:
    from teacher_codec import CODES, Codec, ROLES


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "teacher_config.json").read_text(encoding="utf-8"))


def log_distribution(logits, allowed, explore):
    temperature = CFG["rollout_temperature"] if explore else 1.0
    masked = logits.masked_fill(~allowed, -torch.inf) / temperature
    logp = masked.log_softmax(-1)
    if explore:
        mix = CFG["rollout_uniform_mix"]
        probs = (1 - mix) * logp.exp() + mix / allowed.sum(-1, keepdim=True)
        logp = probs.log()
    return logp.masked_fill(~allowed, 0.0)


class Teacher:
    def __init__(self, model_path, adapter_path=None, train=False):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.codec = Codec(json.loads((HERE / "taxonomy.json").read_text(encoding="utf-8")))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        ids = [self.tokenizer.encode(s, add_special_tokens=False) for s in CODES]
        if any(len(seq) != 1 for seq in ids) or len({seq[0] for seq in ids}) != len(ids):
            raise ValueError("Qwen tokenizer must represent each moderation code as one distinct token")
        self.code_ids = torch.tensor([seq[0] for seq in ids], device="cuda")
        self.indices = torch.arange(len(ids), device="cuda")
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        self.model = base
        if adapter_path:
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=train)
        elif train:
            self.model = get_peft_model(base, LoraConfig(
                r=CFG["lora_rank"], lora_alpha=CFG["lora_alpha"], lora_dropout=0, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
            ))
        if train:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        self.model.eval()

    def encode(self, row):
        text = self.tokenizer.apply_chat_template(self.codec.turns(row), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        total = len(ids)
        limit = CFG["max_input_tokens"]
        if total > limit:
            ids = ids[:limit // 2] + ids[-(limit - limit // 2):]
        return ids, total

    def pad(self, prompts):
        width = max(map(len, prompts))
        ids, masks = [], []
        for prompt in prompts:
            gap = width - len(prompt)
            ids.append([self.tokenizer.pad_token_id] * gap + prompt)
            masks.append([0] * gap + [1] * len(prompt))
        return torch.tensor(ids, device="cuda"), torch.tensor(masks, device="cuda")

    def forced_logits(self, prompts, widths, actions):
        ids, mask = self.pad(prompts)
        ids = torch.cat((ids, self.code_ids[actions[:, :-1]]), dim=1)
        mask = torch.cat((mask, torch.ones_like(actions[:, :-1])), dim=1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        raw = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                         logits_to_keep=7, use_cache=False).logits
        logits = raw.index_select(-1, self.code_ids).float()
        allowed = self.indices < torch.as_tensor(widths, device="cuda").unsqueeze(-1)
        return logits, allowed

    @torch.no_grad()
    def generate_codes(self, prompts, widths, sample=False):
        self.model.eval()
        ids, mask = self.pad(prompts)
        widths = torch.as_tensor(widths, device="cuda")
        past = None
        codes, scores, selected_logp = [], [], []
        for slot in range(7):
            pos = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
            result = self.model(input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=True,
                                past_key_values=past, logits_to_keep=1)
            past = result.past_key_values
            raw = result.logits[:, -1].index_select(-1, self.code_ids).float()
            allowed = self.indices < widths[:, slot:slot+1]
            law = log_distribution(raw, allowed, explore=sample)
            if sample:
                action = torch.multinomial(law.exp().masked_fill(~allowed, 0), 1)
            else:
                action = raw.masked_fill(~allowed, -torch.inf).argmax(-1, keepdim=True)
            selected_logp.append(law.gather(-1, action).squeeze(-1))
            scores.append(raw)
            codes.append(action.squeeze(-1))
            ids = self.code_ids[action]
            mask = torch.cat((mask, torch.ones_like(ids)), -1)
        return torch.stack(codes, dim=1), torch.stack(selected_logp, dim=1), torch.stack(scores, dim=1)

    def predict(self, rows, batch_size=6):
        outputs = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start+batch_size]
            prepared = [self.encode(r) for r in batch]
            actions, _, logits = self.generate_codes([p for p, _ in prepared],
                                                     [self.codec.widths(r) for r in batch])
            for row, (ids, original_len), codes, scores in zip(batch, prepared, actions.tolist(), logits.tolist()):
                evidence = ["none"] + [str(i) for i in range(len(row["messages"]))]
                kd = {}
                for role_no, role in enumerate(ROLES):
                    kd[role] = {}
                    for i, (field, values) in enumerate((("decision", ["safe", "unsafe"]),
                                                         ("category", self.codec.categories),
                                                         ("evidence_turn", evidence))):
                        kd[role][field] = {"values": values, "logits": scores[3*role_no+i][:len(values)]}
                outputs.append({"id": row["id"], "split": row.get("split"),
                                "prediction": self.codec.decode(row, codes), "format_valid": codes[-1] == 0,
                                "token_codes": codes, "input_tokens": len(ids),
                                "original_input_tokens": original_len, "kd_teacher": kd})
        return outputs
