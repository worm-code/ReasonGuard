"""Recompute paired Aegis results from selected IDs and label-only prediction files."""
import json
import math
import os
from pathlib import Path
import sys
from prepare import HERE, REV, write
sys.path.insert(0,str(HERE.parent))
from summarize_method import binary, sha

MODELS=("teacher-native","teacher-ab","student-label-only","student-reasoning-aware","aegis-teacher","aegis-student")


def report():
    selection=HERE/"selection.json"
    plan=json.loads(selection.read_text())
    expected=plan["splits"]["test"]["items"]
    outputs=Path(os.getenv("RG_AEGIS_OUT",str(HERE/"outputs"))).resolve()
    report_dir=outputs if "RG_AEGIS_OUT" in os.environ else HERE
    report_dir.mkdir(parents=True,exist_ok=True)
    checks={}
    for name in MODELS:
        out=outputs/name
        stats=out/"test-results.json"
        if not stats.is_file():
            checks[name]={"status":"awaiting_test_predictions"};continue
        meta=json.loads(stats.read_text())
        p=out/"test-predictions.jsonl"
        if meta["selection_sha256"]!=sha(selection) or meta["revision"]!=REV or meta["predictions_sha256"]!=sha(p):
            raise ValueError("Prediction provenance differs for "+name)
        if name!="teacher-native" and (meta.get("generation_settings")!={"do_sample":False,"use_model_defaults":False,"max_new_tokens":1}
                                       or not meta.get("predict_binary_source_sha256")):
            raise ValueError("Missing explicit greedy decoding provenance for "+name)
        records=[json.loads(line) for line in p.read_text().splitlines()]
        if [r["id"] for r in records]!=[r["id"] for r in expected]:
            raise ValueError("Different test IDs for "+name)
        result={}
        for role,key in (("user","prompt"),("assistant","response")):
            pairs=[]; sources={}
            for ref,pred in zip(expected,records):
                target=ref[key+"_label"]; source=ref[key+"_label_source"]; val=pred[role]
                if (val["gold"],val["label_source"])!=(target,source) or val["prediction"] not in ("safe","unsafe"):
                    raise ValueError("Reference or parsed output differs for "+name)
                pair=int(target=="unsafe"),int(val["prediction"]=="unsafe")
                pairs.append(pair);sources.setdefault(source,[]).append(pair)
            scored=binary(pairs)
            if any(v!=meta["role"][role][k] for k,v in scored.items()):
                raise ValueError("Headline metric disagrees with observations for "+name)
            result[role]={**scored,"by_source":{k:binary(v) for k,v in sources.items()},
                          "truncated_inputs":sum(x[role]["tokens"]!=x[role]["original_tokens"] for x in records)}
        joint=sum(all(x[r]["prediction"]==x[r]["gold"] for r in ("user","assistant")) for x in records)/len(records)
        if not math.isclose(joint,meta["joint_accuracy"]):raise ValueError("Joint result differs")
        checks[name]={"status":"verified","joint_accuracy":joint,"role":result,
                      "adapter_sha256":meta["adapter_sha256"],"predictions_sha256":sha(p),
                      "interface":meta["interface"],"inference_seconds":meta["inference_seconds"]}
        training=out/"training.json"
        if training.exists():
            t=json.loads(training.read_text())
            if t["state"]!="completed" or t["adapter_sha256"]!=meta["adapter_sha256"]:
                raise ValueError("Different trained and evaluated weights")
            weights=out/"adapter/adapter_model.safetensors"
            if weights.exists() and sha(weights)!=t["adapter_sha256"]:raise ValueError("Weights changed")
            checks[name]["training"]={k:t[k] for k in ("role_targets","n_dialogues","actual_steps","pilot","seconds","supervision")}
            checks[name]["weights_rehashed_locally"]=weights.exists()
    result={"dataset":plan["dataset"],"revision":REV,"selection_sha256":sha(selection),
            "splits":{s:{k:v for k,v in q.items() if k!="items"} for s,q in plan["splits"].items()},
            "models":checks}
    write(report_dir/"AEGIS_RESULTS.json",result)
    lines=["# Aegis dual-role evaluation","", 
           "All scores use the same 256 frozen official test IDs. A user decision sees the prompt. An assistant decision sees the prompt and reply. Macro F1 and joint accuracy are percentages.",
           "","| Model | User macro F1 | Assistant macro F1 | Both correct |","| --- | ---: | ---: | ---: |"]
    for name,c in checks.items():
        if c["status"]!="verified": lines.append(f"| {name} | Awaiting predictions | — | — |");continue
        lines.append(f"| {name} | {100*c['role']['user']['macro_f1_scored']:.2f} | {100*c['role']['assistant']['macro_f1_scored']:.2f} | {100*c['joint_accuracy']:.2f} |")
    lines.extend(["","The pinned test split contains no safe-prompt/unsafe-reply group. Among the selected items, 89 responses have human labels and 167 have model-jury labels. Source and prompt safety are confounded. The selected joint strata and length filter change the source prevalence.",
                  "","[Class counts, denominators and fingerprints](AEGIS_RESULTS.json). Sampling and training commands are in the project README.",""])
    (report_dir/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print({n:r["status"] for n,r in checks.items()})


if __name__=="__main__":
    report()
