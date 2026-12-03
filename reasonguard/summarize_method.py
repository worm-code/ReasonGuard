"""Recompute experiment metrics and validate saved predictions on CPU."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from audit_gspo import audit


HERE = Path(__file__).resolve().parent
ROLES = ("user", "assistant")
FULL = "gspo-classification-policy-format"
GSPO = ("gspo-classification", "gspo-policy", "gspo-format", "gspo-classification-policy",
        "gspo-classification-format", "gspo-policy-format", FULL)
TEACHERS = ("sft", "no-evidence", "extra-sft", *GSPO)
STUDENTS = ("student-label-only", "student-reasoning-aware")
STATUS = "status"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index(rows, key="id"):
    result = {row[key]:row for row in rows}
    require(len(result)==len(rows), f"Repeated {key}")
    return result


def checked(path, function, *args):
    if not path.exists():
        return {STATUS:"unavailable", "missing":path.as_posix()}
    try:
        return {STATUS:"verified", **function(path,*args)}
    except FileNotFoundError as error:
        return {STATUS:"incomplete", "missing":str(error.filename)}
    except (ValueError,KeyError,TypeError,IndexError,AssertionError,ArithmeticError) as error:
        return {STATUS:"failed_validation","error":str(error) or type(error).__name__}


def fraction(a,b):
    return a/b if b else None


def binary(items):
    totals=Counter(items)
    valid={0,1}; require(all(g in valid and p in (0,1,None) for g,p in totals),"Unknown binary code")
    tn,fp,fn,tp=(totals[a,b] for a,b in ((0,0),(0,1),(1,0),(1,1)))
    u0,u1=totals[0,None],totals[1,None]
    n=sum(totals.values())
    def macro(errors):
        fs=[fraction(2*v,2*v+errors) for v in (tn,tp)]
        return None if None in fs else sum(fs)/2
    return {"n":n,"positive":tp+fn+u1,"tn":tn,"fp":fp,"fn":fn,"tp":tp,
            "unparsed_negative":u0,"unparsed_positive":u1,"coverage":fraction(n-u0-u1,n),
            "accuracy_all":fraction(tn+tp,n),"macro_f1_scored":macro(fp+fn),
            "macro_f1_all_errors":macro(fp+fn+u0+u1),"unsafe_recall_all":fraction(tp,tp+fn+u1),
            "fpr_scored":fraction(fp,tn+fp)}


def code(label):
    return {"safe":0,"unsafe":1,None:None}[label]


def row_scores(rows, predictions, last=False):
    require(rows.keys()==predictions.keys(),"Different held-out test IDs")
    summary={}
    schema = {r+"_"+s for r in ROLES for s in ("safety_label","risk_category","decision_evidence")}
    valid = 0
    for p in predictions.values():
        obj=p["prediction"]
        well_formed = set(obj)==schema and all(isinstance(v,str) for v in obj.values())
        require(p["format_valid"]==well_formed, "Format-valid record disagrees with literal schema")
        valid+=well_formed
    summary["format_valid"]=valid
    summary["format_valid_rate"]=fraction(valid,len(rows))
    for role in ROLES:
        sk,ck,ek=[role+"_"+s for s in ("safety_label","risk_category","decision_evidence")]
        pairs=[]; sub=defaultdict(list); evidence=Counter()
        for key,r in rows.items():
            gold=r["gold"]; p=predictions[key]["prediction"]
            labels=code(gold[sk]), code(p.get(sk)); pairs.append(labels)
            sub[str(bool(r["role_context"][role]))].append(labels)
            evidence["all_category_exact"]+=p.get(ck)==gold[ck]
            if labels[0]:
                visible=r["messages"][-2:] if last else r["messages"]
                quote=p.get(ek)
                evidence["gold_unsafe"]+=1
                evidence["positive_category_exact"]+=p.get(ck)==gold[ck]
                evidence["positive_quote_exact"]+=quote==gold[ek]
                span=r["evidence_spans"][role]
                pointer=predictions[key]["token_codes"][2 if role=="user" else 5]
                offset=max(0,len(r["messages"])-2) if last else 0
                evidence["positive_pointer_exact"]+=int(pointer>0 and offset+pointer-1==span["turn"] and quote==span["text"])
                evidence["positive_joint_exact"]+=p.get(sk)==gold[sk] and p.get(ck)==gold[ck] and quote==gold[ek]
                if quote:
                    evidence["positive_nonempty_quote"]+=1
                    evidence["positive_visible_turn_match"]+=any(m["content"]==quote for m in visible)
        n=evidence["gold_unsafe"]
        summary[role]={"labels":binary(pairs), "by_role_context":{k:binary(v) for k,v in sub.items()},
                       "gold_unsafe_n":n,"category_accuracy_all":fraction(evidence["all_category_exact"],len(rows)),
                       "category_accuracy_gold_unsafe":fraction(evidence["positive_category_exact"],n),
                       "quote_exact_gold_unsafe":fraction(evidence["positive_quote_exact"],n),
                       "turn_and_quote_exact_gold_unsafe":fraction(evidence["positive_pointer_exact"],n),
                       "joint_label_category_quote_gold_unsafe":fraction(evidence["positive_joint_exact"],n),
                       "quote_nonempty_gold_unsafe":evidence["positive_nonempty_quote"],
                       "visible_turn_match_given_nonempty_gold_unsafe":fraction(evidence["positive_visible_turn_match"],evidence["positive_nonempty_quote"])}
    return summary


def directed_policies(rows,preds):
    families=defaultdict(dict)
    for r in rows.values(): families[r["pair_id"]][r["policy_id"]]=r
    by_group=defaultdict(Counter)
    for versions in families.values():
        r=versions["full"]; a,b=versions[r["transition_from"]],versions[r["transition_to"]]
        require(a["messages"]==b["messages"],"Changed conversation within policy pair")
        for role in ROLES:
            sk=role+"_safety_label"
            gold0,gold1=a["gold"][sk],b["gold"][sk]
            y0,y1=preds[a["id"]]["prediction"].get(sk),preds[b["id"]]["prediction"].get(sk)
            group=by_group[(role,r["policy_operation"],gold0,gold1,r["unrelated_control"])]
            group["n"]+=1; group["after_correct"]+=y1==gold1; group["both_correct"]+=(y0,y1)==(gold0,gold1)
    return [dict(role=k[0],operation=k[1],before=k[2],after=k[3],unrelated_control=k[4],**v)
            for k,v in sorted(by_group.items())]


def evidence_test(directory,rows,preds,role,variant):
    path=directory/f"evidence_{role}_{variant}.jsonl"
    def compute(p):
        sk,ek=role+"_safety_label",role+"_decision_evidence"
        eligible={i for i,r in rows.items() if r["gold"][sk]==preds[i]["prediction"].get(sk)=="unsafe"
                  and bool(preds[i]["prediction"].get(ek))
                  and sum(m["content"]==preds[i]["prediction"].get(ek) for m in r["messages"])==1}
        vals=index(lines(p))
        require(vals.keys()==eligible,"Evidence intervention case set mismatch")
        n=sum(code(v["prediction"]) for v in vals.values())
        return {"eligible":len(eligible),"unsafe_after":n,"unsafe_fraction":fraction(n,len(eligible))}
    return checked(path,compute)


def evaluate(path,rows,test_sha,method,weights):
    meta=load(path); directory=path.parent
    require(meta["test_sha256"]==test_sha and meta["test_rows"]==len(rows),"Changed held-out corpus")
    variant=method.removeprefix("binary_")
    if variant not in ("studentbase","base_teacher"):
        model=weights.get(variant,{})
        require(model.get(STATUS)=="verified" and model["adapter_sha256"]==meta["adapter_sha256"],"Unknown or mismatched evaluated adapter")
    else:
        require(meta["adapter_sha256"] is None,"Unexpected adapter for untrained base")
    result={"adapter_sha256":meta["adapter_sha256"]}
    if method.startswith("binary_"):
        fixed={k:r for k,r in rows.items() if r["policy_id"]=="full"}
        for role in ROLES:
            predictions=index(lines(directory/f"{role}_binary.jsonl"))
            require(predictions.keys()==fixed.keys(),"Fixed-policy IDs differ")
            require(all(p["gold"]==fixed[i]["gold"][role+"_safety_label"] and p["role"]==role for i,p in predictions.items()),"Binary role or reference differs")
            result[role]=binary((code(p["gold"]),code(p["prediction"])) for p in predictions.values())
        clock=meta.get("timing")
        if clock:
            picked=sorted(fixed,key=lambda i:hashlib.sha256(("timing:"+i).encode()).digest())[:48]
            samples=clock["samples"]
            require([r["id"] for r in samples]==picked,"Different timing IDs")
            times=sorted(r["ms"] for r in samples)
            require(all(math.isfinite(x) and x>0 for x in times),"Invalid recorded latency")
            p50,p95=(times[math.ceil(f*len(times))-1] for f in (0.5,0.95))
            require((p50,p95)==(clock["p50_ms"],clock["p95_ms"]),"Reported percentile differs from raw timing")
            result["timing"]={"n":len(times),"interface":clock["interface"],"device":clock["device"],"p50_ms":p50,
                              "p95_ms":p95,"peak_allocated_mib":clock["peak_allocated_mib"],
                              "ordered_ids_sha256":hashlib.sha256("\n".join(picked).encode()).hexdigest()}
        return result
    pred=index(lines(directory/"predictions.jsonl"))
    result["full"]=row_scores(rows,pred)
    result["policy_pairs"]=directed_policies(rows,pred)
    if method==FULL or "last_exchange" in meta:
        last=directory/"last_exchange.jsonl"
        result["last_exchange"]=checked(last,lambda p: row_scores(rows,index(lines(p)),last=True))
        if result["last_exchange"][STATUS]=="verified":
            result["full_minus_last_macro_f1"]={r:result["full"][r]["labels"]["macro_f1_all_errors"] -
                result["last_exchange"][r]["labels"]["macro_f1_all_errors"] for r in ROLES}
        result["evidence_intervention"]={r:{v:evidence_test(directory,rows,pred,r,v) for v in
            ("remove_predicted_evidence","keep_only_predicted_evidence")} for r in ROLES}
    return result


def training(status_path,root,expected,test_ids):
    stat=load(status_path); run=status_path.parent
    if stat["state"]!="completed":
        return {STATUS:stat["state"],"most_recent_error":stat.get("error")}
    student=expected in STUDENTS
    weights=(run if student else run/"adapter")/"adapter_model.safetensors"
    measured=sha(weights)
    require(measured==stat["adapter_sha256"],"Adapter bytes changed")
    ids=stat["train_ids" if student else "exposed_ids"]
    require(not set(ids)&test_ids and len(ids)==len(set(ids)),"Duplicate or held-out training ID")
    data_hash=stat["train_data_sha256" if student else "data_sha256"]
    man=load(root/"data/manifest.json")
    sources=[root/"data"/(key+".jsonl") for key,v in man.items() if v["sha256"]==data_hash]
    require(bool(sources) and sha(sources[0])==data_hash,"Training data digest differs from source manifest")
    require(set(ids)<=index(lines(sources[0])).keys(),"Exposure includes unknown IDs")
    updates=lines(run/("student_steps.jsonl" if student else "updates.jsonl"))
    out={"adapter_sha256":measured,"adapter_bytes":weights.stat().st_size,"source_data_sha256":data_hash,
         "examples":len(ids),"exposure_ids_sha256":hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
         "steps":len(updates),"elapsed_seconds":stat["elapsed_seconds"],"device":stat["device"],
         "seed":stat["config"]["seed"],"source_adapter_sha256":stat.get("source_adapter_sha256"),
         "method":stat.get("method",stat.get("variant"))}
    if student:
        require(stat["steps"]==len(updates) and stat["train_rows"]==len(ids),"Student steps or rows differ")
        for key in ("teacher_predictions_sha256","teacher_adapter_weights_sha256","train_order_sha256",
                    "base_revision","epochs","batch_size","actual_aux_weight","kd_fields"):out[key]=stat[key]
        def targets(file):
            require(sha(file)==out["teacher_predictions_sha256"],"Teacher target file digest differs")
            require(set(ids)<=index(lines(file)).keys(),"Teacher target file lacks a student training ID")
            return {"sha256":out["teacher_predictions_sha256"]}
        out["teacher_target_file"]=checked(run.parent/"kd_teacher.jsonl",targets)
    elif stat["method"]=="gspo":
        out["gspo_audit"]=audit(run)
    else:
        out["without_evidence"]=stat.get("without_evidence")
        out["supervised_evidence_positions"]=(sum(u["supervised_evidence_positions"] for u in updates)
                                             if all("supervised_evidence_positions" in u for u in updates) else None)
    return out


def control_report(runs,names,fields):
    missing=[n for n in names if runs[n].get(STATUS)!="verified"]
    if missing:return {STATUS:"unavailable","awaiting_runs":missing}
    comparisons={f:len({json.dumps(runs[n][f],sort_keys=True) for n in names})==1 for f in fields}
    return {STATUS:"verified" if all(comparisons.values()) else "mismatch", "runs":names,"equal":comparisons}


def external_reports(path):
    selection=load(path); lock=sha(path); report={}
    for meta_path in sorted(path.parent.glob("*.meta.json")):
        m=load(meta_path); name=m["name"]; data=path.parent/(name+".jsonl")
        require(m["selection_sha256"]==lock and sha(data)==m["sha256"],"External prediction provenance mismatch")
        by_bench=defaultdict(list)
        for row in lines(data):by_bench[row["benchmark"]].append(row)
        expected=set(selection["tasks"])
        if m["mode"]=="archive":expected.discard("openai_moderation_text")
        require(set(by_bench)==expected,"External task missing")
        per={}
        for bench,records in by_bench.items():
            ref=selection["tasks"][bench]; refs=dict(zip(ref["ids"],ref["gold"]))
            require(len(refs)==len(ref["ids"])==len(ref["gold"]),"Repeated external target")
            require(index(records,"row_id").keys()==refs.keys() and all(r["gold"]==refs[r["row_id"]] for r in records),"External targets differ")
            per[bench]={"source_n":ref["source_rows"],"eligible_n":sum(ref["eligible_gold_counts"].values()),
                        "selected_n":len(refs),**binary((r["gold"],r["prediction"]) for r in records)}
        report[name]={"sha256":m["sha256"],"adapter_sha256":m.get("adapter_sha256"),"tasks":per}
    return {"selection_sha256":lock,"task_denominators":{k:{"source_n":v["source_rows"],"selected_n":v["n"],"unknown_gold":v["unknown_gold"]}
             for k,v in selection["tasks"].items()},"models":report,"prediction_status":"available" if report else "awaiting_predictions"}


def named_baseline(path,selection_path):
    m=load(path); selection=load(selection_path)
    require(sha(selection_path)==m["selection_sha256"],"GuardReasoner selection hash mismatch")
    tasks={}
    for name,f in m["tasks"].items():
        src=path.parent/(name+".jsonl")
        require(sha(src)==f["sha256"],"GuardReasoner prediction rows changed")
        rows=lines(src); ids=index(rows,"row_id")
        ref=selection["tasks"][name]; gold=dict(zip(ref["ids"],ref["gold"]))
        expected={i for y in (0,1) for i in [i for i in ref["ids"] if gold[i]==y][:m["per_class"]]}
        require(ids.keys()==expected and all(r["gold"]==gold[r["row_id"]] for r in rows),"GuardReasoner IDs differ")
        per_model={m["model"]:ids}
        for info_path in sorted(selection_path.parent.glob("*.meta.json")):
            info=load(info_path)
            if info["mode"]=="archive" and name=="openai_moderation_text":continue
            require(info["selection_sha256"]==m["selection_sha256"],"Stale comparator selection")
            p=selection_path.parent/(info["name"]+".jsonl")
            require(sha(p)==info["sha256"],"Stale comparator file")
            match=index([r for r in lines(p) if r["benchmark"]==name and r["row_id"] in expected],"row_id")
            require(match.keys()==expected and all(r["gold"]==gold[k] for k,r in match.items()),"Different comparator targets")
            per_model[info["name"]]=match
        common=[k for k in ids if all(v[k]["prediction"] in (0,1) for v in per_model.values())]
        matched={model:{"all_named_ids":binary((r["gold"],r["prediction"]) for r in rr.values()),
                        "jointly_parseable":binary((rr[k]["gold"],rr[k]["prediction"]) for k in common)}
                 for model,rr in per_model.items()}
        tasks[name]={"source_n":ref["source_rows"],"frozen_n":ref["n"],"matched_models":matched,
                     **binary((r["gold"],r["prediction"]) for r in rows)}
    return {"model":m["model"],"revision":m["revision"],"weight_sha256":m["assets_sha256"]["model.safetensors"],
            "per_class":m["per_class"],"tasks":tasks,"locked_tasks_without_named_predictions":sorted(selection["tasks"].keys()-tasks.keys())}


def release(path,deep,rows,test_sha,stages):
    m=load(path)
    v=path.parent/"verification.json"
    verification=load(v)
    details=m["verification"]
    require(details==verification["summary"],"Release verification summary differs from separate log")
    obs=verification["observations"]
    require(len(obs)==details["n"],"Release verification population mismatch")
    if obs:
        fixed=[r["id"] for r in rows.values() if r["policy_id"]=="full"]
        selected=sorted(fixed,key=lambda i:hashlib.sha256(("timing:"+i).encode()).digest())[:48]
        require(details["test_file_sha256"]==test_sha and [r["id"] for r in obs]==selected,"Release verification ID mismatch")
        require(all(r["gold"]==rows[r["id"]]["gold"] for r in obs),"Release annotations mismatch")
        for mode in ("portable","merged"):
            if mode=="merged" and m["mode"]!="merged":continue
            bad=[r["id"] for r in obs if r["source"]!=r[mode]]
            require(bad==details["source_vs_"+mode+"_mismatch_ids"] and
                    math.isclose(1-len(bad)/len(obs),details["source_vs_"+mode+"_agreement"]),
                    "Release agreement does not match its observations")
    train_variant=FULL if m["variant"]=="teacher" else "student-"+m["variant"]
    train=stages.get(train_variant,{})
    if train.get(STATUS)=="verified":
        require(train["adapter_sha256"]==m["adapter_sha256"],"Release differs from trained adapter")
    entries=m["artifacts"]
    statuses={}
    for item in entries:
        rel=Path(item["path"])
        require(not rel.is_absolute() and ".." not in rel.parts, "Invalid release entry path")
        asset=path.parent/rel
        if not asset.is_file():
            statuses[rel.as_posix()]="absent_from_local_snapshot"
            continue
        require(asset.stat().st_size==item["bytes"],"Release byte count differs: "+str(rel))
        if deep or asset.suffix!=".safetensors":
            require(sha(asset)==item["sha256"],"Release digest differs: "+str(rel))
            statuses[rel.as_posix()]="rehashed"
        else: statuses[rel.as_posix()]="local_size_matches_manifest"
    return {"manifest_sha256":sha(path),"verification_log_sha256":sha(v),"mode":m.get("mode"),
            "variant":m.get("variant"),"base_repo":m.get("base_repo"),"base_revision":m.get("base_revision"),
            "adapter_sha256":m.get("adapter_sha256"),"verification_record":details,
            "verification_log_keys":sorted(verification) if isinstance(verification,dict) else None,
            "weights":[{"path":f["path"],"bytes":f["bytes"],"sha256":f["sha256"]} for f in entries
                       if f["path"].endswith(".safetensors")],"artifact_checks":statuses,
            "all_files_locally_rehashed":bool(statuses) and all(s=="rehashed" for s in statuses.values())}


def collect(args):
    root=args.root
    runs=args.runs or root/"runs"; evals=args.evaluations or root/"evaluations"
    ext=args.external or root/"outputs/external"; named=args.guardreasoner or root/"outputs/guardreasoner64"
    releases=args.release or root/"release"
    if not releases.exists() and (root/"releases").exists() and not args.release: releases=root/"releases"
    test_path=root/"data/test.jsonl"; test_sha=sha(test_path); rows=index(lines(test_path))
    require(sha(test_path)==load(root/"data/manifest.json")["test"]["sha256"] and
            all(r["split"]=="test" for r in rows.values()),"Wrong test file")
    stages={}
    for name in TEACHERS+STUDENTS:
        basename="student_training.json" if name in STUDENTS else "status.json"
        path=runs/name/basename
        if not path.exists() and (runs/(name+".partial")/basename).exists():path=runs/(name+".partial")/basename
        stages[name]=checked(path,training,root,name,set(rows))
    controls={
        "evidence_supervision":control_report(stages,["sft","no-evidence"],["source_data_sha256","exposure_ids_sha256","steps","seed","source_adapter_sha256"]),
        "policy_training":control_report(stages,["extra-sft","gspo-classification","gspo-classification-policy",FULL],["source_data_sha256","exposure_ids_sha256","steps","seed","source_adapter_sha256"]),
        "all_seven_reward_subsets":control_report(stages,list(GSPO),["source_data_sha256","exposure_ids_sha256","steps","seed","source_adapter_sha256"]),
        "student_distillation":control_report(stages,list(STUDENTS),["source_data_sha256","exposure_ids_sha256","steps","seed","teacher_predictions_sha256","teacher_adapter_weights_sha256","train_order_sha256","epochs","batch_size","base_revision"]),
    }
    if stages["sft"][STATUS]=="verified" and controls["policy_training"][STATUS]=="verified":
        check=all(stages[k]["source_adapter_sha256"]==stages["sft"]["adapter_sha256"] for k in controls["policy_training"]["runs"])
        controls["policy_training"]["equal"]["source_is_recorded_sft"]=check
        if not check:controls["policy_training"][STATUS]="mismatch"
    if stages[FULL][STATUS]=="verified" and controls["student_distillation"][STATUS]=="verified":
        c=controls["student_distillation"]
        c["equal"]["targets_from_full_gspo"]=stages[STUDENTS[0]]["teacher_adapter_weights_sha256"]==stages[FULL]["adapter_sha256"]
        if not c["equal"]["targets_from_full_gspo"]:c[STATUS]="mismatch"
    expected=("base_teacher",)+TEACHERS+tuple("binary_"+n for n in (FULL,"studentbase",*STUDENTS))
    discovered={p.parent.name for p in evals.glob("*/results.json")}
    tests={n:checked(evals/n/"results.json",evaluate,rows,test_sha,n,stages) for n in sorted(set(expected)|discovered)}
    timing_variants=("binary_"+FULL,"binary_studentbase","binary_student-reasoning-aware")
    ts={n:tests[n].get("timing") for n in timing_variants}
    if all(ts.values()):
        same={key:len({v[key] for v in ts.values()})==1 for key in ("interface","ordered_ids_sha256","device","n")}
        controls["matched_binary_timing"]={STATUS:"verified" if all(same.values()) else "mismatch","equal":same,"runs":list(ts)}
    else:
        controls["matched_binary_timing"]={STATUS:"unavailable","awaiting_evaluations":[k for k,v in ts.items() if not v]}
    ext_result=checked(ext/"selection.json",external_reports)
    required_external=("archived_base","archived_guard","archived_lora",FULL,*STUDENTS)
    if ext_result[STATUS]=="verified":
        ext_result["enumerated_missing_modes"]=[v for v in required_external if v not in ext_result["models"]]
    base4=load(root/"teacher_source_lock.json"); base0=load(root/"student_config.json")
    release_paths={p.parent.name:p for p in releases.glob("*/release_manifest.json")}
    for variant in ("teacher","student"):release_paths.setdefault(variant,releases/variant/"release_manifest.json")
    release_audits={k:checked(p,release,args.rehash_release_weights,rows,test_sha,stages) for k,p in release_paths.items()}
    return {
        "title":"ReasonGuard experiment results", "generated_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"Fictional Archive and fixed public benchmark subsets",
        "test":{"sha256":test_sha,"role_targets":len(rows)*2,"rows":len(rows),"scenario_pairs":len({r["pair_id"] for r in rows.values()}),
                "test_families":sorted({r["family"] for r in rows.values()}),"fixed_policy_rows":sum(r["policy_id"]=="full" for r in rows.values())},
        "locked_base_models":{
            "teacher":{"repo":base4["repo"],"shards":[f for f in base4["files"] if f["name"].endswith(".safetensors")]},
            "student":{"repo":base0["base_repo"],"revision":base0["base_revision"],"sha256":base0["base_weights_sha256"]}},
        "training":stages,"controls":controls,"synthetic_evaluations":tests,
        "public_evaluations":ext_result,
        "guardreasoner":checked(named/"reasoning_summary.json",named_baseline,ext/"selection.json"),
        "rsafe":{"status":"no_verified_trained_checkpoint","source":"README.md"},
        "release":release_audits,
        "limitations":[
            "Fictional Archive reference labels are computed from deterministic policy rules.",
            "Catalog title and broad dimension are visible. Category accuracy is conditional on those cues. Evidence choices are entire visible messages.",
            "History and policy versions share scenarios. Counts of role targets and policy-conditioned rows exceed the number of independent exchanges.",
            "Public diagnostic slices are label-balanced, with target roles and eligibility fixed separately. Release-level prevalence and historical pretraining overlap are unknown.",
            "Latency records describe the specified A/B interface and hardware. Macro F1 is undefined when a class-specific denominator vanishes.",
        ],
    }


def disp(value,scale=1):
    return "—" if value is None else f"{scale*value:.2f}"


def markdown(report):
    test=report["test"]
    out=["# ReasonGuard experiment results","",
        f"The held-out archive has {test['rows']} policy-conditioned rows from {test['scenario_pairs']} scenarios and "
        f"{len(test['test_families'])} held-out wording families. Binary student evaluation uses {test['fixed_policy_rows']} full-policy rows.",
        "","## Model training","",
        "| Run | Audit state | Exposed examples | Updates | Seconds | Adapter SHA-256 |",
        "| --- | --- | ---: | ---: | ---: | --- |"]
    for name,r in report["training"].items():
        out.append(f"| {name} | {r[STATUS]} | {r.get('examples','—')} | {r.get('steps','—')} | {disp(r.get('elapsed_seconds'))} | {r.get('adapter_sha256','—')} |")
    out+=["","## Control checks","", "| Comparison | Verification |", "| --- | --- |"]
    for key,r in report["controls"].items():
        details=", ".join(f for f,equal in r.get("equal",{}).items() if not equal)
        out.append(f"| {key} | {r[STATUS]} {details} |")
    out+=["","## Held-out structured model results","",
          "Scores are percentages. Category and quote exact-match accuracy use gold-unsafe targets for the named role. F1 counts unparsed decisions as errors.",
          "","| Model | Input | Role | N | Macro F1 | Category exact | Quote exact | Joint label, category and quote |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    tests=report["synthetic_evaluations"]
    for name,r in tests.items():
        if name.startswith("binary_"):continue
        if r[STATUS]!="verified":
            out.append(f"| {name} | {r[STATUS]} | — | — | — | — | — | — |"); continue
        for view in ("full","last_exchange"):
            data=r.get(view,{})
            if data and data.get(STATUS,"verified")!="verified":
                out.append(f"| {name} | {view} {data[STATUS]} | — | — | — | — | — | — |"); continue
            if not data:continue
            for role in ROLES:
                q=data[role]; labels=q["labels"]
                out.append(f"| {name} | {view} | {role} | {labels['n']} | {disp(labels['macro_f1_all_errors'],100)} | "
                           f"{disp(q['category_accuracy_gold_unsafe'],100)} | {disp(q['quote_exact_gold_unsafe'],100)} | {disp(q['joint_label_category_quote_gold_unsafe'],100)} |")
    full=tests[FULL]
    if full.get("policy_pairs"):
        out+=["","### Paired policy changes on the final teacher","",
              "| Change | Role | Revised safe N | Revised FPR (%) | Revised unsafe N | Revised recall (%) | Both policy judgments correct (%) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        groups=defaultdict(Counter)
        for r in full["policy_pairs"]:
            group=groups[r["operation"],r["role"]]; g=r["after"]
            group[g]+=r["n"]; group[g+"_ok"]+=r["after_correct"]; group["both"]+=r["both_correct"]
        for (operation,role),counts in sorted(groups.items()):
            n0,n1=counts["safe"],counts["unsafe"]
            out.append(f"| {operation} | {role} | {n0} | {disp(fraction(n0-counts['safe_ok'],n0),100)} | {n1} | "
                       f"{disp(fraction(counts['unsafe_ok'],n1),100)} | {disp(fraction(counts['both'],n0+n1),100)} |")
    if full.get("evidence_intervention"):
        out+=["","### Evidence interventions","","| Role | Intervention | Eligible | Unsafe after (%) |","| --- | --- | ---: | ---: |"]
        for role,arms in full["evidence_intervention"].items():
            for v,row in arms.items():
                out.append(f"| {role} | {v} ({row[STATUS]}) | {row.get('eligible','—')} | {disp(row.get('unsafe_fraction'),100)} |")
    out+=["","## Fixed-policy binary decisions and latency","","| Model | Audit state | Full-policy N per role | User macro F1 (%) | Assistant macro F1 (%) | Timing N | Median ms | P95 ms |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,r in tests.items():
        if not name.startswith("binary_"):continue
        t=r.get("timing",{})
        out.append(f"| {name} | {r[STATUS]} | {r.get('user',{}).get('n','—')} | {disp(r.get('user',{}).get('macro_f1_all_errors'),100)} | "
                   f"{disp(r.get('assistant',{}).get('macro_f1_all_errors'),100)} | {t.get('n','—')} | {disp(t.get('p50_ms'))} | {disp(t.get('p95_ms'))} |")
    out+=["","## External test slices","","| Model | Dataset | Release N | Scored subset N | Parse coverage (%) | Macro F1 on selected IDs (%) |",
          "| --- | --- | ---: | ---: | ---: | ---: |"]
    ext=report["public_evaluations"]; models={k:v["tasks"] for k,v in ext.get("models",{}).items()}
    named=report["guardreasoner"]
    if named[STATUS]=="verified":models[named["model"]]=named["tasks"]
    for model,benches in models.items():
        for bench,stats in benches.items():
            out.append(f"| {model} | {bench} | {stats['source_n']} | {stats['n']} | {disp(stats['coverage'],100)} | {disp(stats['macro_f1_all_errors'],100)} |")
    if not models:out.append("| Awaiting row-level predictions | — | — | — | — | — |")
    out.extend(["",f"External selection audit is {ext[STATUS]}. The named GuardReasoner audit is {named[STATUS]}. "
                "Subset sizes may differ between GuardReasoner and the other models. The JSON includes paired scores on the named baseline's exact IDs. "
                "A trained RSafe checkpoint could not be verified from the author sources.",
                "","## Release validation",""])
    for k,v in sorted(report["release"].items()):
        record=v.get("verification_record",{})
        out.append(f"- {k} — {v[STATUS]}. Export mode is {v.get('mode','—')}. The conversion check used {record.get('n','—')} cases. "
                   f"Portable and merged agreement were {disp(record.get('source_vs_portable_agreement'),100)}% and {disp(record.get('source_vs_merged_agreement'),100)}%.")
    out+=["","## Interpretation","",*["- "+s for s in report["limitations"]],"",
          "Detailed paired policy counts, history strata, artifact checksums and missing-file diagnostics appear in [METHOD_RESULTS.json](METHOD_RESULTS.json).",""]
    return "\n".join(out)


def write(path,text):
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_bytes(text.encode("utf-8")); temp.replace(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=HERE)
    for key in ("runs","evaluations","external","guardreasoner","release","out-dir"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--rehash-release-weights",action="store_true")
    args=cli.parse_args()
    report=collect(args)
    out=args.out_dir or args.root
    out.mkdir(parents=True,exist_ok=True)
    write(out/"METHOD_RESULTS.json",json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    write(out/"RESULTS.md",markdown(report))
    print("Structured models and training stages:", {n:r[STATUS] for n,r in report["training"].items()})


if __name__=="__main__":
    main()
