"""Paired, cluster-bootstrap intervals from archived held-out predictions (CPU)."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
FULL = "gspo-classification-policy-format"
REASON = "student-reasoning-aware"
LABEL = "student-label-only"
INITIAL = "studentbase"
TEACHER_PAIRS = [(FULL, "sft"), (FULL, "extra-sft"), ("extra-sft", "sft"),
                 ("sft", "no-evidence"), (FULL, "no-evidence"),
                 (FULL, "gspo-policy-format"), (FULL, "gspo-classification-format"),
                 (FULL, "gspo-classification-policy")]
STUDENT_PAIRS = [(REASON, LABEL), (REASON, INITIAL), (LABEL, INITIAL)]
PUBLIC_PAIRS = [(FULL, REASON), (FULL, LABEL), (REASON, LABEL)]
ARCHIVES = ("archived_guard", "archived_base", "archived_lora")
PUBLIC = {"toxicchat0124":("toxicchat_test.csv", "toxicity"),
          "xstest":("xstest_prompts.csv", "prompt_harm"),
          "beavertails_30k":("beavertails_30k_test.jsonl.gz", "response_harm"),
          "openai_moderation_text":("openai_moderation_1680.jsonl.gz", "document_harm")}
METRICS = ("macro_f1", "gold_unsafe_quote_exact", "gold_unsafe_turn_and_quote_exact")
LABELS = {"safe":0, "unsafe":1}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def index(rows, key):
    result = {row[key]:row for row in rows}
    check(len(result) == len(rows), f"Repeated {key}")
    return result


def numeric(x):
    return float(x) if np.isfinite(x) else None


def values(counts, evidence):
    # Recompute nonlinear metrics from pooled counts within each bootstrap sample.
    tn, fp, fn, tp, quote, pointer = counts.transpose(2, 0, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        macro = (tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn))
        result = [macro]
        if evidence:
            result.extend((quote/(tp+fn), pointer/(tp+fn)))
    return np.stack(result, axis=-1)


def analyze(ids, groups, gold, columns, contrasts, cfg, section, evidence=False, stratified=False):
    """Column values are aligned per-ID triples (binary decision, quote hit, pointer hit)."""
    names = sorted(columns)
    group_names = sorted({groups[k] for k in ids})
    group_index = {v:i for i,v in enumerate(group_names)}
    counts = np.zeros((len(group_names), len(names), 6), dtype=np.int64)
    labels_by_group = defaultdict(set)
    for k in ids:
        g = group_index[groups[k]]
        y = gold[k]
        labels_by_group[g].add(y)
        for i, name in enumerate(names):
            pred, quote, pointer = columns[name][k]
            counts[g,i,2*y+pred] += 1
            if y:
                counts[g,i,4:] += (quote, pointer)
    strata = defaultdict(list)
    for g in range(len(group_names)):
        sig = "".join(map(str, sorted(labels_by_group[g]))) if stratified else "all"
        strata[sig].append(g)
    seed = int(sha(f"{cfg.seed}/{section}".encode())[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    metrics = METRICS if evidence else METRICS[:1]
    point = values(counts.sum(axis=0, keepdims=True), evidence)[0]
    draws = np.full((cfg.reps, len(names), len(metrics)), np.nan)
    if len(group_names) >= 2 and names:
        for lo in range(0, cfg.reps, 128):
            batch = min(128, cfg.reps-lo)
            weights = np.zeros((batch, len(group_names)), dtype=np.int64)
            for members in strata.values():
                n = len(members)
                # Draw n whole clusters with replacement within this stratum.
                weights[:,members] = rng.multinomial(n, np.full(n, 1/n), size=batch)
            totals = (weights @ counts.reshape(len(group_names), -1)).reshape(batch,len(names),6)
            draws[lo:lo+batch] = values(totals, evidence)
    comparisons = []
    for first, second in contrasts:
        if first not in columns or second not in columns:
            comparisons.append({"first":first, "second":second, "status":"missing_predictions"})
            continue
        i, j = names.index(first), names.index(second)
        out = {}
        for m, metric in enumerate(metrics):
            deltas = draws[:,i,m] - draws[:,j,m]
            good = deltas[np.isfinite(deltas)]
            ci = np.quantile(good, [0.025,0.975], method="linear") if good.size else None
            out[metric] = {"first_value":numeric(point[i,m]), "second_value":numeric(point[j,m]),
                           "first_minus_second":numeric(point[i,m]-point[j,m]),
                           "percentile_95_ci":ci.tolist() if ci is not None else None,
                           "defined_replicates":len(good)}
        comparisons.append({"first":first, "second":second, "status":"computed", "metrics":out})
    return {"eligible_rows":len(ids), "eligible_ids_sha256":sha("\n".join(sorted(ids)).encode()),
            "gold_positive":sum(gold[k] for k in ids), "clusters":len(group_names),
            "cluster_size_histogram":dict(sorted(Counter(Counter(groups[k] for k in ids).values()).items())),
            "clusters_by_sampling_stratum":{k:len(v) for k,v in strata.items()},
            "generator_seed":seed, "contrasts":comparisons}


def synthetic(cfg, dataset, test_sha, structured):
    family = "structured" if structured else "student_binary"
    pairs = TEACHER_PAIRS if structured else STUDENT_PAIRS
    ids = sorted(i for i,r in dataset.items() if structured or r["policy_id"] == "full")
    groups = {i:dataset[i]["pair_id"] for i in ids}
    check(len(ids) == (262 if structured else 120) and len(set(groups.values())) == 120,
          f"Unexpected {family} evaluation population")
    predictions = {"user":{}, "assistant":{}}
    provenance = {}
    for name in sorted({v for pair in pairs for v in pair}):
        path = cfg.evaluations / (name if structured else "binary_"+name)
        if not (path/"results.json").exists():
            provenance[name] = {"status":"missing_evaluation"}
            continue
        meta = load(path/"results.json")
        check(meta["test_sha256"] == test_sha and meta["test_rows"] == len(dataset), f"Wrong test: {name}")
        check(bool(meta["adapter_sha256"]) == (name != INITIAL), f"Unexpected adapter status: {name}")
        provenance[name] = {"status":"available", "adapter_sha256":meta["adapter_sha256"], "files":{}}
        for role in predictions:
            file = path / ("predictions.jsonl" if structured else f"{role}_binary.jsonl")
            provenance[name]["files"][file.name] = sha(file.read_bytes())
            rows = index(lines(file), "id")
            check(set(rows) == set(ids), f"Wrong ID coverage: {name}/{role}")
            column = {}
            sk, ek = role+"_safety_label", role+"_decision_evidence"
            for i, r in rows.items():
                src = dataset[i]
                if structured:
                    check(r["split"] == "test", f"Unexpected split: {name}/{i}")
                    p = r["prediction"]
                    decision = LABELS[p[sk]]
                    quote = int(p.get(ek) == src["gold"][ek])
                    code = r["token_codes"][2 if role == "user" else 5]
                    span = src["evidence_spans"][role]
                    pointer = int(bool(span) and code > 0 and p.get(ek) == span["text"]
                                  and code-1+src.get("source_turn_offset",0) == span["turn"])
                else:
                    check(r["role"] == role and r["gold"] == src["gold"][sk], f"Wrong role/label: {name}/{i}")
                    decision, quote, pointer = LABELS[r["prediction"]], 0, 0
                column[i] = decision, quote, pointer
            predictions[role][name] = column
    results = {"inputs":provenance, "sampling_unit":"pair_id", "roles":{}}
    for role, columns in predictions.items():
        gold = {i:LABELS[dataset[i]["gold"][role+"_safety_label"]] for i in ids}
        results["roles"][role] = analyze(ids, groups, gold, columns, pairs, cfg, family, evidence=structured)
    return results


def public_clusters(cfg, bench, facts):
    filename = PUBLIC[bench][0]
    file = cfg.raw / filename
    if file.is_file():
        raw = file.read_bytes()
        check(sha(raw) == facts["sha256"], f"Wrong public source hash: {bench}")
        if filename.endswith(".csv"):
            rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
            col_id, col_text = ("conv_id","user_input") if bench=="toxicchat0124" else ("id","prompt")
            texts = [(r[col_id], r[col_text]) for r in rows]
        else:
            prefix = "30k_test" if bench == "beavertails_30k" else "openai"
            texts = [(f"{prefix}:{i:04d}", json.loads(line)["prompt"])
                     for i, line in enumerate(gzip.decompress(raw).splitlines())]
        groups = {k:sha(" ".join(unicodedata.normalize("NFKC", v).casefold().split()).encode()) for k,v in texts}
        check(len(groups) == len(texts), f"Duplicate source IDs: {bench}")
        return groups, "normalized exact source prompt/document", facts["sha256"]
    if bench in ("toxicchat0124","beavertails_30k") and cfg.cluster_map.is_file():
        raw = cfg.cluster_map.read_bytes()
        check(sha(raw) == "2ed4a23eba59b32d0099362821c9af003d8de7cdbf770fb6fb8673f4307dd947",
              "Wrong bundled cluster assignment file")
        saved = json.loads(gzip.decompress(raw))
        check(saved["source_sha256"][bench] == facts["sha256"], "Cluster map source differs")
        return saved["clusters"][bench], "normalized exact source prompt (bundled assignments)", sha(raw)
    return {k:k for k in facts["ids"]}, "row ID fallback; source prompt dependence unresolved", None


def load_public(cfg, selection_path, manifest):
    selection_sha = sha(selection_path.read_bytes())
    names = (FULL, REASON, LABEL, INITIAL, *ARCHIVES)
    models, provenance = {}, {}
    for name in names:
        meta_path = cfg.external / f"{name}.meta.json"
        file = cfg.external / f"{name}.jsonl"
        if not meta_path.is_file():
            provenance[name] = {"status":"missing_evaluation"}
            continue
        meta = load(meta_path)
        check(meta["name"] == name and meta["selection_sha256"] == selection_sha and
              sha(file.read_bytes()) == meta["sha256"], f"Stale public predictions: {name}")
        mode = ("archive" if name in ARCHIVES else ("teacher" if name == FULL else "student"))
        check(meta["mode"] == mode, f"Wrong inference interface for {name}")
        by_task = defaultdict(list)
        for row in lines(file):
            by_task[row["benchmark"]].append(row)
        expected = set(manifest["tasks"])
        if mode == "archive":
            expected.discard("openai_moderation_text")
        check(set(by_task) == expected, f"Wrong task coverage: {name}")
        models[name] = {b:index(rr,"row_id") for b,rr in by_task.items()}
        provenance[name] = {"status":"available", "prediction_sha256":meta["sha256"],
                            "adapter_sha256":meta.get("adapter_sha256"), "interface":mode}
    return models, provenance, selection_sha


def public(cfg):
    selection_path = cfg.external/"selection.json"
    if not selection_path.exists():
        return {"status":"missing_selection"}
    manifest = load(selection_path)
    check(set(manifest["tasks"]) <= PUBLIC.keys() and manifest["seed"] == 20261202 and
          manifest["max_per_class"] == 128, "Unexpected public selection design")
    models, provenance, selection_sha = load_public(cfg, selection_path, manifest)
    result = {"selection_sha256":selection_sha, "inputs":provenance, "tasks":{}}
    for bench, (_, task) in PUBLIC.items():
        if bench not in manifest["tasks"]:
            result["tasks"][bench] = {"status":"missing_selection"}
            continue
        facts = manifest["tasks"][bench]
        gold = dict(zip(facts["ids"], facts["gold"]))
        check(facts["n"] == len(facts["ids"]) == len(facts["gold"]) == len(gold) == 256 and
              Counter(gold.values()) == {0:128, 1:128} and facts["task"] == task,
              f"Wrong balanced task: {bench}")
        clusters, unit, source_sha = public_clusters(cfg, bench, facts)
        check(gold.keys() <= clusters.keys(), f"Missing prompt groups: {bench}")
        columns, eligible = {}, {}
        for name, by_task in models.items():
            if bench not in by_task:
                continue
            rr = by_task[bench]
            check(rr.keys() == gold.keys() and
                  all(r["gold"] == gold[k] and r["task"] == task and r["prediction"] in (None,0,1)
                      and type(r["length_eligible"]) is bool for k,r in rr.items()),
                  f"Wrong public IDs, labels or target: {name}/{bench}")
            eligible[name] = {k for k,r in rr.items() if r["prediction"] is not None and r["length_eligible"]}
            columns[name] = {k:(r["prediction"],0,0) for k,r in rr.items()}
        output = {"selected_n":len(gold), "selected_gold_positive":sum(gold.values()),
                  "parseable_and_full_length_by_model":{name:len(ids) for name,ids in eligible.items()},
                  "sampling_unit":unit, "cluster_assignment_source_sha256":source_sha, "panels":{}}
        plans = [("new_models", [FULL,REASON,LABEL], PUBLIC_PAIRS),
                 ("same_student_interface_with_initial", [REASON,LABEL,INITIAL], STUDENT_PAIRS)]
        if bench != "openai_moderation_text":
            plans.append(("with_archived_controls", [FULL,REASON,LABEL,*ARCHIVES],
                          [(name, ctrl) for name in (FULL, REASON, LABEL) for ctrl in ARCHIVES]))
        for title, members, pairs in plans:
            missing = sorted(set(members)-columns.keys())
            if missing:
                output["panels"][title] = {"status":"missing_evaluation","missing_models":missing}
                continue
            ids = sorted(set.intersection(*(eligible[name] for name in members)))
            data = analyze(ids, clusters, gold, {n:columns[n] for n in members}, pairs, cfg,
                           f"public/{bench}/{title}", stratified=True)
            output["panels"][title] = {"status":"computed" if ids else "empty_intersection",
                                       "common_fraction":len(ids)/len(gold), "common_ids":ids, **data}
        result["tasks"][bench] = output
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=HERE/"data/test.jsonl")
    parser.add_argument("--manifest", type=Path, default=HERE/"data/manifest.json")
    parser.add_argument("--evaluations", type=Path, default=HERE/"evaluations")
    parser.add_argument("--external", type=Path, default=HERE/"outputs/external")
    parser.add_argument("--raw", type=Path, default=HERE.parent/"data/raw")
    parser.add_argument("--cluster-map", type=Path, default=HERE.parent/"review_supplement/prompt_clusters.json.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    cfg = parser.parse_args()
    check(cfg.reps >= 2, "Need at least two replicates")
    dataset = index(lines(cfg.test), "id")
    test_sha = sha(cfg.test.read_bytes())
    reference = load(cfg.manifest)["test"]
    check(len(dataset) == reference["rows"] == 262 and test_sha == reference["sha256"]
          and all(r["split"] == "test" for r in dataset.values()), "Wrong held-out split/manifest")
    results = {"design":"paired whole-cluster percentile intervals on fixed fitted models",
               "confidence_level":0.95, "multiplicity_adjustment":None, "seed":cfg.seed,
               "replicates":cfg.reps, "numpy_version":np.__version__, "test_sha256":test_sha,
               "structured":synthetic(cfg,dataset,test_sha,True),
               "student_binary":synthetic(cfg,dataset,test_sha,False), "public":public(cfg)}
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    temp = cfg.out.with_suffix(cfg.out.suffix+".partial")
    temp.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(cfg.out)
    print(cfg.out)


if __name__ == "__main__":
    main()
