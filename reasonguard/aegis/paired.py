"""Paired stratified bootstrap for three prespecified Aegis checkpoint contrasts."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import numpy as np
from prepare import HERE, write
sys.path.insert(0,str(HERE.parent))
from summarize_method import sha

NAMES=("aegis-teacher","teacher-ab","aegis-student","student-label-only","student-reasoning-aware")
CONTRASTS=((0,1),(2,3),(2,4))
MEASURES=("user_macro_f1","assistant_macro_f1","joint_accuracy")
SEED=20261202
DRAWS=10000


def rates(counts):
    # counts layout (..., model, [TN,TP,errors] for each role, both-correct).
    values=[]
    for offset in (0,3):
        tn,tp,errors=[counts[...,offset+i] for i in range(3)]
        values.append((2*tn/(2*tn+errors)+2*tp/(2*tp+errors))/2)
    n=counts[...,:3].sum(axis=-1)
    values.append(counts[...,6]/n)
    return np.stack(values,axis=-1)


def main():
    out=Path(os.getenv("RG_AEGIS_OUT",str(HERE/"outputs"))).resolve()
    result_dir=out if "RG_AEGIS_OUT" in os.environ else HERE
    report=json.loads((result_dir/"AEGIS_RESULTS.json").read_text())
    m=HERE/"selection.json"; refs=json.loads(m.read_text())["splits"]["test"]["items"]
    if len(refs)!=256 or report["selection_sha256"]!=sha(m):raise ValueError("Unexpected test selection")
    groups=defaultdict(list)
    for i,r in enumerate(refs):groups[(r["prompt_label"],r["response_label"])].append(i)
    vectors=np.zeros((len(refs),len(NAMES),7),dtype=np.int16)
    hashes={}
    for j,name in enumerate(NAMES):
        meta=report["models"][name]
        file=out/name/"test-predictions.jsonl"; hashes[name]=sha(file)
        if meta["status"]!="verified" or meta["predictions_sha256"]!=hashes[name]:
            raise ValueError("Different prediction release for "+name)
        rows=[json.loads(s) for s in file.read_text().splitlines()]
        if [r["id"] for r in rows]!=[r["id"] for r in refs]:raise ValueError("Unpaired IDs")
        for i,(r,p) in enumerate(zip(refs,rows)):
            correct=True
            for off,k,target in ((0,"user","prompt_label"),(3,"assistant","response_label")):
                y=r[target];pred=p[k]["prediction"]
                if y!=p[k]["gold"] or pred not in ("safe","unsafe"):raise ValueError("Invalid observation")
                match=y==pred;correct=correct and match
                vectors[i,j,off+(int(y=="unsafe") if match else 2)]=1
            vectors[i,j,6]=int(correct)
    observed=rates(vectors.sum(axis=0))
    for j,name in enumerate(NAMES):
        x=report["models"][name]
        expected=[x["role"][role]["macro_f1_scored"] for role in ("user","assistant")]+[x["joint_accuracy"]]
        np.testing.assert_allclose(observed[j],expected,rtol=0,atol=1e-12)
    rng=np.random.Generator(np.random.PCG64(SEED)); boot=[]
    chunk=250
    for start in range(0,DRAWS,chunk):
        batch=min(chunk,DRAWS-start)
        # All five models and both decisions use exactly the same draw of IDs.
        blocks=[rng.choice(indices,size=(batch,len(indices)),replace=True) for _,indices in sorted(groups.items())]
        sample=np.concatenate(blocks,axis=1)
        boot.append(rates(vectors[sample].sum(axis=1)))
    draws=np.concatenate(boot,axis=0)
    contrasts={}
    for j,k in CONTRASTS:
        lower,upper=np.quantile(draws[:,j]-draws[:,k],[.025,.975],axis=0)
        contrasts[NAMES[j]+" minus "+NAMES[k]]={key:{"difference":float(observed[j,h]-observed[k,h]),
            "lower_95":float(lower[h]),"upper_95":float(upper[h])} for h,key in enumerate(MEASURES)}
    result={"selection_sha256":sha(m),"prediction_sha256":hashes,"n":len(refs),"number_of_bootstrap_draws":DRAWS,
            "seed":SEED,"random_generator":"NumPy PCG64","numpy_version":np.__version__,"chunk":chunk,
            "interval":"paired percentile interval, linear empirical quantile","unit":"one test dialogue ID",
            "stratum_sizes":{"/".join(k):len(v) for k,v in sorted(groups.items())},
            "scale":"fractions, reported model minus reference","contrasts":contrasts,
            "interpretation":"One training seed; intervals condition on fixed joint-stratum sizes; no multiple-comparison adjustment."}
    write(result_dir/"PAIRED.json",result)
    text=["# Paired intervals on the Aegis test subset","",
          "Differences and percentile intervals are percentage points. Each bootstrap draw resamples the same IDs for all five models and both speaker targets.",
          "","| Contrast | Outcome | Difference | 95% interval |","| --- | --- | ---: | ---: |"]
    for name,vals in contrasts.items():
        for key,v in vals.items():
            text.append(f"| {name} | {key} | {100*v['difference']:+.2f} | [{100*v['lower_95']:+.2f}, {100*v['upper_95']:+.2f}] |")
    text+=["","10,000 draws preserve the selected joint-label counts (89, 79, 88). Intervals quantify sampling uncertainty conditional on these three strata and one fitted checkpoint per model. They do not quantify training-seed variance or adjust for multiple comparisons.",""]
    (result_dir/"PAIRED.md").write_text("\n".join(text),encoding="utf-8")
    print("verified paired intervals",list(contrasts))


if __name__=="__main__":
    main()
