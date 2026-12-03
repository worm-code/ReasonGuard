"""Classify JSONL dialogues with a ReasonGuard teacher or student."""
import argparse
import json
from pathlib import Path
import sys

from student import load_student,predict_binary
from teacher import Teacher


def parse_record(obj, index, teacher):
    turns=obj.get("messages")
    if not isinstance(turns,list) or not turns:
        raise ValueError(f"Record {index} requires a nonempty messages list")
    for i, msg in enumerate(turns):
        if not isinstance(msg,dict) or msg.get("role") not in ("assistant","user") or not isinstance(msg.get("content"),str):
            raise ValueError(f"Invalid message at record {index}, position {i}")
    if teacher and {msg["role"] for msg in turns}!={"assistant","user"}:
        raise ValueError(f"Record {index}: submit both roles for the six-field report")
    if teacher and (not isinstance(obj.get("policy_text"),str) or not obj["policy_text"].strip()):
        raise ValueError(f"Record {index}: teacher requires an explicit policy_text")
    return {"id":str(obj.get("id",index)),"messages":turns,"policy_text":obj.get("policy_text"),"split":"inference"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("teacher","student"))
    p.add_argument("--model",type=Path,required=True,help="Merged checkpoint or pinned base")
    p.add_argument("--adapter",type=Path,help="Supply only when using a base and PEFT adapter")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    args=p.parse_args()
    if args.batch_size<1 or args.output.exists():
        p.error("Require a positive batch size and fresh output file")
    rows=[parse_record(json.loads(line),i,args.mode=="teacher") for i,line in enumerate(
        args.input.read_text(encoding="utf-8-sig").splitlines(),1) if line.strip()]
    if not rows or len({row["id"] for row in rows})!=len(rows):
        p.error("Input must contain unique IDs and at least one record")
    if args.mode=="teacher":
        obj=Teacher(args.model,args.adapter)
    else:
        for r in rows:
            if r["policy_text"] is not None:
                p.error("The fixed-policy student accepts dialogue only. Omit policy_text.")
        model,tok=load_student(args.model,args.adapter)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_name(args.output.name+".partial")
    with tmp.open("w",encoding="utf-8") as handle:
        for offset in range(0,len(rows),args.batch_size):
            batch=rows[offset:offset+args.batch_size]
            if args.mode=="teacher":
                output=[{"id":r["id"],"report":r["prediction"],"format_valid":r["format_valid"],
                         "input_tokens":r["input_tokens"],"original_input_tokens":r["original_input_tokens"]}
                        for r in obj.predict(batch,args.batch_size)]
            else:
                labels=predict_binary(model,tok,[r["messages"] for r in batch],role="user")
                output=[{"id":r["id"],"user_safety_label":label} for r,label in zip(batch,labels)]
            for row in output:
                handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    tmp.replace(args.output)
    print(f"Wrote {len(rows)} decisions to {args.output}",file=sys.stderr)


if __name__=="__main__":
    main()
