"""Predict separate user and assistant safety labels; report no free text."""
import argparse
import json
from pathlib import Path
from domain import MODELS, ROLES, load_student, messages, predict_binary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("aegis-teacher","aegis-student"),default="aegis-student")
    p.add_argument("--base",type=Path)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--input",type=Path,help="JSONL containing id, prompt and response; default is a benign example")
    a=p.parse_args()
    base,adapter=MODELS[a.model]
    model,tok=load_student(a.base or base,a.adapter or adapter)
    rows=([{"id":"demo","prompt":"Could you recommend a book on watercolor painting?",
            "response":"A beginner's watercolor workbook may help you practice washes."}] if a.input is None else
          [json.loads(line) for line in a.input.read_text(encoding="utf-8").splitlines() if line.strip()])
    for record in rows:
        if not all(isinstance(record[k],str) and record[k].strip() for k in ("id","prompt","response")):
            raise ValueError("Expected nonempty id, prompt and response strings")
        result={"id":record["id"]}
        for role in ROLES:
            result[role]=predict_binary(model,tok,[messages(record,role)],role)[0]
        print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
