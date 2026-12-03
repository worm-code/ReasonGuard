"""Fetch the published Qwen3 4B Instruct 2507 files and check the locked byte hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = "Qwen/Qwen3-4B-Instruct-2507"
CHUNK = 64 * 1024 * 1024


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def get(url, target, bounds=None):
    options = ["--range", f"{bounds[0]}-{bounds[1]}"] if bounds else []
    subprocess.run(["curl","-fLsS","--connect-timeout","15","--max-time","600","--retry","3",
                    *options,url,"-o",str(target)],check=True)


def run(args):
    files = json.loads((HERE / "teacher_source_lock.json").read_text())["files"]
    root = args.models / REPO.split("/")[1]
    root.mkdir(parents=True,exist_ok=True)
    for file in files:
        name=file["name"]
        dest=root/name
        if dest.exists() and digest(dest)==file["sha256"]:
            continue
        if args.verify_only:
            raise ValueError(f"Missing or incorrect {name}")
        u=f'https://www.modelscope.cn/models/{REPO}/resolve/{file["revision"]}/{name}'
        tmp=root/(name+".partial")
        if file["bytes"] <= CHUNK:
            get(u,tmp)
        else:
            parts=root/(".parts_"+name)
            parts.mkdir(exist_ok=True)
            starts=list(range(0,file["bytes"],CHUNK))
            def fetch(start):
                end=min(start+CHUNK,file["bytes"])-1
                out=parts/str(start)
                if out.exists() and out.stat().st_size==end-start+1:
                    return out
                get(u+f"?bytes={start}-{end}",out,(start,end))
                if out.stat().st_size!=end-start+1:
                    raise ValueError(f"Unexpected length {name} {start}")
                return out
            with ThreadPoolExecutor(max_workers=args.workers) as pool, tmp.open("wb") as stream:
                for part in pool.map(fetch,starts):
                    with part.open("rb") as handle:
                        shutil.copyfileobj(handle,stream)
        if tmp.stat().st_size!=file["bytes"] or digest(tmp)!=file["sha256"]:
            raise ValueError(f"Hash mismatch {name}")
        tmp.replace(dest)
        if file["bytes"]>CHUNK:
            for start in starts:
                (parts/str(start)).unlink()
            parts.rmdir()
        print("verified",name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,default=HERE.parent/"models")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--verify-only",action="store_true")
    run(p.parse_args())
