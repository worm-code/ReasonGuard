"""Verify the authors' public 1B reasoning guard against its pinned Git/LFS file hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
from download_teacher import digest, get

HERE=Path(__file__).resolve().parent
REPO="yueliu1999/GuardReasoner-1B"
REV="7366fed092abb513044d6f96bdb5af3230a7fc46"
FILES=("config.json","generation_config.json","special_tokens_map.json","tokenizer.json","tokenizer_config.json","model.safetensors")


def main():
    host=os.getenv("HF_ENDPOINT","https://huggingface.co").rstrip("/")
    directory=HERE.parent/"models"/"GuardReasoner-1B"
    directory.mkdir(parents=True,exist_ok=True)
    lock=json.loads((HERE/"guardreasoner_source_lock.json").read_text())
    assert lock["sha"]==REV
    for entry in lock["siblings"]:
        name=entry["rfilename"]
        if name not in FILES:
            continue
        dst=directory/name
        def valid(p):
            if not p.exists() or p.stat().st_size!=entry["size"]:
                return False
            if "lfs" in entry:
                return digest(p)==entry["lfs"]["sha256"]
            data=p.read_bytes()
            return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==entry["blobId"]
        if valid(dst):
            continue
        url=f"{host}/{REPO}/resolve/{REV}/{name}"
        tmp=dst.with_suffix(".fetching")
        if entry["size"]>24*2**20:
            size=16*2**20
            offsets=list(range(0,entry["size"],size))
            def fetch(offset):
                end=min(offset+size,entry["size"])-1
                part=directory/f".{name}.{offset}"
                if not part.exists() or part.stat().st_size!=end-offset+1:
                    get(url+f"?range={offset}-{end}",part,(offset,end))
                if part.stat().st_size!=end-offset+1:
                    raise ValueError(f"Invalid range response for {offset}")
                return part
            with ThreadPoolExecutor(max_workers=8) as pool, tmp.open("wb") as stream:
                for part in pool.map(fetch,offsets):
                    with part.open("rb") as fp:
                        shutil.copyfileobj(fp,stream)
        else:
            get(url+"?download=true",tmp)
        if not valid(tmp):
            raise ValueError("Upstream checksum mismatch for "+name)
        tmp.replace(dst)
        if entry["size"]>24*2**20:
            for offset in offsets:
                (directory/f".{name}.{offset}").unlink()
        print("verified",name,flush=True)


if __name__=="__main__":
    main()
