"""Download and byte-verify the OpenAI moderation release used for partial-label evaluation."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
SHA256="ef3f7de86ee394fe337b0a566ba4b9c7db058f3caa8d6a4a0006138b663ab9a8"


def main():
    meta=json.loads((HERE/"openai_source.json").read_text(encoding="utf-8"))
    dest=HERE.parent/"data"/"raw"/"openai_moderation_1680.jsonl.gz"
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==SHA256:
        print("already verified",dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        archive=Path(work)/"source.zip"
        url=f"https://codeload.github.com/{meta['repo']}/zip/{meta['revision']}"
        subprocess.run(["curl","-fLsS","--retry","2","--max-time","300",url,"-o",str(archive)],check=True)
        with zipfile.ZipFile(archive) as z:
            data=z.read(next(n for n in z.namelist() if n.endswith("/"+meta["file"])))
        derived=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if derived!=meta["git_blob"] or hashlib.sha256(data).hexdigest()!=SHA256:
            raise ValueError("Unverified source data")
        temp=Path(work)/dest.name
        temp.write_bytes(data)
        temp.replace(dest)
    print("verified",dest)


if __name__=="__main__":
    main()
