import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

from common import RAW, ROOT, digest_file, dump_json


def matches(path, lock):
    if not path.is_file():
        return False
    kind, expected = lock.split(": ")
    if kind == "sha256":
        return digest_file(path) == expected
    if kind == "git":
        data = path.read_bytes()
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected
    raise ValueError(f"Unknown digest algorithm {kind}")


def entries(hf_endpoint, china_mirrors):
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    for model in sources["models"]:
        repo, revision = model["repo"], model["revision"]
        for filename, lock in model["files"].items():
            url = f"{hf_endpoint}/{repo}/resolve/{revision}/{filename}?download=true"
            if china_mirrors and filename == "model.safetensors":
                url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{filename}?source=verified"
            yield "models", Path("models", repo.split("/")[-1], filename), repo, revision, url, lock, None
    for dataset in sources["datasets"]:
        repo, revision = dataset["repo"], dataset["revision"]
        for filename, (remote_path, lock) in dataset["files"].items():
            member = None
            if dataset["host"] == "github" and china_mirrors:
                url = f"https://codeload.github.com/{repo}/zip/{revision}"
                member = f"{repo.split('/')[-1]}-{revision}/{remote_path}"
            elif dataset["host"] == "github":
                url = f"https://raw.githubusercontent.com/{repo}/{revision}/{remote_path}"
            elif china_mirrors and filename == "toxicchat_train.csv":
                url = f"https://www.modelscope.cn/datasets/{repo}/resolve/master/{remote_path}?source=verified"
            else:
                url = f"{hf_endpoint}/datasets/{repo}/resolve/{revision}/{remote_path}?download=true"
            yield "data", (RAW / filename).relative_to(ROOT), repo, revision, url, lock, member


def fetch(url, target):
    subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "15", "--max-time", "1800",
                    url, "-o", str(target)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("all", "models", "data"), default="all", nargs="?")
    parser.add_argument("--china-mirrors", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "outputs" / "source_verification.json")
    args = parser.parse_args()
    default_endpoint = "https://hf-mirror.com" if args.china_mirrors else "https://huggingface.co"
    endpoint = os.environ.get("HF_ENDPOINT", default_endpoint).rstrip("/")
    records = []
    archives = {}
    for scope, relative, repo, revision, url, lock, member in entries(endpoint, args.china_mirrors):
        if args.scope not in ("all", scope):
            continue
        destination = ROOT / relative
        if not matches(destination, lock):
            if args.verify_only:
                raise ValueError(f"Missing file or checksum mismatch: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".download")
            if member:
                if url not in archives:
                    archives[url] = RAW / f"xstest-{revision}.zip"
                    target = archives[url].with_suffix(".partial")
                    fetch(url, target)
                    target.replace(archives[url])
                with zipfile.ZipFile(archives[url]) as archive:
                    temporary.write_bytes(archive.read(member))
            else:
                fetch(url, temporary)
            if not matches(temporary, lock):
                raise ValueError(f"Downloaded artifact has the wrong checksum: {relative}")
            temporary.replace(destination)
        records.append({"path": relative.as_posix(), "repo": repo, "revision": revision, "url": url,
                        "zip_member": member, "lock": lock, "bytes": destination.stat().st_size,
                        "sha256": digest_file(destination)})
        print(f"verified {relative}", flush=True)
    dump_json(args.report, {"configured_hf_endpoint": endpoint, "files": records})


if __name__ == "__main__":
    main()
