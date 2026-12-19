"""Fetch a data-only Qwen snapshot. Require all published sizes and SHA-256 digests."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode

MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "https://www.modelscope.cn/api/v1/models/" + MODEL + "/repo"
FILES = [
    "LICENSE",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "model.safetensors.index.json",
] + [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(4 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def manifest(revision="master"):
    url = BASE + "/files?" + urlencode(dict(Revision=revision, Recursive="true"))
    meta = json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "60", "--proto", "=https", url]
        )
    )
    files = {f["Path"]: f for f in meta["Data"]["Files"]}
    entries = {}
    for name in FILES:
        f = files[name]
        if not re.fullmatch("[0-9a-f]{64}", f["Sha256"]) or int(f["Size"]) <= 0:
            raise ValueError(f"Missing digest or invalid size for {name}")
        entries[name] = {"size": int(f["Size"]), "sha256": f["Sha256"], "revision": f["Revision"]}
    return {"model": MODEL, "source": BASE, "revision": revision, "files": entries}


def fetch(root, snapshot, name):
    meta = snapshot["files"][name]
    path = root / name
    part = path.with_suffix(path.suffix + ".partial")

    def check(p):
        return p.stat().st_size == meta["size"] and sha256(p) == meta["sha256"]

    if path.exists():
        if check(path):
            print("Verified existing", name, flush=True)
            return
        raise ValueError(f"Unexpected content in {path}, please check existing file")
    # The discovery ref can move. Each entry records an immutable per-file revision.
    revision = meta["revision"]
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])
        or type(meta["size"]) is not int
        or meta["size"] <= 0
    ):
        raise ValueError(f"Invalid pinned metadata for {name}")
    url = BASE + "?" + urlencode(dict(Revision=revision, FilePath=name))
    for attempt in range(4):
        print("Fetching", name, attempt + 1, flush=True)
        if part.exists() and part.stat().st_size == meta["size"]:
            if check(part):
                part.replace(path)
                return
            raise ValueError(f"Digest mismatch: {name}")
        args = [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--connect-timeout",
            "20",
            "--max-filesize",
            str(meta["size"]),
            "--speed-limit",
            "1024",
            "--speed-time",
            "60",
            "--max-time",
            "3000",
            "-o",
            str(part),
            "-w",
            name + r" HTTP=%{http_code} B/s=%{speed_download}\n",
        ]
        if part.exists() and part.stat().st_size:
            args.extend(["-C", "-"])
        result = subprocess.run(args + [url])
        if result.returncode == 0 and check(part):
            part.replace(path)
            print("Verified", name, flush=True)
            return
        if result.returncode == 33 and part.exists():
            part.rename(root / (part.name + f".old-{time.time_ns()}"))
        time.sleep(2**attempt)
    raise RuntimeError(f"Download failed for {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path, help="Use a recorded snapshot to verify exact model files"
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    index = root / "snapshot.lock.json"
    source = args.manifest or index
    snap = json.loads(source.read_text()) if source.is_file() else manifest()
    if args.manifest and not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if snap["model"] != MODEL or set(snap["files"]) != set(FILES):
        raise ValueError("Unexpected model or snapshot files")
    if index.exists() and snap != json.loads(index.read_text()):
        raise ValueError("Different manifest already in model directory")
    if not index.exists():
        tmp = index.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, index)
    names = sorted(FILES, key=lambda name: snap["files"][name]["size"], reverse=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda name: fetch(root, snap, name), names))
    data = json.loads((root / "model.safetensors.index.json").read_text())
    if set(data["weight_map"].values()) != set(n for n in FILES if n.endswith(".safetensors")):
        raise ValueError("Shard index mismatch")
    print(f"All {len(names)} files verified. Snapshot SHA-256 {sha256(index)}", flush=True)


if __name__ == "__main__":
    main()
