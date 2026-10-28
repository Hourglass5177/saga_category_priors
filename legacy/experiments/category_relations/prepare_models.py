"""Prepare the fixed relation-study models without loading a model or using CUDA.

All downloaded assets stay on the project's data disk.  The ModelScope manifest
is pinned to immutable revisions; interrupted downloads resume and are verified
before the final filename is made visible.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
import urllib.parse
import urllib.request

MODELS = {
    "sam3": ("facebook/sam3", "f8ee5d16d5c30d0e87b1d22cbd358ce97761df56"),
    "qwen3-vl-8b-instruct": ("Qwen/Qwen3-VL-8B-Instruct", "1610d9f98460d59272cd9963efdf92f0cd3c8dc9"),
}
DEFAULT_ROOT = Path("/mnt/data/3dgs-research/models")
DEFAULT_RUNTIME = Path("/home/hust/3dgs-research/runtime/category-relations")
SAM3_COMMIT = "7f473cfd983d5eb43040ff608f66bff0d7bdcb53"


def _request(url: str, **headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        "User-Agent": "category-relations-fixed-download/1", **headers,
    }), timeout=120)


def manifest(model: str) -> dict:
    model_id, revision = MODELS[model]
    query = urllib.parse.urlencode({"Revision": revision, "Recursive": "true"})
    with _request(f"https://modelscope.cn/api/v1/models/{model_id}/repo/files?{query}") as response:
        payload = json.load(response)
    if payload.get("Code") != 200:
        raise RuntimeError(f"ModelScope listing failed: {payload}")
    files = []
    for item in payload["Data"]["Files"]:
        if item["Type"] != "blob":
            continue
        relative = PurePosixPath(item["Path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe model path: {relative}")
        if model == "sam3" and item["Path"] not in {"sam3.pt", "LICENSE", "config.json"}:
            continue
        if item["Path"] in {".gitattributes", "README.md", "configuration.json"}:
            continue
        files.append({key: item[key] for key in ("Path", "Size", "Sha256", "Revision")})
    return {"model_id": model_id, "revision": revision, "files": files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(model_id: str, item: dict, destination: Path) -> dict:
    target = destination / item["Path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size, expected_hash = int(item["Size"]), item["Sha256"]
    if target.exists():
        if target.stat().st_size == expected_size and _sha256(target) == expected_hash:
            return {"path": str(target), "status": "already_verified"}
        raise RuntimeError(f"Existing final model file failed verification: {target}")
    partial = target.with_name(target.name + ".part")
    query = urllib.parse.urlencode({"Revision": item["Revision"], "FilePath": item["Path"]})
    url = f"https://modelscope.cn/api/v1/models/{model_id}/repo?{query}"
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected_size:
            raise RuntimeError(f"Oversized partial model file: {partial}")
        if offset == expected_size:
            break
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with _request(url, **headers) as response:
                if offset and response.status != 206:
                    # A server that ignores Range must never be appended to.
                    offset = 0
                if offset:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise RuntimeError(f"Unexpected Content-Range: {content_range}")
                with partial.open("ab" if offset else "wb") as stream:
                    while block := response.read(8 * 1024 * 1024):
                        stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            if partial.stat().st_size != expected_size:
                raise OSError(f"Incomplete download: {partial}")
            break
        except (OSError, TimeoutError) as error:
            if attempt == 4:
                raise
            print(json.dumps({"retry": item["Path"], "attempt": attempt + 1, "error": str(error)}), flush=True)
            time.sleep(min(2 ** attempt, 16))
    if partial.stat().st_size != expected_size or _sha256(partial) != expected_hash:
        raise RuntimeError(f"Downloaded model failed verification: {partial}")
    partial.replace(target)
    return {"path": str(target), "status": "downloaded_verified", "bytes": expected_size}


def prepare(root: Path = DEFAULT_ROOT, models: list[str] | None = None, workers: int = 3) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    jobs = []
    for model in models or list(MODELS):
        spec = manifest(model)
        directory = root / model
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "modelscope-manifest.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        summaries[model] = spec
        for item in spec["files"]:
            jobs.append((spec["model_id"], item, directory))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_file, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    for model, spec in summaries.items():
        (root / model / "download-complete.json").write_text(json.dumps({
            "model_id": spec["model_id"], "revision": spec["revision"], "verified_files": len(spec["files"]),
        }, indent=2) + "\n", encoding="utf-8")
    return summaries


def prepare_environment(runtime: Path = DEFAULT_RUNTIME) -> Path:
    """Install an isolated runtime. This function never imports torch or models."""
    runtime.mkdir(parents=True, exist_ok=True)
    cache = Path("/mnt/data/3dgs-research/cache/category-relations")
    cache.mkdir(parents=True, exist_ok=True)
    uv = str(Path.home() / ".local/bin/uv")
    python = runtime / "venv/bin/python"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "UV_CACHE_DIR": str(cache / "uv"),
           "PIP_CACHE_DIR": str(cache / "pip"), "TMPDIR": str(cache / "tmp")}
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    if not python.exists():
        subprocess.run([uv, "venv", "--python", "3.12.13", str(runtime / "venv")], env=env, check=True)
    common = [uv, "pip", "install", "--python", str(python)]
    subprocess.run(common + ["torch==2.7.1", "torchvision==0.22.1", "--no-deps", "--index-url",
                            "https://download.pytorch.org/whl/cu126"], env=env, check=True)
    packages = ["torch==2.7.1", "torchvision==0.22.1", "transformers==4.57.3", "accelerate==1.12.0", "numpy==1.26.4",
                "Pillow==11.3.0", "einops==0.8.1", "setuptools==80.9.0",
                "pycocotools==2.0.11", "opencv-python-headless==4.11.0.86",
                "scipy==1.16.3", "psutil==7.1.3"]
    mirror = ["--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple"]
    subprocess.run(common + packages + mirror, env=env, check=True)
    # A fixed source archive avoids Git's large-pack HTTP/2 failure mode on the
    # server while preserving exactly the same upstream source revision.
    source = cache / f"sam3-{SAM3_COMMIT}.tar.gz"
    if not source.exists():
        partial = source.with_suffix(source.suffix + ".part")
        with _request(f"https://codeload.github.com/facebookresearch/sam3/tar.gz/{SAM3_COMMIT}") as response:
            with partial.open("wb") as stream:
                while block := response.read(8 * 1024 * 1024):
                    stream.write(block)
        partial.replace(source)
    subprocess.run(common + [str(source)] + mirror, env=env, check=True)
    freeze = subprocess.check_output([uv, "pip", "freeze", "--python", str(python)], env=env, text=True)
    (runtime / "requirements-resolved.txt").write_text(freeze, encoding="utf-8")
    (runtime / "environment-ready.json").write_text(json.dumps({
        "python": str(python), "sam3_commit": SAM3_COMMIT,
        "torch": "2.7.1+cu126", "transformers": "4.57.3", "model_loaded": False,
    }, indent=2) + "\n", encoding="utf-8")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", action="append", choices=tuple(MODELS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--environment-only", action="store_true")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between 1 and 4")
    if args.environment_only:
        print(prepare_environment(args.runtime))
    else:
        prepare(args.root, args.model, args.workers)


if __name__ == "__main__":
    main()
