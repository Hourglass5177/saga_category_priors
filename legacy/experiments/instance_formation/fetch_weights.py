"""Original model files from the confirmed ModelScope/NAVER/HF-mirror sources."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile


SAM_REVISION = "b7f2543810586d96ce6185e549f4d695e51560a8"
DINO_REVISION = "33e32ab1db072daf5a093be1ef664bdacf0cf180"
DINO_HUB_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
HF_REVISIONS = {
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
}
PANST3R_BYTES = {"v1": 2708880838, "v2": 2407011296}
PANST3R_MD5 = {"v1": "901ac0e17153f9b15decaa796511b1be", "v2": "6a7a47a2ea635de05af45ded8dcabd57"}


def ms_file(repo, path, revision):
    return f"https://modelscope.cn/api/v1/models/{repo}/repo?" + urlencode(dict(Revision=revision, FilePath=path))


def checksum_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, *, expected_size=None, sha256=None):
    destination = Path(destination)
    if (destination.is_file() and destination.stat().st_size > 0
            and (expected_size is None or destination.stat().st_size == expected_size)
            and (sha256 is None or checksum_file(destination) == sha256)):
        print("reuse", destination, flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        print("fetch", destination, "attempt", attempt + 1, flush=True)
        try:
            # ModelScope's ordinary streaming requests work on the observed
            # network; never require unsupported HTTP Range handling.
            with urlopen(Request(url, headers={"User-Agent": "instance-formation-weight-preparation"}),
                         timeout=120) as source, temporary.open("wb") as target:
                size = expected_size or int(source.headers.get("Content-Length", 0)) or None
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            if size is not None and temporary.stat().st_size != size:
                raise IOError(f"Incomplete model file: {temporary.stat().st_size} of {size} bytes")
            if sha256 is not None and checksum_file(temporary) != sha256:
                raise IOError(f"Model SHA256 differs from the source manifest: {destination.name}")
            temporary.replace(destination)
            print("ready", destination, destination.stat().st_size, flush=True)
            return destination
        except (OSError, HTTPException, ValueError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def download_ranges(url, destination, expected_size, *, connections=4, md5=None):
    """NAVER supports byte ranges; retain each range after an interrupted run."""
    destination = Path(destination)
    if (destination.is_file() and destination.stat().st_size == expected_size
            and (md5 is None or checksum_file(destination, "md5") == md5)):
        print("reuse", destination, flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    block_size = (expected_size + connections - 1) // connections
    curl = shutil.which("curl")
    segments = [(start, min(start + block_size, expected_size) - 1,
                 destination.with_suffix(destination.suffix + f".range-{index}"))
                for index, start in enumerate(range(0, expected_size, block_size))]

    def fetch(segment):
        start, end, path = segment
        required = end - start + 1
        for attempt in range(3):
            existing = path.stat().st_size if path.is_file() else 0
            if existing == required:
                return
            if existing > required:
                raise IOError(f"Unexpected oversized download range: {path}")
            begin = start + existing
            print("range", destination.name, begin, end, "attempt", attempt + 1, flush=True)
            try:
                content_range = f"bytes {begin}-{end}/{expected_size}"
                if curl:
                    headers = path.with_suffix(path.suffix + ".headers")
                    with path.open("ab") as target:
                        result = subprocess.run([
                            curl, "--fail", "--location", "--silent", "--show-error",
                            "--connect-timeout", "30", "--speed-time", "120", "--speed-limit", "1024",
                            "--range", f"{begin}-{end}", "--dump-header", str(headers), url,
                        ], stdout=target, stderr=subprocess.PIPE)
                    received = headers.read_text(encoding="latin-1") if headers.is_file() else ""
                    statuses = re.findall(r"(?im)^HTTP/\S+\s+(\d+)", received)
                    ranges = re.findall(r"(?im)^Content-Range:\s*([^\r\n]+)", received)
                    if not statuses or statuses[-1] != "206" or not ranges or ranges[-1] != content_range:
                        with path.open("r+b") as target:
                            target.truncate(existing)
                        raise IOError("The server did not return the requested NAVER byte range")
                    if result.returncode:
                        raise IOError(result.stderr.decode(errors="replace").strip())
                    headers.unlink()
                else:
                    request = Request(url, headers={"Range": f"bytes={begin}-{end}"})
                    with urlopen(request, timeout=120) as source, path.open("ab") as target:
                        if source.status != 206 or source.headers.get("Content-Range") != content_range:
                            raise IOError("The server did not return the requested NAVER byte range")
                        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                if path.stat().st_size != required:
                    raise IOError(f"Incomplete download range: {path}")
                print("range-ready", destination.name, start, end, flush=True)
                return
            except (OSError, HTTPException):
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=connections) as pool:
        list(pool.map(fetch, segments))
    temporary = destination.with_suffix(destination.suffix + ".part")
    with temporary.open("wb") as target:
        for _, _, path in segments:
            with path.open("rb") as source:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    if temporary.stat().st_size != expected_size:
        raise IOError(f"Incomplete merged model file: {destination}")
    if md5 is not None and checksum_file(temporary, "md5") != md5:
        raise IOError(f"Model MD5 differs from the official PanSt3R README: {destination.name}")
    temporary.replace(destination)
    for _, _, path in segments:
        path.unlink()
    print("ready", destination, expected_size, flush=True)
    return destination


def prepare_dino_hub(torch_home):
    """Cache the original Torch Hub repository without constructing a model."""
    hub = Path(torch_home) / "hub"
    repository = hub / "facebookresearch_dinov2_main"
    if (repository / "hubconf.py").is_file():
        print("reuse", repository, flush=True)
        return repository
    archive = download(f"https://codeload.github.com/facebookresearch/dinov2/zip/{DINO_HUB_REVISION}",
                       hub / f"dinov2-{DINO_HUB_REVISION}.zip")
    with zipfile.ZipFile(archive) as source:
        prefix = f"dinov2-{DINO_HUB_REVISION}/"
        for entry in source.infolist():
            if not entry.filename.startswith(prefix) or entry.is_dir():
                continue
            relative = Path(entry.filename[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unexpected path in DINO source archive")
            destination = repository / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as input_stream, destination.open("wb") as output:
                shutil.copyfileobj(input_stream, output)
    if not (repository / "hubconf.py").is_file():
        raise IOError("The DINO archive did not contain its real Torch Hub entry point")
    (repository / "source-revision.txt").write_text(DINO_HUB_REVISION + "\n", encoding="utf-8")
    return repository


def fetch_hf(repo, cache_dir, endpoint):
    from huggingface_hub import snapshot_download
    revision = HF_REVISIONS.get(repo, "main")
    snapshot = Path(snapshot_download(
        repo, revision=revision, cache_dir=cache_dir, endpoint=endpoint,
        allow_patterns=["*.json", "*.safetensors", "*.pt", "*.model", "*.txt"], max_workers=2))
    # Constructors request the default "main" revision. A download pinned by
    # commit alone does not create that ref, so explicitly make it available
    # for from_pretrained(..., local_files_only=True) and offline operation.
    refs = snapshot.parent.parent / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(snapshot.name, encoding="utf-8")
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--estimate-depth", action="store_true",
                        help="Also prepare depth/camera estimators; known RGB-D cameras do not use them")
    parser.add_argument("--groups", nargs="+", choices=("panst3r", "sam3d", "runtime"),
                        default=["panst3r", "sam3d", "runtime"])
    parser.add_argument("--panst3r-versions", nargs="+", choices=("v1", "v2"), default=["v2", "v1"])
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    torch_home, hf_cache = args.root / "torch", args.root / "huggingface"
    environment = dict(TORCH_HOME=str(torch_home.resolve()), HF_HUB_CACHE=str(hf_cache.resolve()),
                       HF_ENDPOINT="https://hf-mirror.com",
                       HF_HUB_DISABLE_XET="1",
                       SAM3D_DINO_REPO=str((torch_home / "hub/facebookresearch_dinov2_main").resolve()),
                       SAM3D_DINO_WEIGHTS=str((torch_home / "hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth").resolve()),
                       GENIA_SAM3D_WEIGHTS=str((args.root / "sam3d/checkpoints").resolve()))
    os.environ.update(environment)
    (args.root / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    (args.root / "environment.sh").write_text(
        "\n".join(f"export {key}={shlex.quote(value)}" for key, value in environment.items()) + "\n",
        encoding="utf-8")
    if "panst3r" in args.groups:
        for version in args.panst3r_versions:
            name = f"panst3r_{version}_512_5ds.pth"
            download_ranges("https://download.europe.naverlabs.com/ComputerVision/PanSt3R/" + name,
                            args.root / "panst3r" / name, PANST3R_BYTES[version], md5=PANST3R_MD5[version])
    if "sam3d" in args.groups:
        api = f"https://modelscope.cn/api/v1/models/facebook/sam-3d-objects/repo/files?Revision={SAM_REVISION}&Recursive=true"
        files = json.load(urlopen(api))["Data"]["Files"]
        for item in files:
            name = item["Path"]
            if item["Type"] != "blob" or item["Size"] == 0:
                continue
            if (name.startswith("checkpoints/") and Path(name).suffix in (".ckpt", ".yaml", ".json")) or name == "LICENSE":
                download(ms_file("facebook/sam-3d-objects", name, SAM_REVISION), args.root / "sam3d" / name,
                         expected_size=item["Size"], sha256=item.get("Sha256") or None)
        dino = "dinov2_vitl14_reg4_pretrain.pth"
        download(ms_file("facebook/ShapeR", dino, DINO_REVISION), torch_home / "hub/checkpoints" / dino,
                 expected_size=1217607321,
                 sha256="36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51")
        prepare_dino_hub(torch_home)
    if "runtime" in args.groups:
        repos = ["facebook/dinov2-large", "google/siglip-base-patch16-224"]
        if args.estimate_depth:
            repos += ["facebook/map-anything", "Ruicheng/moge-vitl"]
        for repo in repos:
            fetch_hf(repo, hf_cache, environment["HF_ENDPOINT"])
        download("https://download.pytorch.org/models/vgg16-397923af.pth",
                 torch_home / "hub/checkpoints/vgg16-397923af.pth")
    (args.root / "sources.json").write_text(json.dumps(dict(
        sam3d_revision=SAM_REVISION, dino_weight_revision=DINO_REVISION,
        dino_source_revision=DINO_HUB_REVISION, huggingface_revisions=HF_REVISIONS,
        panst3r_bytes=PANST3R_BYTES, panst3r_md5=PANST3R_MD5, groups=args.groups), indent=2), encoding="utf-8")
    print(json.dumps(environment, indent=2))


if __name__ == "__main__":
    main()
