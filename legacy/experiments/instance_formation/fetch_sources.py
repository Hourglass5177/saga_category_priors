"""Fetch the actual upstream revisions and apply this experiment's source edits."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile


SUBMODULES = {
    "must3r": [
        ("dust3r", "naver/dust3r", "bb9f9f54826b4077ed9fd075308eb2fe2d4666f9"),
        ("dust3r/croco", "naver/croco", "d7de0705845239092414480bd829228723bf20de"),
    ],
    "gsplat": [
        ("gsplat/cuda/csrc/third_party/glm", "g-truc/glm", "2d4c4b4dd31fde06cfffad7915c2b3006402322f"),
        ("third_party/googletest", "google/googletest", "d72f9c8aea6817cdf1ca0ac10887f328de7f3da2"),
    ],
}


def fetch_archive(root, repository, revision, cache):
    """Export the exact official commit when Git HTTPS is unavailable."""
    marker = root / ".instance-formation-source.json"
    if marker.is_file():
        recorded = json.loads(marker.read_text())
        if recorded["revision"] != revision or recorded["repository"] != repository:
            raise RuntimeError(f"Source revision differs: {root}")
        return
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"Use an empty source directory for an archive export: {root}")
    url = f"https://codeload.github.com/{repository}/tar.gz/{revision}"
    archive = cache / f"{repository.replace('/', '-')}-{revision}.tar.gz"
    cache.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        part = archive.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
                        "--output", str(part), url], check=True)
        part.replace(archive)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="source-export-", dir=root.parent) as temporary:
        with tarfile.open(archive) as bundle:
            bundle.extractall(temporary, filter="data")
        exported = list(Path(temporary).iterdir())
        if len(exported) != 1 or not exported[0].is_dir():
            raise RuntimeError(f"Unexpected upstream archive layout: {archive}")
        if root.exists():
            root.rmdir()  # Only the already checked empty destination.
        exported[0].replace(root)
    marker.write_text(json.dumps(dict(transport="official_commit_archive", repository=repository,
                                     revision=revision, url=url, archive_sha256=digest), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--transport", choices=("git", "archive"), default="git")
    parser.add_argument("--cache", type=Path,
                        default=Path(os.environ.get("INSTANCE_FORMATION_SOURCE_CACHE",
                                                    "/mnt/data/3dgs-research/cache/instance-formation/source-archives")))
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("upstreams.json").read_text())
    args.root.mkdir(parents=True, exist_ok=True)
    for name, spec in manifest.items():
        root = args.root / name
        if args.transport == "archive":
            repository = spec["url"].removeprefix("https://github.com/").removesuffix(".git")
            fetch_archive(root, repository, spec["revision"], args.cache)
            for path, repository, revision in SUBMODULES.get(name, []):
                fetch_archive(root / path, repository, revision, args.cache)
        elif not root.exists():
            subprocess.run(["git", "clone", "--filter=blob:none", spec["url"], str(root)], check=True)
            subprocess.run(["git", "checkout", spec["revision"]], cwd=root, check=True)
        if args.transport == "git":
            actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            if actual != spec["revision"]:
                raise RuntimeError(f"{root} is at {actual}; use a fresh source directory for the pinned revision")
            if spec.get("submodules"):
                subprocess.run(["git", "submodule", "update", "--init", "--recursive"], cwd=root, check=True)
        patch = Path(__file__).parent / "patches" / spec.get("patch", "absent")
        if patch.is_file() and patch.stat().st_size:
            applied = subprocess.run(["git", "apply", "--reverse", "--check", str(patch.resolve())],
                                     cwd=root, capture_output=True).returncode == 0
            if not applied:
                subprocess.run(["git", "apply", "--check", str(patch.resolve())], cwd=root, check=True)
                subprocess.run(["git", "apply", str(patch.resolve())], cwd=root, check=True)
        print(name, root, flush=True)


if __name__ == "__main__":
    main()
