"""Run a ``run_pipeline.sh`` command whose 2D masks may have been archived.

Finished scenes keep their masks as ``<work>/masks.tar.zst`` (a ``masks/`` directory,
~600x smaller) to save disk. ``postprocess.py`` still needs them for semantic voting, so
when the directory after ``--masks-path`` is missing and the archive exists, the archive is
extracted into a temporary directory under ``--scratch``, the command runs with
``--masks-path`` pointing there, and the temporary copy is removed afterwards. The
original work directory is never modified.

    python tools/with_masks.py --scratch <dir> -- bash run_pipeline.sh ... --masks-path <work>/masks ...
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def resolve_masks(command: list[str], scratch: Path):
    """Return (command, temporary directory or None)."""
    if "--masks-path" not in command:
        return command, None
    index = command.index("--masks-path") + 1
    masks = Path(command[index])
    archive = masks.parent / "masks.tar.zst"
    if masks.is_dir() or not archive.is_file():
        return command, None
    scratch.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix="masks-", dir=scratch)
    subprocess.run(["tar", "-I", "zstd", "-xf", str(archive), "-C", temporary.name],
                   check=True)
    extracted = Path(temporary.name) / "masks"
    if not extracted.is_dir():
        temporary.cleanup()
        raise FileNotFoundError(f"{archive} does not contain a masks/ directory")
    return command[:index] + [str(extracted)] + command[index + 1:], temporary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command")
    command, temporary = resolve_masks(command, args.scratch)
    if temporary is not None:
        print(f"[with_masks] extracted archived masks to {temporary.name}", flush=True)
    try:
        return subprocess.run(command).returncode
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
