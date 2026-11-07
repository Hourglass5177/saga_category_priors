"""Write the per-proposal mask bundles ``grow_from_masks.py`` already knows how to read.

The proposer decides *which* SAM masks belong to one proposal; the growth tool wants them
as ``<scene>__<id>.npz`` with a ``frames`` array and a ``masks`` array. Keeping the writer
here means the proposer stays free of torch, and the bundle format has exactly one
definition -- the one the reader uses.

    python tools/seed_bundles.py --seeds outputs/seeds/agreement/seeds.json \
        --masks ../amg_masks --output outputs/seeds/agreement/bundles
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_bundles(seeds_path: Path, masks_dir: Path, out_dir: Path) -> int:
    """One .npz per proposal; silently skips proposals whose masks are missing."""
    import torch

    payload = json.loads(Path(seeds_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], object] = {}
    written = 0
    for proposal in payload.get("targets", []):
        scene = proposal["scene"]
        frames, masks = [], []
        for reference in proposal.get("mask_refs", []):
            frame, index = str(reference.get("frame", "")), int(reference.get("mask", -1))
            if not frame or index < 0:
                continue
            key = (scene, frame)
            if key not in cache:
                path = Path(masks_dir) / scene / f"{frame}.pt"
                cache[key] = (torch.load(path, map_location="cpu", weights_only=False)
                              if path.is_file() else None)
            table = cache[key]
            if table is None or index >= len(table):
                continue
            frames.append(frame)
            masks.append(np.asarray(table[index], dtype=bool))
        if not masks:
            continue
        shapes = {mask.shape for mask in masks}
        if len(shapes) != 1:
            continue                      # bundles must be a single stacked array
        np.savez_compressed(out_dir / f"{scene}__{proposal['id']}.npz",
                            frames=np.asarray(frames), masks=np.stack(masks))
        written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    written = write_bundles(args.seeds, args.masks, args.output)
    print(json.dumps({"bundles": written}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
