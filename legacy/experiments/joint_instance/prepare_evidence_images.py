"""Choose common full-image evidence, excluding the original diagnostic holdouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from category_priors.joint_instance.data import read_cameras


def select_images(scene_root: Path, output: Path, views: int, diagnostic_root: Path | None = None):
    excluded = set()
    if diagnostic_root:
        for mode in ("category", "global"):
            source = diagnostic_root / "object-explanation-semantic-v2-20260919/before" / mode
            plan = json.loads((source / "plan.json").read_text())
            for case in plan["local_cases"]:
                if case["scene_id"] == scene_root.name:
                    excluded.update(v["camera_uid"].split(":")[-1] for v in case["views"][2:])
            panel_file = diagnostic_root / "core-v7" / mode / "diagnostic-scenes" / scene_root.name / "panels.json"
            panels = json.loads(panel_file.read_text()) if panel_file.exists() else {}
            for file in source.glob("tail-cache-replay/*/banks/*/bank.json"):
                bank = json.loads(file.read_text())
                if bank["uid"].split(":")[0] == scene_root.name:
                    heldout = panels.get(bank["uid"], {}).get("heldout")
                    if heldout:
                        excluded.add(heldout.split(":")[-1])
    cameras = [(n, c) for n, c in read_cameras(scene_root / "fastRecon/dense/sparse/0")
               if Path(n).stem not in excluded]
    chosen = [cameras[i][0] for i in np.linspace(0, len(cameras)-1, min(views, len(cameras))).astype(int)]
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        source = scene_root / "fastRecon/dense/sparse/0/images" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = images / Path(name).name
        if destination.exists() and destination.resolve() != source.resolve():
            raise FileExistsError(destination)
        if not destination.exists():
            destination.symlink_to(source)
    record = dict(scene_id=scene_root.name, scene_root=str(scene_root), views=chosen,
                  excluded_views=sorted(excluded), selected_images=str(images))
    target = output / "selected-views.json"
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError("Existing evidence selection differs")
    target.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--diagnostic-root", type=Path)
    args = parser.parse_args()
    select_images(args.scene_root, args.output, args.views, args.diagnostic_root)
