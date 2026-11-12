"""Split scenes into a development half and a holdout half, deterministically.

Every threshold in this line was previously chosen while looking at all 26 scenes, so the
reported gain could not be separated from the tuning. This split is the fix: parameters are
chosen on ``dev``, numbers are reported on ``holdout``. The order is by sha1 of the scene name
so the assignment does not depend on directory listing order or on the metric.

    python tools/make_split.py --scenes ../scratch/scenes_small.json --dev-fraction 0.667 \
        --output ../outputs/split.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def space_of(scene: str) -> str:
    """ScanNet scene names are ``sceneXXXX_YY``: XXXX is the physical space, YY the scan.

    Splitting on the full name lets two scans of the same room land on opposite sides, so the
    holdout is not an independent physical scene. Everything here groups by space first.
    """
    return scene.split("_")[0]


def ordered(scenes: list[str]) -> list[str]:
    return sorted(scenes, key=lambda name: hashlib.sha1(space_of(name).encode("utf-8")).hexdigest())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.667)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    spaces = {}
    for scene in scenes:
        spaces.setdefault(space_of(scene), []).append(scene)
    ranked_spaces = ordered(list(spaces))
    cut = max(1, min(len(ranked_spaces) - 1,
                     int(round(len(ranked_spaces) * args.dev_fraction))))
    dev_spaces, hold_spaces = ranked_spaces[:cut], ranked_spaces[cut:]
    payload = {"dev": sorted(s for space in dev_spaces for s in spaces[space]),
               "holdout": sorted(s for space in hold_spaces for s in spaces[space]),
               "dev_spaces": dev_spaces, "holdout_spaces": hold_spaces,
               "dev_fraction": args.dev_fraction}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scenes": len(scenes), "dev": len(payload["dev"]),
                      "holdout": len(payload["holdout"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
