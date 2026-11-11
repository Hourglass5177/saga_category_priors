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


def ordered(scenes: list[str]) -> list[str]:
    return sorted(scenes, key=lambda name: hashlib.sha1(name.encode("utf-8")).hexdigest())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.667)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    ranked = ordered(scenes)
    cut = max(1, min(len(ranked) - 1, int(round(len(ranked) * args.dev_fraction))))
    payload = {"dev": ranked[:cut], "holdout": ranked[cut:], "dev_fraction": args.dev_fraction}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scenes": len(scenes), "dev": len(payload["dev"]),
                      "holdout": len(payload["holdout"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
