"""Fail fast on a prediction directory before spending time on evaluation.

The project has repeatedly paid for silent directory/field mistakes: a rescue
directory that only contained dev scenes, a score file written before the blob
pool existed, two configurations that produced bit-identical numbers because a
parameter was hard-coded.  This checker turns the cheap invariants into a hard
gate:

* every requested scene has an ``output.json``;
* ``point_labels`` is non-empty and every non-negative label has an instance
  entry, and every instance entry owns at least one point;
* every instance has a non-empty class, and (optionally) a ``naming`` tag;
* when ``--base`` is given, every base instance still exists in the arm with the
  *same members*; arms may add instances but may not remove or steal base ones.

Class names outside the taxonomy are reported as warnings by default; pass
``--strict-classes`` when the run is supposed to use only canonical names.

    python tools/check_predictions.py --predictions ../outputs/sp_class_clip \
        --scenes ../scratch/hold_space.json --base ../outputs/sp_class \
        --require-naming --output ../outputs/check_sp_class_clip.json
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

from category_priors.class_posterior import ALIAS as PRIOR_ALIAS  # noqa: E402

ALIAS_TO_CANONICAL = {prior: canonical for canonical, prior in PRIOR_ALIAS.items()}


def check_payload(payload: dict, canonical: set[str] | None = None,
                  require_naming: bool = False, base: dict | None = None,
                  strict_classes: bool = False) -> dict:
    """Return a report with ``errors``/``warnings``; never raises on bad data."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(payload, dict):
        return {"errors": ["payload is not a JSON object"], "warnings": warnings}
    labels_raw = payload.get("point_labels")
    if labels_raw is None:
        errors.append("missing point_labels")
        labels = np.zeros(0, dtype=np.int64)
    else:
        labels = np.asarray(labels_raw, dtype=np.int64).reshape(-1)
        if labels.size == 0:
            errors.append("point_labels is empty")
    instances = payload.get("instances") or {}
    if not isinstance(instances, dict):
        errors.append("instances is not an object")
        instances = {}
    ids = {int(key) for key in instances}
    label_ids = {int(value) for value in np.unique(labels) if int(value) >= 0}
    missing = sorted(label_ids - ids)
    extra = sorted(ids - label_ids)
    if missing:
        errors.append(f"labels reference instances without an entry: {missing[:8]}")
    if extra:
        errors.append(f"instances own no points: {extra[:8]}")
    missing_class = []
    unknown_class = []
    missing_naming = []
    for key, entry in instances.items():
        if not isinstance(entry, dict):
            errors.append(f"instance {key} is not an object")
            continue
        name = str(entry.get("class", "")).strip()
        if not name:
            missing_class.append(key)
        elif canonical is not None:
            key_name = name.lower()
            key_name = ALIAS_TO_CANONICAL.get(key_name, key_name)
            if key_name not in canonical:
                unknown_class.append(f"{key}:{name}")
        if require_naming and not str(entry.get("naming", "")).strip():
            missing_naming.append(key)
    if missing_class:
        errors.append(f"instances without a class: {missing_class[:8]}")
    if unknown_class:
        message = f"classes outside the taxonomy: {unknown_class[:8]}"
        (errors if strict_classes else warnings).append(message)
    if missing_naming:
        errors.append(f"instances without a naming tag: {missing_naming[:8]}")

    base_checked = 0
    base_changed = []
    if base is not None:
        base_labels = np.asarray(base.get("point_labels", []), dtype=np.int64).reshape(-1)
        base_ids = {int(key) for key in (base.get("instances") or {})}
        if base_labels.size != labels.size:
            errors.append(f"base labels have {base_labels.size} points, arm has {labels.size}")
        else:
            for instance in sorted(base_ids):
                base_checked += 1
                if instance not in ids:
                    base_changed.append(f"{instance}: removed")
                    continue
                if not np.array_equal(labels == instance, base_labels == instance):
                    base_changed.append(f"{instance}: members changed")
        if base_changed:
            errors.append(f"base instances changed: {base_changed[:8]} "
                          f"({len(base_changed)} total)")
    return {
        "points": int(labels.size),
        "instances": len(ids),
        "base_instances_checked": base_checked,
        "base_instances_changed": len(base_changed),
        "missing_class": len(missing_class),
        "unknown_class": len(unknown_class),
        "missing_naming": len(missing_naming),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=None,
                        help="optional pre-arm directory; base instances must keep their members")
    parser.add_argument("--require-naming", action="store_true")
    parser.add_argument("--strict-classes", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    from category_priors.taxonomy import load_taxonomy
    canonical = {str(name).lower() for name in load_taxonomy().canonical_classes}
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    report: dict[str, dict] = {}
    failed = False
    for scene in scenes:
        path = args.predictions / scene / "output.json"
        if not path.is_file():
            report[scene] = {"errors": ["missing output.json"], "warnings": []}
            failed = True
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        base = None
        if args.base is not None:
            base_path = args.base / scene / "output.json"
            if not base_path.is_file():
                report[scene] = {"errors": [f"missing base {base_path}"], "warnings": []}
                failed = True
                continue
            base = json.loads(base_path.read_text(encoding="utf-8"))
        result = check_payload(payload, canonical, args.require_naming, base,
                                args.strict_classes)
        report[scene] = result
        failed = failed or bool(result["errors"])

    totals = {
        "scenes": len(scenes),
        "scenes_failed": sum(1 for item in report.values() if item.get("errors")),
        "instances": sum(int(item.get("instances", 0)) for item in report.values()),
        "missing_naming": sum(int(item.get("missing_naming", 0)) for item in report.values()),
        "base_instances_checked": sum(int(item.get("base_instances_checked", 0))
                                      for item in report.values()),
        "base_instances_changed": sum(int(item.get("base_instances_changed", 0))
                                      for item in report.values()),
        "passed": not failed,
    }
    summary = {"totals": totals, "scenes": report}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print(json.dumps(totals, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
