"""Build a frozen SS-token bank from an explicit CAD/PartField manifest.

Manifest: {"class_names": [...], "candidates": [{"id": ..., "class_name": ...,
"mesh_path": ... OR "point_bundle": ... OR "points": [[x,y,z],...]}]}.
Paths are relative to the manifest. The checkpoint is the actual nonempty SAM3D
ss_encoder.ckpt, checked against its published hash; nothing is downloaded here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from category_priors.instance_formation.shape_bank import (
    FrozenSSShapeEncoder, SS_ENCODER_SHA256, build_shape_bank,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sam3d-source", type=Path, required=True)
    parser.add_argument("--genia-source", type=Path, help="Required for mesh candidates")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Actual ss_encoder.ckpt")
    parser.add_argument("--encoder-config", type=Path, help="Defaults to checkpoint sibling ss_encoder.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names, records = manifest["class_names"], manifest["candidates"]
    if not isinstance(names, list) or not names or not isinstance(records, list) or not records:
        parser.error("Manifest needs nonempty class_names and candidates lists")
    if manifest.get("complete") is False:
        parser.error("CAD preparation is incomplete; wait for the full manifest")
    expected = manifest.get("expected_candidate_count")
    if expected is not None and len(records) != expected:
        parser.error("Candidate count differs from the declared complete CAD manifest")
    resolved = []
    for item in records:
        record = dict(item)
        record["training_eligible"] = manifest.get("training_eligible", True)
        record["purpose"] = manifest.get("purpose", "shape_prior_bank")
        for key in ("mesh_path", "point_bundle"):
            if key in record:
                path = Path(record[key])
                record[key] = str((manifest_path.parent / path).resolve() if not path.is_absolute() else path.resolve())
        if "mesh_path" in record and args.genia_source is None:
            parser.error("Mesh candidates require --genia-source for the exact upstream voxelizer")
        resolved.append(record)
    encoder = FrozenSSShapeEncoder(args.sam3d_source, args.checkpoint, args.encoder_config,
                                   device=args.device, checkpoint_sha256=SS_ENCODER_SHA256)
    bank = build_shape_bank(resolved, encoder, names, genia_source=args.genia_source, output=args.output)
    summary = {"output": str(args.output.resolve()), "candidate_count": len(bank.ids),
               "class_names": bank.class_names, "tokens_shape": list(bank.tokens.shape),
               "encoder": encoder.provenance, "known_metric_dimensions": int(bank.dimensions_valid.any(-1).sum())}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
