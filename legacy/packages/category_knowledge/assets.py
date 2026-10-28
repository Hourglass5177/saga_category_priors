"""Asset provenance and factual readiness; no implicit gated-data downloads."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess

from .io import write_json


ASSETS = {
    "partnet": {
        "url": "https://partnet.cs.stanford.edu/",
        "provenance_url": "https://github.com/daerduoCarey/partnet_dataset",
        "license": "ShapeNet terms; metadata repository MIT does not relicense source meshes",
        "format": "result.json + objs + point_sample, or official sem_seg_h5 + companion metadata",
        "access": "official_registration_or_public_community_mirror", "role": "main_structure_supervision",
        "public_mirrors": [{
            "repo": "WeixuanYuan/partnet",
            "url": "https://huggingface.co/datasets/WeixuanYuan/partnet",
            "revision": "e5722b3532489ec2f2a1cdd2a9ca4a6e2cd02ea3",
            "files": ["archives/Chair.7z", "archives/Table.7z"],
            "source_kind": "community_rehost",
            "checked": "archive directories, official split coverage, original samples and existing adapter",
            "full_archive_hash_locally_verified": False,
        }],
    },
    "structurenet": {
        "url": "https://github.com/daerduoCarey/structurenet/blob/master/data/partnetdata/README.md",
        "license": "code MIT; derived PartNet geometry remains subject to source terms",
        "format": "*_hier/*.json + *_geo/*.npz parts; child-index relations",
        "access": "author_download_form_and_source_dataset_authorization", "role": "main_structure_supervision",
    },
    "tiny": {
        "url": "https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny",
        "provenance_url": "https://github.com/Pointcept/SAMPart3D/blob/main/PartObjaverse-Tiny/PartObjaverse-Tiny.md",
        "license": "retain original Objaverse per-object licenses and annotation repository terms",
        "format": "GLB + category/uid ordered semantic names + semantic_gt/instance_gt face NPY",
        "access": "public", "role": "adaptation_stress_only",
    },
    "partfield": {
        "url": "https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/main/model_objaverse.ckpt",
        "provenance_url": "https://github.com/nv-tlabs/PartField",
        "license": "upstream PartField/model repository terms; PartNet-trained checkpoint not released",
        "format": "Lightning checkpoint; official model produces 448-dimensional features",
        "access": "public", "role": "frozen_encoder",
    },
    "qwen3vl": {"url": "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct",
                "license": "upstream model repository terms", "format": "Hugging Face model directory",
                "access": "public", "role": "frozen_observer"},
    "sam3": {"url": "https://huggingface.co/facebook/sam3",
             "license": "upstream SAM3 model terms", "format": "official checkpoint",
             "access": "authorized", "role": "frozen_observer"},
    "alphaclip": {"url": "https://github.com/SunzeY/AlphaCLIP",
                  "license": "upstream model and code terms", "format": "official AlphaCLIP checkpoint",
                  "access": "public", "role": "frozen_observer"},
}

# Archive and sample evidence collected 2026-10-21; mirror file metadata
# rechecked 2026-10-22. Remote availability does not imply local readiness.
DOMESTIC_CANDIDATES = [
    {"name": "Original PartNet community archive through hf-mirror",
     "url": "https://hf-mirror.com/datasets/WeixuanYuan/partnet",
     "provenance_url": "https://huggingface.co/datasets/WeixuanYuan/partnet",
     "provenance": "same pinned HF community repository; final file host was us.aws.cdn.hf.co",
     "license": "original PartNet/ShapeNet terms remain applicable",
     "format": "original result/meta/objs/point_sample; all official Chair/Table split IDs covered",
     "status": "verified_original_format_archive_and_samples",
     "domestic_storage_verified": False},
    {"name": "PartNet-Symh with meshes on ModelScope",
     "url": "https://modelscope.cn/datasets/OpenDataLab/PartNet",
     "provenance_url": "https://github.com/iceicepei/PartNet_Dataset",
     "provenance": "actual tar layout is a Symh reorganization; card describes the original PartNet instead",
     "license": "retain source terms; mirror card does not independently relicense source meshes",
     "format": "MAT boxes/labels/ops/syms/part indices, grouped OBJ meshes, original shapename IDs",
     "status": "verified_structural_alternative_samples_not_original_semantic_tree"},
    {"name": "PhysX-3D on ModelScope", "url": "https://www.modelscope.cn/datasets/AI-ModelScope/PhysX-3D/summary",
     "provenance": "publisher card identifies PhysXNet/XL as derived from PartNet",
     "license": "card explicitly retains ShapeNet terms",
     "format": "physics/kinematics-derived assets, not original PartNet hierarchical annotations",
     "status": "not_a_compatible_original_mirror"},
    {"name": "Author Baidu training data for semi-supervised 3D segmentation",
     "url": "https://pan.baidu.com/s/1WAcI8cTYAcYsAuCQNupXfQ?pwd=semi",
     "provenance_url": "https://github.com/isunchy/semi_supervised_3d_segmentation",
     "provenance": "linked directly by paper authors",
     "license": "source PartNet terms still apply; no verified broader redistribution grant",
     "format": "derived TFRecords and augmented shapes; no verified original hierarchy/official val correspondence",
     "status": "requires_access_and_format_verification"},
    {"name": "Binary-symmetry PartNet derivative",
     "url": "https://github.com/kevin-kaixu/partnet-symh",
     "provenance_url": "https://partnet.cs.stanford.edu/",
     "provenance": "directly linked by the PartNet project as the separate Nanjing University/NUDT binary hierarchy effort",
     "license": "original PartNet terms apply; mirror authorization not established",
     "format": "MAT binary-tree ops/boxes/labels/syms; source part mesh indices refer back to original PartNet result_after_merging.json",
     "status": "not_a_compatible_original_mirror"},
]


def _readiness(name, path):
    if path is None:
        return {"status": "missing", "reason": "no local path configured", "path": None}
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "reason": "configured path does not exist", "path": str(path)}
    if path.is_file():
        ready = path.stat().st_size > 0
        return {"status": "ready" if ready else "missing", "path": str(path),
                "bytes": path.stat().st_size, "checked": "file presence/size only", "runtime_verified": False}
    required = {"tiny": ["PartObjaverse-Tiny_semantic.json", "PartObjaverse-Tiny_mesh",
                         "PartObjaverse-Tiny_semantic_gt", "PartObjaverse-Tiny_instance_gt"],
                "qwen3vl": ["config.json"]}.get(name, [])
    missing = [item for item in required if not (path / item).exists()]
    present = any(path.iterdir())
    return {"status": "ready" if present and not missing else "missing", "path": str(path),
            "missing_files": missing, "checked": "layout/presence only", "runtime_verified": False}


def inspect_assets(config):
    """paths maps asset names to authorized local paths; optional output JSON."""
    paths = config.get("paths", {})
    report = {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(),
              "assets": {name: {**entry, **_readiness(name, paths.get(name))} for name, entry in ASSETS.items()},
              "domestic_mirror_check": {"checked_date": "2026-10-22",
                                        "status": "verified_original_format_mirror_entry_available",
                                        "candidates": DOMESTIC_CANDIDATES},
              "partnet_trained_partfield": {"status": "not_released", "reason": "upstream licensing restrictions"}}
    if config.get("output"):
        write_json(config["output"], report)
    return report


def download_partfield(config):
    """Download only the publicly released official Objaverse checkpoint via hf.

    Destination must be explicit. This does not attempt gated PartNet downloads
    or mutate any Python environment. Optional endpoint supports an approved HF
    mirror while preserving the upstream repository and filename.
    """
    destination = Path(config["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    command = [str(config.get("hf", "hf")), "download", "mikaelaangel/partfield-ckpt",
               "model_objaverse.ckpt", "--local-dir", str(destination), "--max-workers", "1"]
    import os
    environment = os.environ.copy()
    if config.get("endpoint"):
        environment["HF_ENDPOINT"] = config["endpoint"]
    completed = subprocess.run(command, env=environment, text=True, capture_output=True,
                               timeout=config.get("timeout_seconds"))
    if completed.returncode:
        raise RuntimeError("official PartField checkpoint download failed: " + completed.stderr[-2000:])
    checkpoint = destination / "model_objaverse.ckpt"
    return {**ASSETS["partfield"], **_readiness("partfield", checkpoint)}


prepare_assets = inspect_assets
