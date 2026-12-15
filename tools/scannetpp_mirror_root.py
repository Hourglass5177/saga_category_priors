"""把从镜像取下来的 ScanNet++ 文件拼成官方目录结构，供 scannetpp_gt.py / scannetpp_scene_prep.py 直接读。

镜像里没有 segments.json：ScanNet++ 的 segments_anno.json 里 segGroups 的 "segments" 就是顶点编号，
已用现有两个场景核对过（与官方数据建的 gt_raw 顶点、实例、无标注顶点完全一致），所以这里写恒等映射。
mesh 用 mesh_aligned_0.05_semantic.ply（顶点与 mesh_aligned_0.05.ply 相同，同样核对过坐标逐位一致）。

    python tools/scannetpp_mirror_root.py --anno <镜像标注根> --iphone <镜像 iPhone 根> --out <raw-root> --sid a b c
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def vertex_count(ply: Path) -> int:
    with ply.open("rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.strip() == b"end_header":
                break
    raise ValueError(f"{ply}: no vertex count in header")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anno", type=Path, required=True, help="含 data/<sid>/scans 与 metadata 的目录")
    parser.add_argument("--iphone", type=Path, default=None, help="含 data/<sid>/iphone 的目录（只建真值时可省）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sid", nargs="+", required=True)
    args = parser.parse_args()

    link(args.anno / "metadata", args.out / "metadata")
    for sid in args.sid:
        scans = args.anno / "data" / sid / "scans"
        dst = args.out / "data" / sid
        mesh = scans / "mesh_aligned_0.05_semantic.ply"
        link(mesh, dst / "scans/mesh_aligned_0.05.ply")
        link(scans / "segments_anno.json", dst / "scans/segments_anno.json")
        segments = dst / "scans/segments.json"
        if not segments.is_file():
            n = vertex_count(mesh)
            segments.write_text(json.dumps({"segIndices": list(range(n))}), encoding="utf-8")
        if args.iphone is not None:
            for name in ("rgb.mkv", "pose_intrinsic_imu.json"):
                link(args.iphone / "data" / sid / "iphone" / name, dst / "iphone" / name)
        print(sid, "ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
