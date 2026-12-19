"""换一种取帧，小物体能被看到多少？（只读：真值网格 + 整段视频位姿）

对每个小物体真值（与 small_loss_buckets 同口径：SAGA20 类、>= 100 顶点、PCA 包围盒对角线 <= 0.886 m），
在给定的帧集合里数"看清"的帧数：
  - 遮挡用真值网格顶点在低分辨率深度缓冲里判（最近深度做 3x3 最小值滤波填缝，容差 5 cm）；
  - 一帧算"看到"：该物体 >= 30% 顶点未被遮挡、在画面里；
  - 一帧算"看清"：在"看到"的基础上，可见顶点在全分辨率画面上的外接框对角线 >= 40 像素。
帧集合：
  current   当时用的帧（准备报告里的 selected_indices）
  even120   整段视频均匀取 120 帧
  even240   整段视频均匀取 240 帧
  stride10  整段视频每 10 帧取 1 帧

    python tools/frame_coverage.py --gt <gt_dir> --mirror <mirror/anno/scannet++/data> \
        --prepared <prepared_val50/scenes> --buckets lb-val50.json --scenes s.json --output out.json [--jobs 12]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WIDTH, HEIGHT = 1920, 1440
DOWN = 8                      # 深度缓冲 240 x 180
TOL = 0.05
MIN_VISIBLE = 0.30
MIN_DIAG_PX = 40.0
OCCLUDER_POINTS = 1_500_000


def frame_sets(n: int, current: list[int]) -> dict[str, list[int]]:
    return {
        "current": sorted(set(current)),
        "even120": sorted(set(np.linspace(0, n - 1, 120).round().astype(int).tolist())),
        "even240": sorted(set(np.linspace(0, n - 1, 240).round().astype(int).tolist())),
        "stride10": list(range(0, n, 10)),
    }


def scene_coverage(job: tuple) -> dict:
    scene, gt_path, mesh_dir, report_path = job
    from category_priors.evaluator import load_ground_truth_npz, obb_diagonal

    coords, gt = load_ground_truth_npz(gt_path, scene)
    small = []
    for iid in np.unique(gt.instance):
        if iid < 0:
            continue
        m = gt.instance == iid
        sem = int(gt.semantic[m][0])
        if sem < 0 or m.sum() < 100 or obb_diagonal(coords[m]) > 0.886:
            continue
        small.append((int(iid), sem, np.nonzero(m)[0]))

    poses = json.loads((mesh_dir / "iphone/pose_intrinsic_imu.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in poses if k.startswith("frame_"))
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    current = report["video"]["selected_indices"]
    sets = frame_sets(len(keys), current)
    needed = sorted(set().union(*sets.values()))

    rng = np.random.default_rng(0)
    occ = coords if len(coords) <= OCCLUDER_POINTS else coords[rng.choice(len(coords), OCCLUDER_POINTS, replace=False)]
    w, h = WIDTH // DOWN, HEIGHT // DOWN
    obj_idx = np.concatenate([v for _, _, v in small]) if small else np.zeros(0, int)
    obj_of = np.concatenate([np.full(len(v), j) for j, (_, _, v) in enumerate(small)]) if small else np.zeros(0, int)
    obj_pts = coords[obj_idx]
    n_obj = len(small)
    lens = np.array([len(v) for _, _, v in small])

    seen = {}     # 帧号 -> (看到 bool[n_obj], 看清 bool[n_obj])
    for fi in needed:
        entry = poses[keys[fi]]
        c2w = np.asarray(entry["aligned_pose"], np.float64)
        K = np.asarray(entry["intrinsic"], np.float64)
        w2c = np.linalg.inv(c2w)
        R, t = w2c[:3, :3], w2c[:3, 3]
        cam = occ @ R.T + t
        z = cam[:, 2]
        ok = z > 0.05
        cam, z = cam[ok], z[ok]
        u = (K[0, 0] * cam[:, 0] / z + K[0, 2]) / DOWN
        v = (K[1, 1] * cam[:, 1] / z + K[1, 2]) / DOWN
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ui, vi, zi = u[inside].astype(int), v[inside].astype(int), z[inside]
        buf = np.full(h * w, np.inf)
        order = np.argsort(-zi)
        buf[(vi * w + ui)[order]] = zi[order]
        buf = buf.reshape(h, w)
        pad = np.pad(buf, 1, constant_values=np.inf)
        buf = np.min(np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), 0)

        camo = obj_pts @ R.T + t
        zo = camo[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uo = K[0, 0] * camo[:, 0] / zo + K[0, 2]
            vo = K[1, 1] * camo[:, 1] / zo + K[1, 2]
        vis = (zo > 0.05) & (uo >= 0) & (uo < WIDTH) & (vo >= 0) & (vo < HEIGHT)
        idx = np.nonzero(vis)[0]
        d = buf[(vo[idx] / DOWN).astype(int), (uo[idx] / DOWN).astype(int)]
        vis[idx] = zo[idx] <= d + TOL
        frac = np.bincount(obj_of[vis], minlength=n_obj) / np.maximum(lens, 1)
        look = frac >= MIN_VISIBLE
        clear = np.zeros(n_obj, bool)
        for j in np.nonzero(look)[0]:
            sel = vis & (obj_of == j)
            du = uo[sel].max() - uo[sel].min()
            dv = vo[sel].max() - vo[sel].min()
            clear[j] = np.hypot(du, dv) >= MIN_DIAG_PX
        seen[fi] = (look, clear)

    rows = []
    for j, (iid, sem, _) in enumerate(small):
        row = {"scene": scene, "instance": iid, "sem": sem, "n_vertices": int(lens[j])}
        for name, frames in sets.items():
            row[f"{name}_look"] = int(sum(seen[f][0][j] for f in frames))
            row[f"{name}_clear"] = int(sum(seen[f][1][j] for f in frames))
        rows.append(row)
    return {"scene": scene, "n_frames_video": len(keys), "rows": rows,
            "set_sizes": {k: len(v) for k, v in sets.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "mirror", "prepared", "buckets", "scenes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--min-frames", type=int, default=3)
    args = parser.parse_args()

    from category_priors.taxonomy import load_taxonomy

    names = [c.lower() for c in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    buckets = json.loads(args.buckets.read_text(encoding="utf-8"))["rows"]
    by_scene: dict[str, list] = {}
    for r in buckets:
        by_scene.setdefault(r["scene"], []).append(r)

    jobs = [(s, args.gt / f"{s}.npz", args.mirror / s, args.prepared / s / "scannetpp_prep_report.json")
            for s in scenes]
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for res in pool.map(scene_coverage, jobs):
            b = by_scene.get(res["scene"], [])
            if len(b) != len(res["rows"]):
                raise SystemExit(f"{res['scene']}: 分桶 {len(b)} 个，覆盖 {len(res['rows'])} 个，对不上")
            for r, br in zip(res["rows"], b):
                if names[r["sem"]] != br["class"] or r["n_vertices"] != br["n_vertices"]:
                    raise SystemExit(f"{res['scene']}: 物体顺序对不上 {r} {br}")
                r["class"], r["bucket"] = br["class"], br["bucket"]
            results.append(res)
            print(res["scene"], res["n_frames_video"], res["set_sizes"], flush=True)

    rows = [r for res in results for r in res["rows"]]
    order = ["已找到", "合并后丢", "过大", "过小", "错位", "叫错类", "没有"]
    summary = {}
    for crit in ("look", "clear"):
        for name in ("current", "even120", "even240", "stride10"):
            key = f"{name}_{crit}"
            c = Counter(r["bucket"] for r in rows if r[key] >= args.min_frames)
            summary[key] = {b: c.get(b, 0) for b in order}
            summary[key]["合计"] = sum(c.values())
    total = Counter(r["bucket"] for r in rows)
    report = {"n_small": len(rows), "bucket_totals": {b: total.get(b, 0) for b in order},
              "min_frames": args.min_frames, "seen_by_bucket": summary,
              "video_frames": {res["scene"]: res["n_frames_video"] for res in results}, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "video_frames")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
