"""先验修边 vs 基线：挑 IoU 变化最大的小物体，投到真实照片上对比（只读）

每个小物体真值（SAGA20 类、>= 100 顶点、对角线 <= 0.886 m）取基线 B 和修边后同类预测的最佳顶点 IoU；
按变化挑例子；每个例子在 120 张照片里挑"可见比例 x 画面大小"最高的一张；把可见顶点（真值网格深度缓冲
判遮挡，容差 5 cm）投到照片上：真值绿色、基线红色、修边蓝色，后两栏叠真值轮廓。

    python viz_refine.py <B> <修边> <gt_dir> <saga_root> <scenes_half> <scenes.json> <out_dir> [IoU 变化阈值：全画]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W = Path("/mnt/data/3dgs-research/project/work/scale/saga-restart")
sys.path.insert(0, str(W))
sys.path.insert(0, str(W / "tools"))
from category_priors.evaluator import load_ground_truth_npz, obb_diagonal  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tail_ap import load  # noqa: E402

DOWN, TOL = 4, 0.05
CN = {"socket": "插座", "switch": "开关", "phone": "手机", "cup": "杯子", "speaker": "音箱", "trash can": "垃圾桶",
      "chair": "椅子", "book": "书", "plant": "植物", "painting": "画", "lamp": "台灯", "cabinet": "柜子"}


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cams(sparse: Path):
    cam = [l.split() for l in (sparse / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")][0]
    w, h, fx, fy, cx, cy = int(cam[2]), int(cam[3]), *map(float, cam[4:8])
    lines = [l for l in (sparse / "images.txt").read_text().splitlines() if not l.startswith("#")]
    frames = []
    for l in lines[::2]:
        p = l.split()
        if len(p) < 10:
            continue
        frames.append((p[9], qvec2rot(list(map(float, p[1:5]))), np.array(list(map(float, p[5:8])))))
    return (w, h, fx, fy, cx, cy), frames


def project(pts, R, t, cam):
    w, h, fx, fy, cx, cy = cam
    c = pts @ R.T + t
    z = c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * c[:, 0] / z + cx
        v = fy * c[:, 1] / z + cy
    ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, ok


def zbuffer(occ, R, t, cam):
    w, h = cam[0] // DOWN, cam[1] // DOWN
    u, v, z, ok = project(occ, R, t, cam)
    ui, vi, zi = (u[ok] / DOWN).astype(int), (v[ok] / DOWN).astype(int), z[ok]
    buf = np.full(h * w, np.inf)
    order = np.argsort(-zi)
    buf[(vi * w + ui)[order]] = zi[order]
    buf = buf.reshape(h, w)
    pad = np.pad(buf, 1, constant_values=np.inf)
    return np.min(np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), 0)


def visible(pts, R, t, cam, buf):
    u, v, z, ok = project(pts, R, t, cam)
    idx = np.nonzero(ok)[0]
    d = buf[(v[idx] / DOWN).astype(int), (u[idx] / DOWN).astype(int)]
    ok[idx] = z[idx] <= d + TOL
    return u, v, z, ok


def splat(u, v, z, ok, shape, fx):
    """投影点画成区域：每点按 1 cm 的屏幕半径画方块（近处顶点稀，画大些），再闭运算补上点间空隙。"""
    from scipy.ndimage import binary_closing
    m = np.zeros(shape, bool)
    r_all = np.clip(np.round(fx * 0.01 / z[ok]), 1, 8).astype(int)
    ui, vi = u[ok].astype(int), v[ok].astype(int)
    for r in np.unique(r_all):
        sel = r_all == r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                m[np.clip(vi[sel] + dy, 0, shape[0] - 1), np.clip(ui[sel] + dx, 0, shape[1] - 1)] = True
    return binary_closing(m, structure=np.ones((3, 3), bool), iterations=2)


def outline(m):
    e = m.copy()
    e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
    o = m & ~e
    o2 = o.copy()
    o2[1:] |= o[:-1]; o2[:, 1:] |= o[:, :-1]
    return o2


def overlay(img, mask, color, alpha=0.5, edge=None):
    a = img.astype(float)
    a[mask] = a[mask] * (1 - alpha) + np.array(color) * alpha
    if edge is not None:
        a[edge] = (40, 230, 60)
    return a.astype(np.uint8)


def iou(a, b):
    i = np.count_nonzero(a & b)
    return i / max(np.count_nonzero(a | b), 1), i / max(np.count_nonzero(b), 1), i / max(np.count_nonzero(a), 1)


def best(gt_mask, cls, preds):
    out = (0.0, 0.0, 0.0, None)
    for p in preds:
        if p.class_id != cls:
            continue
        r = iou(gt_mask, p.mask)
        if r[0] > out[0]:
            out = (*r, p.mask)
    return out


def main() -> int:
    b_dir, r_dir, gt_dir, saga_root, half, scenes_json, out = map(Path, sys.argv[1:8])
    out.mkdir(parents=True, exist_ok=True)
    names = [c.lower() for c in load_taxonomy().canonical_classes]
    scenes = json.loads(scenes_json.read_text())["scenes"]
    rows, keep = [], {}
    for s in scenes:
        gt, pb, _ = load(gt_dir, b_dir, saga_root, [s], 0.05, 0.80)
        _, pr, _ = load(gt_dir, r_dir, saga_root, [s], 0.05, 0.80)
        g = gt[0]
        for iid in np.unique(g.instance):
            if iid < 0:
                continue
            m = g.instance == iid
            cls = int(g.semantic[m][0])
            if cls < 0 or m.sum() < 100 or obb_diagonal(g.coords[m]) > 0.886:
                continue
            ib, ir = best(m, cls, pb), best(m, cls, pr)
            if abs(ir[0] - ib[0]) < 1e-9:
                continue
            rows.append({"scene": s, "instance": int(iid), "class": names[cls], "iou_b": ib[0], "iou_r": ir[0],
                         "prec_b": ib[1], "rec_b": ib[2], "prec_r": ir[1], "rec_r": ir[2]})
            keep[(s, int(iid))] = tuple(None if x is None else np.nonzero(x)[0] for x in (m, ib[3], ir[3]))
        print(s, "changed", sum(r["scene"] == s for r in rows), flush=True)
    rows.sort(key=lambda r: r["iou_r"] - r["iou_b"], reverse=True)
    pick, per = [], {}
    for r in rows:                       # 变好的：每类最多 2 个，共 10 个
        if r["iou_r"] - r["iou_b"] < 0.05 or len([p for p in pick if p["kind"] == "好"]) >= 10:
            continue
        if per.get(r["class"], 0) >= 2:
            continue
        per[r["class"]] = per.get(r["class"], 0) + 1
        pick.append({**r, "kind": "好"})
    per = {}
    for r in reversed(rows):              # 变差的：每类最多 2 个，共 5 个
        if r["iou_b"] - r["iou_r"] < 0.05 or len([p for p in pick if p["kind"] == "差"]) >= 5:
            continue
        if per.get(r["class"], 0) >= 2:
            continue
        per[r["class"]] = per.get(r["class"], 0) + 1
        pick.append({**r, "kind": "差"})
    if len(sys.argv) > 8:                 # 给了阈值：IoU 变化 >= 阈值的全部画出来
        thr = float(sys.argv[8])
        pick = [{**r, "kind": "好" if r["iou_r"] > r["iou_b"] else "差"} for r in rows if abs(r["iou_r"] - r["iou_b"]) >= thr]
    n_up = sum(r["iou_r"] > r["iou_b"] for r in rows)
    print(f"变化的小物体 {len(rows)}：变好 {n_up}，变差 {len(rows) - n_up}", flush=True)

    rng = np.random.default_rng(0)
    for k, p in enumerate(pick):
        s = p["scene"]
        coords, _ = load_ground_truth_npz(gt_dir / f"{s}.npz", s)
        occ = coords if len(coords) <= 1_500_000 else coords[rng.choice(len(coords), 1_500_000, replace=False)]
        m, mb, mr = keep[(s, p["instance"])]
        sparse = half / s / "fastRecon/dense/sparse/0"
        cam, frames = read_cams(sparse)
        union = np.unique(np.concatenate([x for x in (m, mb, mr) if x is not None]))
        best_f, best_score = None, -1.0
        for need in (0.95, 0.6):          # 真值完整在画面里优先，找不到再放宽
            for name, R, t in frames:         # 真值要完整在画面里；按"三者并集的可见比例 x 画面大小"挑
                u, v, z, ok = project(coords[m], R, t, cam)
                if ok.mean() < need:
                    continue
                buf = zbuffer(occ, R, t, cam)
                u, v, z, vis = visible(coords[m], R, t, cam, buf)
                if vis.sum() < 20:
                    continue
                diag = np.hypot(np.ptp(u[vis]), np.ptp(v[vis]))
                vu = visible(coords[union], R, t, cam, buf)[3].mean()
                score = vis.mean() * vu * min(1.0, diag / 150.0)
                if score > best_score:
                    best_f, best_score = (name, R, t, buf), score
            if best_f is not None:
                break
        if best_f is None:
            print("no frame", s, p["instance"]); continue
        name, R, t, buf = best_f
        img = np.asarray(Image.open(sparse / "images" / name).convert("RGB"))
        shape = img.shape[:2]
        masks = []
        for mm in (m, mb, mr):
            if mm is None:
                masks.append(np.zeros(shape, bool)); continue
            u, v, z, vis = visible(coords[mm], R, t, cam, buf)
            masks.append(splat(u, v, z, vis, shape, cam[2]))
        ys, xs = np.nonzero(masks[0])
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half_size = max(np.ptp(ys), np.ptp(xs)) * 1.4 + 30
        for mm in masks[1:]:              # 预测跑出去太远时适当放大，但最多到真值的 3 倍
            yy, xx = np.nonzero(mm)
            if len(yy):
                ext = max(abs(yy - cy).max(), abs(xx - cx).max()) + 15
                half_size = max(half_size, min(ext, max(np.ptp(ys), np.ptp(xs)) * 3))
        y0, y1 = int(max(cy - half_size, 0)), int(min(cy + half_size, shape[0]))
        x0, x1 = int(max(cx - half_size, 0)), int(min(cx + half_size, shape[1]))
        edge = outline(masks[0])
        panels = [img, overlay(img, masks[0], (40, 230, 60), 0.55),
                  overlay(img, masks[1], (235, 50, 50), 0.55, edge), overlay(img, masks[2], (40, 110, 255), 0.55, edge)]
        tiles = [Image.fromarray(pp[y0:y1, x0:x1]).resize((320, int(320 * (y1 - y0) / max(x1 - x0, 1)))) for pp in panels]
        hgt = max(t_.height for t_ in tiles)
        canvas = Image.new("RGB", (4 * 320 + 3 * 6, hgt), (255, 255, 255))
        for j, t_ in enumerate(tiles):
            canvas.paste(t_, (j * 326, 0))
        fn = f"{k:02d}-{p['kind']}-{p['class'].replace(' ', '_')}-{s}-{p['instance']}.jpg"
        canvas.save(out / fn, quality=88)
        p.update({"file": fn, "frame": name, "cn": CN.get(p["class"], p["class"])})
        print(fn, f"{p['iou_b']:.2f} -> {p['iou_r']:.2f}", flush=True)
    (out / "examples.json").write_text(json.dumps({"n_changed": len(rows), "n_up": n_up, "rows": rows, "pick": pick},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print("VIZDONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
