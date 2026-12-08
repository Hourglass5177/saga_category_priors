"""Name an existing 3-D instance from the photographs, without training anything.

Every previous naming attempt scored a 32-dimensional feature against a text table, and even
with *perfect* ground-truth members it only got 1 of 6 objects right. This tool answers the
other half of the question: can the pictures name these objects at all?

The instance is fixed. We render which pixels each of its Gaussians wins in a handful of
views, crop those boxes out of the *original* photographs (sharper than the reconstruction),
encode each crop with CLIP, average the view embeddings, and compare against CLIP text
embeddings of the class names. No instance feature is involved.

``--mode candidate`` names *every* predicted instance above ``--min-support`` and never
opens a ground-truth file: it is the scoring channel a formal evaluation needs, because
``--mode pred`` picks the instances it names by their ground-truth IoU. With
``--scores-out`` it also writes the class distributions that ``tools/noise_rescue.py
--clip-scores`` consumes, keyed by the ``rescue_blob`` ids a rescue pass stored on its
instances. Ground truth enters only later, in ``tools/target_eval.py``.

    python tools/clip_name.py --mode gt --scenes ../scratch/scene1.json \
        --gt ../outputs/gt --saga-root <scannet-saga> --output ../outputs/naming_clip_gt.json

    python tools/clip_name.py --mode candidate --scenes ../scratch/scenes6f.json \
        --predictions ../outputs/rescued_probe --saga-root <scannet-saga> \
        --scores-out ../outputs/clip_scores.json --output ../outputs/naming_candidate.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
# CLIP's own tokenizer prefers natural phrases over bare SAGA class names
PROMPTS = {
    "power outlet": "a photo of a wall power outlet",
    "light switch": "a photo of a light switch on a wall",
    "telephone": "a photo of a telephone",
    "trash can": "a photo of a trash can",
    "door": "a photo of a door",
}


def import_clip():
    """The clip package imports pkg_resources, which this environment lacks."""
    import packaging

    if "pkg_resources" not in sys.modules:
        shim = types.ModuleType("pkg_resources")
        shim.packaging = packaging
        sys.modules["pkg_resources"] = shim
    import clip

    return clip


def crop_box(mask: np.ndarray, margin: float, minimum: int) -> tuple[int, int, int, int]:
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return 0, 0, 0, 0
    height, width = mask.shape
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(cols.min()), int(cols.max()) + 1
    pad_y = int((bottom - top) * margin)
    pad_x = int((right - left) * margin)
    top, bottom = max(0, top - pad_y), min(height, bottom + pad_y)
    left, right = max(0, left - pad_x), min(width, right + pad_x)
    # grow to a square of at least `minimum` pixels so CLIP sees the object, not a sliver
    side = max(bottom - top, right - left, minimum)
    centre_y, centre_x = (top + bottom) // 2, (left + right) // 2
    top = max(0, centre_y - side // 2)
    left = max(0, centre_x - side // 2)
    return top, left, min(height, top + side), min(width, left + side)


def read_photo(folder: Path, name: str):
    from PIL import Image

    for suffix in ("", ".jpg", ".png", ".JPG"):
        candidate = folder / (Path(name).name + suffix)
        if candidate.is_file():
            return np.asarray(Image.open(candidate).convert("RGB"))
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("gt", "pred", "candidate"), default="gt",
                        help="gt: name ground-truth instances; pred: name only predictions "
                             "whose best GT IoU reaches 0.25 (diagnostic); candidate: name "
                             "every predicted instance above --min-support, no ground truth")
    parser.add_argument("--predictions", type=Path, default=None,
                        help="prediction directory used by --mode pred/candidate")
    parser.add_argument("--min-support", type=int, default=100)
    parser.add_argument("--max-score", type=float, default=None,
                        help="--mode candidate: only name instances whose score is below this")
    parser.add_argument("--other-class", action="store_true",
                        help="add a generic 'other object' text class next to the taxonomy")
    parser.add_argument("--save-scores", action="store_true",
                        help="store the full class cosine vector, needed for prior fusion")
    parser.add_argument("--scores-out", type=Path, default=None,
                        help="with --mode candidate: write the class distributions of the "
                             "rescued blobs (keyed by rescue_blob) for noise_rescue "
                             "--clip-scores")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None,
                        help="ground-truth directory; required by --mode gt/pred, never read "
                             "by --mode candidate")
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--minimum", type=int, default=96)
    parser.add_argument("--min-pixels", type=int, default=80)
    parser.add_argument("--bg-weight", type=float, default=0.5,
                        help="how much of the painted-out context crop to subtract")
    parser.add_argument("--iso", action=argparse.BooleanOptionalAction, default=True,
                        help="render the instance alone so the host does not hide it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode != "candidate" and args.gt is None:
        parser.error("--gt is required for --mode gt/pred")
    if args.mode in ("pred", "candidate") and args.predictions is None:
        parser.error(f"--mode {args.mode} needs --predictions")
    save_scores = args.save_scores or args.scores_out is not None

    import torch
    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    from scipy.spatial import cKDTree
    from PIL import Image

    from category_priors.evaluator import load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.render_instances import build_args

    clip = import_clip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device, download_root=str(ROOT.parent / "models/clip"))
    canonical = [str(name) for name in load_taxonomy().canonical_classes]
    taxonomy_classes = list(canonical)
    if args.other_class:
        canonical.append("object")
        PROMPTS.setdefault("object", "a photo of an object")
    # ensembling a few templates per class is the cheapest accuracy win in CLIP naming: a single
    # prompt is sensitive to wording, and averaging keeps the text side stable across classes
    templates = ("a photo of a {}", "a photo of the {} in a room", "a small {}",
                 "a close-up photo of a {}", "a {} on a surface")
    with torch.no_grad():
        stacked = []
        for name in canonical:
            variants = [PROMPTS.get(name, f"a photo of a {name}")]
            variants += [template.format(name) for template in templates]
            encoded = model.encode_text(clip.tokenize(variants).to(device))
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            average = encoded.mean(dim=0)
            stacked.append(average / average.norm())
        text = torch.stack(stacked)

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    resolution_scales: set = set()
    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = None if args.mode == "candidate" else args.gt / f"{scene}.npz"
        if gt_path is not None and not gt_path.is_file():
            continue
        xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        truth = np.full(len(xyz), -1, dtype=np.int64)
        gt_classes: dict[int, str | None] = {}
        if gt_path is not None:
            from category_priors.evaluator import load_ground_truth_npz
            from tools.target_eval import _vertex_instance_classes

            coords, ground = load_ground_truth_npz(gt_path, scene)
            distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                      workers=-1)
            mapped = np.isfinite(distance)
            truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
            gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, canonical)

        runtime = build_args(root)
        degree = runtime.sh_degree
        with open(runtime.point_cloud_path, "rb") as handle:
            header = handle.read(4096).decode("latin-1")
        if header.count("f_rest_"):
            degree = int(round((header.count("f_rest_") / 3 + 1) ** 0.5)) - 1
        gaussians = GaussianModel(degree)
        gaussians.load_ply(runtime.point_cloud_path)
        cameras = _load_cameras(runtime)
        photo_dir = root / "fastRecon/dense/sparse/0/images"

        if args.mode == "gt":
            work = []
            for instance in sorted(set(truth[truth > 0].tolist())):
                name = gt_classes.get(int(instance))
                if name is None:
                    continue
                members = np.flatnonzero(truth == instance)
                if len(members) < args.min_support:
                    continue
                work.append((int(instance), name, None, members))
        elif args.mode == "pred":
            prediction_path = args.predictions / scene / "output.json"
            if not prediction_path.is_file():
                continue
            payload = json.loads(prediction_path.read_text())
            predicted = np.asarray(payload["point_labels"], dtype=np.int64)
            work = []
            for pid in sorted(set(predicted[predicted >= 0].tolist())):
                members = np.flatnonzero(predicted == pid)
                if len(members) < args.min_support:
                    continue
                best_iou, best_instance = 0.0, None
                for instance in set(truth[members][truth[members] > 0].tolist()):
                    own = truth == instance
                    shared = int(np.count_nonzero(own[members]))
                    union = int(own.sum()) + len(members) - shared
                    iou = shared / max(union, 1)
                    if iou > best_iou:
                        best_iou, best_instance = iou, instance
                if best_iou < 0.25:
                    continue
                name = gt_classes.get(int(best_instance))
                if name is None:
                    continue
                work.append((int(pid), name, None, members))
        else:
            # every predicted instance above --min-support; no ground truth is consulted
            prediction_path = args.predictions / scene / "output.json"
            if not prediction_path.is_file():
                continue
            payload = json.loads(prediction_path.read_text())
            predicted = np.asarray(payload["point_labels"], dtype=np.int64)
            work = []
            for pid in sorted(set(predicted[predicted >= 0].tolist())):
                members = np.flatnonzero(predicted == pid)
                if len(members) < args.min_support:
                    continue
                entry = payload.get("instances", {}).get(str(pid), {})
                if args.max_score is not None and float(entry.get("score", 1.0)) >= args.max_score:
                    continue
                work.append((int(pid), str(entry.get("class", "")),
                             entry.get("rescue_blob"), members))

        for instance, name, blob, members in work:
            row = {"scene": scene, "instance": int(instance)}
            if args.mode == "candidate":
                row["pred_class"] = name
                row["score"] = float(payload["instances"][str(instance)].get("score", 1.0))
                row["rescue_blob"] = blob
            else:
                row["gt_class"] = name
            colours = np.zeros((len(xyz), 3), dtype=np.float32)
            colours[members] = 1.0
            override = torch.from_numpy(colours).cuda()
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            saved_opacity = None
            if args.iso:
                # isolate the instance: with the host still rendered it hides the fragment, so
                # the silhouette would be the host's and the crop would show host pixels
                keep = torch.zeros(len(xyz), 1, device="cuda",
                                   dtype=gaussians._opacity.dtype)
                keep[torch.from_numpy(np.asarray(members)).cuda()] = 1.0
                saved_opacity = gaussians._opacity.data.clone()
                gaussians._opacity.data = torch.where(
                    keep.bool(), saved_opacity, torch.full_like(saved_opacity, -30.0))
            scored = []
            with torch.no_grad():
                for camera in cameras:
                    rendered = render(camera, gaussians, runtime, background,
                                      override_color=override)["render"]
                    mask = rendered[0].detach().cpu().numpy() > 0.6
                    pixels = int(mask.sum())
                    if pixels >= args.min_pixels:
                        scored.append((pixels, camera, mask))
            scored.sort(key=lambda item: -item[0])
            if saved_opacity is not None:
                gaussians._opacity.data = saved_opacity
            embeddings, used, pending, pending_bg = [], [], [], []
            for pixels, camera, mask in scored[: args.views]:
                photo = read_photo(photo_dir, camera.image_name)
                if photo is None:
                    continue
                top, left, bottom, right = crop_box(mask, args.margin, args.minimum)
                if photo.shape[:2] != mask.shape:
                    # the photograph can be larger than the training resolution: map the
                    # render-space box (and mask) into photo pixels instead of cutting the
                    # same pixel indices out of a differently sized image
                    sy, sx = photo.shape[0] / mask.shape[0], photo.shape[1] / mask.shape[1]
                    resolution_scales.add((round(sy, 3), round(sx, 3)))
                    rows_index = np.minimum((np.arange(photo.shape[0]) / sy).astype(int),
                                            mask.shape[0] - 1)
                    cols_index = np.minimum((np.arange(photo.shape[1]) / sx).astype(int),
                                            mask.shape[1] - 1)
                    mask = mask[rows_index][:, cols_index]
                    top, bottom = int(top * sy), int(bottom * sy)
                    left, right = int(left * sx), int(right * sx)
                if bottom - top < 16 or right - left < 16:
                    continue
                crop = Image.fromarray(photo[top:bottom, left:right]).resize(
                    (224, 224), Image.BICUBIC)
                tensor = torch.from_numpy(np.asarray(crop)).permute(2, 0, 1).float().to(device)
                tensor = (tensor / 255.0 - torch.tensor(
                    [0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None]) / torch.tensor(
                    [0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None]
                pending.append(tensor)
                # same crop with the instance's pixels painted out: encoding this and subtracting
                # removes the "it is on a table" evidence that drags every fragment toward the
                # host class
                context = photo[top:bottom, left:right].copy()
                local = mask[top:bottom, left:right]
                if local.any() and (~local).any():
                    context[local] = context[~local].mean(axis=0).astype(context.dtype)
                    backdrop = Image.fromarray(context).resize((224, 224), Image.BICUBIC)
                    bg_tensor = torch.from_numpy(np.asarray(backdrop)).permute(2, 0, 1).float().to(device)
                    bg_tensor = (bg_tensor / 255.0 - torch.tensor(
                        [0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None]) / torch.tensor(
                        [0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None]
                    pending_bg.append(bg_tensor)
                else:
                    pending_bg.append(torch.zeros_like(tensor))
                used.append((camera.image_name, pixels))
            if pending:
                # one forward pass per 64 crops instead of per crop: the per-view loop was
                # leaving the GPU idle between single-image calls
                with torch.no_grad():
                    batch = torch.stack(pending)
                    encoded = torch.cat([model.encode_image(batch[start:start + 64])
                                         for start in range(0, len(batch), 64)])
                    encoded = encoded / encoded.norm(dim=-1, keepdim=True)
                    if pending_bg:
                        batch_bg = torch.stack(pending_bg)
                        encoded_bg = torch.cat([model.encode_image(batch_bg[start:start + 64])
                                                for start in range(0, len(batch_bg), 64)])
                        encoded_bg = encoded_bg / encoded_bg.norm(dim=-1, keepdim=True)
                        encoded = encoded - args.bg_weight * encoded_bg
                        encoded = encoded / encoded.norm(dim=-1, keepdim=True)
                embeddings.extend(encoded)
            if not embeddings:
                row.update({"clip_top1": None, "views": 0})
                rows.append(row)
                continue
            pooled = torch.stack(embeddings).mean(dim=0)
            pooled = pooled / pooled.norm()
            similarity = (text @ pooled).float().detach().cpu().numpy()
            order = np.argsort(-similarity)
            logits = 100.0 * similarity
            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum()
            # per-view votes: how often the individual view agrees with the pooled top-1, which
            # is what the stability confidence measures downstream
            per_view = []
            for vector, (view_name, _) in zip(embeddings, used):
                view_scores = (text @ vector).float().detach().cpu().numpy()
                pick = int(np.argmax(view_scores))
                per_view.append({"view": view_name, "top1": canonical[pick],
                                 "cos": round(float(view_scores[pick]), 4)})
            row.update({
                "clip_top1": canonical[int(order[0])],
                "top3": [[canonical[int(i)], round(float(similarity[i]), 4)]
                         for i in order[:3]],
                "probs": [round(float(value), 5) for value in probs],
                "views": len(used), "view_names": [name_ for name_, _ in used],
                "view_votes": per_view,
                "scores": [round(float(value), 5) for value in similarity]
                if save_scores else None,
                "classes": canonical})
            if args.mode != "candidate":
                row["correct"] = int(canonical[int(order[0])] == name)
            rows.append(row)
            print(f"{scene} #{instance} {name} -> {canonical[int(order[0])]} "
                  f"({len(used)} 视角)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "rows": rows,
        "n": len(rows),
        "mode": args.mode,
        "meta": {
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "git_head": git_head(),
            "argv": sys.argv,
            "predictions": str(args.predictions) if args.predictions is not None else None,
            "scenes": str(args.scenes),
            "saga_root": str(args.saga_root),
            "gt": str(args.gt) if args.gt is not None else None,
            "views": args.views,
            "min_support": args.min_support,
            "min_pixels": args.min_pixels,
            "bg_weight": args.bg_weight,
            "iso": args.iso,
            "save_scores": save_scores,
            "max_score": args.max_score,
            "other_class": args.other_class,
            "taxonomy_classes": taxonomy_classes,
            "photo_to_render_scales": sorted(resolution_scales),
        },
    }
    if args.mode != "candidate":
        summary["correct"] = sum(row.get("correct", 0) for row in rows)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"instances": len(rows), "mode": args.mode,
                      "correct": summary.get("correct")}))

    if args.scores_out is not None:
        scored: dict[str, dict[str, dict]] = {}
        for row in rows:
            if row.get("rescue_blob") is None or not row.get("scores"):
                continue
            scored.setdefault(row["scene"], {})[str(int(row["rescue_blob"]))] = {
                "classes": row["classes"], "scores": row["scores"]}
        args.scores_out.parent.mkdir(parents=True, exist_ok=True)
        args.scores_out.write_text(json.dumps(scored, ensure_ascii=False), encoding="utf-8")
        if not scored:
            print("warning: --scores-out found no instance carrying a rescue_blob",
                  file=sys.stderr)
        print(json.dumps({"scored_blobs": sum(len(blobs) for blobs in scored.values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
