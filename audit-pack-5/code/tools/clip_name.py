"""Name an existing 3-D instance from the photographs, without training anything.

Every previous naming attempt scored a 32-dimensional feature against a text table, and even
with *perfect* ground-truth members it only got 1 of 6 objects right. This tool answers the
other half of the question: can the pictures name these objects at all?

The instance is fixed. We render which pixels each of its Gaussians wins in a handful of
views, crop those boxes out of the *original* photographs (sharper than the reconstruction),
encode each crop with CLIP, average the view embeddings, and compare against CLIP text
embeddings of the class names. No instance feature is involved.

    python tools/clip_name.py --mode gt --scenes ../scratch/scene1.json \
        --gt ../outputs/gt --saga-root <scannet-saga> --output ../outputs/naming_clip_gt.json
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    parser.add_argument("--mode", choices=("gt", "pred"), default="gt")
    parser.add_argument("--predictions", type=Path, default=None,
                        help="prediction directory used when --mode pred")
    parser.add_argument("--min-support", type=int, default=100)
    parser.add_argument("--save-scores", action="store_true",
                        help="store the full 32-class cosine vector, needed for prior fusion")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--minimum", type=int, default=96)
    parser.add_argument("--min-pixels", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    from scipy.spatial import cKDTree
    from PIL import Image

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.render_instances import build_args
    from tools.target_eval import _vertex_instance_classes

    clip = import_clip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device, download_root=str(ROOT.parent / "models/clip"))
    canonical = [str(name) for name in load_taxonomy().canonical_classes]
    prompts = [PROMPTS.get(name, f"a photo of a {name}") for name in canonical]
    with torch.no_grad():
        text = model.encode_text(clip.tokenize(prompts).to(device))
        text = text / text.norm(dim=-1, keepdim=True)

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = args.gt / f"{scene}.npz"
        if not gt_path.is_file():
            continue
        xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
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
                work.append((int(instance), name, members))
        else:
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
                work.append((int(pid), name, members))

        for instance, name, members in work:
            colours = np.zeros((len(xyz), 3), dtype=np.float32)
            colours[members] = 1.0
            override = torch.from_numpy(colours).cuda()
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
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
            embeddings, used = [], []
            for pixels, camera, mask in scored[: args.views]:
                photo = read_photo(photo_dir, camera.image_name)
                if photo is None:
                    continue
                top, left, bottom, right = crop_box(mask, args.margin, args.minimum)
                if bottom - top < 16 or right - left < 16:
                    continue
                crop = Image.fromarray(photo[top:bottom, left:right]).resize(
                    (224, 224), Image.BICUBIC)
                tensor = torch.from_numpy(np.asarray(crop)).permute(2, 0, 1).float().to(device)
                tensor = (tensor / 255.0 - torch.tensor(
                    [0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None]) / torch.tensor(
                    [0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None]
                with torch.no_grad():
                    vector = model.encode_image(tensor.unsqueeze(0))
                embeddings.append((vector / vector.norm(dim=-1, keepdim=True))[0])
                used.append((camera.image_name, pixels))
            if not embeddings:
                rows.append({"scene": scene, "instance": int(instance), "gt_class": name,
                             "clip_top1": None, "views": 0})
                continue
            pooled = torch.stack(embeddings).mean(dim=0)
            pooled = pooled / pooled.norm()
            similarity = (text @ pooled).float().detach().cpu().numpy()
            order = np.argsort(-similarity)
            rows.append({"scene": scene, "instance": int(instance), "gt_class": name,
                         "clip_top1": canonical[int(order[0])],
                         "top3": [[canonical[int(i)], round(float(similarity[i]), 4)]
                                  for i in order[:3]],
                         "views": len(used), "view_names": [name_ for name_, _ in used],
                         "scores": [round(float(value), 5) for value in similarity]
                         if args.save_scores else None,
                         "classes": canonical,
                         "correct": int(canonical[int(order[0])] == name)})
            print(f"{scene} #{instance} {name} -> {canonical[int(order[0])]} "
                  f"({len(used)} 视角)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    correct = sum(row.get("correct", 0) for row in rows)
    args.output.write_text(json.dumps({"rows": rows, "n": len(rows), "correct": correct},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"instances": len(rows), "correct": correct}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
