"""Run SAM-V's own every-object mode and write the masks in the layout the rest of the code reads.

All previous SAM-V work in this project drove the model from ground truth: ``run_samv_probe.py``
opens a coverage file, walks the GT instances and prompts at the object's brightest pixel. That
measured the model, not a method. SAM-V ships an automatic front end -- a prompt grid per frame,
one SAM-V call per prompt group, then panoramic NMS (``SamVGGTAutomaticMaskGenerator``) -- which
this tool simply runs on a scene and dumps.

The output is deliberately the same layout ``run_amg.py`` produces, so the existing chain works
unchanged:

    samsv_propose.py  ->  masks/<scene>/<frame>.pt
                      ->  render_mask_members.py  (3-D lift, renderer-based)
                      ->  seed_proposer.py --source amg
                      ->  seed_eval.py / grow_from_masks.py

Thresholds are passed in because SAM-V's IoU head scores its own training data, not ScanNet
frames: with the SAM defaults (0.86 / 0.92) every mask is filtered out, and the measured range
on our frames tops out near 0.62.

Run under the SAM-V environment (it needs VGGT + the SAM-HQ submodule):

    <samv>/venv/bin/python tools/samsv_propose.py --scenes ../scenes_small.json \
        --saga-root <scannet-saga> --samv-root /mnt/data/wly/SAM-V \
        --sam-v-ckpt /mnt/data/wly/SAM-V/checkpoints/sam_v_stage2.pth \
        --frames 4 --points-per-side 6 --output ../outputs/seeds/samsv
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


def pick_frames(folder: Path, count: int) -> list[Path]:
    """Evenly spaced frames, so one scene does not hand us four nearly identical views."""
    paths = sorted(folder.glob("*.jpg")) or sorted(folder.glob("*.png"))
    if not paths or count <= 0:
        return []
    stride = max(1, len(paths) // count)
    return paths[::stride][:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--samv-root", type=Path, default=Path("/mnt/data/wly/SAM-V"))
    parser.add_argument("--sam-v-ckpt", type=Path,
                        default=Path("/mnt/data/wly/SAM-V/checkpoints/sam_v_stage2.pth"))
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--points-per-side", type=int, default=6)
    parser.add_argument("--points-per-batch", type=int, default=16)
    parser.add_argument("--pred-iou", type=float, default=0.15)
    parser.add_argument("--stability", type=float, default=0.30)
    parser.add_argument("--box-nms", type=float, default=0.7)
    parser.add_argument("--min-mask-pixels", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="stop after N scenes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from PIL import Image

    sys.path.insert(0, str(args.samv_root))
    sys.path.insert(0, str(args.samv_root / "submodules/sam-hq"))
    sys.path.insert(0, str(args.samv_root / "submodules/vggt"))
    from benchmarks.compare_baseline_sam2 import load_samvggt_checkpoint  # noqa: E402
    from masks.automatic_mask_generator import SamVGGTAutomaticMaskGenerator  # noqa: E402
    from model.sam_vggt_model import build_sam_vggt  # noqa: E402

    device = torch.device("cuda")
    model = build_sam_vggt(
        device=str(device), sam_model_type="vit_h",
        sam_checkpoint=str(args.samv_root / "submodules/sam-hq/checkpoints/sam_vit_h_4b8939.pth"),
        vggt_checkpoint=str(args.samv_root / "submodules/vggt/checkpoints/model.pt"))
    load_samvggt_checkpoint(model, str(args.sam_v_ckpt), device)
    model.eval()

    generator = SamVGGTAutomaticMaskGenerator(
        model=model, points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch, pred_iou_thresh=args.pred_iou,
        stability_score_thresh=args.stability, box_nms_thresh=args.box_nms,
        output_mode="binary_mask")

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.limit:
        scenes = scenes[: args.limit]
    summary = []
    for scene in scenes:
        folder = args.saga_root / scene / "fastRecon/dense/sparse/0/images"
        frames = pick_frames(folder, args.frames)
        if len(frames) < 2:
            summary.append({"scene": scene, "status": "too_few_frames"})
            continue
        batch = torch.stack([
            torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float()
            for path in frames])
        with torch.no_grad():
            try:
                annotations = generator.generate(batch, prompt_frame_idx=None, prompt_groups=None)
            except RuntimeError as error:      # out of memory on a shared GPU
                torch.cuda.empty_cache()
                summary.append({"scene": scene, "status": "inference_error",
                                "error": str(error)[:160]})
                continue
        stems = [path.stem for path in frames]
        per_frame: dict[str, list[np.ndarray]] = {stem: [] for stem in stems}
        kept = 0
        for annotation in annotations:
            views = annotation.get("per_view_masks") or {}
            carried = False
            for index, mask in views.items():
                array = np.asarray(mask, dtype=bool)
                if array.sum() < args.min_mask_pixels:
                    continue
                per_frame[stems[int(index)]].append(array)
                carried = True
            kept += int(carried)
        scene_dir = args.output / "masks" / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for stem, masks in per_frame.items():
            if not masks:
                continue
            shapes = {mask.shape for mask in masks}
            if len(shapes) != 1:
                continue
            torch.save(torch.from_numpy(np.stack(masks)), scene_dir / f"{stem}.pt")
            written += 1
        summary.append({"scene": scene, "status": "ok", "frames": len(frames),
                        "annotations": len(annotations), "kept": kept,
                        "frames_written": written})
        print(f"{scene}: {len(annotations)} annotations, {kept} with masks, "
              f"{written} frames written", flush=True)
        torch.cuda.empty_cache()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps({"frames_per_scene": args.frames,
                    "points_per_side": args.points_per_side,
                    "pred_iou": args.pred_iou, "stability": args.stability,
                    "scenes": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = [row for row in summary if row["status"] == "ok"]
    print(json.dumps({"scenes": len(ok),
                      "annotations": sum(row["annotations"] for row in ok)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
