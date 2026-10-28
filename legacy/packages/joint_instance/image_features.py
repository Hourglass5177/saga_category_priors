"""Optional frozen full-image features; no GT boxes, old clusters or object crops."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def extract_features(images: Path, encoder: Path, output: Path, *, device: str = "cpu",
                     short_side: int = 518) -> None:
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(str(encoder), local_files_only=True)
    model = AutoModel.from_pretrained(str(encoder), local_files_only=True).to(device).eval()
    if model.config.model_type != "dinov2":
        raise ValueError("This patch-grid adapter supports DINOv2 without register tokens")
    model.requires_grad_(False)
    patch = model.config.patch_size
    output.mkdir(parents=True, exist_ok=True)
    for image_path in sorted(images.iterdir()):
        if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        path = output / (image_path.stem + ".npy")
        if path.exists():
            raise FileExistsError(path)
        image = Image.open(image_path).convert("RGB")
        scale = short_side / min(image.size)
        width, height = [max(patch, round(size * scale / patch) * patch) for size in image.size]
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        inputs = processor(images=image, return_tensors="pt", do_resize=False, do_center_crop=False)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            tokens = model(**inputs).last_hidden_state[0, 1:]
        if tokens.shape[0] != (height // patch) * (width // patch):
            raise ValueError("Encoder output does not match the full image patch grid")
        features = tokens.reshape(height // patch, width // patch, -1).float().cpu().numpy()
        np.save(path, features)
        print(json.dumps({"image": image_path.name, "grid": list(features.shape)}), flush=True)
    (output / "encoder.json").write_text(json.dumps({"encoder": str(encoder), "frozen": True,
        "model_type": model.config.model_type, "short_side": short_side, "crop": False}, indent=2))


def generate_proposals(images: Path, checkpoint: Path, output: Path, *, model_type: str = "vit_h",
                       points_per_side: int = 16, device: str = "cpu") -> None:
    """One common grid per full image, all SAM alternatives per prompt retained."""
    from segment_anything import SamPredictor, sam_model_registry
    if points_per_side < 1:
        raise ValueError("points_per_side must be positive")
    model = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device).eval()
    model.requires_grad_(False)
    predictor = SamPredictor(model)
    output.mkdir(parents=True, exist_ok=True)
    grid = (np.arange(points_per_side) + .5) / points_per_side
    unit = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        destination = output / (path.stem + ".npz")
        if destination.exists():
            raise FileExistsError(destination)
        image = np.asarray(Image.open(path).convert("RGB"))
        groups, masks, scores = [], [], []
        with torch.inference_mode():
            predictor.set_image(image)
            points = torch.from_numpy(unit * [image.shape[1], image.shape[0]]).float().to(device)
            points = predictor.transform.apply_coords_torch(points, image.shape[:2])
            for index in range(0, len(points), 8):
                batch = points[index:index+8]
                prediction, confidence, _ = predictor.predict_torch(batch[:, None],
                    torch.ones(len(batch), 1, device=device), multimask_output=True)
                for alternatives, quality in zip(prediction.cpu(), confidence.cpu()):
                    start = len(masks)
                    masks.extend(list(alternatives))
                    groups.append(list(range(start, len(masks))))
                    scores.append(quality.tolist())
        all_masks = torch.stack(masks).numpy()
        np.savez_compressed(destination, packed=np.packbits(all_masks), shape=np.asarray(all_masks.shape))
        destination.with_suffix(".groups.json").write_text(json.dumps(groups))
        destination.with_suffix(".prompts.json").write_text(json.dumps({"unit_points": unit.tolist(),
            "scores_diagnostic_only": scores, "sam_checkpoint": str(checkpoint), "whole_image": True}))
        print(json.dumps({"image": path.name, "groups": len(groups), "alternatives": len(masks)}), flush=True)
