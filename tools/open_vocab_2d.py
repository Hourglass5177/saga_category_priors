"""Open-vocabulary 2D front-ends for the stage-1 bake-off (GPU; run in the ``envs/vlm`` env).

Every view is processed as the full 1920 x 1440 image plus 2 x 2 overlapping tiles
(``--tile`` of each side; a tile is enlarged ~1.7x by the models' fixed input size). Tile
detections whose box touches an inner tile border are dropped; masks are pasted back,
stored at ``--out-scale`` of the full resolution (0.5 = the 960 x 720 cameras of the
pipeline), and duplicates with the same name and IoU > 0.7 are merged (highest score kept).

Methods
    gdino    GroundingDINO + SAM ViT-H (env-saga), caption = small-object nouns and synonyms only,
             box threshold ``--score-threshold`` (0.25 for this arm).
    sam3     SAM 3 promptable concept segmentation; prompts are the fixed nouns of
             ``category_priors.open_vocab_names.PROMPTS`` or, with ``--tags``, the free-text
             names a VLM listed for that frame. Vision features are computed once per view.
    rex      Rex-Omni boxes for the fixed nouns, SAM 3 tracker (box prompt) for the masks.
    tags     Qwen3-VL lists the objects it sees (free text) in the full image and each tile.
    namemap  Qwen3-VL (text only) maps every listed name to a SAGA20 class or "other".

Output per frame: ``<out>/<scene>/<frame>.json`` with COCO RLE masks, name, score and source
view (``full`` / ``t0``..``t3``), plus seconds and peak GPU memory; existing frames are skipped.

    python tools/open_vocab_2d.py --method sam3 --scenes dev.json --out <runtime>/ovd2d/S
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.open_vocab_names import PROMPTS, SMALL_TARGETS, normalise  # noqa: E402

SMALL_CLASSES = SMALL_TARGETS + ("painting", "plant", "fan")   # small-object classes of ledger 1.8

MODELS = Path("/home/hust/3dgs-research/models")
TAG_PROMPT = (
    "List all the different kinds of objects visible in this image, including small items "
    "on shelves, desks and tables and small fixtures on walls. Use short singular English "
    "noun phrases (for example \"book\", \"bottle\"). Do not list walls, floor, ceiling or "
    "other parts of the room. Answer only with a JSON list of strings.")
MAP_PROMPT = (
    "Map each object name below to the best matching category from this list, or \"other\" "
    "if none fits: {classes}. Answer only with a JSON object from name to category.\n"
    "Names: {names}")


# ---------------------------------------------------------------- common helpers
def wait_gpu(need_mib: int, poll: int = 60) -> None:
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        if out and int(out[0]) >= need_mib:
            return
        print(f"waiting for {need_mib} MiB free GPU memory (free {out})", flush=True)
        time.sleep(poll)


def work_items(args, config) -> list[tuple[str, Path]]:
    """(scene, full-res image) pairs: every frame of ``--scenes``, or just ``--frames scene/frame``."""
    def images(scene):
        return Path(config["scenes"][scene]) / "fastRecon/dense/sparse/0/images"

    if args.frames:
        return [(sf.split("/")[0], images(sf.split("/")[0]) / f"{sf.split('/')[1]}.jpg") for sf in args.frames]
    out = []
    for scene in json.loads(args.scenes.read_text())["scenes"]:
        frames = sorted(images(scene).glob("*.jpg"))
        out += [(scene, f) for f in (frames[:args.limit] if args.limit else frames)]
    return out


def views(width: int, height: int, tile: float) -> list[tuple[str, tuple[int, int, int, int]]]:
    out = [("full", (0, 0, width, height))]
    if tile <= 0:                                   # full image only
        return out
    tw, th = int(round(width * tile)), int(round(height * tile))
    for i, (x, y) in enumerate((x, y) for y in (0, height - th) for x in (0, width - tw)):
        out.append((f"t{i}", (x, y, x + tw, y + th)))
    return out


def touches_inner_border(box, view_box, full_size, margin: float) -> bool:
    """Box (view coords, output scale) touches a tile border that is not an image border."""
    x0, y0, x1, y1 = box
    vx0, vy0, vx1, vy1 = view_box
    w, h = vx1 - vx0, vy1 - vy0
    W, H = full_size
    return ((vx0 > 0 and x0 <= margin) or (vy0 > 0 and y0 <= margin)
            or (vx1 < W and x1 >= w - margin) or (vy1 < H and y1 >= h - margin))


def paste(mask: np.ndarray, view_box, out_size) -> np.ndarray:
    W, H = out_size
    canvas = np.zeros((H, W), dtype=bool)
    x0, y0 = view_box[0], view_box[1]
    canvas[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
    return canvas


def merge(cands: list[dict], iou_thr: float = 0.7) -> list[dict]:
    """Greedy per-name NMS on 2x-downsampled masks."""
    keep: list[dict] = []
    for name in sorted({c["name"] for c in cands}):
        group = sorted((c for c in cands if c["name"] == name), key=lambda c: -c["score"])
        small = [c["mask"][::2, ::2] for c in group]
        taken: list[int] = []
        for i, m in enumerate(small):
            area = m.sum()
            if area == 0:
                continue
            dup = False
            for j in taken:
                inter = np.logical_and(m, small[j]).sum()
                if inter / (area + small[j].sum() - inter) > iou_thr:
                    dup = True
                    break
            if not dup:
                taken.append(i)
        keep += [group[i] for i in taken]
    return keep


def write_frame(path: Path, frame: str, out_size, cands: list[dict], secs: float) -> None:
    import torch
    from pycocotools import mask as rle

    items = []
    for c in cands:
        enc = rle.encode(np.asfortranarray(c["mask"].astype(np.uint8)))
        enc["counts"] = enc["counts"].decode("ascii")
        items.append({"rle": enc, "name": c["name"], "score": round(float(c["score"]), 4),
                      "source": c["source"]})
    gpu = int(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"frame": frame, "size": [out_size[1], out_size[0]], "masks": items,
                                "secs": round(secs, 2), "gpu_mib": gpu}))


def run_frames(args, config, process) -> None:
    """Loop over scenes and frames; ``process(image, frame_name, scene)`` returns candidates."""
    import torch
    from PIL import Image

    todo = work_items(args, config)
    for i, (scene, frame) in enumerate(todo):
        out = args.out / scene / f"{frame.stem}.json"
        if out.is_file():
            continue
        image = Image.open(frame).convert("RGB")
        W, H = image.size
        out_size = (int(round(W * args.out_scale)), int(round(H * args.out_scale)))
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        cands = merge(process(image, frame.stem, scene, out_size))
        write_frame(out, frame.stem, out_size, cands, time.time() - start)
        print(f"[{i + 1}/{len(todo)}] {scene}/{frame.stem}: {len(cands)} masks, "
              f"{time.time() - start:.1f}s", flush=True)


def scaled_box(box, scale):
    return tuple(int(round(v * scale)) for v in box)


# ---------------------------------------------------------------- SAM 3 concept prompts
def method_sam3(args, config) -> None:
    import torch
    from transformers import Sam3Model, Sam3Processor

    wait_gpu(args.need_mib)
    path = str(MODELS / "sam3")
    model = Sam3Model.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    processor = Sam3Processor.from_pretrained(path)
    text_cache: dict[str, object] = {}

    def text_inputs(prompt):
        if prompt not in text_cache:
            text_cache[prompt] = processor(text=prompt, return_tensors="pt").to("cuda")
        return text_cache[prompt]

    def prompts_for(scene, frame):
        if args.tags is None:
            return list(PROMPTS)
        data = json.loads((args.tags / scene / f"{frame}.json").read_text(encoding="utf-8"))
        return data["names"]

    if args.compile:
        model.forward = torch.compile(model.forward, dynamic=False)
    chunk_cache: dict[tuple, tuple] = {}

    def chunk_text(chunk):
        """--fast：每组提示词的文字特征只算一次（与每次重算的结果相同）。"""
        key = tuple(chunk)
        if key not in chunk_cache:
            texts = [text_inputs(p) for p in chunk]
            ids = torch.cat([t["input_ids"] for t in texts])
            mask = torch.cat([t["attention_mask"] for t in texts])
            chunk_cache[key] = (model.get_text_features(input_ids=ids, attention_mask=mask, return_dict=True), mask)
        return chunk_cache[key]

    def post_process(outputs, size, n):
        """--fast：与 processor.post_process_instance_segmentation 逐元素相同，但先按分数筛再算 sigmoid、
        一次性放大与拷回（原实现对全部 200 个候选的掩码做 sigmoid，并逐个拷回）。"""
        from transformers.models.sam3.image_processing_sam3 import _scale_boxes

        scores = outputs.pred_logits.sigmoid()
        if outputs.presence_logits is not None:
            scores = scores * outputs.presence_logits.sigmoid()
        boxes = _scale_boxes(outputs.pred_boxes, [(size[1], size[0])] * n)
        keep = scores > args.score_threshold
        counts = keep.sum(1).tolist()
        masks = outputs.pred_masks[keep].sigmoid()
        if len(masks):
            masks = torch.nn.functional.interpolate(masks.unsqueeze(0), size=(size[1], size[0]), mode="bilinear",
                                                    align_corners=False).squeeze(0)
        masks = (masks > 0.5).cpu().numpy()
        sc = scores[keep].float().cpu().tolist()
        bx = boxes[keep].float().cpu().tolist()
        out, k = [], 0
        for c in counts:
            out.append((masks[k:k + c], bx[k:k + c], sc[k:k + c]))
            k += c
        return out

    @torch.no_grad()
    def process(image, frame, scene, out_size):
        cands = []
        prompts = prompts_for(scene, frame)
        for source, box in views(*image.size, args.tile):
            crop = image.crop(box)
            vbox = scaled_box(box, args.out_scale)
            size = (vbox[2] - vbox[0], vbox[3] - vbox[1])
            img_inputs = processor(images=crop, return_tensors="pt").to("cuda")
            vision = model.get_vision_features(pixel_values=img_inputs.pixel_values.to(torch.bfloat16))
            # --prompt-batch N: N prompts share one forward (vision features repeated); every prompt is
            # already padded to the same 32 tokens, so this only changes the batching, not the inputs
            for start in range(0, len(prompts), args.prompt_batch):
                chunk = prompts[start:start + args.prompt_batch]
                n = len(chunk)
                if args.fast:
                    embeds = vision if n == 1 else type(vision)(
                        fpn_hidden_states=tuple(t.expand(n, *t.shape[1:]) for t in vision.fpn_hidden_states),
                        fpn_position_encoding=tuple(t.expand(n, *t.shape[1:]) for t in vision.fpn_position_encoding))
                    text_embeds, mask = chunk_text(chunk)
                    outputs = model(vision_embeds=embeds, text_embeds=text_embeds, attention_mask=mask)
                    results = post_process(outputs, size, n)
                    for prompt, (ms, bs, ss) in zip(chunk, results):
                        for m, b, s in zip(ms, bs, ss):
                            if source != "full" and touches_inner_border(b, vbox, out_size, 2):
                                continue
                            cands.append({"mask": paste(m, vbox, out_size), "name": prompt, "score": s,
                                          "source": source})
                    continue
                if n == 1:
                    outputs, embeds = model(vision_embeds=vision, **text_inputs(chunk[0])), vision
                else:
                    embeds = type(vision)(fpn_hidden_states=tuple(t.expand(n, *t.shape[1:]) for t in vision.fpn_hidden_states),
                                          fpn_position_encoding=tuple(t.expand(n, *t.shape[1:]) for t in vision.fpn_position_encoding))
                    texts = [text_inputs(p) for p in chunk]
                    outputs = model(vision_embeds=embeds,
                                    input_ids=torch.cat([t["input_ids"] for t in texts]),
                                    attention_mask=torch.cat([t["attention_mask"] for t in texts]))
                results = processor.post_process_instance_segmentation(
                    outputs, threshold=args.score_threshold, mask_threshold=0.5,
                    target_sizes=[(size[1], size[0])] * len(chunk))
                for prompt, res in zip(chunk, results):
                    for m, b, s in zip(res["masks"], res["boxes"], res["scores"]):
                        b = b.float().tolist()
                        if source != "full" and touches_inner_border(b, vbox, out_size, 2):
                            continue
                        cands.append({"mask": paste(m.bool().cpu().numpy(), vbox, out_size),
                                      "name": prompt, "score": float(s), "source": source})
        return cands

    run_frames(args, config, process)


# ---------------------------------------------------------------- GroundingDINO best effort (env-saga)
def method_gdino(args, config) -> None:
    """Small-object nouns only (no wall / cabinet in the caption), SAM ViT-H box masks."""
    import torch
    import torchvision
    from groundingdino.util.inference import Model
    from segment_anything import SamPredictor, sam_model_registry

    from grounded_SAM_masks import span_predict_with_classes

    wanted = set(SMALL_CLASSES)
    names = [p for p, c in PROMPTS.items() if c in wanted]
    weights = args.gdino_weights
    wait_gpu(args.need_mib)
    # ViT-H in half precision: only ~4.7 GB of the shared GPU is free while another job runs
    sam = SamPredictor(sam_model_registry["vit_h"](checkpoint=str(weights / "sam_vit_h_4b8939.pth")).to("cuda").half())
    dino = Model(model_config_path=str(weights / "GroundingDINO_SwinT_OGC.py"),
                 model_checkpoint_path=str(weights / "groundingdino_swint_ogc.pth"))

    def process(image, frame, scene, out_size):
        rgb = np.asarray(image)
        cands = []
        for source, box in views(*image.size, args.tile):
            x0, y0, x1, y1 = box
            crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, ::-1])          # BGR like step 1
            det = span_predict_with_classes(dino, crop, names, args.score_threshold)
            if len(det.xyxy) == 0:
                continue
            order = torchvision.ops.nms(torch.from_numpy(det.xyxy), torch.from_numpy(det.confidence),
                                        0.8).numpy()
            vbox = scaled_box(box, args.out_scale)
            size = (vbox[2] - vbox[0], vbox[3] - vbox[1])
            kept = [i for i in order if source == "full" or not touches_inner_border(
                [v * args.out_scale for v in det.xyxy[i]], vbox, out_size, 2)]
            if not kept:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                sam.set_image(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            for i in kept:
                with torch.autocast("cuda", dtype=torch.float16):
                    masks, scores, _ = sam.predict(box=det.xyxy[i], multimask_output=True)
                m = torch.from_numpy(masks[int(np.argmax(scores))].astype(np.float32))
                m = torch.nn.functional.interpolate(m[None, None], size=(size[1], size[0]),
                                                    mode="area")[0, 0] >= 0.5
                cands.append({"mask": paste(m.numpy(), vbox, out_size), "name": names[int(det.class_id[i])],
                              "score": float(det.confidence[i]), "source": source})
        return cands

    run_frames(args, config, process)


# ---------------------------------------------------------------- Rex-Omni boxes + SAM 3 tracker
REX_PROMPT = "Detect {}. Output the bounding box coordinates in [x0, y0, x1, y1] format."


def parse_rex(text: str, width: int, height: int) -> list[tuple[str, list[float]]]:
    """Rex-Omni output ``<|object_ref_start|>cup<|object_ref_end|><|box_start|><x0><y0><x1><y1>, ...``
    (bins 0..999 of the input image), as in the official ``rex_omni/parser.py``."""
    text = text.split("<|im_end|>")[0]
    if not text.endswith("<|box_end|>"):
        text += "<|box_end|>"
    out = []
    pattern = r"<\|object_ref_start\|>\s*([^<]+?)\s*<\|object_ref_end\|>\s*<\|box_start\|>(.*?)<\|box_end\|>"
    for name, coords in re.findall(pattern, text):
        for part in coords.split(","):
            bins = [int(v) for v in re.findall(r"<(\d+)>", part)]
            if len(bins) == 4:
                out.append((name.strip(), [bins[0] / 999 * width, bins[1] / 999 * height,
                                           bins[2] / 999 * width, bins[3] / 999 * height]))
    return out


def method_rex(args, config) -> None:
    """Official Rex-Omni settings (transformers backend): system prompt, 16..2560 x 28 x 28 pixels,
    greedy decoding, repetition penalty 1.05; the package itself is not installable offline."""
    import torch
    from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration, Sam3TrackerModel,
                              Sam3TrackerProcessor)

    wait_gpu(args.need_mib)
    rex_path = str(MODELS / "rex-omni")
    rex = Qwen2_5_VLForConditionalGeneration.from_pretrained(rex_path, dtype=torch.bfloat16).cuda().eval()
    # Rex-Omni reuses ids 150643..151642 for its bins <0>..<999>; transformers 5 appends them instead
    # and shifts <|image_pad|> etc. by 1000. rex-omni-tok = the same files with the bins dropped from
    # tokenizer_config.json, and the bins are decoded by hand below.
    rproc = AutoProcessor.from_pretrained(str(MODELS / "rex-omni-tok"), min_pixels=16 * 28 * 28,
                                          max_pixels=2560 * 28 * 28)

    def decode(ids):
        text, run = [], []
        for i in ids:
            if 150643 <= i <= 151642:
                text.append(rproc.tokenizer.decode(run, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False))
                text.append(f"<{i - 150643}>")
                run = []
            else:
                run.append(i)
        text.append(rproc.tokenizer.decode(run, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        return "".join(text)

    path = str(MODELS / "sam3")
    tracker = Sam3TrackerModel.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    tproc = Sam3TrackerProcessor.from_pretrained(path)
    prompt = REX_PROMPT.format(", ".join(PROMPTS))

    def detect(crop):
        messages = [{"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": [{"type": "image", "image": crop},
                                                 {"type": "text", "text": prompt}]}]
        text = rproc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = rproc(text=[text], images=[crop], padding=True, return_tensors="pt").to("cuda")
        out = rex.generate(**inputs, max_new_tokens=4096, do_sample=False, repetition_penalty=1.05,
                           pad_token_id=rproc.tokenizer.eos_token_id)
        raw = decode(out[0, inputs["input_ids"].shape[1]:].tolist())
        return parse_rex(raw, *crop.size)

    @torch.no_grad()
    def process(image, frame, scene, out_size):
        cands = []
        for source, box in views(*image.size, args.tile):
            crop = image.crop(box)
            found = [(n, b) for n, b in detect(crop) if normalise(n) in PROMPTS]
            if not found:
                continue
            names = [normalise(n) for n, _ in found]
            boxes = [b for _, b in found]
            inputs = tproc(images=crop, input_boxes=[boxes], return_tensors="pt").to("cuda")
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            outputs = tracker(**inputs, multimask_output=False)
            masks = tproc.post_process_masks(outputs.pred_masks.float().cpu(), inputs["original_sizes"])[0]
            scores = outputs.iou_scores.float().cpu().reshape(-1).tolist()
            vbox = scaled_box(box, args.out_scale)
            size = (vbox[2] - vbox[0], vbox[3] - vbox[1])
            for m, b, name, s in zip(masks[:, 0], boxes, names, scores):
                small = torch.nn.functional.interpolate(m[None, None].float(), size=(size[1], size[0]),
                                                        mode="area")[0, 0] >= 0.5
                b = [v * args.out_scale for v in b]
                if source != "full" and touches_inner_border(b, vbox, out_size, 2):
                    continue
                cands.append({"mask": paste(small.numpy(), vbox, out_size), "name": name,
                              "score": float(s), "source": source})
        return cands

    run_frames(args, config, process)


# ---------------------------------------------------------------- Qwen3-VL tagging and name map
def load_qwen(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    wait_gpu(args.need_mib)
    path = str(MODELS / args.vlm)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    processor = AutoProcessor.from_pretrained(path)
    return model, processor


def ask(model, processor, content, max_new_tokens=768) -> str:
    import torch

    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def parse_json(text: str, kind: str):
    match = re.search(r"\[.*\]" if kind == "list" else r"\{.*\}", text, flags=re.S)
    if not match:
        return [] if kind == "list" else {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return [] if kind == "list" else {}


def method_tags(args, config) -> None:
    import torch
    from PIL import Image

    model, processor = load_qwen(args)
    for scene, frame in work_items(args, config):
        out = args.out / scene / f"{frame.stem}.json"
        if out.is_file():
            continue
        image = Image.open(frame).convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        per_view, union = {}, []
        for source, box in views(*image.size, args.tile):
            text = ask(model, processor, [{"type": "image", "image": image.crop(box)},
                                          {"type": "text", "text": TAG_PROMPT}])
            names = [normalise(n) for n in parse_json(text, "list") if isinstance(n, str)]
            per_view[source] = names
            union += [n for n in names if n and n not in union]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"frame": frame.stem, "views": per_view, "names": union,
                                   "secs": round(time.time() - start, 2),
                                   "gpu_mib": int(torch.cuda.max_memory_allocated() / 2 ** 20)},
                                  ensure_ascii=False))
        print(f"{scene}/{frame.stem}: {len(union)} names", flush=True)


def method_namemap(args, config) -> None:
    from category_priors.open_vocab_names import name_to_class
    from category_priors.taxonomy import load_taxonomy

    classes = [c.lower() for c in load_taxonomy().canonical_classes]
    names = set()
    for path in args.tags.glob("*/*.json"):
        names.update(json.loads(path.read_text(encoding="utf-8"))["names"])
    todo = sorted(n for n in names if name_to_class(n) is None)
    print(f"{len(names)} names, {len(todo)} need the language model", flush=True)
    model, processor = load_qwen(args)
    mapping: dict[str, str | None] = {}
    for i in range(0, len(todo), 40):
        batch = todo[i:i + 40]
        text = ask(model, processor, [{"type": "text", "text": MAP_PROMPT.format(
            classes=json.dumps(classes), names=json.dumps(batch))}], max_new_tokens=2048)
        reply = parse_json(text, "dict")
        for n in batch:
            c = str(reply.get(n, "other")).lower().strip()
            mapping[n] = c if c in classes else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "name_map.json").write_text(json.dumps(mapping, indent=1, ensure_ascii=False))
    print(f"mapped {sum(v is not None for v in mapping.values())} of {len(mapping)} to SAGA20")


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sam3", "gdino", "rex", "tags", "namemap"), required=True)
    parser.add_argument("--scenes", type=Path, default=None)
    parser.add_argument("--frames", nargs="+", default=None, help="scene/frame list (smoke test)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark/scannetpp_teacher.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tags", type=Path, default=None, help="tags dir (sam3 prompts / namemap input)")
    parser.add_argument("--tile", type=float, default=0.6, help="0 = full image only")
    parser.add_argument("--out-scale", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--prompt-batch", type=int, default=1, help="sam3: prompts per forward (speed only)")
    parser.add_argument("--fast", action="store_true",
                        help="sam3：文字特征按组缓存、后处理先筛后算并一次拷回（结果与不加相同，只是更快）")
    parser.add_argument("--compile", action="store_true", help="sam3：torch.compile 模型前向（数值可能有极小差异）")
    parser.add_argument("--vlm", default="qwen3-vl-8b")
    parser.add_argument("--need-mib", type=int, default=8000)
    parser.add_argument("--gdino-weights", type=Path,
                        default=Path("/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights"))
    parser.add_argument("--limit", type=int, default=None, help="first N frames per scene (smoke)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["scenes"] = dict(config["scenes"]) if isinstance(config["scenes"], list) else config["scenes"]
    {"sam3": method_sam3, "gdino": method_gdino, "rex": method_rex, "tags": method_tags, "namemap": method_namemap}[args.method](args, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
