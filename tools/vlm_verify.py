"""VLM check of detection-first 3D instances (GPU; run in the ``envs/vlm`` env).

For every candidate of ``detect_first_3d.py --candidates-out`` the full-resolution views (up to 3)
are cropped around the instance's projected box (box plus half its size on each side, at least
256 px), the box is drawn in red, and Qwen3-VL answers in one turn with all views: what the main
object inside the red box is (free short noun, asked first), whether it is the detected class
or a kind of it (``match``), and how many separate such objects the box holds.
The free name goes to a SAGA20 class only through the benchmark's own GT synonym table
(``tools/scannetpp_saga20_gt.RAW_TO_SAGA``: ceiling lights are not lamps, glasses are not cups)
and the front-ends' fixed synonyms; any other name is "other" (no language-model mapping, which
put "light" under lamp and "remote" under tv).

Output ``<out>/<scene>.json``: instance id -> name, match, class (None = other), count, and the
input class / Gaussian count so ``detect_first_3d.py --verdicts`` can check it matches.

    python tools/vlm_verify.py --candidates <dir> --scenes s.json --out <dir> [--mode free]
"""
from __future__ import annotations

import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from category_priors.open_vocab_names import name_to_class, normalise  # noqa: E402
from open_vocab_2d import ask, load_qwen, parse_json  # noqa: E402
from scannetpp_saga20_gt import RAW_TO_SAGA  # noqa: E402

PROMPT = (
    "These images show the same part of a room from different viewpoints. Look at what is inside "
    "the red box. Answer only with a JSON object {{\"name\": short singular English noun for the main "
    "object inside the red box, \"match\": true if that object is a {hint} or a kind of {hint}, "
    "otherwise false, \"count\": number of separate objects of that kind inside the red box}}.")
PROMPT_FREE = (   # --mode free: the name only, no class in the prompt
    "These images show the same part of a room from different viewpoints. Look at what is inside "
    "the red box. Answer only with a JSON object {\"name\": short singular English noun for the main "
    "object inside the red box, \"count\": number of separate objects of that kind inside the red box}.")
HINT = {"socket": "electrical socket", "switch": "light switch"}   # as the fixed synonyms


def crop(image, box, min_side=256, max_side=768):
    from PIL import ImageDraw

    W, H = image.size
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side_w, side_h = max(2 * bw, min_side), max(2 * bh, min_side)
    region = (int(max(cx - side_w / 2, 0)), int(max(cy - side_h / 2, 0)),
              int(min(cx + side_w / 2, W)), int(min(cy + side_h / 2, H)))
    out = image.crop(region).copy()
    ImageDraw.Draw(out).rectangle([x0 - region[0], y0 - region[1], x1 - region[0], y1 - region[1]],
                                  outline=(255, 0, 0), width=max(2, int(max(out.size) / 200)))
    scale = max_side / max(out.size)
    if scale < 1:
        out = out.resize((int(out.width * scale), int(out.height * scale)))
    return out


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark/scannetpp_teacher.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vlm", default="qwen3-vl-8b")
    parser.add_argument("--need-mib", type=int, default=20000)
    parser.add_argument("--mode", choices=("hint", "free"), default="free",
                        help="hint: also ask whether it is the detected class; free: name only")
    args = parser.parse_args()

    from PIL import Image

    config = json.loads(args.config.read_text())
    roots = dict(config["scenes"]) if isinstance(config["scenes"], list) else config["scenes"]
    model, processor = load_qwen(args)
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in json.loads(args.scenes.read_text())["scenes"]:
        out = args.out / f"{scene}.json"
        if out.is_file():
            continue
        images = Path(roots[scene]) / "fastRecon/dense/sparse/0/images"
        cands = json.loads((args.candidates / f"{scene}.json").read_text())["instances"]
        start, answers = time.time(), {}
        for cand in cands:
            if not cand["views"]:
                continue
            content = [{"type": "image", "image": crop(Image.open(images / f"{v['frame']}.jpg").convert("RGB"),
                                                       v["box"])} for v in cand["views"]]
            hint = HINT.get(cand["class"], cand["class"])
            text = PROMPT.format(hint=hint) if args.mode == "hint" else PROMPT_FREE
            reply = parse_json(ask(model, processor, content + [{"type": "text", "text": text}],
                                   max_new_tokens=64), "dict")
            name = normalise(str(reply.get("name", "")))
            try:
                count = max(1, min(int(reply.get("count", 1)), 50))
            except (TypeError, ValueError):
                count = 1
            answers[str(cand["id"])] = {"name": name, "match": reply.get("match") is True, "count": count,
                                        "class_in": cand["class"], "n": cand["n"]}
        for a in answers.values():
            a["class"] = name_to_class(a["name"], RAW_TO_SAGA) if a["name"] else None
        out.write_text(json.dumps(answers, indent=1, ensure_ascii=False))
        kept = sum(a["match"] or a["class"] == a["class_in"] for a in answers.values())
        split = sum(a["count"] > 1 and a["class"] is not None for a in answers.values())
        print(f"{scene}: {len(answers)} checked, {kept} same class, {split} multi, "
              f"{time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
