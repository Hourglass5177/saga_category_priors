"""Open-vocabulary front-end output (``tools/open_vocab_2d.py`` per-frame JSON) -> SAGA step-1 layout.

Writes ``<out>/masks/<frame>.pt`` (bool [M, H, W]) and ``<out>/labels/<frame>.pt`` (indices into the
32-class ``DEFAULT_CLASSES``), so get_scale / contrastive training / postprocess run unchanged.
Names are mapped with ``category_priors.open_vocab_names`` (plus ``--name-map``); names that map to
no SAGA20 class are dropped. Masks of the same class with IoU > 0.7 are merged (highest score kept),
because synonyms ("socket", "power outlet") detect the same object. Frames without any mask get no
file, as in step 1.

    python tools/open_vocab_to_saga.py --pred <ovd2d>/S/<scene> --out <work>/<scene> [--name-map m.json]
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def dedup(masks: np.ndarray, classes: list[int], scores: list[float], iou_thr: float = 0.7) -> list[int]:
    keep: list[int] = []
    for i in np.argsort(-np.asarray(scores)):
        m = masks[i]
        area = m.sum()
        if area == 0:
            continue
        if any(classes[j] == classes[i] and
               np.logical_and(m, masks[j]).sum() / (area + masks[j].sum() - np.logical_and(m, masks[j]).sum())
               > iou_thr for j in keep):
            continue
        keep.append(int(i))
    return sorted(keep)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="<ovd2d run>/<scene>")
    parser.add_argument("--out", type=Path, required=True, help="<work>/<scene>")
    parser.add_argument("--name-map", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from pycocotools import mask as rle

    from category_priors.open_vocab_names import load_name_map, name_to_class
    from postprocess import DEFAULT_CLASSES

    index = {name: i for i, name in enumerate(DEFAULT_CLASSES)}
    name_map = load_name_map(args.name_map)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    frames = kept = dropped = 0
    for path in sorted(args.pred.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        masks, classes, scores = [], [], []
        for item in data["masks"]:
            cls = name_to_class(item["name"], name_map)
            if cls is None:
                dropped += 1
                continue
            masks.append(rle.decode(item["rle"]).astype(bool))
            classes.append(index[cls])
            scores.append(item["score"])
        frames += 1
        if not masks:
            continue
        stack = np.stack(masks)
        keep = dedup(stack, classes, scores)
        kept += len(keep)
        torch.save(torch.from_numpy(stack[keep]), args.out / "masks" / f"{data['frame']}.pt")
        torch.save(torch.tensor([classes[i] for i in keep], dtype=torch.int64),
                   args.out / "labels" / f"{data['frame']}.pt")
    print(f"{args.pred.name}: {frames} frames, {kept} masks kept, {dropped} unmapped dropped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
