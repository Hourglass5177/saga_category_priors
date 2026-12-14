"""Format-parity check: rewrite the baseline GroundingDINO+SAM masks (spp-t1h work layout)
as the open_vocab_2d.py per-frame JSON, so mask_recall_2d.py --pred must give the same
numbers as --work (ledger 1.8: 36 of 127).

    python baseline_to_json.py <work> <object_masks> <out> <scene> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as rle

sys.path.insert(0, str(Path.cwd()))
from postprocess import DEFAULT_CLASSES  # noqa: E402
from tools.mask_lift_probe import ALIAS_32  # noqa: E402

work, gt_dir, out = map(Path, sys.argv[1:4])
for scene in sys.argv[4:]:
    data = np.load(gt_dir / f"{scene}.npz")
    frames = [n for n in data.files if n not in ("seed_xyz", "seed_id", "objects")]
    for frame in frames:
        height, width = data[frame].shape
        mask_path = work / scene / "masks" / f"{frame}.pt"
        items = []
        if mask_path.is_file():
            masks = torch.load(mask_path, map_location="cpu")
            labels = torch.as_tensor(torch.load(work / scene / "labels" / f"{frame}.pt")).reshape(-1)
            assert masks.shape[-2:] == (height, width), (frame, masks.shape)
            for m, l in zip(masks > 0.5, labels.tolist()):
                enc = rle.encode(np.asfortranarray(m.numpy().astype(np.uint8)))
                name = DEFAULT_CLASSES[int(l)]
                items.append({"rle": {"size": enc["size"], "counts": enc["counts"].decode("ascii")},
                              "name": ALIAS_32.get(name, name), "score": 1.0, "source": "full"})
        path = out / scene / f"{frame}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"frame": frame, "size": [height, width], "masks": items}))
    print(scene, len(frames), flush=True)
