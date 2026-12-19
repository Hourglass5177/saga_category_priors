import json, sys
from pathlib import Path
import numpy as np
from pycocotools import mask as rle
B = Path(sys.argv[1])
ref = {p.relative_to(B / "A"): json.loads(p.read_text()) for p in (B / "A").rglob("frame_*.json")}
for arm in ("B", "C", "D"):
    same, ious, n_ref, n_arm, matched = 0, [], 0, 0, 0
    for rel, a in ref.items():
        p = B / arm / rel
        if not p.is_file():
            continue
        b = json.loads(p.read_text())
        key = lambda d: [(m["name"], m["score"], m["source"], m["rle"]["counts"]) for m in d["masks"]]
        same += key(a) == key(b)
        n_ref += len(a["masks"]); n_arm += len(b["masks"])
        for m in a["masks"]:
            ma = rle.decode(m["rle"]).astype(bool)
            best = 0.0
            for o in b["masks"]:
                if o["name"] != m["name"]:
                    continue
                mb = rle.decode(o["rle"]).astype(bool)
                inter = (ma & mb).sum(); best = max(best, inter / max((ma | mb).sum(), 1))
            ious.append(best)
    ious = np.array(ious)
    print(f"{arm}: 帧完全相同 {same}/{len(ref)}  掩码数 参照 {n_ref} 本组 {n_arm}  "
          f"参照掩码最佳 IoU 平均 {ious.mean():.4f} 最小 {ious.min():.3f} <0.9 的 {int((ious < 0.9).sum())} 个")
