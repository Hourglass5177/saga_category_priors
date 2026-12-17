import json, numpy as np
ap = lambda v: np.mean([v[k] for k in v if k.startswith("ap_") and k != "ap_0.25"]) * 100
ev = {n: json.load(open(f"eval-Bpp10-{n}.json")) for n in ("base", "s55", "s55-shuffle0", "s55-shuffle1", "s55-shuffle2", "s55-agnostic")}
for n, d in ev.items():
    print(f"{n:14s} 小 {d['small']['value']*100:.2f}/{d['small']['ap50']*100:.2f}  大 {d['not_small']['value']*100:.2f}  整体 {d['overall']['value']*100:.2f}")
for k in ("small", "not_small"):
    print("==", k, "基线 → s55")
    for c, v in ev["base"][k]["per_class"].items():
        if v["gt_instances"] == 0:
            continue
        b = ap(ev["s55"][k]["per_class"][c]) - ap(v)
        if abs(b) > 0.005:
            print(f"{c:12s} 真值 {v['gt_instances']:3d} 基线 {ap(v):6.2f}  差 {b:+.2f}")
