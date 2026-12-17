import json, sys, numpy as np
X = sys.argv[1]
b = json.load(open(f"{X}/check-eval-base.json"))
arms = sys.argv[2:]
ev = {a: json.load(open(f"{X}/eval2-{a}.json")) for a in arms}
ap = lambda v: np.mean([v[k] for k in v if k.startswith("ap_") and k != "ap_0.25"]) * 100
for k in ("small", "not_small"):
    print("==", k, "  基线 → " + " / ".join(arms))
    for c, v in b[k]["per_class"].items():
        if v["gt_instances"] == 0:
            continue
        ds = [ap(ev[a][k]["per_class"][c]) - ap(v) for a in arms]
        if any(abs(d) > 0.005 for d in ds):
            print(f"{c:13s} 真值 {v['gt_instances']:3d} 基线 {ap(v):6.2f}  差 " + " / ".join(f"{d:+.2f}" for d in ds))
