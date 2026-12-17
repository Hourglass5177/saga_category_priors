import json, sys
S8 = sys.argv[1]
b = json.load(open(f"{S8}/eval-base.json")); g = json.load(open(f"{S8}/eval-g.json"))
for k in ("small", "not_small"):
    print("==", k)
    rows = []
    for c, v in b[k]["per_class"].items():
        keys = [x for x in v if x.startswith("ap_") and x != "ap_0.25"]
        mb = sum(v[x] for x in keys if v[x] is not None) / max(1, len(keys))
        w = g[k]["per_class"].get(c, {})
        mg = sum(w[x] for x in keys if w.get(x) is not None) / max(1, len(keys))
        rows.append((mg - mb, c, mb, mg, v.get("gt", v.get("n_gt"))))
    for d, c, mb, mg, n in sorted(rows):
        print(f"{c:14s} 基线 {mb*100:6.2f}  修边 {mg*100:6.2f}  差 {d*100:+6.2f}  {n}")
