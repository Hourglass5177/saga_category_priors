import json, numpy as np
for ds in ("sn", "pp"):
    for a in ("A", "B"):
        R = json.load(open(f"rec-{ds}-{a}.json"))["records"]
        t = np.array([r["true"] for r in R]); t25 = np.array([r["true25"] for r in R])
        print(f"{ds} {a}: judged {len(R)}, true50 {t.sum()}, true25 {t25.sum()}, precision50 {t.mean():.3f}")
        for key in ("prior0-range", "shuffle0-range", "shuffle1-range", "shuffle2-range", "agnostic0-range"):
            ex = np.array([np.nan if r.get(key) is None else r[key] for r in R], float)
            keep = ~(ex > 1.0)
            name = key.split("-")[0]
            print(f"    {name:10s} kept {keep.sum():5d}  true kept {t[keep].sum():3d}/{t.sum()}  precision50 {t[keep].mean():.3f}  true25 kept {t25[keep].sum()}/{t25.sum()}")
