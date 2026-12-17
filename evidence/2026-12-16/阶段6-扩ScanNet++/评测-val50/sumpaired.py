import json, glob, os, sys
X = sys.argv[1]
for f in sorted(glob.glob(f"{X}/paired-*.json")):
    d = json.load(open(f)); ctl = os.path.basename(f)[7:-5]
    for k in ("small", "not_small"):
        b = d[k]
        for key in ("method-base", f"method-{ctl}"):
            r = b[key]
            print(f"{ctl:12s} {k:9s} {key:20s} {r['diff']*100:+.2f} [{r['diff_low']*100:+.2f}, {r['diff_high']*100:+.2f}] 正比例 {r['share_positive']:.3f}")
