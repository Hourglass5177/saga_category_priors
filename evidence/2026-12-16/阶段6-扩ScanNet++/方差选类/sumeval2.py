import json, glob, os, sys
X = sys.argv[1]
fs = [("base", f"{X}/check-eval-base.json")] + [(os.path.basename(f)[6:-5], f) for f in sorted(glob.glob(f"{X}/eval2-*.json"))]
for n, f in fs:
    d = json.load(open(f))
    print(f"{n:16s} 小 {d['small']['value']*100:.2f}/{d['small']['ap50']*100:.2f}  大 {d['not_small']['value']*100:.2f}/{d['not_small']['ap50']*100:.2f}  整体 {d['overall']['value']*100:.2f}")
