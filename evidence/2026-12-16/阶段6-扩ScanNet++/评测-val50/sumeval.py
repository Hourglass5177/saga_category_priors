import json, glob, os, sys
S8, T = sys.argv[1], sys.argv[2]
fs = [("teacher-b1", f"{S8}/eval-teacher-b1.json"), ("teacher-b0", f"{S8}/eval-teacher-b0.json")]
fs += [(os.path.basename(f)[5:-5], f) for f in sorted(f for f in glob.glob(f"{S8}/eval-*.json") if "teacher" not in f)]
for n, f in fs:
    d = json.load(open(f))
    row = [n.ljust(16)]
    for k, lab in (("small", "小"), ("not_small", "大"), ("overall", "整体")):
        b = d.get(k, {})
        row.append(f"{lab} {b['value']*100:.2f}/{b['ap50']*100:.2f}")
    row.append(f"小gt {d['small'].get('gt')} 场景 {d['overall'].get('scenes')}")
    print("  ".join(row))
