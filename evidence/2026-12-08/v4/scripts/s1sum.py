import json, sys, glob, os
root = sys.argv[1]
for ds in sys.argv[2:]:
    print(f"== {ds}")
    print(f"{'arm':34s} {'all mAP/AP50':>14s} {'small mAP/AP50':>15s} {'notsmall mAP/AP50':>18s} {'sm ptR':>6s} {'sm ip50':>7s} {'npred':>5s}")
    rows = []
    for f in sorted(glob.glob(f"{root}/{ds}/eval_*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        n = os.path.basename(f)[5:-5]
        o, s, ns = d["overall"], d["small"], d["not_small"]
        pm = s["point_metrics"]
        rows.append((n, o, s, ns, pm))
    rows.sort(key=lambda r: -r[2]["value"])
    for n, o, s, ns, pm in rows:
        print(f"{n:34s} {100*o['value']:6.2f}/{100*o['ap50']:6.2f} {100*s['value']:6.2f}/{100*s['ap50']:6.2f}  {100*ns['value']:6.2f}/{100*ns['ap50']:6.2f}    {100*pm['point_recall']:5.1f} {100*pm['instance_precision']['0.50']:6.1f} {pm['predictions_in_range']:5d}")
