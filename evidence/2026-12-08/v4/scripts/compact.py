import json, sys, glob, os
out = {}
for root in sys.argv[2:]:
    for f in sorted(glob.glob(f"{root}/eval_*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        key = f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[5:-5]}"
        row = {}
        for s in ("overall", "small", "not_small"):
            e = d[s]; b = e.get("bootstrap") or {}
            row[s] = {"mAP": round(100*e["value"], 2), "AP50": round(100*e["ap50"], 2),
                      "mAP_ci": [round(100*b["low"], 2), round(100*b["high"], 2)] if b else None,
                      "gt": e["gt_instances_counted"]}
        pm = d["small"]["point_metrics"]
        row["small"].update({"point_recall": round(100*pm["point_recall"], 1),
                             "point_precision": round(100*pm["point_precision"], 1),
                             "inst_precision50": round(100*pm["instance_precision"]["0.50"], 1),
                             "pred_in_range": pm["predictions_in_range"]})
        row["scenes"] = d["overall"]["scenes_used"]
        out[key] = row
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out))
