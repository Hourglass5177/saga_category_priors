# 新 50 场景测试集结果汇总：各档小物体 / 大物体 / 整体，配对自助法，小物体逐类对比（只读评测文件，不算新东西）
import json
import sys
from pathlib import Path

S8 = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/hust/3dgs-research/runtime/s8val50")
ARMS = ["base", "g", "g-shuffle0", "g-shuffle1", "g-shuffle2", "g-agnostic", "g-quantile", "g-component", "g-oldprior"]


def load(name):
    path = S8 / f"eval-{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


evals = {n: load(n) for n in ARMS}
print("档位 | 小物体 mAP | AP50 | AP25 | 实例精度@0.5 | 大物体 mAP | 整体 mAP | 小真值数 | 场景数")
for n, d in evals.items():
    if d is None:
        print(n, "缺")
        continue
    s, l, o = d["small"], d["not_small"], d["overall"]
    prec = (s.get("point_metrics") or {}).get("instance_precision", {}).get("0.50")
    print(f"{n} | {s['value']*100:.2f} | {s['ap50']*100:.2f} | {s['ap25']*100:.2f} | "
          f"{'' if prec is None else f'{prec*100:.1f}'} | {l['value']*100:.2f} | {o['value']*100:.2f} | "
          f"{s['gt_instances_counted']} | {s['scenes_used']}")

paired = S8 / "paired-g.json"
if paired.exists():
    p = json.loads(paired.read_text())
    print(f"\n配对自助法（{p['n_scenes']} 场景，{p['rounds']} 轮），定版修边 减 对照：")
    for layer, label in (("small", "小物体"), ("not_small", "大物体")):
        print(f"[{label}] 合并点估计：" + "，".join(f"{k} {v*100:.2f}" for k, v in p[layer]["point"].items()))
        for key, r in p[layer].items():
            if key == "point":
                continue
            mark = "显著" if r["diff_low"] > 0 else ("显著变差" if r["diff_high"] < 0 else "不显著")
            print(f"  vs {key[len('method-'):]}: {r['diff']*100:+.2f} [{r['diff_low']*100:+.2f}, {r['diff_high']*100:+.2f}] "
                  f"正 {r['share_positive']*100:.1f}% → {mark}")

base, g = evals.get("base"), evals.get("g")
if base and g:
    print("\n小物体逐类（historical AP50:95 / AP50，基线 → 定版；真值数）：")
    for cls, b in base["small"]["per_class"].items():
        m = g["small"]["per_class"].get(cls, {})
        if not b.get("gt_instances"):
            continue
        print(f"  {cls}: {b['historical_ap_50_95']*100:.2f} → {m.get('historical_ap_50_95', 0)*100:.2f} | "
              f"{b['ap_0.50']*100:.2f} → {m.get('ap_0.50', 0)*100:.2f}  (真值 {b['gt_instances']}，预测 {b['pred_instances']} → {m.get('pred_instances')})")
    print("\n大物体逐类（historical AP50:95，基线 → 定版；真值数）：")
    for cls, b in base["not_small"]["per_class"].items():
        m = g["not_small"]["per_class"].get(cls, {})
        if not b.get("gt_instances"):
            continue
        print(f"  {cls}: {b['historical_ap_50_95']*100:.2f} → {m.get('historical_ap_50_95', 0)*100:.2f}  (真值 {b['gt_instances']})")
