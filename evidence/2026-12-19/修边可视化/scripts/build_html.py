"""把 viz_refine.py 的对比图和 examples.json 拼成一页 HTML（图片放同目录 img/）。

    python build_html.py <修边可视化目录>
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
ex = json.loads((d / "img/examples.json").read_text(encoding="utf-8"))
perclass = (d.parent / "新重建上的先验/逐类.txt").read_text(encoding="utf-8").splitlines()
CN = {"socket": "插座", "switch": "开关", "phone": "手机", "cup": "杯子", "speaker": "音箱", "trash can": "垃圾桶",
      "chair": "椅子", "book": "书", "plant": "植物", "painting": "画", "lamp": "台灯", "cabinet": "柜子",
      "door": "门", "refrigerator": "冰箱"}

rows = []
for line in perclass:
    p = line.split()
    name = " ".join(p[:p.index("B")])
    b, s, diff = float(p[p.index("B") + 1]), float(p[p.index("s55") + 1]), float(p[p.index("diff") + 1])
    if diff == 0:
        continue
    cls = "up" if diff > 0 else "down"
    rows.append(f'<tr><td>{CN.get(name, name)}</td><td>{b:.2f}</td><td>{s:.2f}</td><td class="{cls}">{diff:+.2f}</td></tr>')


def card(p, label):
    return (f'<div class="card"><img src="img/{p["file"]}" loading="lazy">'
            f'<div class="cap"><b>{label} · {p["cn"]}</b> · 场景 {p["scene"]} · 照片 {p["frame"]}<br>'
            f'IoU <b>{p["iou_b"]:.2f} → {p["iou_r"]:.2f}</b>　'
            f'精度 {p["prec_b"]:.2f} → {p["prec_r"]:.2f}　召回 {p["rec_b"]:.2f} → {p["rec_r"]:.2f}</div></div>')


good = "\n".join(card(p, f"变好第 {i + 1} 例") for i, p in enumerate(q for q in ex["pick"] if q["kind"] == "好" and "file" in q))
bad = "\n".join(card(p, f"变差第 {i + 1} 例") for i, p in enumerate(q for q in ex["pick"] if q["kind"] == "差" and "file" in q))
n, up = ex["n_changed"], ex["n_up"]

html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>先验修边 vs 基线：实际例子</title>
<style>
body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif; max-width: 1360px; margin: 24px auto; padding: 0 16px; color: #222; line-height: 1.6; }}
h1 {{ font-size: 24px; }} h2 {{ font-size: 19px; margin-top: 36px; border-bottom: 2px solid #ddd; padding-bottom: 4px; }}
table {{ border-collapse: collapse; margin: 8px 0; }} td, th {{ border: 1px solid #ccc; padding: 4px 12px; text-align: center; }}
th {{ background: #f3f3f3; }} .up {{ color: #0a7d2c; font-weight: bold; }} .down {{ color: #c0262d; font-weight: bold; }}
.legend span {{ display: inline-block; padding: 2px 10px; margin-right: 8px; border-radius: 3px; color: #fff; }}
.head {{ display: grid; grid-template-columns: repeat(4, 1fr); max-width: 1298px; font-weight: bold; color: #555; margin-top: 8px; }}
.card {{ margin: 10px 0 22px; max-width: 1298px; }} .card img {{ display: block; width: 100%; height: auto; border: 1px solid #ddd; box-sizing: border-box; }}
.cap {{ font-size: 14px; color: #333; margin-top: 4px; }}
.note {{ background: #f7f7f2; border-left: 4px solid #c9b458; padding: 8px 14px; }}
</style></head><body>
<h1>先验修边 vs 基线：实际例子（val50 均匀取帧重建，41 个场景）</h1>

<p><b>先验修边在做什么</b>：对尺寸稳定的类（插座、开关、手机、杯子、音箱、垃圾桶、椅子等），按这一类的典型尺寸在预测周围开一个盒子，
放在高斯最密的地方；剪掉盒子外的点，补进盒子里的背景点。书、画、植物、柜子、台灯这类尺寸差别大的类不动。</p>

<h2>总体数字</h2>
<table><tr><th>小物体 mAP</th><th>值</th><th>修边比它高多少 [95% 区间]</th></tr>
<tr><td>基线（不加先验）</td><td>5.30</td><td>+0.19 [−0.06, +0.82]，不显著</td></tr>
<tr><td>打乱先验 ×3</td><td>4.86 / 5.14 / 4.04</td><td>+0.63 / +0.35 / +1.45，都显著</td></tr>
<tr><td>不分类别的先验</td><td>5.00</td><td>+0.49 [+0.19, +1.27]，显著</td></tr>
<tr><td><b>先验修边</b></td><td><b>5.49</b></td><td></td></tr></table>
<p>449 个小物体里，修边让 <b>{n}</b> 个的最佳 IoU 发生了变化：<span class="up">变好 {up}</span>，<span class="down">变差 {n - up}</span>。</p>

<p>逐类小物体 mAP（只列有变化的类）：</p>
<table><tr><th>类</th><th>基线</th><th>修边</th><th>变化</th></tr>
{''.join(rows)}</table>

<h2>怎么看图</h2>
<p class="legend"><span style="background:#28e63c;color:#111">绿 = 真值</span><span style="background:#eb3232">红 = 基线预测</span><span style="background:#286eff">蓝 = 修边后</span></p>
<p>每行四格：原照片 / 真值 / 基线 / 修边后。后两格的绿色描边是真值轮廓，色块越贴合绿框越好。
预测是三维高斯，投到照片上，被别的东西挡住的部分不画。每个物体取它在 120 张照片里看得最清楚的一张。
IoU、精度、召回都在三维顶点上算（精度 = 预测里有多少是对的，召回 = 真值里有多少被盖住）。</p>

<h2>修边变好的例子（按 IoU 提升从大到小，每类最多 2 个）</h2>
<div class="head"><div>原照片</div><div>真值</div><div>基线</div><div>修边后</div></div>
{good}

<h2>修边变差的例子（按 IoU 下降从大到小，每类最多 2 个）</h2>
<div class="head"><div>原照片</div><div>真值</div><div>基线</div><div>修边后</div></div>
{bad}

<h2>从图里能看到什么</h2>
<div class="note">
<p><b>修边有用的时候</b>：基线把旁边的东西一起包了进来，比如音箱连着键盘（第 1 例）、杯子连着远处另一只杯子（第 2 例）、插座连着旁边的深色物体（第 3 例）。
盒子按类别尺寸收紧后，这些多余部分被剪掉，精度明显上升。</p>
<p><b>修边出错的三种情况</b>：</p>
<ul>
<li><b>盒子放错地方</b>：几个开关挨在一起时，盒子放在高斯"最密"的地方，落到了旁边的开关上，真物体反而被剪掉（变差第 4 例）；或者盒子偏到墙上（变差第 3 例）。</li>
<li><b>物体比典型尺寸大</b>：多联插座在标注里算一个物体，比单个插座大得多，盒子把它剪得只剩一小块，甚至整个剪没（变差第 1、2 例）。</li>
<li><b>补进了别的东西</b>：往盒子里补背景点时，把旁边的水龙头和墙面也补了进来（变差第 5 例）。</li>
</ul>
<p><b>修边管不到的</b>：预测本来就缺的部分。比如垃圾桶（变好第 7 例），基线只盖住一部分，修边后也只多盖了一点，大半个桶仍然缺着。
盒子只能在已有的点附近补，物体真正缺的高斯多半不在候选里。这和理想上限的测量一致：补缺的空间（+9.9）比剪多余（+6.5）大，而修边实际只拿到 +0.2。</p>
</div>
</body></html>
"""
(d / "index.html").write_text(html, encoding="utf-8")
print("wrote", d / "index.html")
