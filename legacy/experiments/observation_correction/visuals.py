"""Small full-image comparisons and a standalone rotating point-cloud viewer."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np


LABELS = ("可见性汇总", "通用校正", "类别校正")


def _font(size):
    from PIL import ImageFont
    for path in ("/home/hust/3dgs-research/runtime/fonts/msyh.ttc",
                 "C:/Windows/Fonts/msyh.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "C:/Windows/Fonts/arial.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _overlay(rgb, mask, color=(255, 156, 42), alpha=.48):
    result = np.asarray(rgb, np.uint8).copy()
    selected = np.asarray(mask, bool)
    result[selected] = (result[selected] * (1 - alpha) +
                        np.asarray(color) * alpha).astype(np.uint8)
    # A one-pixel contour preserves small features at the full-image scale.
    core = selected.copy()
    core[1:-1, 1:-1] &= (selected[:-2, 1:-1] & selected[2:, 1:-1]
                         & selected[1:-1, :-2] & selected[1:-1, 2:])
    result[selected & ~core] = color
    return result


def observation_panel(path, rgb, observation, arrays=None, *, title="", source=None):
    """Show the saved construction input and masks without loading annotations."""
    from PIL import Image, ImageDraw

    rgb = np.asarray(rgb, np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB construction image")
    arrays = {} if arrays is None else arrays
    shape = rgb.shape[:2]
    actual_input = observation.get("actual_input") or {}
    crop = actual_input.get("crop")
    domain = arrays.get("actual_observed_pixels")
    if domain is None and crop:
        domain = np.zeros(shape, bool)
        left, top, width, height = (int(crop[key]) for key in ("left", "top", "width", "height"))
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(shape[1], left + width), min(shape[0], top + height)
        if x1 > x0 and y1 > y0:
            domain[y0:y1, x0:x1] = True
    if domain is not None:
        domain = np.asarray(domain, bool)
        if domain.shape != shape:
            raise ValueError("Construction domain must use original RGB coordinates")
    source = arrays.get("source", source)
    masks = (source, arrays.get("sam"), arrays.get("coverage_foreground"))
    for value in masks:
        if value is not None and np.asarray(value).shape != shape:
            raise ValueError("Construction masks must use original RGB coordinates")
    statuses = {
        "complete": "观察完成", "completed": "观察完成", "ok": "观察完成", "success": "观察完成",
        "unlocalized": "未能定位来源", "no_positive_optical_depth": "来源没有有效正深度",
        "no_reliable_point": "缺少可靠正提示点", "observation_missing": "观察文件缺失",
        "prediction_missing": "分割与覆盖数组缺失", "pending": "观察尚未完成",
        "running": "观察仍在进行",
    }
    code = observation.get("status", "observation_missing")
    status = statuses.get(code, f"观察未完成（状态代码：{code}）")
    reason = observation.get("reason")
    if reason:
        status += "；原因：" + str(reason)
    panels = [("原照片", rgb.copy())]
    colors = ((70, 205, 255), (255, 156, 42), (64, 216, 140))
    names = ("来源投影", "实际分割", "覆盖前景（参与覆盖评分）")
    for name, value, color in zip(names, masks, colors):
        if value is None:
            label, pixels = name + "：未生成", rgb.copy()
        else:
            mask = np.asarray(value, bool)
            label = f"{name}：{int(mask.sum()):,} 像素"
            if name == "实际分割" and domain is not None and domain.any():
                label += f"（占输入域 {100 * (mask & domain).sum() / domain.sum():.1f}%）"
            pixels = _overlay(rgb, mask, color)
        if domain is not None:
            pixels[~domain] = (pixels[~domain].astype(float) * .42).astype(np.uint8)
        panels.append((label, pixels))
    panel_width = min(shape[1], 800)
    panel_height = round(shape[0] * panel_width / shape[1])
    margin, band, heading = 12, 36, 106
    canvas = Image.new("RGB", (2 * panel_width + 3 * margin,
                              2 * (panel_height + band) + 3 * margin + heading), "#17212d")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, fill="white", font=_font(20))
    draw.text((margin, 40), status, fill="#e5edf8", font=_font(16))
    detail = "黄色框：实际输入域；红色十字：正提示点；其余面板中输入域外变暗。"
    if domain is None:
        detail = "实际输入域未记录；红色十字表示已记录的正提示点。"
    draw.text((margin, 69), detail, fill="#c0cfdf", font=_font(16))
    point = actual_input.get("point_image")
    scale_x, scale_y = panel_width / shape[1], panel_height / shape[0]
    bounds = None
    if domain is not None and domain.any():
        yy, xx = np.where(domain)
        bounds = (float(xx.min()), float(yy.min()), float(xx.max()), float(yy.max()))
    for index, (label, pixels) in enumerate(panels):
        x = margin + (index % 2) * (panel_width + margin)
        y = heading + margin + (index // 2) * (panel_height + band + margin)
        draw.text((x, y + 4), label, fill="white", font=_font(16))
        image_y = y + band
        canvas.paste(Image.fromarray(pixels).resize((panel_width, panel_height),
                                                  Image.Resampling.LANCZOS), (x, image_y))
        if bounds is not None:
            left, top, right, bottom = bounds
            draw.rectangle((x + left * scale_x, image_y + top * scale_y,
                            x + right * scale_x, image_y + bottom * scale_y),
                           outline="#ffe04d", width=3)
        if point is not None and len(point) == 2 and np.isfinite(point).all():
            px, py = float(point[0]), float(point[1])
            if 0 <= px < shape[1] and 0 <= py < shape[0]:
                px, py = x + px * scale_x, image_y + py * scale_y
                draw.ellipse((px - 8, py - 8, px + 8, py + 8), outline="white", width=3)
                draw.line((px - 11, py, px + 11, py), fill="#ff344c", width=3)
                draw.line((px, py - 11, px, py + 11), fill="#ff344c", width=3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return str(path)


def photo_comparison(path, rgb, known, truth, predictions, *, title="", metrics=None):
    """Six full-image panels; no crop or contributor domain changes the score."""
    from PIL import Image, ImageDraw

    rgb = np.asarray(rgb, np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image")
    known = np.asarray(known, bool)
    if known.shape != rgb.shape[:2]:
        raise ValueError("Known domain must use original RGB coordinates")
    panels = [("原照片", rgb)]
    if truth is None:
        panels.append(("目标与标注的对应未知", rgb.copy()))
    else:
        gt = _overlay(rgb, truth, (64, 216, 140))
        gt[~known] = (gt[~known].astype(float) * .35).astype(np.uint8)
        panels.append(("投影标注（未知区域变暗）", gt))
    methods = list(LABELS)
    for name in methods:
        label = name
        if metrics and metrics[name].get("iou") is not None:
            label += f"　交并比 {100 * metrics[name]['iou']:.1f}%"
        panels.append((label, _overlay(rgb, predictions[name])))
    generic, category = (np.asarray(predictions[name], bool) for name in methods[1:])
    change = _overlay(rgb, category & ~generic, (50, 230, 140), .7)
    change = _overlay(change, generic & ~category, (245, 70, 185), .7)
    panels.append(("类别相对通用：绿色新增，粉色移除", change))
    width = min(rgb.shape[1], 800)
    height = round(rgb.shape[0] * width / rgb.shape[1])
    margin, band, heading = 12, 33, 42
    canvas = Image.new("RGB", (3 * width + 4 * margin,
                              2 * (height + band) + 3 * margin + heading), "#17212d")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 11), title, fill="white", font=_font(20))
    for index, (label, pixels) in enumerate(panels):
        x = margin + (index % 3) * (width + margin)
        y = heading + margin + (index // 3) * (height + band + margin)
        draw.text((x, y + 3), label, fill="white", font=_font(16))
        image = Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y + band))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return str(path)


def pointcloud_viewer(path, xyz, rgb, local_members, written_members, *, title=""):
    """Self-contained canvas, with a common sampled domain for all conditions."""
    xyz, rgb = np.asarray(xyz), np.asarray(rgb)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
        raise ValueError("Expected matching N by 3 geometry and RGB")
    methods = list(local_members)
    union = np.unique(np.concatenate([
        np.asarray(values, np.int64) for group in (local_members, written_members)
        for values in group.values()
    ]))
    if np.any(union < 0) or np.any(union >= len(xyz)):
        raise ValueError("Object member outside geometry")
    rng = np.random.default_rng(0)
    selected = union if len(union) <= 32000 else np.sort(rng.choice(union, 32000, False))
    context = np.arange(len(xyz))
    if len(context) > 14000:
        context = np.sort(rng.choice(context, 14000, False))
    indices = np.union1d(context, selected)
    finite = np.isfinite(xyz[indices]).all(axis=1)
    indices = indices[finite]
    points = xyz[indices].astype(float)
    focus = xyz[union] if len(union) else points
    focus = focus[np.isfinite(focus).all(axis=1)]
    if len(focus):
        center = np.median(focus, axis=0)
        radius = max(float(np.linalg.norm(focus - center, axis=1).max()), .1)
    else:
        center, radius = np.zeros(3), 1.
    colors = np.asarray(rgb[indices], float)
    if colors.size and np.nanmax(colors) <= 1.01:
        colors *= 255
    colors = np.clip(np.nan_to_num(colors), 0, 255).astype(np.uint8)
    payload = {"xyz": np.round((points - center) / radius, 5).tolist(),
               "rgb": colors.tolist(), "methods": methods, "local": {}, "written": {},
               "counts": {}, "sampled": len(indices), "total": len(xyz)}
    for name in methods:
        for key, group in (("local", local_members), ("written", written_members)):
            payload[key][name] = np.isin(indices, group[name]).astype(np.uint8).tolist()
        payload["counts"][name] = {
            "local": len(local_members[name]), "written": len(written_members[name])}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = """<!doctype html><meta charset="utf-8"><title>__TITLE__</title>
<style>body{margin:0;background:#101823;color:#e8eef6;font:15px system-ui}
header{padding:14px 20px;background:#1a2738}select,button{font:inherit;margin:0 8px;padding:5px}
canvas{display:block;width:100vw;height:calc(100vh - 105px);touch-action:none}
small{color:#a9b8ce}#status{margin-top:8px}</style>
<header><b>__TITLE__</b> <select id="method"></select>
<select id="mode"><option value="written">实际写回</option><option value="local">局部选中</option></select>
<label><input type="checkbox" id="context">显示场景背景</label>
<button id="reset">重置视角</button><br>
<small>拖动旋转；滚轮缩放。各方法共用采样点；橙色为当前物体，灰色为场景背景。</small>
<div id="status"></div></header><canvas id="view"></canvas>
<script>
const d=__DATA__, canvas=document.getElementById('view'),ctx=canvas.getContext('2d');
const method=document.getElementById('method'),mode=document.getElementById('mode');
for(const m of d.methods){const o=document.createElement('option');o.value=o.textContent=m;method.append(o)}
let yaw=.65,pitch=-.45,zoom=.8,drag=null;
function draw(){
 canvas.width=canvas.clientWidth*devicePixelRatio;canvas.height=canvas.clientHeight*devicePixelRatio;
 const w=canvas.width,h=canvas.height,s=Math.min(w,h)*zoom;
 ctx.fillStyle='#101823';ctx.fillRect(0,0,w,h);
 const mask=d[mode.value][method.value],show=document.getElementById('context').checked;
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),pts=[];
 for(let i=0;i<d.xyz.length;i++){if(!mask[i]&&!show)continue;
 const [x,y,z]=d.xyz[i],a=cy*x-sy*y,b=sy*x+cy*y;
 pts.push([w/2+a*s,h/2-(cp*z-sp*b)*s,sp*z+cp*b,i])}
 pts.sort((a,b)=>a[2]-b[2]);
 for(const p of pts){const active=mask[p[3]];
 ctx.fillStyle=active?'#ffb04c':'#48586b';const r=active?2.3*devicePixelRatio:1*devicePixelRatio;
 ctx.fillRect(p[0]-r/2,p[1]-r/2,r,r)}
 const c=d.counts[method.value];
 document.getElementById('status').textContent=`成员：局部 ${c.local} / 写回 ${c.written}；交互预览共 ${d.sampled} / ${d.total} 点（抽样仅影响显示）`;
}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];draw()};
canvas.onpointerup=()=>drag=null;canvas.onpointercancel=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.001);zoom=Math.max(.03,Math.min(zoom,100));draw()};
document.getElementById('reset').onclick=()=>{yaw=.65;pitch=-.45;zoom=.8;draw()};
method.onchange=mode.onchange=document.getElementById('context').onchange=draw;
window.onresize=draw;draw();
</script>"""
    page = page.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return str(path)


def write_gallery(path, entries, *, title="固定观察：可见性汇总、通用校正、类别校正",
                  description=None, show_status=True):
    """Link every object, including those without a reliable GT identity."""
    path = Path(path)
    sections = []
    for row in entries:
        heading = html.escape(f"场景 {row['scene_id']} / {row['uid']} / {row.get('category') or '类别未知'}")
        status = "已匹配" if row.get("status") == "matched" else "未知"
        links = []
        for label, target in row.get("links", {}).items():
            relative = Path(target).relative_to(path.parent).as_posix()
            links.append(f'<a href="{html.escape(relative)}">{html.escape(label)}</a>')
        status_line = f"<p>标注对应：{status}</p>" if show_status else ""
        if row.get("quality_note"):
            status_line += "<p>" + html.escape(row["quality_note"]) + "</p>"
        sections.append(f"<article><h2>{heading}</h2>{status_line}<p>{' · '.join(links)}</p></article>")
    if description is None:
        description = ("照片按完整图像的已知官方标注评分。未知目标不计分但保留展示；局部与写回结果分别列出。"
                       "三维页面可拖动旋转；未取得可靠三维标注对应的对象只展示几何，不给三维分数。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<!doctype html><meta charset=utf-8><title>观察校正对照</title>"
                    "<style>body{max-width:1100px;margin:40px auto;padding:0 20px;font:16px system-ui;"
                    "background:#101823;color:#e5edf8}a{color:#82bcff}article{padding:16px 0;border-bottom:1px solid #35445a}"
                    "h2{font-size:20px}</style><h1>" + html.escape(title) + "</h1>"
                    "<p>" + html.escape(description) + "</p>"
                    + "".join(sections), encoding="utf-8")
    return str(path)
