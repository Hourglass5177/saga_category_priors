"""Offline, self-contained review of frozen candidate points and membership."""
from __future__ import annotations

import base64
from html import escape
import json
from pathlib import Path

import numpy as np

from .evaluation import visualization_payload
from .integration import apply_local_decision
from .io import json_value


def _view_records(views):
    records = []
    for index, value in enumerate(views):
        row = {"path": value} if isinstance(value, (str, Path)) else dict(value)
        if "path" not in row:
            raise ValueError("a supplied preview needs an actual image path")
        path = Path(row["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif"}.get(path.suffix.lower())
        if mime is None:
            raise ValueError("preview images must be PNG, JPEG, WebP or GIF")
        records.append({"label": str(row.get("label", path.name)),
                        "camera_uid": row.get("camera_uid"), "role": row.get("role"),
                        "source_path": str(path.resolve()),
                        "image": "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")})
    return records


def write_object_report(output_dir, target, graph, match, decision, metrics=None, views=()):
    """Write report.html with no network/library dependency or invented previews.

    Metrics use ``{'object': ..., 'scene': ...}`` for explicitly separate
    evaluation scopes; a plain metrics dictionary is treated as object metrics.
    Views are paths or dictionaries with path, label, camera_uid and role.
    """
    data = visualization_payload(graph, target, decision, match)
    final_ids = apply_local_decision(target, decision)
    data.update(scene_id=target.scene_id, scope_kind=target.scope_kind,
                physical_owner_uid=target.physical_owner_uid,
                identity_anchor_ids=target.identity_anchor_ids.tolist(),
                current_owner=graph.current_owner.tolist(),
                total_initial_count=len(target.initial_g2_ids), total_final_count=len(final_ids),
                omitted_initial_count=int(np.count_nonzero(~np.isin(target.initial_g2_ids, graph.original_ids))),
                omitted_final_count=int(np.count_nonzero(~np.isin(final_ids, graph.original_ids))),
                match_status=match.status, energy=match.energy,
                reference_part_names=match.diagnostics.get("reference_part_names", graph.metadata.get("reference_part_names", [])),
                reobserve=decision.reobserve, views=_view_records(views))
    augmented = graph.metadata.get("point_domain") == "synthetic_training_rows"
    data["input_note"] = (
        "真实标注网格的适配检查：遮挡、混入部件和观察量由增强生成，初始成员是模拟状态；此页不代表真实场景或原 G2 的研究效果。"
        if augmented else "原 G2 与冻结候选预览；尚未应用学习匹配器的成员修改。"
        if graph.metadata.get("preview_only") else "")
    metrics = json_value(metrics or {})
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a dictionary with separate object and scene scopes")
    if "object" in metrics or "scene" in metrics:
        data["object_metrics"], data["scene_metrics"] = metrics.get("object"), metrics.get("scene")
    else:
        data["object_metrics"], data["scene_metrics"] = metrics or None, None
    encoded = json.dumps(json_value(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    encoded = encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    template = _HTML.replace("原 G2", "模拟初始成员").replace("高斯", "样本点") if augmented else _HTML
    html = template.replace("__TITLE__", escape(f"{target.target_uid} · 三维成员对照")).replace("__DATA__", encoded)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
:root{color-scheme:dark;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;background:#10151d;color:#e4eaf3}
*{box-sizing:border-box}body{margin:0}main{max-width:1680px;margin:auto;padding:24px}h1{font-size:24px;margin:0 0 6px}
h2{font-size:18px;margin:0 0 12px}p{margin:6px 0}.muted{color:#9aa9be}.eyebrow{font-size:12px;letter-spacing:.14em;color:#7bb9ff;margin-bottom:8px}
.top,.toolbar,.legend,.stats{display:flex;gap:14px;flex-wrap:wrap;align-items:center}.top{justify-content:space-between;align-items:flex-start}
.toolbar{background:#1a2330;border:1px solid #334156;border-radius:12px;padding:12px;margin:18px 0 10px}
select,input,button{font:inherit;background:#0d1521;color:#edf3ff;border:1px solid #46566d;border-radius:6px;padding:5px 8px}
button{cursor:pointer}button:hover{border-color:#81b9ff}.toolbar label{display:flex;gap:6px;align-items:center}
input[type=number]{width:100px}.legend{font-size:12px;margin:10px 0 14px}.dot{width:9px;height:9px;display:inline-block;border-radius:50%;margin-right:5px}
.viewers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.panel,section{border:1px solid #334156;background:#151e2a;border-radius:12px;overflow:hidden}
.panel header{padding:10px 14px;display:flex;justify-content:space-between}.panel canvas{display:block;width:100%;height:430px;background:#0a1019;touch-action:none;cursor:grab}
.panel canvas:active{cursor:grabbing}.panel footer{padding:7px 12px;color:#9aa9be;font-size:12px;min-height:34px}
.stats{gap:10px;margin:16px 0}.stat{background:#1a2635;border-radius:9px;padding:10px 14px;min-width:110px}.stat strong{font-size:22px;display:block}
.details{display:grid;grid-template-columns:minmax(240px,.8fr) minmax(320px,1.2fr);gap:14px;margin-top:16px}section{padding:16px;margin-top:16px}.details section{margin-top:0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 ui-monospace,Consolas,monospace;max-height:400px;overflow:auto;margin:8px 0}
details summary{cursor:pointer;color:#b9cce7}.metric-row{display:flex;justify-content:space-between;border-bottom:1px solid #2b394c;padding:5px 0;gap:12px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}.gallery figure{margin:0}.gallery img{width:100%;max-height:550px;object-fit:contain;background:#0b111a;border-radius:8px}.gallery figcaption{font-size:13px;margin-top:6px}
.notice{padding:9px 12px;border-left:3px solid #e4af55;background:#33291c;color:#f3d59d;border-radius:4px;margin:12px 0}
#tooltip{position:fixed;display:none;pointer-events:none;padding:7px 10px;background:#26364e;border:1px solid #7995b9;border-radius:6px;font-size:12px;z-index:10;max-width:300px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{text-align:left;border-bottom:1px solid #2b394c;padding:6px 8px}th{color:#9fb1ca}.table-wrap{max-height:280px;overflow:auto}
@media(max-width:1000px){.viewers{grid-template-columns:1fr}.panel canvas{height:370px}.details{grid-template-columns:1fr}main{padding:14px}}
</style></head><body><main>
<div class="top"><div><div class="eyebrow">FROZEN GAUSSIAN MEMBERSHIP</div><h1 id="heading"></h1><p class="muted" id="subtitle"></p></div><p class="muted" id="match-info"></p></div>
<div id="notice"></div><div class="stats" id="stats"></div>
<div class="toolbar"><label>颜色 <select id="color"><option value="change">成员变化</option><option value="part">对应部件</option><option value="region">候选区域</option></select></label>
<label>显示 <select id="filter"><option value="all">全部</option><option value="changed">仅增删</option><option value="uncertain">未知与冲突</option></select></label>
<label>每窗点数 <select id="limit"><option value="10000">10,000</option><option value="30000" selected>30,000</option><option value="0">全部</option></select></label>
<label>点大小 <input id="size" type="range" min="1" max="5" step=".5" value="2"></label>
<label>原始 ID <input id="find-id" type="number" min="0" placeholder="0"></label><button id="find">定位</button><button id="reset">重置视角</button></div>
<p class="muted">拖动旋转，Shift + 拖动平移，滚轮缩放；三个窗口共用相机和尺度。点选查看原始编号、区域及部件对应。</p>
<div class="legend" id="legend"></div><div class="viewers">
<div class="panel"><header><strong>候选区域</strong><span class="muted" id="count-candidate"></span></header><canvas id="candidate"></canvas><footer id="foot-candidate"></footer></div>
<div class="panel"><header><strong>原 G2</strong><span class="muted" id="count-before"></span></header><canvas id="before"></canvas><footer id="foot-before"></footer></div>
<div class="panel"><header><strong>新成员</strong><span class="muted" id="count-after"></span></header><canvas id="after"></canvas><footer id="foot-after"></footer></div></div>
<div class="details"><section><h2>所选高斯</h2><pre id="selection">点选一个高斯，或输入原始 ID。</pre></section><section><h2>区域与部件对应</h2><div class="table-wrap"><table><thead><tr><th>区域</th><th>点数</th><th>归属</th><th>参考部件</th></tr></thead><tbody id="regions"></tbody></table></div></section></div>
<div class="details"><section><h2>对象范围评价</h2><div id="object-metrics"></div></section><section><h2>整场实例评价</h2><div id="scene-metrics"></div></section></div>
<section><h2>实际图像与投影</h2><div class="gallery" id="gallery"></div></section>
<section><details><summary>观察来源与后续观察请求</summary><pre id="evidence"></pre></details></section>
<p class="muted">当前页面仅改变显示视角；原始几何和高斯编号保持不变。对象局部指标与整场一对一实例指标分别呈现。</p>
</main><div id="tooltip"></div><script id="report-data" type="application/json">__DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("report-data").textContent), el=id=>document.getElementById(id);
const colors={retained:"#67a7ee",added:"#4ed3a2",removed:"#f47c73",unknown:"#9ba5b5",conflict:"#e7b457",candidate:"#465367"};
const names={retained:"保留",added:"新增",removed:"删除",unknown:"未知",conflict:"冲突",candidate:"其他候选"};
const roleNames={target:"目标",external:"外部",unknown:"未知"};
const fmt=n=>n.toLocaleString("zh-CN"), count=v=>v.reduce((s,x)=>s+(x?1:0),0);
el("heading").textContent=D.target_uid;el("subtitle").textContent=`${D.scene_id} · 范围 ${D.scope_node} (${D.scope_kind}) · ${D.original_ids.length} 个候选高斯`;
el("match-info").textContent=`匹配 ${D.match_status} · 参考 ${D.reference_uid||"未知"} · 姿态 ${(D.pose||{}).status||"未知"}`;
const added=D.initial_g2.reduce((s,x,i)=>s+(!x&&D.final_membership[i]?1:0),0), removed=D.initial_g2.reduce((s,x,i)=>s+(x&&!D.final_membership[i]?1:0),0);
for(const [label,value] of [["原 G2",D.total_initial_count],["新成员",D.total_final_count],["新增",added],["删除",removed],["未知/冲突",D.change_state.filter(x=>x==="unknown"||x==="conflict").length]]){
 const item=document.createElement("div");item.className="stat";const strong=document.createElement("strong");strong.textContent=fmt(value);item.append(strong,document.createTextNode(label));el("stats").append(item);
}
if(D.omitted_initial_count||D.omitted_final_count){const note=document.createElement("div");note.className="notice";note.textContent=`候选图没有坐标的成员：原 G2 ${D.omitted_initial_count}，新成员 ${D.omitted_final_count}。统计包含这些成员，三维窗口只显示具有坐标的候选。`;el("notice").append(note);}
if(D.input_note){const note=document.createElement("div");note.className="notice";note.textContent=D.input_note;el("notice").append(note);}
function partName(region){const p=D.matched_parts[region];return p===null?"未对应":(D.reference_part_names[p]||`部件 #${p}`);}
function legend(){const box=el("legend");box.replaceChildren();const mode=el("color").value,rows=[];
 if(mode==="change"){for(const [key,label] of Object.entries(names))rows.push([colors[key],label]);}
 else if(mode==="part"){for(const p of new Set(D.matched_parts)){rows.push([p===null?"#8793a5":`hsl(${(p*137.508)%360} 65% 66%)`,p===null?"未对应":(D.reference_part_names[p]||`部件 #${p}`)]);}}
 else for(let r=0;r<D.region_names.length;r++)rows.push([`hsl(${(r*137.508)%360} 65% 66%)`,`区域 ${r}`]);
 for(const [color,label] of rows.slice(0,32)){const span=document.createElement("span"),dot=document.createElement("i");dot.className="dot";dot.style.background=color;span.append(dot,document.createTextNode(label));box.append(span);}
 if(rows.length>32)box.append(document.createTextNode(`另 ${rows.length-32} 项可在区域表中查看`));
}legend();
const sizes=Array(D.region_names.length).fill(0);for(const r of D.point_regions)sizes[r]++;
for(let r=0;r<sizes.length;r++){const tr=document.createElement("tr");for(const value of [`${r} · ${D.region_names[r]}`,fmt(sizes[r]),roleNames[D.region_owners[r]]||D.region_owners[r],partName(r)]){const td=document.createElement("td");td.textContent=value;tr.append(td);}el("regions").append(tr);}
function metricBlock(id,value){const container=el(id);if(!value){container.textContent="未提供此范围的评价。";container.className="muted";return;}
 const labels={delta_iou:"IoU 变化",delta_mean_iou:"平均 IoU 变化",added_count:"新增高斯",removed_count:"删除高斯",mean_matched_iou:"一对一平均 IoU",gt_instances:"真值实例",predicted_instances:"预测实例",valid_points:"已知评价点"};
 for(const [key,label] of Object.entries(labels)){if(value[key]===undefined)continue;const row=document.createElement("div");row.className="metric-row";const left=document.createElement("span"),right=document.createElement("strong");left.textContent=label;const v=value[key];right.textContent=v===null?"未定义":(key.includes("iou")?(100*v).toFixed(2)+"%":String(v));row.append(left,right);container.append(row);}
 const details=document.createElement("details"),summary=document.createElement("summary"),pre=document.createElement("pre");summary.textContent="完整指标与计分范围";pre.textContent=JSON.stringify(value,null,2);details.append(summary,pre);container.append(details);
}
metricBlock("object-metrics",D.object_metrics);metricBlock("scene-metrics",D.scene_metrics);
if(!D.views.length){el("gallery").textContent="未提供图像或投影预览。";el("gallery").className="muted";}
for(const view of D.views){const fig=document.createElement("figure"),img=document.createElement("img"),caption=document.createElement("figcaption");img.src=view.image;img.alt=view.label;img.loading="lazy";caption.textContent=[view.label,view.camera_uid,view.role].filter(Boolean).join(" · ");fig.append(img,caption);el("gallery").append(fig);}
el("evidence").textContent=JSON.stringify({evidence_refs:D.evidence_refs,reobserve:D.reobserve,identity_anchor_ids:D.identity_anchor_ids,physical_owner_uid:D.physical_owner_uid},null,2);
const points=D.xyz, n=points.length, center=[0,0,0], low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
for(const p of points)for(let k=0;k<3;k++){low[k]=Math.min(low[k],p[k]);high[k]=Math.max(high[k],p[k]);}
for(let k=0;k<3;k++)center[k]=n?(low[k]+high[k])/2:0;
const scale=n?Math.max(...high.map((v,k)=>v-low[k]),1e-12):1;
const xyz=points.map(p=>p.map((v,k)=>(v-center[k])/scale)), panels=["candidate","before","after"], projection={};
let yaw=-.7,pitch=.35,zoom=1,panX=0,panY=0,selected=-1,scheduled=false;
function tint(i){const mode=el("color").value,r=D.point_regions[i];if(mode==="change")return colors[D.change_state[i]];
 const index=mode==="region"?r:D.matched_parts[r];return index===null?"#8793a5":`hsl(${(index*137.508)%360} 65% 66%)`;}
function visible(i,panel){if(panel==="before"&&!D.initial_g2[i])return false;if(panel==="after"&&!D.final_membership[i])return false;
 const f=el("filter").value,s=D.change_state[i];return f==="all"||(f==="changed"?D.initial_g2[i]!==D.final_membership[i]:(s==="unknown"||s==="conflict"));}
function render(){scheduled=false;const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch),size=Number(el("size").value),limit=Number(el("limit").value);
 const rotated=xyz.map(p=>{const x=cy*p[0]+sy*p[2],z=-sy*p[0]+cy*p[2];return [x,cp*p[1]-sp*z,sp*p[1]+cp*z];});
 for(const name of panels){const canvas=el(name),rect=canvas.getBoundingClientRect(),ratio=Math.min(devicePixelRatio||1,2),w=rect.width,h=rect.height;
 canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);ctx.fillStyle="#0a1019";ctx.fillRect(0,0,w,h);
 const factor=Math.min(w,h)*.78*zoom,indices=[];for(let i=0;i<n;i++)if(visible(i,name))indices.push(i);
 const total=indices.length,step=limit&&total>limit?total/limit:1,chosen=[];for(let j=0;j<total;j+=step)chosen.push(indices[Math.floor(j)]);
 if(selected>=0&&visible(selected,name)&&!chosen.includes(selected))chosen.push(selected);
 const projected=chosen.map(i=>({i,x:w/2+rotated[i][0]*factor+panX*w,y:h/2-rotated[i][1]*factor+panY*h,z:rotated[i][2]})).sort((a,b)=>a.z-b.z);
 for(const p of projected){ctx.fillStyle=tint(p.i);ctx.globalAlpha=D.change_state[p.i]==="candidate"?.45:.9;ctx.fillRect(p.x-size/2,p.y-size/2,size,size);}
 ctx.globalAlpha=1;const picked=projected.find(p=>p.i===selected);if(picked){ctx.strokeStyle="#fff";ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(picked.x,picked.y,size+5,0,Math.PI*2);ctx.stroke();}
 projection[name]=projected;el("count-"+name).textContent=fmt(total);el("foot-"+name).textContent=step>1?`显示 ${fmt(chosen.length)} / ${fmt(total)} 点；可选择“全部”查看全部候选。`:`显示全部 ${fmt(total)} 点`;
 ctx.strokeStyle="#586a82";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(14,h-18);ctx.lineTo(14+Math.min(w,h)*.15,h-18);ctx.stroke();ctx.fillStyle="#9aa9be";ctx.font="11px system-ui";ctx.fillText("共同尺度",14,h-25);
 }}
function redraw(){if(!scheduled){scheduled=true;requestAnimationFrame(render);}}
function pick(name,x,y){let best=null,bestD=144;for(const p of projection[name]||[]){const d=(p.x-x)**2+(p.y-y)**2;if(d<bestD){best=p;bestD=d;}}return best;}
function describe(i){const r=D.point_regions[i];return {"原始高斯 ID":D.original_ids[i],"xyz":D.xyz[i],"区域":r,"区域名称":D.region_names[r],"匹配部件":partName(r),"参考对象":D.reference_uid,"匹配归属":D.region_owners[r],"原 G2":D.initial_g2[i],"新成员":D.final_membership[i],"变化":names[D.change_state[i]],"原场景归属编号":D.current_owner[i],"身份锚点":D.identity_anchor_ids.includes(D.original_ids[i])};}
function select(i){selected=i;el("selection").textContent=i<0?"没有找到该原始 ID。":JSON.stringify(describe(i),null,2);redraw();}
for(const name of panels){const canvas=el(name);let drag=null,moved=0;
 canvas.addEventListener("pointerdown",event=>{drag=[event.clientX,event.clientY];moved=0;canvas.setPointerCapture(event.pointerId);el("tooltip").style.display="none";});
 canvas.addEventListener("pointermove",event=>{if(drag){const dx=event.clientX-drag[0],dy=event.clientY-drag[1];moved+=Math.abs(dx)+Math.abs(dy);drag=[event.clientX,event.clientY];if(event.shiftKey){panX+=dx/canvas.clientWidth;panY+=dy/canvas.clientHeight;}else{yaw+=dx*.008;pitch=Math.max(-1.55,Math.min(1.55,pitch+dy*.008));}redraw();return;}
 const rect=canvas.getBoundingClientRect(),p=pick(name,event.clientX-rect.left,event.clientY-rect.top),tip=el("tooltip");tip.style.display=p?"block":"none";if(p){tip.textContent=`ID ${D.original_ids[p.i]} · 区域 ${D.point_regions[p.i]} · ${partName(D.point_regions[p.i])}`;tip.style.left=Math.min(innerWidth-280,event.clientX+12)+"px";tip.style.top=event.clientY+12+"px";}});
 canvas.addEventListener("pointerup",event=>{if(moved<5){const rect=canvas.getBoundingClientRect(),p=pick(name,event.clientX-rect.left,event.clientY-rect.top);if(p)select(p.i);}drag=null;});
 canvas.addEventListener("pointercancel",()=>{drag=null;});canvas.addEventListener("pointerleave",()=>{el("tooltip").style.display="none";});
 canvas.addEventListener("wheel",event=>{event.preventDefault();zoom=Math.max(.1,Math.min(20,zoom*Math.exp(-event.deltaY*.001)));redraw();},{passive:false});
}
for(const id of ["color","filter","limit","size"])el(id).addEventListener("input",redraw);
el("color").addEventListener("input",legend);
el("find").addEventListener("click",()=>{const value=el("find-id").value;select(value===""?-1:D.original_ids.indexOf(Number(value)));});
el("find-id").addEventListener("keydown",event=>{if(event.key==="Enter")el("find").click();});
el("reset").addEventListener("click",()=>{yaw=-.7;pitch=.35;zoom=1;panX=panY=0;redraw();});
addEventListener("resize",redraw);redraw();
</script></body></html>'''


__all__ = ["write_object_report"]
