"""SAM 3 单帧各环节耗时剖析（只读，3 帧，不写输出）。"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, "/mnt/data/3dgs-research/project/work/scale/saga-restart")
import numpy as np, torch
from PIL import Image
import tools.open_vocab_2d as ov
from transformers import Sam3Model, Sam3Processor

model = Sam3Model.from_pretrained(str(ov.MODELS / "sam3"), dtype=torch.bfloat16).cuda().eval()
proc = Sam3Processor.from_pretrained(str(ov.MODELS / "sam3"))
prompts = list(ov.PROMPTS); print("prompts", len(prompts))
scene = Path("/mnt/data/3dgs-research/project/work/scale/outputs/benchmark/prepared_val50sp/scenes/09c1414f1b/fastRecon/dense/sparse/0/images")
frames = sorted(scene.glob("*.jpg"))[40:43]
T = {}
def tic(): torch.cuda.synchronize(); return time.time()
def add(k, t0): torch.cuda.synchronize(); T[k] = T.get(k, 0) + time.time() - t0
tc = {}
with torch.no_grad():
    for f in frames:
        image = Image.open(f).convert("RGB"); W, H = image.size; out_size = (W // 2, H // 2)
        cands = []
        for source, box in ov.views(W, H, 0.6):
            crop = image.crop(box); vbox = ov.scaled_box(box, 0.5); size = (vbox[2]-vbox[0], vbox[3]-vbox[1])
            t = tic(); ii = proc(images=crop, return_tensors="pt").to("cuda"); add("预处理图像", t)
            t = tic(); vision = model.get_vision_features(pixel_values=ii.pixel_values.to(torch.bfloat16)); add("视觉编码", t)
            for s in range(0, len(prompts), 8):
                chunk = prompts[s:s+8]; n = len(chunk)
                emb = type(vision)(fpn_hidden_states=tuple(x.expand(n, *x.shape[1:]) for x in vision.fpn_hidden_states),
                                   fpn_position_encoding=tuple(x.expand(n, *x.shape[1:]) for x in vision.fpn_position_encoding))
                t = tic()
                texts = [proc(text=p, return_tensors="pt").to("cuda") for p in chunk]
                ids = torch.cat([x["input_ids"] for x in texts]); am = torch.cat([x["attention_mask"] for x in texts])
                add("文字分词", t)
                t = tic(); te = model.get_text_features(input_ids=ids, attention_mask=am, return_dict=True); add("文字编码", t)
                t = tic(); out = model(vision_embeds=emb, text_embeds=te, attention_mask=am); add("检测解码", t)
                t = tic(); res = proc.post_process_instance_segmentation(out, threshold=0.5, mask_threshold=0.5, target_sizes=[(size[1], size[0])]*n); add("后处理(掩码上采样)", t)
                t = time.time()
                for p, r in zip(chunk, res):
                    for m, b, sc in zip(r["masks"], r["boxes"], r["scores"]):
                        b = b.float().tolist()
                        if source != "full" and ov.touches_inner_border(b, vbox, out_size, 2): continue
                        cands.append({"mask": ov.paste(m.bool().cpu().numpy(), vbox, out_size), "name": p, "score": float(sc), "source": source})
                T["贴回(CPU)"] = T.get("贴回(CPU)", 0) + time.time() - t
        t = time.time(); merged = ov.merge(cands); T["合并(CPU)"] = T.get("合并(CPU)", 0) + time.time() - t
        t = time.time(); ov.write_frame(Path("/tmp/sam3prof.json"), f.stem, out_size, merged, 0); T["写文件(CPU)"] = T.get("写文件(CPU)", 0) + time.time() - t
tot = sum(T.values())
for k, v in sorted(T.items(), key=lambda x: -x[1]): print(f"{k:16s} {v/len(frames):6.2f} 秒/帧 {100*v/tot:5.1f}%")
print("合计", round(tot/len(frames), 2), "秒/帧")
