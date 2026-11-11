# 证据文件清单

## 本轮前沿（救回噪声 + CLIP 命名）
| 文件 | 内容 |
|---|---|
| eval_tile0.8_clip.json | 基线：0.8 m 分块 + CLIP 命名（严格 32，精度 0.134） |
| eval_rescue_clip.json | 救回（宽：r1.5/m40）+ CLIP，无间隔过滤（严格 38，精度 0.073） |
| eval_rescue_r15_m80.json | 同上的中间版本（严格 32、小目标宽松 28，说明救回只涨召回） |
| eval_strict_clip.json | 救回（严：r1.3/m100/a2.0）+ CLIP（严格 38，精度 0.093） |
| eval_tight_clip.json | **救回（更严：r1.2/m200/a1.6）+ CLIP（严格 36，精度 0.115）** |
| eval_gap_clip.json | 加了"离已有实例≥6 cm"过滤（严格 33）——证明这条规则会排除真实物体 |
| naming_strict.json / naming_tight.json | 两次救回实例的 CLIP 命名明细 |

## 六种"改已有实例"的阴性对照
| 文件 | 内容 |
|---|---|
| eval_A.json | 同一类别假设下合并 |
| eval_namingB.json | 0.8 与 3.0 两套尺度的类别仲裁 |
| eval_cck025/05/075.json | 聚类阶段按类别阈值的 k 扫描（单调下降） |
| eval_csc_class/global/shuffle.json | 类别尺度归一化空间项的三条件对照 |
| struct_fixed/class/shuffled.json | 结构测量窗口（固定 k / 类别 r_c / 错配） |

## 前一轮基线
| 文件 | 内容 |
|---|---|
| eval_s0_sf26.json | `sf_*` 语义头命名（严格 7） |
| eval_w10.json | CLIP 命名（严格 16） |
| naming_clip_all26.json | 181 个实例的 CLIP 命名明细（判对 107） |
