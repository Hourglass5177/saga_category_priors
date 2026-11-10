# 证据文件清单

| 文件 | 内容 |
|---|---|
| eval_s0_sf26.json | `sf_*` 命名，26 场景，严格口径基线（严格 7） |
| eval_w10.json | 纯 CLIP 命名（严格 16） |
| eval_w075 / w05 / w025 | CLIP + 尺寸先验，权重 0.75 / 0.5 / 0.25 |
| eval_A.json | 路线 A：同一类别假设下合并 |
| eval_tile0.8_clip.json | 0.8 m 分块 + CLIP 命名（严格 32） |
| eval_tile3.0_clip.json | 3.0 m 分块 + CLIP 命名（严格 11） |
| eval_namingB.json | 路线 B：0.8 与 3.0 的类别仲裁（严格 22） |
| eval_cck025 / 05 / 075 | 路线 C：按类别阈值，k=0.25 / 0.5 / 0.75 |
| eval_cc08.json / eval_cc15.json | 路线 C 第一版（物理估算阈值，已废弃，保留作对照） |
| eval_tile_amg_26.json | 此前主结果（AMG 特征 + 1.5 m），未受本轮影响 |
| eval_merged_6.json | 主结果 + 实例合并（6 场景） |
| naming_clip_all26.json | CLIP 命名明细：181 个实例，判对 107 |
| naming_clip_pred.json | CLIP 命名在 6 场景上的明细（严格口径对照用） |
