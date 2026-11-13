# 证据文件清单

| 文件 | 内容 |
|---|---|
| residual_dev.json | dev 47 场景的真实残余块（17710 块，1600 块纯度≥0.6 且词表内） |
| residual_hold.json | holdout 23 场景（6245 块，822 纯块） |
| residual_arms.json | 固定预算 20/场景的四组精度与置换 p（A 0.086 / B 0.099 / C 0.117 / D 0.114；C p=0.144） |
| residual_auc.json | dev+holdout 全量 AUC（11118 候选、1115 正样本）：A 0.5031 / B 0.5047 / C 0.5139 / D 0.5192；C 置换均值 0.5049、最大 0.5202 |
| naming_clip_all26.json | CLIP 命名明细（181 实例，判对 107） |
| eval_s0_sf26.json / eval_w10.json | `sf_*` 命名 7 vs CLIP 命名 16（严格命中） |

## 说明

`residual_*.json` 是诊断数据：GT 只用于事后关联与监督标签，不进入推理。
`residual_auc.json` 的尺寸律在同一批残块上拟合与打分（泄漏），因此它回答的是
"这些信号有多可分"，不回答"泛化如何"。
