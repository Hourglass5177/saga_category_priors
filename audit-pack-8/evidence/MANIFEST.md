# 证据文件清单

## 空格划分后的 holdout 五组（23 场景）
| 文件 | 内容 |
|---|---|
| eval_sp_base/none/union/class/shuffle.json | 基线 19 / A 19 / B 19 / C 21 / D 20（严格命中） |
| eval_p8_1..20.json | 20 次随机配对的置换分布（19 或 20，无一次 ≥21） |
| split_space.json | 按 sceneXXXX 分组后的划分（交叉 0） |
| apfix_base.json / apfix_class.json | 修正协议后的 AP25/AP50 |

## 片段观测模型
| 文件 | 内容 |
|---|---|
| fragment_model.json | 每类每可见比例的 μ/σ（全局 μ=−0.717, σ=0.634） |
| eval_fr_base/class/fragment.json | holdout 三组（19 / 21 / 22） |
| thresholds_frag.json | dev 上片段模型的阈值扫描（全部 feasible=false） |

## 跨视角共视
| 文件 | 内容 |
|---|---|
| consensus_rescue.json | dev 真实救回候选的 median_iou / agree |
| probe_ious/<scene>.json | 每个候选取与 GT 的最佳 IoU（用于分组） |
| consensus_ho.json | holdout 候选的共视分数 |
| eval_gate_ho.json / eval_rank_ho.json | 硬阈值门控 / 排序+预算 的 holdout 结果（均为 19） |

## 判定说明
"共视证伪 C 的增益"依据的是 **holdout 上 9 个命中的分数表**（报告 §5），
它由 consensus_ho.json 与逐候选 IoU 直接得到，不经过任何拟合。
