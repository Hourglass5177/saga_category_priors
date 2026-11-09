# 证据文件清单

| 文件 | 内容 |
|---|---|
| eval_ab_amgfeat_a0.json | A/B 的对照臂：AMG 特征 + 语义类别，scene0100_00 |
| eval_ab_dual_norm_a0.json | A/B 的实验臂：双掩码（归一化语义损失）特征，同场景 |
| eval_tile_amg_26.json | 主结果：AMG 特征 + 1.5 m 分块，26 场景 |
| eval_merged_6.json | 上一行 + 实例合并（6 场景） |
| eval_strict_semantic_6.json | 严格口径，语义类别（已作废，保留对照） |
| eval_strict_fused_6.json | 严格口径，融合先验（已作废，保留对照） |
| eval_b3.json | B3 多尺度选择（已作废，保留对照） |
| eval_old_6.json / eval_old_20.json | 原管线基线，6 / 20 场景 |
| eval_amg_6.json / eval_amg_20.json | 换 AMG 监督源，6 / 20 场景 |
| eval_tile2.5.json / eval_tile3.5.json | 分块尺寸消融 |
| sep_old_6.json / sep_amg_6.json | 特征可分性 |
| prior_class_eval.json | 旧判类实验（110 样本，低支持为 0，已作废） |
| class_sweep.json | 旧判类参数扫描（通道错误，已作废） |

## 关于"已作废"

这些 JSON 本身没有错，错的是它们所依赖的特征：那些特征里 `sf_*` 通道是未训练的初始值。
保留是为了让审计能对照"修复前我们看到了什么"。verify_claims.py 里对它们的核对只验证
报告没有误引数字，不代表结论仍成立。
