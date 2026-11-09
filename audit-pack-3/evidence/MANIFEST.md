# 证据文件清单

全部由真实运行产生，路径对应项目内的 `outputs/`。`verify_claims.py` 读取的就是这些文件。

## 主结果

| 文件 | 内容 |
|---|---|
| `eval_old_6.json` / `eval_old_20.json` | 原管线（类别掩码特征）在 6 / 20 场景上的评测 |
| `eval_amg_6.json` / `eval_amg_20.json` | 换 SAM 自动掩码特征后，同样 6 / 20 场景 |
| `eval_tile_amg_26.json` | **主结果**：AMG 特征 + 1.5 m 分块，26 场景 |
| `eval_merged_6.json` | 在上一行基础上加相邻实例合并（相似度 0.85） |

## 类别感知口径

| 文件 | 内容 |
|---|---|
| `eval_strict_semantic_6.json` | 严格命中（要求类别一致），类别来自纯语义特征 |
| `eval_strict_fused_6.json` | 严格命中，类别来自尺寸先验 + 校准融合 |
| `eval_b3.json` | B3 多尺度先验选择之后的严格命中 |

## 取舍与消融

| 文件 | 内容 |
|---|---|
| `eval_tile2.5.json` / `eval_tile3.5.json` | 分块尺寸 2.5 m / 3.5 m |
| `eval_cm12.json` / `eval_cm16.json` | 中心合并阈值 0.12 / 0.16 |

## 诊断

| 文件 | 内容 |
|---|---|
| `sep_old_6.json` / `sep_amg_6.json` | 特征可分性：每个目标的内部相似度与"与支撑面相似度" |
| `prior_class_eval.json` | 110 个匹配实例的类别判读，纯语义 vs 融合，逐条记录 |
| `class_sweep.json` | 判类参数的 48 组扫描结果（截断/完整高斯 × 权重 × 温度 × 原型鲁棒性） |

## 复现方式

每个文件由其同名工具在 26 场景（或 6/20 场景子集）上产生，命令行见报告第 9 节与
`code/` 下的脚本。关键点：

- 特征：`train_contrastive_feature.py`，`--masks_path` 指向 SAM 自动掩码；
- 聚类：`tools/scale_adaptive_cluster.py`，`--tile-size 1.5 --tile-sample 2000 --tile-halo 0.6`；
- 评测：`tools/target_eval.py`，加 `--class-aware` 得到严格口径；
- 可分性：`tools/feature_separability.py`；
- 判类：`tools/eval_class_naming.py`、`tools/class_prior_sweep.py`。
