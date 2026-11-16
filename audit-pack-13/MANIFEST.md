# 第十三包：MaskClustering / 自动种子 Phase 1（2026-11-17）

## 结论

**Phase 1 预注册门未通过；停止进入 Phase 2（类别先验）。**

21 个冻结小目标，6 个 pilot 场景：

| 方法 | hit25（IoU≥.25） | usable（纯度≥.5 且覆盖≥.05） |
|---|---:|---:|
| AMG 种子池（现有基线） | 4/21 | **13/21** |
| MC + AMG | 10/21 | 6/21 |
| MC + AMG + NMS | **11/21** | 10/21 |
| MC + CropFormer | 9/21 | **3/21** |

- MaskClustering 提升覆盖/召回，不提升纯度；CropFormer 公平输入也没有解决。
- 根因：AMG 是重叠区域提案；CropFormer 也把部分小目标并进更大实体/漏检；类别先验无法拆分已混合 cluster。
- 详细分析：`docs/新方向-MaskClustering-2026-11-17.md`。

## 证据

| 文件 | 内容 |
|---|---|
| `evidence/phase1_rows.json` | 21 目标 × 4 方法的 per-target IoU/coverage/purity |
| `../docs/新方向-MaskClustering-2026-11-17.md` | 方法、结果、门判定、下一步 |
| `$W/outputs/mc-20261117/clusters/` | AMG / NMS / CropFormer 的 cluster JSON |
| `$W/cropformer-data/*/output/mask/` | CropFormer 2D 实例掩码 |
| `$W/third_party/ckpt/CropFormer_hornet_3x_03823a.pth` | CropFormer 权重（用户提供） |

## 场景内特征适配（2026-11-17，阴性）

16 个有宿主目标：

| 指标 | raw 32D | adapted |
|---|---:|---:|
| 目标-宿主 AUC 中位 | 0.5152 | 0.5032 |
| margin 中位 | 0.0063 | 0.0049 |
| AUC≥0.65 | — | 6/16 |

- 每场景独立投影（32→64→32），CropFormer mask 正负对 + 硬负样本 + SupCon/margin；训练不用 GT。
- 中位 AUC 没提高，margin 略降；单场景 scene0100 的提升不具普遍性。
- 判定：**阴性；停全管线**。详细分析：`docs/特征适配-2026-11-17.md`。

| 文件 | 内容 |
|---|---|
| `evidence/feature_adapt_eval_21.json` | 16 目标 raw/adapted AUC/margin |

## 复现

见 `docs/新方向-MaskClustering-2026-11-17.md` §6；官方代码在 `tools/mc_official/`，数据 adapter 在 `tools/mc_backprojection.py`。
