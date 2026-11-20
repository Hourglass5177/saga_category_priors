# 当前仓库索引（2026-11-19 清理后）

本仓库只保留老师四步 SAGA 管线、当前评测/协议代码和最近的必要结果记录。旧审计包、历史实验文档、`artifacts/`、`outputs/`、`tmp/`、旧工具和旧测试已移到仓库外：

`F:\3DGS_Research_archive_20261119\saga-repo-archive`

清理前完整 git bundle：`F:\3DGS_Research_archive_20261119\saga-repo-archive/repo-before-cleanup.bundle`；归档清单：`F:\3DGS_Research_archive_20261119\saga-repo-archive/MANIFEST.md`。所有移出的内容可原路径恢复。

## 当前结果，先读

1. [根因审查：指标与数据](根因审查-指标与数据-2026-11-18.md)
2. [B0/B1 复现记录](B0-B1复现-2026-11-18.md)
3. [现有变体 AP](变体AP-2026-11-18.md)
4. [Tail3DGS-Bench 数据卡](benchmark/Tail3DGS-Bench.md)
5. [易错清单](易错清单.md)
6. [原始 SAGA 与四楼数据](原始SAGA与四楼数据-2026-11-19.md)（lab 基线已复现）
7. [Host 类别条件 2D](Host-类别条件2D-2026-11-20.md)
8. [Reference 候选身份与合并](Reference-候选身份与合并-2026-11-19.md)
8. [Host 判别切分 8e6](Host-判别切分-8e6-2026-11-19.md)
8. [Host 多视角 Lift 6 案例](Host-多视角Lift-6案例-2026-11-19.md)
8. [Lab 类别证据 CLIP](Lab-类别证据-CLIP-2026-11-19.md)
8. [Lab 候选先验](Lab-候选先验-2026-11-19.md)
8. [Lab 基线复现与保护实验](Lab-基线复现与保护实验-2026-11-19.md)
8. [清理记录](清理记录-2026-11-19.md)

## 当前唯一可复现基线

- B0：`4.8348 / 12.3609 / 16.9391`（48 场景，454 GT，historical10）
- B1：`4.8225 / 12.2891 / 18.0528`（同上）
- 文档里的 B0 `4.8225 / 12.29 / 18.05` 实际等于当前 B1。
- 历史 B1 5.616、旧 B0 5.452 不可验证：旧 `6239d976` 输出没有 AP score。
- 任何新方法必须同时看 **mAP、AP50、large/head AP**，不能用 AP25 单独报收益。

## 下一步（未执行）

老师电话里“效果不错”指原始默认 `other_classes` 在“四楼办公室”场景上的结果，不是 9/11 学生截图，也不是当前 B0/B1。先恢复原始办公室基线，再做“小物体通过噪声/过滤阶段保护”的独立 arm；具体见对话记录，不在本索引重复。

## 目录

- `grounded_SAM_masks.py`、`get_scale.py`、`train_contrastive_feature.py`、`postprocess.py`、`train_scene.py`：老师主流程，**未改**。
- `category_priors/`：当前评测与先验代码。
- `tools/`：当前协议/评测/benchmark/重建工具。
- `configs/baseline/`：当前 reference、48 场景、47 共同场景、5-fold、variants。
- `configs/benchmark/`：Tail3DGS-Bench 数据卡配置。
- `evidence/teacher-g2/`：老师 9/11 G2 关键结果的小型证据。
- `evidence/2026-11-18/`：当前 B0/B1/变体证据。

历史审计与旧实验只从归档读取，不再进入工作树。
