# category_priors：评测协议与先验基础模块

只保留老师管线（`postprocess.py`）运行与 ScanNet/ScanNet++ 评测所需的模块；
其余实验模块在 git 分支 `archive/pre-restart-2026-12-06`。

| 模块 | 作用 | 被谁用 |
|---|---|---|
| `candidate_bank.py` | 候选捕获、SAGA20 类别表、投票证据 | `postprocess.py` |
| `semantic_voting.py` | 多视角实例类别投票 | `postprocess.py` |
| `legacy_candidate_replay.py` | 老师原版 `filter3d(k=256)` + `filter_num(10)` 的精确复现 | `postprocess.py` |
| `prediction_contract.py`、`prediction_finalization.py` | 预测收缩与 `output.json` 导出契约 | `postprocess.py` |
| `geometry.py`、`io.py`、`scannet.py`、`taxonomy.py` | 基础工具、词表 | 各处 |
| `evaluator.py`、`instance_projection.py` | ScanNet 口径 AP（逐类、阈值档、void） | `tools/eval_*`、`tools/tail_ap.py` |
| `evaluation_strata.py` | head / tail / large 分层 | `tools/eval_protocol.py` |
| `priors.py` | 按物理场景平衡的类别尺寸/平滑统计与收缩 | 先验构建 |
| `class_posterior.py` | 类别尺寸似然（`metric-priors-train-v2.json`）与类名别名 `ALIAS` | `tools/fuse_naming.py`、`tools/check_predictions.py` |
| `small_object_protection.py` | lab 场景"小簇保护"对照臂（已判负，保留作复现） | `tools/lab_reproduce.py` |
| `effective_repair_core.py` | G2 多视角回写的成员公式（老师 9-11 肯定过的组件） | 待接入 |
