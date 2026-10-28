# 类别先验（轻基线）

2026-10-29 起只保留老师原版流程与 ScanNet200 评价所需的模块。已归档的实验见 [legacy/README.md](../legacy/README.md)。

| 模块 | 作用 |
|---|---|
| `candidate_bank.py` | 候选捕获、SAGA20 类别表、投票证据 |
| `semantic_voting.py` | 多视角实例投票 |
| `prediction_contract.py`、`prediction_finalization.py` | 预测收缩与导出契约 |
| `legacy_candidate_replay.py` | 老师原版 `filter3d(k=256)` + `filter_num(10)` 的精确复现 |
| `geometry.py`、`io.py`、`scannet.py`、`taxonomy.py` | 基础工具 |
| `evaluator.py`、`scannet200_eval.py` | 本地 AP 适配与官方 ScanNet200 评价 |
| `evaluation_strata.py` | head / common / tail 分层 |
| `priors.py` | 按物理场景平衡的类别尺寸/平滑统计与收缩 |
| `effective_repair_core.py` | G2 成员公式与一次场景合并 |

运行 `pytest tests -q` 会检查主路径没有反向依赖 `legacy/`。
