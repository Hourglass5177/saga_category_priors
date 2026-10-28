# 归档区

2026-10-29 归档。这里放退出主线、但需要查阅或引用的代码。

**不保证可运行。** 这些模块被整体搬出 `category_priors` 包，相对 import 已经断开。要真正跑其中任何一条实验，请从 git tag `archive/gpt-2026-10-28`（或分支 `legacy`）检出完整树，不要在归档目录里修 import。

## 为什么归档

主线回到老师原版四步流程（`grounded_SAM_masks.py → get_scale.py → train_contrastive_feature.py → postprocess.py`）加 ScanNet200 官方评价。归档的都是已给出阴性结果、且不在主运行路径上的实验链。

| 目录 | 内容 | 为什么退出主线 |
|---|---|---|
| `packages/instance_formation/` | PanSt3R / MUSt3R / SAM3D / GenIA / ObjectGS 全量接入与训练 | 只训练二维感知，不进入三维成员；`correct` 条件化的是模型自身后验；单组一个 epoch 32 分钟，200×3 组约 320 GPU 小时 |
| `packages/category_knowledge/` | PartNet 结构匹配、PartField、MILP 归属 | CAD 只有 chair/table 两类；结构对应改善未转成真实分割收益 |
| `packages/joint_instance/` | 全场联合实例模型 | 自建浅层主干，两场景平均实例 IoU 3.39%，低于教师 B0 的 10.71% |
| `packages/category_relations/` | SAM3 + Qwen 类别关系 | 完整 103 GT 上加入关系表后下降 |
| `packages/observation_correction/`、`modules/observation_correction.py` | 固定观察校正与类别偏置 | 自动来源丢失原类别、目标身份错置；评价绑定错误物体 |
| `packages/object_explanation_v2/` | 对象解释闭环 | 未实际运行闭环 |
| `packages/object_scope/`、`packages/object_verification/` | AlphaCLIP、SAM、相机与观察层 | 只被已归档的 `run_effective_repair.py` 使用 |
| `experiments/` | 上述各条实验的运行入口 | 随实验一起归档 |
| `entrypoints/run_effective_repair*.py`、`recheck_evaluation.py` | 2026-09 有效回写的回放与重评 | 结果已在 `artifacts/dev2-object-scope-v2-20260909/`；公式保留在 `category_priors/effective_repair_core.py:g2_members` |
| `modules/` | 其余单文件实验模块 | 不在 `postprocess.py` 与评价路径的依赖闭包内 |
| `tests/` | 上述模块的测试 | 随模块归档 |

## 保留在主线的东西

G2 公式（`effective_repair_core.g2_members`，20 行）、类别先验拟合（`category_priors/priors.py`）、head/common/tail 分层（`evaluation_strata`）、ScanNet200 官方评价器（`scannet200_eval.py`）。

## 引用历史结果

结果文件仍在 `saga/artifacts/`、`saga/outputs/`，不受本次归档影响。文档里的结论按 `.agents/目标007来源更正.md` 与 `handoff.md` 的更正说明读。
