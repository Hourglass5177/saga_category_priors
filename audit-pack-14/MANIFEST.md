# 第十四包：Tail3DGS-Bench v1（2026-11-17）

## 结论

**Real 子集完成：10 个 ScanNet++ 场景 / 48 个目标，A0 在干净高分辨率数据上仍然只有 6 hit（12.5%）。**

| split | GT | hit | absorbed | missed | hit rate |
|---|---:|---:|---:|---:|---:|
| dev | 26 | 3 | 15 | 8 | 11.5% |
| holdout | 22 | 3 | 10 | 9 | 13.6% |
| **all** | **48** | **6** | **25** | **17** | **12.5%** |

- 干净 ScanNet++ 人工 GT + 1920×1440 + 120 帧 + 3DGS 15k，仍然 25/48 absorbed、17/48 missed。
- 4e0b 的目标支撑中位 **33 个高斯**，9/13 直接 missed；8e6 中位 422，11/12 absorbed。
- 所以“小物体被吞/漏”不是 ScanNet GT 脏；同时存在 **3DGS 支撑不足** 和 **A0 形成机制** 两类问题。
- `9444b90aaa` 因相机覆盖自检失败（union 0.148）排除，不是结果筛选。

## Real 逐场景

| 场景 | split | GT | hit | absorbed | missed | map% | support median |
|---|---|---:|---:|---:|---:|---:|---:|
| 618310ed87 | dev | 8 | 0 | 2 | 6 | 78.2 | 168 |
| 6855e1ac32 | dev | 2 | 1 | 0 | 1 | 79.7 | 2,474 |
| 69922a42d8 | dev | 3 | 0 | 2 | 1 | 88.6 | 7,378 |
| 80ffca8a48 | dev | 1 | 1 | 0 | 0 | 66.8 | 6,606 |
| 8e6ff28354 | dev | 12 | 1 | 11 | 0 | 78.6 | 422 |
| 4e0b8cbd33 | holdout | 13 | 0 | 4 | 9 | 61.1 | 33 |
| 66ba53719a | holdout | 1 | 0 | 1 | 0 | 82.4 | 9,851 |
| 8e22c48c20 | holdout | 2 | 1 | 1 | 0 | 71.0 | 25,701 |
| 909a9ea5fc | holdout | 3 | 2 | 1 | 0 | 86.1 | 4,082 |
| 928c9da20c | holdout | 3 | 0 | 3 | 0 | 84.0 | 895 |

## 特征可分性诊断

- 27 个有宿主 target：AUC 中位 **0.878**，20/27 ≥0.65；
- 8e6：12 个目标 AUC 中位 0.894，但 A0 11/12 absorbed → **不是特征不可分，是 A0 分组/归属**；
- 4e0b：9 个低支撑目标直接 missed（支撑中位 33），属于 **3DGS 支撑不足**；
- 证据：`evidence/benchmark_feature_diag.json`。

## A0 formation sweep（8e6，dev）

- baseline 1 hit / 11 absorbed / 0 missed；
- tile 0.8 m：0 / 2 / 10；
- sample 20k + min-size 2：0 / 10 / 2；
- 更细配置没有改善，只是把 absorbed 变 missed → **结构性形成问题，不是参数问题**；
- 证据：`evidence/8e6_formation_sweep.json`。

## Feature-guided split 原型（8e6，dev，阴性）

- A0 大 cluster 上做空间 kNN + 特征余弦切边；baseline 1/11/0，所有 cos/radius 配置仍 1/11/0；
- speaker59 best IoU 0.081→0.454，但总 hit 未变；books 仍是 29k host component（IoU 0.01）；
- 结论：简单切边不足以拆 book/host；轻量原型失败，不跑 holdout；下一步换形成机制/主干；
- 证据：`evidence/fg_split_sweep.json`。

## P0 GT-seeded 宿主分解（8e6，oracle，阴性）

- 11 个 absorbed 目标；GT 种子 10%/20%/40%，5 次；target prototype vs host 外原型；
- **1–2/11** 达到 IoU≥.25；40% 中位 IoU 0.0203；speaker59 0.261 但 damage 0.099；
- **P0 失败**：即使知道 GT 种子，简单原型差异也不足以恢复成员；
- 证据：`evidence/p0_oracle_seed.json`；详细：`../docs/第十二轮审计回应-P0-2026-11-17.md`。

## P0.5 GT-seeded 图割（8e6，oracle，阴性）

- GT 20%/40% 种子、固定 kNN 图割，均 **0/11**；中位 IoU 0.0163/0.0122；
- 停止图割/自动种子，转新形成机制/主干；
- 证据：`evidence/p0_graphcut_20.json`、`evidence/p0_graphcut_40.json`。

## Table 子集（数据审计完成，baseline 待做）

- DesktopObjects-360（CC BY 4.0）：6 桌 / 56 物体 / 3,364 张 2D masks / 900,850 Gaussians；
- 每桌 3DGS PLY 带 `inst_label` 与 `class.txt`；适合 controlled 小物体机制验证；
- 尚未跑 A0/Table baseline，不冒充 Real 结果。

## 证据

| 文件 | 内容 |
|---|---|
| `evidence/tail3dgs_v1.json` | 10 场景/48 目标、dev/holdout、排除 9444 |
| `evidence/benchmark_a0_summary.json` | 逐场景 A0/hit/absorbed/missed/support |
| `evidence/eval/*.json` | 10 个场景的 scannetpp_eval 原始结果 |
| `evidence/table_v1.json` | Table 6 桌/56 物体/3D 标注审计 |
| `../docs/benchmark/Tail3DGS-Bench.md` | 完整数据卡/协议/结果/限制 |
| `../configs/benchmark/*.json` | 可复现场景清单 |

## 复现

见 `docs/benchmark/Tail3DGS-Bench.md` §6；代码 commit `fde78c4` 之后，`tools/benchmark_audit.py`、`run_benchmark_scene.sh`、`benchmark_report.py`。
