# Tail3DGS-Bench v1：目标级、干净、可复现的 3DGS 小物体基准

> **2026-12-06 说明**：本卡的**数据定义**（场景、split、目标、GT 构建 `scannetpp_gt.py`、场景准备 `scannetpp_scene_prep.py`、`benchmark_build/audit.py`）继续有效。
> 下文的 A0 管线（AMG 掩码、`scale_adaptive_cluster.py`）与 `scannetpp_eval.py`（类无关 hit 指标）、`run_benchmark_scene.sh`、`benchmark_report.py`、`desktopobjects_audit.py` 已移到分支 `archive/pre-restart-2026-12-06`；
> 后续在这些场景上跑**老师四步管线**并用类别正确的小物件 AP 评测，A0 的 6/48 hit 不作为基线。

> 目的：把“数据 vs 观测 vs 特征 vs 实例形成”分开，而不是继续在 ScanNet 70 上调后处理。
>
> 状态：**Real 子集完成**（10 场景/48 目标，全部 A0 评测）；Table 子集数据已审计（6 桌/56 物体）；Legacy 70 只作宽域对照。

## 0. 老师管线准备（2026-12-07）

| 项 | 状态 |
|---|---|
| 场景清单 | `configs/benchmark/scannetpp_teacher.json`：10 场景（9 个在 `benchmark/prepared`，8e6 用 `scannetpp/prepared_small`），120 帧 1920×1440、PINHOLE、3DGS sh_degree 3（老师步骤须传 `--sh_degree 3`）；dev/holdout 沿用下文 |
| SAGA20 GT | `tools/scannetpp_saga20_gt.py` → 云机 `outputs/benchmark/gt_saga20/`；原始名同义词表保守（不并 ceiling lamp、monitor 等） |
| 小物体（对角线 ≤0.886 m，≥100 顶点） | **160 个**：book 58、cup 25、socket 22、switch 15、plant 9、painting 7、trash can 12、speaker 4、lamp 3、phone 3 |
| 对齐 | GT→高斯中位距离 0.7–2.5 cm；小物体顶点 98–100% 有 5 cm 内高斯。4e0b8cbd33 全网格覆盖 0.883（激光网格大于照片范围），评测用 `--min-mapped 0.85` |
| 分辨率 | ScanNet++ 原图 1920×1440 跑老师管线：单场景显存 29 GB、特征训练 2.4 步/秒（30000 步约 3.4 小时）、掩码 5.8 GB。瓶颈是 32 通道特征光栅化的反向（130 万高斯，每步两次渲染），随像素数增长。半分辨率 960×720（`tools/scannetpp_downscale_scenes.py --scale 0.5`，只重写图像与 `cameras.txt`，高斯与 3D 评测不变）：5.7 步/秒、显存 11.4 GB、掩码约 1.45 GB。SAM/GroundingDINO 内部本就缩到约 1024/800 像素，2D 掩码损失很小。场景 4e0b8cbd33 的全分辨率 b1 结果留在 `outputs/teacher/spp-t1/` 作分辨率对照 |
| 特征训练轮数 | 与 B0/B1 基线一致用自适应预算 `--feature-iterations 0` = `min(10×相机数, 10000)`（ScanNet++ 120 相机 = 1200 步，半分辨率约 4.5 分钟）。30000 步对照只做 2 个场景，排在队列末尾（`*-it30k`，复用主任务掩码，结果在 `outputs/teacher/abl-it30k/` 与 `/home/hust/3dgs-research/runtime/teacher/abl-it30k/`） |
| GPU 任务 | `tools/make_teacher_jobs.py` → 云机 `outputs/teacher/queue.jsonl`（148 个 = 下述 142 个 + 6 个 30000 步对照；12-07 12:15 按自适应预算重新挂起。142 个：spp-t1h 半分辨率+不旋转+按类打分、spp-t0h 半分辨率+老师默认、sn-t1 ScanNet 48 场景修复版；ScanNet++ 先 dev 后 holdout，t1/t0 交替，每个 ScanNet++ 场景后插 2 个 ScanNet 场景；各 run 末尾 2 个 CPU 评测任务写 `eval_b{1,0}.json`）。sn-t1 的中间文件在根分区 `/home/hust/3dgs-research/runtime/teacher/sn-t1`（`/mnt/data` 只剩约 60 GB）。`tools/gpu_queue.py --workers 2 --settle 300 --retries 1`，显存门槛 ScanNet++ 14 GB / ScanNet 12 GB / 后处理 8–10 GB。12-07 11:50 重新挂起；看进度 `outputs/teacher/queue-status.json`、`queue.log`、`logs/` |
| 缺 | 原始 ScanNet++ 数据在外接盘 `/mnt/3dgs-archive`（当前未连接），扩充场景需插盘 |

## 1. 子集

| 子集 | 来源 | 场景 | 目标 | 用途 |
|---|---|---:|---:|---|
| `Real` | ScanNet++ 20 mesh+anno 中 10 个可用 target 场景 | 10 | 48 | 干净、高分辨率、类感知主基准 |
| `Table` | DesktopObjects-360（CC BY 4.0） | 6 | 56 | 受控小物体/遮挡；类无关机制验证 |
| `Legacy` | 现有 ScanNet 70 | 70 | 10 small | 宽域对照；不进干净 claim |

### 为什么是 10 而不是 20

20 个 mesh+anno 场景里只有 11 个含目标实例；`9444b90aaa` 的相机覆盖自检失败（union 0.148 < 0.30，相机没有覆盖点云），只有 1 个目标，按数据质检排除。最终 **10 场景/48 目标**，不是“挑好结果”。

### 分裂（按物理场景）

| split | 场景 | 目标 |
|---|---|---:|
| dev | 8e6ff28354, 618310ed87, 69922a42d8, 6855e1ac32, 80ffca8a48 | 26 |
| holdout | 4e0b8cbd33, 928c9da20c, 909a9ea5fc, 8e22c48c20, 66ba53719a | 22 |
| 排除 | 9444b90aaa（几何自检失败） | 0 |

- 场景不跨 split；holdout 不参与调参。
- 目标类别：book 19、cup 12、trash can 9、speaker 4、socket 3、lamp 1。
- 5-fold scene-grouped CV 仍建议用于最终论文；v1 先固定 split 保证可复现。

## 2. 构建协议

- 图像：ScanNet++ iPhone `rgb.mkv`，解码 **120 帧**，1920×1440；
- 3DGS：`train_scene.py -r 2 --iterations 15000 --densify_until_iter 3000`；
- SAGA 路径：`output_models/point_cloud/iteration_30000 -> iteration_15000` 软链；
- 2D mask：SAM AMG，120 帧、`points_per_side=32`；
- 尺度：`get_scale.py`；特征：`train_contrastive_feature.py --resolution 2 --iterations 5000 --num_sampled_rays 200`；
- GT：`scannetpp_gt.py --vocab raw`（人工激光标注、米制 OBB；不是 ScanNet 5 cm 映射）；
- 评测：`scannetpp_eval.py`，A0 类无关实例形成，support<1500 为 small，IoU≥0.25 为 hit。

## 3. Real 结果（A0，完整 10 场景）

| 场景 | split | GT | hit | absorbed | missed | map% | 目标支撑中位 |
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
| **合计** |  | **48** | **6** | **25** | **17** |  |  |

- **hit 率 6/48 = 12.5%**；dev 3/26（11.5%），holdout 3/22（13.6%）。
- **absorbed 25/48（52.1%）**；missed 17/48（35.4%）。
- 4e0b 的目标支撑中位只有 **33 个高斯**，9/13 直接 missed；618 中位 168，6/8 missed；8e6 中位 422，11/12 absorbed。
- 高支撑场景（8e22 25,701；909a 4,082；6855 2,474）开始出现 hit，但仍有 absorbed/missed。

**结论**：在人工精标、高分辨率、干净边界的 ScanNet++ 上，A0 仍然只有 12.5% hit。  
“小物体被吞并/漏掉”不是 ScanNet GT 脏造成的；至少同时存在 **3DGS 支撑不足**（4e0b 的 33 个高斯）和 **A0 形成机制**（8e6 的 11/12 absorbed）两类问题。这个基准第一次把这两类问题分开量化。

## 4. Table 子集（数据已审计）

| desk | objects | Gaussians | 2D masks |
|---|---:|---:|---:|
| Desk1 | 10 | 154,947 | 324 |
| Desk2 | 10 | 121,152 | 373 |
| Desk3 | 10 | 174,916 | 957 |
| Desk4 | 9 | 138,378 | 740 |
| Desk5 | 10 | 192,247 | 764 |
| Desk6 | 7 | 119,210 | 206 |
| **合计** | **56** | **900,850**（6 桌） | **3,364** |

- 每桌 `point_cloud.ply` 带 `inst_label`（3D 实例）+ `class.txt` + 2D masks；
- 6 桌/56 物体，目标大、遮挡可控、360° 覆盖；适合验证类别尺寸/平滑先验的“机制”；
- **尚未跑 A0/Table baseline**；先作为 controlled evidence，不冒充室内长尾。

## 4b. 特征可分性诊断（补充）

用冻结 32D 特征 + A0 预测，对每个有宿主的 target 算 cosine-to-target-mean 的 target-vs-host AUC：

- 48 个 target 中 **27 个有明确宿主**；AUC 中位 **0.878**，20/27 ≥0.65；
- 8e6 的 12 个目标中位 **0.894**，但 A0 仍 11/12 absorbed；
- 4e0b 只有 2 个目标有宿主（AUC 0.966/0.697），其余 9 个低支撑目标直接 missed（支撑中位 33）；
- 69922/66ba/8e22/6855 的少量目标 AUC 偏低（0.38–0.64），但样本太小，不能单独下结论。

**结论**：对高支撑、被 absorbed 的目标（尤其 8e6），特征并非不可分；瓶颈在 **A0 的分组/归属**（cluster 把目标并进宿主，或没有形成目标实例）。低支撑目标则是另一类问题：**3DGS 点数不足**。这两类必须在报告里分开。

## 4c. A0 formation sanity sweep（8e6，dev）

在 8e6（12 目标，特征 AUC 中位 0.894，baseline 1 hit / 11 absorbed）上只改 formation 参数，不动 holdout：

| 配置 | hit | absorbed | missed |
|---|---:|---:|---:|
| baseline A0 | 1 | 11 | 0 |
| tile 0.8 m / tile-sample 4000 | 0 | 2 | 10 |
| sample 20k / min-size 2 | 0 | 10 | 2 |

两种“更细”配置都没有改善；tile 只是把 absorbed 变成 missed。**A0 失败是结构性的，不是 min-size/tile/sample 参数能修**；下一步应换形成机制/主干，而不是继续扫参数。

## 4d. Feature-guided split 原型（8e6，dev）

保留 A0 骨架，对 support>4000 的大 cluster 建空间 kNN 图，按特征余弦切边，取 support 40–4000、extent≤1.5m、coherence≥0.5 的连通块；不读 GT。

| 配置 | hit | absorbed | missed |
|---|---:|---:|---:|
| baseline A0 | 1 | 11 | 0 |
| cos 0.70 / radius 0.05 | 1 | 11 | 0 |
| cos 0.80 / 0.60 / 0.93 / 0.95 | 1 | 11 | 0 |
| cos 0.95 / radius 0.10 / min 20 | 1 | 11 | 0 |

- speaker59 的 best component IoU 从 **0.081 → 0.454**，但总 hit 未变；books 完全没被切出，best component 仍是 29k host（IoU 0.01）。
- 说明：**简单特征切边无法把 book 从 host 的连通图里分出来**；阈值/半径不是主因。轻量原型失败，不进入 holdout；下一步换形成机制/主干，不再扫这组参数。

## 4e. P0：GT-seeded 宿主分解上限（8e6，11 absorbed，oracle）

- 种子：目标在宿主内的 GT Gaussian 抽 10%/20%/40%，5 次；target prototype=种子均值，host prototype=宿主内 GT 目标外均值；分数=cos(target)−cos(host)；
- 评价：未参与种子的 GT 目标成员；成功门槛：≥6/11 IoU≥.25 且 damage≤5%；
- 结果：**1–2/11**；40% 中位 IoU 0.0203；speaker59 IoU 0.261 但 damage 0.099；books 0.005–0.157；O0 90% 种子 0/10（中位 0.0014–0.0066）；
- **P0 失败**：即使知道 GT 种子，简单 target-prototype 相对宿主打分也不足以恢复成员；不能把 AUC .894 当成自动能力。
- **P0.5 图割**：GT 20%/40% 种子、固定能量，均 **0/11**（中位 IoU 0.0163/0.0122）；图割路线也失败。
- 证据：`F:\3DGS_Research_archive_20261119\saga-repo-archive\audit-pack-14/evidence/p0_oracle_seed.json`；详细：`F:\3DGS_Research_archive_20261119\saga-repo-archive\docs/第十二轮审计回应-P0-2026-11-17.md`。

## 5. 数据质量轴（每个场景随结果记录）

- 目标 GT 支撑（Gaussian 数）、GT mesh 顶点数；
- Gaussian→mesh 映射率（本基准 61–89%）；
- 目标可见帧数/像素面积；
- 2D mask 覆盖可见帧比例（后续补）；
- A0 hit/absorbed/missed；
- 目标 vs 宿主特征 AUC（后续补）。

## 6. 复现

```bash
W=/mnt/data/3dgs-research/project/work/scale
cd $W/saga
# 审计：20 个 mesh+anno -> 10 场景/48 目标
$W/venv/bin/python tools/benchmark_audit.py --raw-root /mnt/3dgs-archive/scannetpp_raw \
  --output $W/outputs/benchmark/tail3dgs_v1.json
# 单场景全链路（prepare -> 3DGS -> AMG -> get_scale -> features -> GT；A0/eval 见脚本）
bash tools/run_benchmark_scene.sh <sid>
# 聚合
$W/venv/bin/python tools/benchmark_report.py --root $W/outputs/benchmark \
  --manifest configs/benchmark/tail3dgs_v1.json --output $W/outputs/benchmark/benchmark_a0_summary.json
```

- 结果 JSON：`outputs/benchmark/benchmark_a0_summary.json`；
- 证据：`F:\3DGS_Research_archive_20261119\saga-repo-archive\audit-pack-14/evidence/`；
- 代码：`tools/benchmark_audit.py`、`benchmark_build.py`、`run_benchmark_scene.sh`、`benchmark_report.py`、`desktopobjects_audit.py`。

## 7. 已知限制

- 48 个目标统计量小；最终必须报 5-fold scene-grouped CV，不能只报一次 holdout。
- 目标类别只覆盖 6/8 类；phone/switch 在这些 ScanNet++ 场景没有实例。
- 4e0b 的目标支撑低至 33 个高斯，这类目标已经接近“重建不可见”；不能把它和 8e6 的 absorbed 混为一谈。
- Table 是桌面域；只做 controlled 机制验证，不冒充室内长尾。
- Legacy GT 5 cm 映射放大 1.4–1.8×；只做宽域对照。
- 9444 排除是几何自检失败，不是结果筛选。
