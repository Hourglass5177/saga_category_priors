# 当前索引（2026-12-06 重启）

课题（王老师 7-24 / 9-03 / 10-28）：3DGS 实例分割中用**类别先验**（一般大小、平滑程度等）对类别做特殊化处理；重点是**长尾小物体**——少量高斯、容易被当噪声杀掉或聚出杂点；**准确率优先**；**小物件单独设计评价指标**，大物体只要不受负面影响。老师原话在 `../../.agents/`。

## 先读

1. [接手审计-2026-12-06.md](接手审计-2026-12-06.md)：为什么重启、瓶颈在哪、重启方案
2. [结论账本.md](结论账本.md)：基线、数据事实、成立/撤回/走死的结论，每条带证据位置
3. [易错清单.md](易错清单.md)：真实发生过的 bug 与早发现方法
4. [benchmark/Tail3DGS-Bench.md](benchmark/Tail3DGS-Bench.md)：ScanNet++ 小物体数据集定义
5. [给老师-阶段A-2026-12-06.md](给老师-阶段A-2026-12-06.md)：小物件专项评测与第一轮结果（一页）
6. [给老师-第1步修复-2026-12-08.md](给老师-第1步修复-2026-12-08.md)：修好第一步检测后的 48 + 10 场景结果与下一步（一页）
7. [给老师-小物体候选-2026-12-09.md](给老师-小物体候选-2026-12-09.md)：2D 投票候选 + 类别先验门控接入管线、holdout 结果与结论（一页）

## 基线

| arm | mAP50:95 | AP50 | AP25 |
|---|---:|---:|---:|
| B0（关小物件分支） | 4.8348 | 12.3609 | 16.9391 |
| B1（老师默认 `other_classes`） | 4.8225 | 12.2891 | 18.0528 |

48 场景 ScanNet，SAGA20，`min_region_size=100`（GT 454），historical10。

**主指标（小物件，2026-12-06 起）**：AP_small = COCO 规则尺寸档 AP（PCA 包围盒对角线 ≤0.886 m，126 GT）：B0 1.66 / 4.42 / 6.59，B1 1.65 / 4.39 / 8.09；另报点级精度/召回与非小物体护栏。入口 `tools/eval_protocol.py`。

**第 1 步修复后（2026-12-08，结论账本 §1.2）**：`run_pipeline.sh --rotate none --label-mode span`（自适应特征预算 `--feature-iterations 0`）。ScanNet 48 场景 t1 B0：总体 11.86 / 34.88 / 48.61，AP_small 5.48 / 15.51 / 22.92，小档点级召回 42.2%；同日同机老师原第 1 步对照 t0 B0：6.19 / 14.33 / 17.98，AP_small 1.51 / 3.96 / 5.33。**今后以 t1 为新起点**，先验方法在 t1 B1 上比较。ScanNet++ 10 场景小物体仍基本未形成（点级召回 < 9%）。类别尺寸先验已接入 `postprocess.py --size-prior`（默认 off）：能删杂点、提精度，但预注册判据未通过、AP 不升（结论账本 §1.3），**当前最佳仍是 t1 B0**。任务生成 `tools/make_teacher_jobs.py` + `tools/gpu_queue.py`。

**小物体丢失漏斗（2026-12-08，结论账本 §1.4）**：ScanNet 小物体 48% 形成、37% 因 1 万点均匀抽样没抽到、11% 在导出丢（含同义词分票 bug）；ScanNet++ 87% 没抽到，瓶颈在重建（物体只有几十个高斯）和 2D 检出。查询尺度对特征可分性无影响。"2D 逐高斯投票 + kNN 扩散 + 3D 连通"候选配合类别尺寸先验（v2，τ=3）在 dev 上可补回基线漏掉的小物体（ScanNet 11 个、ScanNet++ 10 个），且赢过 shuffle 与 agnostic 对照；尚未并入管线测 AP。工具：`tools/small_object_funnel.py`、`tools/mask_lift_probe.py`、`tools/gvote_components.py`、`tools/refinalize.py`、`tools/calibrate_size_priors.py`。

**投票候选接入管线 + holdout（2026-12-09，结论账本 §1.5）**：`postprocess.py --merge-synonyms --export-low-threshold 0.2 --gvote-candidates prior --gvote-take host --gvote-score s3 --gvote-rank append`（全部默认关闭，关闭时与 t1 逐字节一致）。dev 上 AP_small ScanNet 6.73 → 7.68、ScanNet++ 2.82 → 4.86；**holdout 上 ScanNet 6.25 → 6.88（+10%）、ScanNet++ 不变**，预注册目标（+50%、ScanNet++ 召回 ≥ 25%、先验赢过对照）均未达成。类别先验在 AP 上与类无关先验打平，作用是减少误检。放大重检测（`tools/zoom_detect.py`）和 CLIP 核验（`tools/clip_verify.py`）都没过门槛。ScanNet++ 的瓶颈在重建侧。

**重建侧加高斯（2026-12-10，结论账本 §1.6）**：ScanNet++ 上把加密做到第 15000 步（标准加密），以及按类别先验掩码降低加密门槛（定向加密，`train_scene.py --focus-mode`，默认关闭）。小物体高斯数中位 156 → 311 / 344，但小物体在渲染里反而更不显眼，开发集 AP_small 不涨，未跑 holdout。单纯多加高斯救不了小物体。

**物体优先·上限（2026-12-13，结论账本 §1.7）**：在 ScanNet++ 两个场景上，用真值表面放专属高斯、真值掩码的 Dice 损失监督 3DGS（`train_scene.py --object-masks`，默认关闭）。小物体像素按物体编号的归属 IoU 达 0.95，但下游 AP_small 持平（6.35 → 6.25）。重建形成是必要条件而非充分条件，重建侧收尾，下一步看下游（2D 检出、特征、聚类）。

**2D 检出检查（2026-12-14，结论账本 §1.8）**：用真值可见掩码在图像上直接量，ScanNet++ 10 个场景、160 个小物体中只有 36/127 个可见物体被 GroundingDINO+SAM 检成自己的类（28%）：书 1/48、开关 0/10，书架上的书被整体检成柜子。检出的掩码是贴身的，问题在"找到并叫对"。ScanNet++ 小物体的第一道关是 2D 检出。工具 `tools/mask_recall_2d.py`。

**二维前端对比（2026-12-15，结论账本 §1.9）**：只换 2D 前端，在 holdout 5 个场景上量。SAM 3 文本概念分割（全分辨率 + 2×2 切片，SAGA20 类名加固定同义词）把小物体本类检出从 17.6% 提到 60.3%（书 1/32 → 24/32），大物体 55.6% → 67.7%，小类掩码误检估计 20% → 37%。给 GroundingDINO 同样的分辨率、切片和同义词，holdout 只到 28%。预注册判据（≥ 55%）通过，阶段 2 用 SAM 3 作前端。工具 `tools/open_vocab_2d.py`。

**SAM 3 掩码接入三维（2026-12-15，结论账本 §1.10）**：两种接法在 holdout 上都没过预注册判据（小物体 mAP 需比 t1 B0 的 5.91 高 50%）。原管线照跑得 3.03；检测优先（`tools/detect_first_3d.py`，掩码直接投到高斯再合并）得 4.76，但 AP25 从 11.5 升到 27.7，说明小物体找到了、边界切不准，相邻的书会粘连，大物体也被切碎。下一阶段加 VLM 命名、大小类分流和 VLM 逐实例复核。

**语言驱动 + 新投影（2026-12-15，结论账本 §1.11）**：损失分解显示，三维完美标注时小物体 mAP 有 70–80，重建不是瓶颈，损失主要在"二维掩码投到高斯"这一步。新的深度一致投影（`detect_first_3d.py --lift project`）在真值掩码下把开发集小物体 mAP 从 11.2 提到 24.3，用 SAM 3 掩码、按尺寸分流时开发集从 2.82 提到 7.10。但 holdout 只有 3.86（t1 B0 为 5.91），判据未通过；holdout 的小物体分数几乎由 3 盆植物、2 幅挂画和 7 个垃圾桶决定。VLM 逐实例复核（`tools/vlm_verify.py`）删掉的真物体比错误候选更伤分，是负结果；VLM 列名也没带来增益。

**"二维到三维投影"专项（2026-12-15，结论账本 §1.12）**：用真值掩码把投影损失拆开，关联完美只多 0–2.6 分，损失几乎全在"每个物体包含哪些高斯"，所以不启用 SAM-V 身份传播。权重投影（α·T）、表面投票、特征生长、视角共识关联和类别尺寸先验门，在开发集上都没超过阶段 3 的深度一致投影，冻结配置沿用阶段 3。ScanNet 24 个 holdout 场景上，小物体 mAP 6.25 → 7.70（+23%，AP50 +64%），整体持平（13.51 → 13.49），落在"再修一轮"区间。三个数据集上，按尺寸分流都让小物体分少了 18–41%，是下一轮要修的点。另：阶段 3 的"新投影"就是 11-23 可见性成员审计的重做，已在账本更正。

**再修一轮：改分流（2026-12-15，结论账本 §1.12 续）**：在 ScanNet 开发集上从 18 个分流变体里按事先定的规则选出"检测优先不设大小上限、只做加法（不从原管线的大实例身上拿高斯）、分数排在原管线之后"（`--df-max-diag 100 --protect-large --df-score-scale 0.3`）。网格在开发集上扩了两次，都在看 holdout 之前。ScanNet holdout：小物体 6.25 → 8.87（+42%），大物体 21.75 → 24.96，整体 13.51 → 16.99，三项同时提高。但小物体没到预注册的 +50%，且大物体和整体的涨幅大多来自把补充候选排在排序尾部。ScanNet++ holdout：小物体 5.91 → 4.89，整体 8.13 → 7.90，大物体持平。书、插座、开关仍为 0。约定的一轮修正已用完。

**反思与回到主线（2026-12-15，结论账本 §1.13）**：§1.6–1.12 连续 7 个阶段都在修上游，没有检验类别先验，这是第二次走偏。调整为只回答"同一基线上，加类别先验 vs 不加 / 打乱 / 类无关"，主指标为小物体专项 AP（配对自助法判显著），先量空间再动手。第 0 步结果：在 t1 B1 和阶段 4 冻结管线上，理想裁判（删掉全部杂点、一个都不判错）也只让 ScanNet 开发集小物体 mAP 涨 0% / 2%，因为杂点本来就排在真物体后面。正确尺寸先验的区分力也不比类无关先验强。按预注册规则停下。

**防吞并（2026-12-15，结论账本 §1.14）**：在阶段 4 冻结管线（基线 B）上，让小的 SAM 3 检测实例从被保护的大实例里拿回自己的高斯，由尺寸先验决定谁可以拿，并用打乱先验和类无关先验做对照。历史上"宿主内释放"的坑这次避开了：候选来自独立检测，大物体损伤最多 1 分。但理想上限只有 +14%（ScanNet 开发集小物体 9.66 → 11.00；ScanNet++ 8.89 → 10.10），低于预注册的 +20%，按规则停下，没有跑 holdout。正确类别尺寸先验 τ=2 在 ScanNet 开发集上到了 11.11，大物体只掉 0.45，高于不分类别的统一尺寸（9.66）和 τ=2 的三个打乱先验（≤ 9.70），方向上支持"类别尺寸知识能改善小物体分割"。τ=3 的一个打乱先验也到了 11.02，但它的配对多是小类之间互换，尺寸相近。ScanNet++ 只有 5 个真检测，测不出差别。停下的原因是空间小，不是先验无效。

**小物体 mAP 主要丢在边界上（2026-12-15，结论账本 §1.15）**：小物体在基线 B 上 AP25 有 54，但 mAP 只有 9.66。只修已经找到的小物体边界（理想情况），ScanNet 开发集 mAP 只剪多余就到 24.90、只补缺到 30.92，ScanNet++ 只剪到 27.93，是防吞并空间的 10 倍以上。多出来的点近一半离物体 10 cm 以上，预测普遍比真物体大（ScanNet++ 中位 1.56 倍）。下一步：类别尺寸先验修边，先把先验校准到高斯实测尺寸上。

**先验修边（2026-12-16，结论账本 §1.16）**：`tools/prior_refine.py`（默认全关）按类别尺寸开最密窗口剪掉多余高斯、补入窗口内背景高斯。ScanNet++ 开发集小物体 8.89 → 14.99，赢过打乱、类无关和通用剪法；ScanNet 开发集持平。归因：ScanNet 的小物体一半是大类的小个体，真值只有先验均值的 0.55–0.71 倍，预测本来也较准；ScanNet++ 多是插座、开关、杯子这类尺寸稳定的小物件，真值≈先验均值，预测膨胀 1.56 倍。重建不是原因（两边真值到高斯都是 1.2 cm）。不防跨层时 ScanNet++ holdout 大物体 13.82 → 8.52（大画、电视被剪小），定版加 `--layer-guard` 后大物体不变（13.81），小物体 4.89 → 5.87。旧 10 场景合并配对自助法：比基线 +1.28 不显著，比打乱先验和分位数剪法显著。ScanNet++ 场景太少，阶段 6 用镜像数据扩到官方 nvs_sem_val 50 场景做测试集（`tools/scannetpp_mirror_root.py`，镜像标注已与官方数据逐位核对）。配对自助法 `tools/paired_bootstrap.py` 改为每场景匹配只算一次，可一次比多个对照。

复现：

```bash
# 云机：W=/mnt/data/3dgs-research/project/work/scale
SEEDS=42 bash tools/run_reference_suite.sh      # 输出 $W/outputs/repro-20261118/{b0,b1}-seed42
```

## 仓库里有什么

| 位置 | 内容 |
|---|---|
| `grounded_SAM_masks.py` → `get_scale.py` → `train_contrastive_feature.py` → `postprocess.py` | 老师四步管线 |
| `category_priors/` | 管线依赖与评测协议模块（见其 README） |
| `tools/` | 22 个：B0/B1 复现与官方 AP（`run_reference_suite.sh`、`run_b0.py`、`eval_b0.py`、`eval_protocol.py`、`make_gt_npz.py`）；尾部指标（`tail_ap.py`、`make_tail_gt.py`、`tail_metric.py`、`long_tail_stats.py`、`target_eval.py`）；命名（`clip_name.py`、`render_instances.py`、`fuse_naming.py`）；lab 原场景（`lab_reproduce.py`、`lab_candidate_clip.py`）；ScanNet++（`scannetpp_gt.py`、`scannetpp_scene_prep.py`、`scannetpp_priors.py`、`benchmark_build.py`、`benchmark_audit.py`）；`check_predictions.py`、`gpu_queue.py` |
| `configs/baseline/` | 48 场景表、5 折、变体、`metric-priors-train-v2.json`（ScanNet train 尺寸先验） |
| `evidence/` | B0/B1 与变体 AP、lab 原场景、老师 G2 |

## 历史去哪了

- 11-18 至 11-30 的全部代码、文档、审计包：git 分支 `archive/pre-restart-2026-12-06`（`git show archive/pre-restart-2026-12-06:<路径>` 取回单个文件）
- 大文件：`F:\3DGS_Research_archive_20261206\saga-untracked`
- 11-19 之前：`F:\3DGS_Research_archive_20261119\saga-repo-archive`（含 `repo-before-cleanup.bundle`）
- 云机工作区：`ssh l40`，`/mnt/data/3dgs-research/project/work/scale/saga`；数据 `.../cloud-root/autodl-tmp/saga/data/scannet-saga`（只读）
