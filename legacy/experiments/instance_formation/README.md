# 类别知识参与实例形成

本目录接入真实 PanSt3R、MUSt3R、SAM 3D、GenIA、ObjectGS 和 gsplat 源码，提供训练、全场推理、生成反馈、几何更新及 ScanNet200 评估入口。研究目标是最终三维分割的类别增益；实现完成不等于已经获得增益。

2026-10-28 新讨论明确以长尾对象为研究重点，详见[研究判断修正](../../类别先验研究重构.md#2026-10-28-新讨论后的研究判断修正)。当前全量二维队列是广义类别条件比较，不直接检验稀疏 Gaussian 被删或误并；完整 CAD 库仅覆盖 head 类 chair/table，不能以对象数量代替长尾类别覆盖。此次审计未更改队列。

2026-10-28：启动队列全部完成，包括真实 GenIA 生成拟合、单场景训练、新场景重建与原生三维基线、10,196 件完整 CAD 编码。1,086 个训练、115 个开发、312 个评估扫描的 RGB-D 与标注已全部准备好。训练侧目前仅两个扫描有 Gaussian，正式首阶段显式采用全量二维感知监督，三维阶段另行准备。当前实测图、单场景 AP 与生成拟合问题见[结果](../../outputs/instance-formation/results-20261028/结果.md)。

## 方法与直接复用

| 路径 | 直接复用 | 本次接入与改动 |
|---|---|---|
| 感知 | PanSt3R v1/v2、MUSt3R、DINO、原上采样器和 mask transformer | 全视图低分辨率查询更新、高分辨率逐视图输出、查询保留梯度、类别和形状条件 |
| 成员 | gsplat 完整贡献接口、已有 RayBundle/index_add | 全场 Gaussian 对全部查询及 unknown 竞争，分块解码，成员渲染监督 |
| 形状 | SAM 3D SparseStructureEncoder、GenIA voxelizer、已有 PartField | 冻结 CAD token 库，类别后验与视觉检索，独立公制统计分支，4 个候选 |
| 反馈 | GenIA Stage 1/2、SLAT/pose 拟合、可微 Gaussian 解码与渲染 | 软掩码及未知观测、全视图分块采样、三轮成员/查询更新 |
| 原生几何 | 原始 3DGS 参数及 gsplat 标准可微渲染 | 位置、尺度、旋转、opacity、SH 和成员联合更新；逐场景保存 Adam 状态 |
| ObjectGS | 官方 anchor、神经 Gaussian、生长与裁剪 | 用共享查询软归属替换 one-hot，恢复成员梯度，生长/裁剪同步成员状态 |
| 评估 | 项目已有 ScanNet200 AP 适配器及官方 evaluator | 原网格完整 GT、显式网格映射、头/中/尾及 CAD 覆盖类别汇总 |

源提交在 [upstreams.json](upstreams.json)，实际源码修改在 [patches](patches)。`sam3d.patch` 已包含 GenIA 官方 SAM 3D 补丁，不要再次叠加。静态 RGB-D 路径使用已知相机和深度，不加载 ActionMesh、MapAnything 或 MoGe 的模型权重；MoGe 的 Python 几何代码仍是 SAM 3D 的依赖。

## L40 环境与权重

以下命令从 `saga/` 执行。源码与独立环境放在项目目录，权重和输出放在 `/mnt/data/3dgs-research`。先完成已授权外接盘挂载和归档迁移，为活跃盘腾出空间，再执行完整权重下载。环境准备不会在本地 Windows 上执行。

```bash
sources=/home/hust/3dgs-research/sources/instance-formation
runtime=/home/hust/3dgs-research/runtime/instance-formation
cuda=/home/hust/3dgs-research/runtime/cuda-12.8
large=/mnt/data/3dgs-research
cache="$large/cache/instance-formation"
export CONDA_EXE=/home/hust/miniforge3/bin/conda
export CONDA_PKGS_DIRS="$cache/conda-pkgs" PIP_CACHE_DIR="$cache/pip"
export TMPDIR="$cache/tmp" TORCH_EXTENSIONS_DIR="$cache/torch-extensions"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
eval "$("$CONDA_EXE" shell.bash hook)"
if [[ ! -x "$cuda/bin/nvcc" ]]; then
    nice -n 10 "$CONDA_EXE" create -y -p "$cuda" --override-channels \
        -c nvidia/label/cuda-12.8.1 -c conda-forge cuda-toolkit=12.8.1
fi
python3 experiments/instance_formation/fetch_sources.py --root "$sources" --transport archive
nice -n 10 bash experiments/instance_formation/install_static_runtime.sh "$sources" "$runtime" "$cuda" "$cache"
conda activate "$runtime"
export CUDA_HOME="$cuda" TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=1
export CC="$cuda/bin/x86_64-conda-linux-gnu-cc" CXX="$cuda/bin/x86_64-conda-linux-gnu-c++"
export PATH="$cuda/bin:$PATH" CPATH="$cuda/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$cuda/lib:$cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python experiments/instance_formation/fetch_weights.py --root "$large/models/instance-formation"
```

运行模型前设置下载脚本生成的 `environment.json` 中的 `TORCH_HOME`、`HF_HUB_CACHE`、`HF_ENDPOINT`、`GENIA_SAM3D_WEIGHTS`。下载器使用固定 ModelScope 原始 SAM 3D/ShapeR 来源、NAVER 官方 PanSt3R 地址及已确认的 HF 镜像。Python/PyTorch/CUDA 分别为 3.11/2.7.1/12.8，gsplat 使用 `512d366b67073d77ca099ede742683c165dfc23b`。

同一环境文件还设置 `SAM3D_DINO_REPO`、`SAM3D_DINO_WEIGHTS`。SAM3D 补丁使用固定版本的本地 DINO 源码及完整权重，绕过 Torch Hub 对 GitHub 默认分支的联网探测；本地文件缺失时直接报错。离线 CPU 检查记录在 `outputs/instance-formation/runtime-dino-offline/status.json`，包含真实 518 分辨率的 RGB/掩码前向、联网尝试计数和 CUDA 初始化状态。

私有 CUDA 12.8.1 包同时提供 GCC 13 和 sysroot。安装脚本优先使用该编译器，并补充 conda CUDA 的 `targets/x86_64-linux/include` 头文件路径；显式传入 `CC`、`CXX` 可覆盖默认值。编译限制为单任务，缓存和临时文件均位于项目数据盘。

扩展依赖使用 GitHub 官方 codeload 的固定版本归档，避免 L40 的 Git 连接超时；原有版本不变，原先未固定的 fused-ssim 补充固定为 `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`。GenIA 的原始 requirements 保留，安装时只在缓存副本中替换 gsconverter 的等价下载地址。

Git HTTPS 不可达时，`fetch_sources.py --root "$sources" --transport archive` 下载同一固定提交的官方 codeload 归档，包含 MUSt3R、gsplat 必需的子模块，记录提交与归档 SHA，并应用相同补丁。该模式产生归档展开目录，不包含 Git checkout 元数据。

外接盘已持久挂载到 `/mnt/3dgs-archive`，项目归档在其 `3dgs-research/` 子目录。PartNet 完整压缩包及历史联合实例结果已迁移，原路径保留链接。历史类别关系结果包含大量小文件，在 exFAT 上膨胀至约 107 GiB，现保留 SSD 原目录并在外接盘保存约 13 GiB 的单个 tar 归档。正式 ScanNet 下载分配到两盘，保留完整原始 `.sens`；不改变其他训练和共享 ScanNet++。

## 数据和形状库

已保存 [scannet200-splits.json](scannet200-splits.json)：开发训练 1,086 序列/509 物理场景，开发集 115/56，最终训练 1,201/565，验证评估 312/142。种子为 `20261026`。

L40 已启动覆盖全部 1,201 个训练侧扫描和 312 个评估扫描的下载、逐场景导出队列。`scannet_pipeline.py` 复用官方下载器并处理已有原始文件；`prepare_scannet_batches.py` 根据真实文件大小分配两盘，保存可恢复状态和单进程锁。队列、状态与日志位于 `outputs/instance-formation/data-plans/`，`data-capacity-plan.json` 记录完整数据容量。`data/train-scenes.json` 和 `development-scenes.json` 随导出更新；`bootstrap-train-scenes.json`、`bootstrap-development-scenes.json` 仅供真实模型初次运行使用，不能当正式训练集。已有的 `scene0191_00` 属于训练侧，`scene0119_00` 属于开发侧。

```bash
python experiments/instance_formation/prepare_data.py prepare \
  --splits experiments/instance_formation/scannet200-splits.json --split train \
  --scans-root /path/scannet/scans --sens-root /path/sens \
  --annotation-root /path/projected-label-zips \
  --label-map /path/scannetv2-labels.combined.tsv \
  --output "$large/outputs/instance-formation/data" \
  --reconstruction-root "$large/outputs/instance-formation/reconstructions"
```

投影标注路径为 `annotation-root/<scene>/<scene>_2d-instance-filt.zip`。输出 `scene.json`、RGB、原始深度及训练清单；`--reconstruction-root` 同时调用已有场景准备代码。场景 Gaussian 路径指向 `output_models/point_cloud/iteration_30000/scene_point_cloud.ply`，重建仍调用项目 `train_scene.py`。需要使用其原有 CUDA 环境，并传 `--allow_principle_point_shift` 保留 ScanNet 主点。Gaussian 尚未重建时可训练二维感知；几何联合训练需要实际 PLY。

读取保持米制深度、彩色/深度外参和 axisAlignment。`.sens` 深度相机位姿先转换成 RGB 位姿；图像、深度注册、标注和内参遵循同一像素中心变换。PNG 实例值采用 `objectId + 1`，类别采用 TSV 的原始 `id`，未知像素不进入匹配或 mask 损失。

保存的相机内参以整数位置为像素中心。新重建及 gsplat 渲染只在各自光栅器入口转换半像素约定，密集渲染与完整贡献查询保持一致，不改写原始相机标定。

类别尺寸只从训练物理场景计算：

```bash
python experiments/instance_formation/prepare_metric_priors.py \
  --splits experiments/instance_formation/scannet200-splits.json --split train \
  --scans-root /path/scannet/scans --label-map /path/scannetv2-labels.combined.tsv \
  --output "$large/outputs/instance-formation/metric-priors-train.json"
```

每个物理场景确定选一次扫描，记录米制 PCA-OBB 尺寸的 log 均值、方差和样本数；缺类和单样本方差分别保留未知状态。最终重训使用 `--split final_train` 重新计算。

CAD 清单包含完整有序 `class_names`（与 ScanNet200 词表一致）及 `candidates`：

```json
{"class_names": ["wall", "chair", "...完整词表..."], "candidates": [
  {"id": "chair-1277", "physical_id": "partnet-1277", "class_name": "chair",
   "split": "train", "mesh_path": "meshes/chair-1277.obj"}
]}
```

```bash
python experiments/instance_formation/build_shape_bank.py \
  --manifest /path/cad-manifest.json --sam3d-source "$sources/sam-3d-objects" \
  --genia-source "$sources/GenIA" \
  --checkpoint "$large/models/instance-formation/sam3d/checkpoints/ss_encoder.ckpt" \
  --output "$large/outputs/instance-formation/shape-bank" --device cuda
```

完整 mesh 使用 GenIA 的原体素化器。已有 PartField 输入可用 `point_bundle`（NPZ 的 `xyz`）和 448 维 `partfield_features`；表面点路径会明确记录为点占据编码。归一化 CAD 不当作公制尺寸。缺少 CAD 的类别仍有类别条件，生成阶段填充真实图像条件候选。

## 训练与推理

```bash
python experiments/instance_formation/train.py --upstreams "$sources" \
  --pretrained "$large/models/instance-formation/panst3r/panst3r_v2_512_5ds.pth" \
  --scenes "$large/outputs/instance-formation/data/train-scenes.json" \
  --shape-bank "$large/outputs/instance-formation/shape-bank" \
  --metric-priors "$large/outputs/instance-formation/metric-priors-train.json" \
  --output "$large/outputs/instance-formation/class-shape"
```

[config.json](config.json) 沿用 5 视图、batch 1/累积 4、AdamW、原解码器 `1e-5`、新增模块 `1e-4`、BF16。200 epochs 是当前训练周期配置，可按收敛和开发集调整，不是研究时长上限。`--resume` 恢复优化器；`--unfreeze-geometry-layers N` 解冻 MUSt3R 最后 N 层并保存其更新。

### 全量正式首阶段

`run_formal_training.py` 冻结完整 1,086/115 个扫描清单，按轮交替执行通用组、等容量类无关组和正确类别先验组。后两组使用相同完整 CAD 库、公制统计、初始化种子和参数容量，只改变 `knowledge-mode`。三组均从原始 PanSt3R 权重开始，不复用单场景启动训练的检查点。

```bash
python3 experiments/instance_formation/run_formal_training.py \
  --output "$large/outputs/instance-formation/formal-20261028/perception"
```

队列先用同一自动对象运行 GenIA 默认 100 步拟合诊断，再开始三组训练。每项 GPU 工作都等待显卡无计算进程且资源充足。`--prepare-only` 仅准备清单和配置。当前阶段固定 `--supervision perception`，完全跳过 Gaussian 和生成反馈；`gaussian` 模式则要求全部训练 PLY 存在。旧 `auto` 模式只为保留原入口兼容，不用于这次正式对照。

`--end-epoch` 控制本次运行结束位置，保留固定总周期的学习率调度。每轮使用完整 115 个开发扫描的固定视图及采样点，先平均同一物理场景的各扫描，再对 56 个物理场景等权平均二维损失。该值用于阶段内模型选择，不称三维 AP。每组保存原子的 `latest.pt`、`best.pt` 和逐轮 `training.jsonl`、`validation.jsonl`；队列进度在输出目录的 `status.json`。最终三维效果仍需统一重建后的配对评价。

条件开关同时适用于 `train.py` 和 `infer.py`：

| 条件 | 参数 |
|---|---|
| 通用共享查询/成员 | 不传类别、形状、GenIA 参数 |
| 显式类别条件 | `--category-only` |
| 类别＋完整形状 | `--shape-bank <bank>`，可加 `--metric-priors <json>` |
| 1/4/8 个候选 | `--candidates 1` / `4` / `8` |
| 等容量类无关条件 | 相同模型加 `--knowledge-mode agnostic` |
| 类别入口置乱 | 相同模型加 `--knowledge-mode shuffled --knowledge-seed 20261026` |
| GenIA 反馈 | `--genia-checkpoints <sam3d/checkpoints> --feedback-rounds 3` |
| 单次/交替反馈 | `--feedback-rounds 1` / `3` |

类别干预发生在每一层条件入口，后续查询、候选与成员重新计算。`--feedback-size 64` 控制低分辨率证据；原图及原内参仍用于 GenIA 拟合。训练默认对初始预测加 `0.2` 的平滑 logit 扰动，可用 `--feedback-perturbation` 调整。GT 不传入 GenIA，最终损失同时监督当前真实预测和反馈后的结果。GenIA 的内部拟合解作为证据，外层候选融合、query/member 更新保持梯度；不宣称对内部 Adam 进行端到端展开。

```bash
python experiments/instance_formation/infer.py --upstreams "$sources" \
  --pretrained "$large/models/instance-formation/panst3r/panst3r_v2_512_5ds.pth" \
  --checkpoint "$large/outputs/instance-formation/class-shape/latest.pt" \
  --scene /path/prepared/scene.json --shape-bank /path/shape-bank \
  --metric-priors /path/metric-priors-train.json --output /path/scene-prediction
```

推理配置须与训练相符。默认所有 Gaussian 都进入解码，未知状态是第 0 通道；不以观察覆盖裁掉实例域。逐视图积累完整 T-alpha 贡献，CPU 保留 N×D 特征，GPU 仅解码一个 Gaussian 块，保存 top-4 的原始竞争概率。生成阶段释放视觉骨干显存，缓存的视觉特征供三轮查询和成员更新复用。`--geometry-checkpoint` 可指定更新后的原生几何；否则优先查找模型旁的逐场景几何，再使用输入场景原 PLY。run JSON 记录实际来源。

原生 PanSt3R 基线用 [native_infer.py](native_infer.py)，参数包括 `--upstreams --pretrained --scene --output --keyframes`。它直接调用上游推理和 v1/v2 原后处理，再用完整贡献汇总到三维；这一步是项目的三维适配，不称 PanSt3R 官方三维 AP。历史完整 G2 仍用原观察、提示和原结果做独立对照。

## 几何支线

`train.py --geometry-training` 通过正常 gsplat 可微渲染联合更新原始位置、尺度、旋转、opacity、SH 和成员。RGB、有效深度和成员分别约束；每个场景的几何/Adam 状态保存在 `geometry/<scene>/checkpoint.pt`。所有查询参加 softmax，仅匹配到标注的成员通道需要保留为渲染通道。该开关可与 GenIA 反馈组合。

ObjectGS 重拟合可由 `infer.py --export-objectgs` 导出共享查询、完整种子 PLY 和当前软预测教师，然后运行：

```bash
python -m category_priors.instance_formation.geometry_training \
  --objectgs-repo "$sources/ObjectGS" \
  --manifest /path/scene-prediction/objectgs_teacher/scene.json \
  --output /path/objectgs-fit --train-queries
```

导出的软预测教师不称 GT。在线调用 `ObjectGSTrainer.step` 可提供经共享 query 匹配的监督及可学习 queries。ObjectGS anchor 是新表示，原 PLY 中心用作全场种子，不声称无损加载原生 SH/协方差；其 RGB/成员重拟合、生长、裁剪和成员参数优化均沿用实际上游执行路径。

## 三维 AP

```bash
python experiments/instance_formation/evaluate.py fetch --cache-dir /path/evaluator
python experiments/instance_formation/evaluate.py map \
  --prediction-ply /path/prediction-order.ply --mesh-ply /path/scene_vh_clean_2.ply \
  --mesh-metadata /path/scene.txt --max-distance 0.05 --output /path/mesh-to-gaussian.npy
python experiments/instance_formation/evaluate.py run --manifest /path/eval.json \
  --evaluator-path /path/evaluator/<revision>/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py \
  --shape-bank /path/shape-bank --output /path/evaluation
```

`fetch` 会打印准确 evaluator 路径。映射阈值需预先固定并在所有方法中一致；示例的 0.05 m 不代表已调好的最优值。`eval.json` 的 `scenes` 每行含 `scene_id`、`prediction`、`mesh_ply`、`mesh_mapping` 和 `gt_scannet: {aggregation, segments, label_map}`；路径相对清单。GT 保留原网格全部顶点，映射缺失只让预测为空，不删掉 GT。更新几何或点顺序后须重新生成对应映射。

报告包含 AP/AP50/AP25、头/中/尾及先验覆盖类，标为本地 ScanNet200 协议适配结果。分类词表为 200 类，实例 AP 按协议排除 wall/floor；不能混用旧稀疏参考点结果或官方服务器成绩。最终验证集 312 序列应完整运行，并另列此前未用于项目开发的物理场景；方法选择使用训练侧开发集。

## 当前检查与后续运行

L40 的 PanSt3R CPU 结果位于 `outputs/instance-formation/runtime-real-panst3r-cpu/`，包含两张真实照片的原生分割图、完整权重前向状态及共享查询输出维度。它证明运行链路可用，不是三维 AP 或类别增益结果。此前本地 tiny 网络、CPU 数学样例和 GenIA 证据 fixture 仍按各自用途保留，不当作生成模型结果。

已完成的启动队列入口为 `/home/hust/3dgs-research/control/run-instance-gpu-bootstrap-20261027.py`，其状态在 `outputs/instance-formation/runtime-gpu-bootstrap/status.json`。当前正式队列见上文 `run_formal_training.py`：每项工作先检查 GPU 无计算进程、可用显存至少 40 GiB、主机可用内存至少 24 GiB，间隔 30 秒再次确认后执行。已完成项保留，失败停止并记录具体阶段。

启动队列已执行真实 gsplat 贡献查询、开发场景原生三维基线、自动掩码驱动的 SAM3D/GenIA 生成拟合、单训练场景的一轮训练、`scene0528_00` 重建及原生基线网格 AP、完整训练 CAD 编码。单场景启动训练只检查实际损失、反传和检查点链路。后续全量对照使用新的输出与原始预训练初始化，按开发集表现判断类别条件的作用。

新的训练、模型、逐场景预测和图像放在 `outputs/instance-formation/`。日志只记录新增、修改、修复及解决的问题。
