# ScanNet++ 接入：管线跑通了，第一次评测也出来了

2026-11-07。记录把 ScanNet++ 接进 SAGA 全流程的完整做法、真实成本、踩到的坑，以及第一个评测结果。

## 一、为什么接 ScanNet++

ScanNet 的 GT 实例被系统性放大 1.4–1.8 倍（见 `docs/ScanNet++先验.md`），而且实例质量差：
小物体被 5 cm 最近顶点规则粘到桌面上。要回答"类别先验有没有用"，需要**边界干净、尺寸无偏**的 GT。
ScanNet++ 的实例是人工标注在激光扫描上、带米制 OBB，正是这样的 GT。

## 二、数据底数（`/mnt/3dgs-archive/scannetpp_raw`，423 GB / 1006 场景）

| 资源 | 场景数 |
|---|---:|
| `scans/segments_anno.json`（人工实例标注） | 784 |
| `scans/mesh_aligned_0.05.ply`（激光网格） | 64 |
| **两者都有** | **20** |
| `iphone/pose_intrinsic_imu.json` | 879 |
| `iphone/rgb.mkv` | 1006 |
| 队友渲染帧 `pxp_rendered` | 766 |

**关键约束**：那 20 个"网格+标注"场景**没有一个**有现成渲染帧，但都有 `rgb.mkv` + 位姿，
所以图像必须自己从 mkv 解（机器上没有 ffmpeg，用 opencv）。

## 三、接入做了什么

### 1. `tools/scannetpp_scene_prep.py`：mkv + 位姿 → COLMAP 格式
- 从 `iphone/rgb.mkv` 顺序解码抽帧（`--frame-stride`），读 `pose_intrinsic_imu.json`；
- **位姿约定是靠探针自动判定的**：四组候选（`pose` / `aligned_pose` × camera_to_world / world_to_camera）
  各算一遍"相机中心落在点云 bbox 内的比例 + 视锥并集覆盖率"，实测 `aligned_pose:camera_to_world` 得分 0.80，
  其余全 0 —— 所以帧位姿是 **camera_to_world**，输出时取逆。这一点最初判断错了，靠探针纠正。
- 写 `cameras.txt`（PINHOLE）、`images.txt`（裸文件名）、`points3D.ply`（从激光网格采 20 万点，带法线占位）；
- 自检门：旋转正交性、行列式、视锥覆盖、相机-质心距离、位姿往返重投影。
  **20 个场景在 300 帧下全部通过**。

### 2. 3DGS 训练
`train_scene.py -s <scene> -m <model> --sparse_path ... --images_path ...`。
注意 `--sparse_path` / `--images_path` 是必传的 CLI 参数（默认空字符串），否则报
`Could not recognize scene type!`。

### 3. 掩码、尺度、特征
用 SAM AMG（`tools/run_amg.py`）替代 GroundingDINO（集群没有 DINO 权重）→ `get_scale.py` →
`train_contrastive_feature.py`。

### 4. GT 与评测
`tools/scannetpp_gt.py`（网格 + segments + anno → npz，歧义保留、stuff→void、带 `instance_classes`）
+ `tools/scannetpp_eval.py`（高斯→网格顶点映射后算 hit/absorbed/missed）。

## 四、真实成本与四个坑

| 步骤 | 成本 |
|---|---|
| 场景准备（300 帧） | ~3 分钟 |
| 3DGS 训练（15000 步） | **11 分钟** |
| SAM 掩码（1920×1440，points_per_side=24） | **37 秒/帧**（300 帧约 3 小时，120 帧约 75 分钟） |
| get_scale | ~2 秒/帧 |
| 特征训练（5000 步） | 十几分钟（取决于高斯数） |

**坑 1：`pytorch3d` 没装，集群无外网。** 它只用于特征平滑的 kNN。已改为可选，
回退用 **scipy KD-tree**（先试的 cdist 在 296 万高斯下等于 9e12 次距离计算，卡死）。

**坑 2：`-r 4` 会让高斯变多而不是变少。** 分辨率降低后每个高斯覆盖更多像素、致密化更凶：
300 帧 `-r 2` → 296 万，120 帧 `-r 4` → **467 万**。真正的杠杆是 `--densify_until_iter 3000`，
同样 120 帧降到 **72 万**。

**坑 3：特征训练必须传 `--resolution`。** 3DGS 用 `-r 2` 训练，但特征训练默认按原图 1920×1440 渲染，
72 万高斯也会 CUDA OOM；传 `--resolution 2` 后正常。

**坑 4：A0 的路径是硬编码的。** `tools/scale_adaptive_cluster.py` 读
`<saga-root>/<scene>/output_models/point_cloud/iteration_30000/scene_point_cloud.ply`，
而 `train_scene.py -m` 写到任意目录，需要先建软链。

**另外：GPU 是共用的。** 观测到其他用户占 21 GB、队友 infinigen 占 11 GB，
可用显存只有 ~12 GB。上面所有 OOM 都要放在这个背景下理解。

## 五、第一个评测结果（场景 `8e6ff28354`，raw 词表）

- 94 个前景对象，8 个目标类在该场景都有实例；
- 高斯到网格映射率 **78.6%**，A0 输出 **59 个实例**；
- 可评的目标类实例 **12 个**（book 10、speaker 2）：

| 类别 | GT | 命中 | 被吞并 | 漏掉 |
|---|---:|---:|---:|---:|
| book | 10 | 0 | **10** | 0 |
| speaker | 2 | 1 | 1 | 0 |
| **合计** | **12** | **1** | **11** | **0** |

**这个结果很重要**：在**人工精标、边界干净**的 ScanNet++ 实例上，基线照样吞并 11/12。
说明"小物体被吞并"不是 ScanNet 标注脏造成的，**是 A0 的实例形成机制本身的问题**
（HDBSCAN 在 1 万个采样点上聚类，小物体点数太少，被并进大块）。

## 六、下一步

1. **选目标实例多的场景**：`4e0b8cbd33`（73 个目标实例、640 个标注组）、`618310ed87`（21 个），
   用同一套链跑，得到足够样本；
2. 在这些场景上做**两件事**：
   - 用无偏 GT 回答"类别尺寸先验（v2 vs v3）在干净实例上判类准不准"；
   - 把主线失败的机制换到干净数据上重试（尤其是宿主切分：干净边界可能让"选哪块"变得可判）。
3. 定**场景规模上限**（帧数 × 分辨率 × `--densify_until_iter`），否则每个场景都会撞显存。

## 七、复现

```bash
W=/mnt/data/3dgs-research/project/work/scale; E=$W/env-saga; cd $W/saga
SID=8e6ff28354
$E/bin/python tools/scannetpp_scene_prep.py --sid $SID --max-frames 120 --output $W/outputs/scannetpp/prepared_small
# 3DGS（注意 --sparse_path/--images_path，以及限制致密化）
$E/bin/python train_scene.py -s <scene> -m <model> -r 2 --iterations 15000 --densify_until_iter 3000 \
  --sparse_path <scene>/fastRecon/dense/sparse/0 --images_path <scene>/fastRecon/dense/sparse/0/images
$E/bin/python tools/run_amg.py --scene-root <scene> --output-dir <masks> --frames 120
$E/bin/python get_scale.py --sh_degree 0 --masks_path <masks> --point_cloud_path <model>/point_cloud/iteration_15000/scene_point_cloud.ply \
  --sparse_path <scene>/fastRecon/dense/sparse/0 --images_path <scene>/fastRecon/dense/sparse/0/images --mask_scales_path <scene>/saga/mask_scales
$E/bin/python train_contrastive_feature.py --sh_degree 0 --feature_dim 32 --resolution 2 \
  --images_path <scene>/fastRecon/dense/sparse/0/images --sparse_path <scene>/fastRecon/dense/sparse/0 \
  --masks_path <masks> --mask_scales_path <scene>/saga/mask_scales --point_cloud_path <model>/point_cloud/iteration_15000/scene_point_cloud.ply \
  --contrastive_feature_point_cloud_path <scene>/saga/contrastive_feature_point_cloud.ply --scale_gate_path <scene>/saga/scale_gate.pt \
  --iterations 5000 --num_sampled_rays 200
ln -sfn <model>/point_cloud/iteration_15000 <scene>/output_models/point_cloud/iteration_30000
$W/venv/bin/python tools/scannetpp_gt.py --sid $SID --vocab raw --output $W/outputs/scannetpp/gt_raw
$W/venv/bin/python tools/scannetpp_eval.py --gt $W/outputs/scannetpp/gt_raw --predictions <a0> --scene $SID \
  --saga-root <scenes> --output eval.json
```
