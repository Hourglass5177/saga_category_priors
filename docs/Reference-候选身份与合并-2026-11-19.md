# 参考源码学习：候选身份、合并与选择（2026-11-19）

## 结论

本项目的候选问题不是“再写一个聚类器”，而是把已有的 **mask track / view consensus / relation merge / NMS** 用起来。

本轮只复用算法，不直接拷贝外部代码；MaskClustering 仓库根目录未提供 LICENSE 文件，因此只按论文算法重实现，不复制其源码。

## 1. MaskClustering

仓库：https://github.com/PKU-EPIC/MaskClustering

关键文件：

- `graph/construction.py`
- `graph/iterative_clustering.py`
- `graph/node.py`
- `utils/mask_backprojection.py`

### 实际实现

`graph/construction.py`：

- `build_point_in_mask_matrix`
  - 建 `(scene_points, frame_num)` 的 point-in-mask 矩阵；
  - 每帧 mask 反投影到点；
  - 记录 `mask_point_clouds`、`point_frame_matrix`、`global_frame_mask_list`；
  - 处理多 mask 边界点。
- `process_masks` / `process_one_mask`
  - 对每个 mask 计算 visible frames；
  - 计算 contained masks；
  - 用 `mask_visible_threshold` / `contained_threshold` / `undersegment_filter_threshold` 过滤欠分割 mask。
- `get_observer_num_thresholds`
  - observer 数从 95% 到 0% 的阈值序列。

`graph/iterative_clustering.py`：

- `update_graph`
  - `observer_nums = visible_frames @ visible_frames.T`
  - `supporter_nums = contained_masks @ contained_masks.T`
  - **view consensus rate = supporter / observer**
  - 低于 observer 阈值的 pair 断开；
  - consensus ≥ threshold 连边。
- `iterative_clustering`
  - 每轮按 observer 阈值下降，连通分量合并；
  - 直到节点稳定。

### 对本项目

直接借鉴：

- 用 **point-in-mask matrix** 表示每个 host 点在每个 mask/frame 的归属；
- 用 **visible/contained mask** 建跨帧身份；
- 用 **view consensus** 合并 mask track；
- 用 undersegment filter 防止一个 mask 把多个 book 合并。

不直接照搬：

- 它面向完整场景点云 + 多帧 mask；我们只有 host 点和 8e6 SAM mask；
- 不引入它的 3D backbone/训练；
- 不复制代码，按算法重实现。

## 2. Open3DIS

仓库：https://github.com/VinAIResearch/Open3DIS

关键文件：

- `open3dis/src/clustering/clustering.py`
- `open3dis/src/clustering/clustering_utils.py`
- `open3dis/src/fusion_util.py`

### 实际实现

`clustering.py`：

- `hierarchical_agglomerative_clustering`
  - 每个 2D mask 投到 superpoint；
  - 计算 mask 与 superpoint 的权重；
  - 对候选做 relation matrix：
    - IoU / precision / recall；
    - feature cosine；
  - `adjacency = (iou >= visi) | (recall >= reca)`，再用 `simi` 过滤；
  - 连通分量合并；
  - 迭代合并。
- `compute_relation_matrix_self` / `compute_relation_matrix`
  - 3D 成员 IoU、precision、recall；
- `fusion_util.py`
  - `mask_nms`：2D mask NMS；
  - `matrix_nms`：proposal matrix NMS；
  - `NMS`/`NMS_cuda`：bbox NMS。

### 对本项目

直接借鉴：

- candidate relation 用 **3D member IoU + feature cosine**；
- 合并条件用 **IoU/recall + feature**，不是单一距离；
- `mask_nms`/`matrix_nms` 用于一个 host 内多候选去重；
- 不引入 superpoint 训练，但用 host 点集作为轻量 superpoint。

## 3. OpenMask3D

仓库：https://github.com/OpenMask3D/openmask3d

关键文件：

- `openmask3d/compute_features_single_scene.py`
- `openmask3d/compute_features_scannet200.py`
- `openmask3d/utils.py`

### 实际实现

- 2D mask -> 3D mask；
- 多视角 mask feature 聚合；
- 每个 mask 一个 CLIP/OpenSeg feature；
- 保留 class-agnostic mask，不依赖 3D 实例主干。

### 对本项目

直接借鉴：

- track 级 feature mean，而不是单帧 feature；
- full-context/多视角 feature 聚合；
- 类别证据只做排序，不直接决定实例。

不照搬：

- 不用它完整 ScanNet200 pipeline；
- 不引入新的 3D 模型。

## 4. OVIR-3D

仓库：https://github.com/shiyoung77/ovir-3d

关键文件：

- `src/proposed_fusion.py`

### 实际实现

- `iou_matching_greedy` / `iou_matching_hungarian`：2D/3D mask 匹配；
- `compute_relation_matrix`：member IoU/precision/recall；
- `merge_instances`：连通分量合并实例；
- `filter_by_instance_size`：按点数/中位 mask 面积过滤；
- `filter_pt_by_visibility_count`：可见性过滤；
- DBSCAN / connected components。

### 对本项目

直接借鉴：

- 一个 host 内多候选的 **Hungarian/greedy matching**；
- 合并后按点数、中位 mask 面积过滤；
- 可见性阈值防止少量帧的伪候选。

## 5. 本轮设计结论

### O1 track-level candidate

新增 `tools/mask_tracks.py`：

1. 对每个 host，构建 `point-in-mask` 矩阵；
2. 每帧 mask 投到 host 点；
3. 按 MaskClustering 的 visible/contained 关系建 mask 图；
4. view consensus 迭代合并；
5. 每个 track 输出：
   - frames、mask_ids；
   - positive members union；
   - 3D centroid/extent；
   - feature mean；
   - cohesion（view consensus）。
6. 不复制 MaskClustering 源码；按算法实现。

### O2 类条件候选

- GroundingDINO 文本 prompt + SAM；
- 仅对 book/socket/speaker 等 target class；
- 权重可用才做；否则跳过，不下载大模型阻塞。

### O3 合并/NMS

- Open3DIS/OVIR 式 member IoU + feature cosine 合并；
- `mask_nms` / matrix NMS；
- 一个 track 一个代表，不按 GT 选。

## 6. 复用表

| 来源 | 复用 | 方式 |
|---|---|---|
| MaskClustering | point-in-mask, visible/contained, view consensus | 按论文重实现 |
| Open3DIS | 3D member IoU/recall + feature relation, mask NMS | 算法复用 |
| OpenMask3D | 多视角 mask feature 聚合 | 已有 feature 均值 |
| OVIR-3D | IoU matching, merge, size/visibility filter | 算法复用 |
| 现有 `host_candidate_cut.py` | 2D seeds, logistic, GraphCut | 直接复用 |
| 现有 `oracle_seed_graphcut.py` | maximum_flow | 直接复用 |
| 现有 `recovery_core.py` | largest_component/protected_split | 直接复用 |
| 现有 `candidate_priors.py` | 尺寸先验 | 直接复用 |

## 7. 不做

- 不复制外部源码；
- 不引入训练主干；
- 不跑 ScanNet200 全 pipeline；
- 不用 GT 选 seed/track；
- 不因为参考实现复杂就重写 SAM/CLIP。

## 8. 参考

- MaskClustering: https://github.com/PKU-EPIC/MaskClustering
- Open3DIS: https://github.com/VinAIResearch/Open3DIS
- OpenMask3D: https://github.com/OpenMask3D/openmask3d
- OVIR-3D: https://github.com/shiyoung77/ovir-3d
- SAM2: https://github.com/facebookresearch/sam2
- GroundingDINO: https://github.com/IDEA-Research/GroundingDINO
- SAGA: https://arxiv.org/html/2312.00860v3