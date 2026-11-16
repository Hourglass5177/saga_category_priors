# 新方向 Phase 1：MaskClustering 自动种子 + 类别先验（2026-11-17）

> 目标：用 MaskClustering 的 view-consensus mask graph 做自动 3D 实例种子，再用类别尺寸/平滑先验做对象级验证。先验证候选形成，再谈先验。
>
> 结论：**Phase 1 预注册门未通过；停止进入 Phase 2（类别先验）**。MaskClustering 把“覆盖/hit”提上去了，但没有把“纯度/usable”提上去；CropFormer 公平输入也没有解决。

## 1. 做了什么

- 接入官方 MaskClustering 图核心（`tools/mc_official/`，CPU 化 + 我们的数据 adapter）；论文：Yan et al., CVPR 2024，[arXiv:2401.07745](https://arxiv.org/abs/2401.07745)。
- 数据 adapter：`tools/mc_backprojection.py`，用现有 COLMAP 投影/z-buffer 把每帧 mask 映到 Gaussian，不复制官方 PyTorch3D/Open3D 反投影。
- 三种 2D 输入：
  1. **AMG**：SAM Automatic Mask Generator，重叠区域提案；
  2. **AMG + NMS**：小目标优先的非重叠选择；
  3. **CropFormer**：官方 MC 使用的 2D 实例分割前端（detectron2 + CropFormer，权重由用户提供）。
- 环境：独立 `cropformer-venv`（复用 env-saga torch 2.4.1+cu124），detectron2/CropFormer/CUDA ops 均编译通过；权重 `CropFormer_hornet_3x_03823a.pth` 已传到 L40，本地已删除。
- 评价：6 个 pilot 场景、21 个冻结小目标；GT 只用于打分，不参与候选构建。

## 2. 结果

| 方法 | hit25（IoU≥.25） | usable（纯度≥.5 且覆盖≥.05） |
|---|---:|---:|
| AMG 种子池（现有基线） | 4/21 | **13/21** |
| MC + AMG | 10/21 | 6/21 |
| MC + AMG + NMS | **11/21** | 10/21 |
| MC + CropFormer | 9/21 | **3/21** |

- **MaskClustering 强在覆盖/召回，不强在纯度**：AMG 输入 hit 4→10，NMS 11；但 usable 只有 6/10，低于现有 AMG 池的 13。
- **CropFormer 公平输入也没有通过**：usable 只有 3/21，hit 9/21；CropFormer 实例掩码在部分小目标上仍把目标并进宿主，或在其它场景漏掉。
- 典型例子（scene0100_00）：
  - gt4（cup）：CropFormer MC 最好 IoU **0.706 / 纯度 0.756**；NMS **0.735 / 0.802**——干净、可用。
  - gt19（cup）：最好 IoU 0.374 / 纯度 **0.383**；gt26：0.335 / **0.336**——覆盖到了，但 cluster 仍含宿主。
  - 并非所有场景都这样：scene0329_02 的 CropFormer 对 3 个目标几乎没有可用候选（漏检）。
- 结论：**2D 观测/实例掩码本身**仍是主要瓶颈；“自动种子 + 类别先验”无法在错误的 cluster 上修正纯度；类别先验只能做对象级验证，不能把并在一起的目标拆开。

## 3. 预注册门判定

Plan 的 Phase 1 判据：43 目标 pool 可用 ≥30（约 21 目标 ≥15），probe top-8 ≥2/6。

- 21 目标上最好变体（NMS）usable **10/21**，CropFormer **3/21**；均远低于 15/21。
- **判定：Phase 1 失败**；按计划不进入 Phase 2（类别先验验证/add-only），不再用类别先验掩盖候选纯度问题。

## 4. 为什么失败（机制）

1. **AMG 是区域提案，不是实例掩码**：50–75 个互相重叠的 mask；MC 的 view-consensus 会把“杯子+桌子”的大 mask 当作共同观察者，cluster 必然混。
2. **CropFormer 也不是万能的**：它是 class-agnostic 实体分割，部分小目标被并进更大实体，部分场景直接漏；在我们的 21 目标上 usable 反而更低。
3. **类别先验不能修 cluster 纯度**：尺寸/平滑只能判断“这个 cluster 像不像某类物体”；一旦 cluster 是“目标+宿主”，先验要么接受（FP）要么拒绝（丢 hit），不能拆分。
4. **历史结论一致**：宿主释放/边界裁剪/分配半径都因“目标与宿主特征不可分”失败；这次只是换成 2D 候选形成，问题提前到 2D 观测层。

## 5. 下一步（需要决策）

- **A. 换更强的 2D 观测**：SAM3 / 更高分辨率 / 类别条件裁剪（但逐帧裁剪历史负；需要新方法，不是重做旧 crop）。
- **B. 转 per-scene 特征适配 fallback**：场景内 mask 正负对 + OpenSplat3D 式对比损失；不跨场景投影；但历史上特征 target-vs-host AUC≈0.5，风险高。
- **C. 向老师说明数据/观测瓶颈**：现有 70 场景、10 个小目标 GT；没有干净小目标留出。若要“通用数据集有效”，需要新场景/更细掩码，而不是继续后处理。
- **不推荐**：继续在 AMG/CropFormer cluster 上叠类别先验；或者写“MaskClustering + 先验”的论文——当前数字不支持。

## 6. 证据与复现

- 代码：`tools/mc_adapter.py`、`tools/mc_backprojection.py`、`tools/mc_official/`、`tools/mc_mask_eval.py`。
- 结果：`$W/outputs/mc-20261117/`；`audit-pack-13/evidence/phase1_rows.json`（21 目标 per-method 行）。
- CropFormer：`$W/cropformer-data/<scene>/output/mask/`；权重 `$W/third_party/ckpt/CropFormer_hornet_3x_03823a.pth`。
- 复现：
  ```bash
  cd $W/saga
  python tools/mc_adapter.py --scene scene0100_00 \
    --masks $W/cropformer-data/scene0100_00/output/mask \
    --saga-root $S --max-mask-area 0.25 \
    --contained-threshold 0.7 --view-consensus-threshold 0.8 \
    --overlap-limit 0 --output $W/outputs/mc-20261117/clusters/scene0100_00_cropformer.json
  ```
- 引用：MaskClustering (Yan et al., CVPR 2024)；CropFormer / High-Quality Entity Segmentation (Qi et al., ICCV 2023)。官方仓库无 LICENSE 文件；使用已获项目负责人明确许可，论文/报告需注明来源。
