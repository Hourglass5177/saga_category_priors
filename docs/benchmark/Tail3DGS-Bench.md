# Tail3DGS-Bench v1：目标级、干净、可复现的 3DGS 小物体基准

> 目的：把“数据 vs 观测 vs 特征 vs 实例形成”分开，而不是继续在 ScanNet 70 上调后处理。
>
> 状态：v1 构建中。审计完成；3 个 pilot 场景（8e6、4e0b、618）已跑通全链路，其余 7 个可用场景 3DGS/AMG/feature 构建中；`9444b90aaa` 因几何自检失败排除。

## 1. 子集

| 子集 | 来源 | 场景 | 目标 | 用途 |
|---|---|---:|---:|---|
| `Real` | ScanNet++ 20 mesh+anno 中 10 个可用 target 场景 | 10 | 48 | 干净、高分辨率、类感知主基准 |
| `Table` | DesktopObjects-360（待接入） | 6 | 56 | 受控小物体/遮挡；类无关机制验证 |
| `Legacy` | 现有 ScanNet 70 | 70 | 10 small | 宽域对照；不进干净 claim |

### 场景/分裂（`Real`）

| split | 场景 | 目标 |
|---|---|---:|
| dev | 8e6ff28354, 618310ed87, 69922a42d8, 6855e1ac32, 80ffca8a48 | 26 |
| holdout | 4e0b8cbd33, 928c9da20c, 909a9ea5fc, 8e22c48c20, 66ba53719a | 22 |
| 排除 | 9444b90aaa（几何自检 union 0.148，相机未覆盖点云；1 个目标） | 0 |

- 共 48 个目标实例；类别：book 19、cup 12、trash can 10、speaker 4、socket 3、lamp 1（按 annotations；GT 重建后略有差异）。
- 分裂按物理场景；任何场景只出现在一个 split；holdout 不参与调参。

## 2. Pilot 结果（全链路已跑通）

| 场景 | split | GT targets | hit | absorbed | missed | map% | 预测实例 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8e6ff28354 | dev | 12 | 1 | 11 | 0 | 78.6 | 60 |
| 4e0b8cbd33 | holdout | 13 | 0 | 4 | 9 | 61.1 | 107 |
| 618310ed87 | dev | 8 | 0 | 2 | 6 | 78.2 | 67 |
| **合计** |  | **33** | **1** | **17** | **15** |  |  |

**结论（pilot）**：干净 GT + 1920×1440 + 120 帧 + 3DGS 15k，仍然只有 1/33 hit。  
`4e0b` 的 13 个目标里，book 只有 **7–33** 个高斯、cup **15–363**；`618` 的 cup **17–449**；`8e6` 相对好（book 83–1,753，speaker 1,167–2,984）。  
这直接说明：**部分目标在 3DGS 里点数太少，A0 无法形成实例；不是 GT 脏。**

## 3. 数据质量轴（必须随每个场景记录）

- 目标 GT 支撑（Gaussian 数）、GT mesh 顶点数；
- Gaussian→mesh 映射率；
- 目标可见帧数/像素面积；
- 2D mask 覆盖可见帧比例；
- A0 的 hit/absorbed/missed；
- 目标 vs 宿主特征 AUC。

## 4. 复现路径

- 审计：`tools/benchmark_audit.py --raw-root /mnt/3dgs-archive/scannetpp_raw --output configs/benchmark/tail3dgs_v1.json`
- 单场景：`tools/benchmark_build.py --sid <sid> --stage all`（prepare → 3DGS → AMG → get_scale → features → GT；eval 单独调 `scannetpp_eval.py`）
- 3DGS：`train_scene.py -r 2 --iterations 15000 --densify_until_iter 3000`；SAGA 路径 `iteration_30000 -> iteration_15000`
- 特征：`train_contrastive_feature.py --resolution 2 --iterations 5000 --num_sampled_rays 200`
- GT：`scannetpp_gt.py --vocab raw`

## 5. 已知限制

- `Real` 只有 10 场景/48 目标；统计量小，必须报 5-fold scene-grouped CV，不能只报一次 holdout。
- 目标类别只覆盖 6/8 类；phone/switch 在 ScanNet++ 这些场景没有实例。
- 9444 因几何自检排除；不是“挑好结果”，而是相机覆盖失败。
- `Table` 是桌面域，只做 controlled 机制验证，不冒充室内长尾。
- `Legacy` GT 5 cm 映射放大 1.4–1.8×，只做宽域对照。
