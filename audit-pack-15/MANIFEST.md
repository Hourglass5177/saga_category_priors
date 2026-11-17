# 第十五包：OpenSplat3D 8e6 外部形成对照（2026-11-17）

## Feature-only（已完成）

- 官方 OpenSplat3D，独立 venv；8e6 120 帧 SAM masks；冻结 SAGA 3DGS，只训练 8D 特征 10k 步；
- 聚类：140 clusters，noise **73.5%**（530,187/720,864）；
- `scannetpp_eval`：**1 hit / 0 absorbed / 11 missed**；
- A0 同场景：1 hit / 11 absorbed / 0 missed；
- 结论：feature-only 没有形成 book 实例，反而把 absorbed 变 missed；不是完整官方训练，不能作为最终 OpenSplat3D 判决。
- 证据：`evidence/os3d_feature_only/{eval.json,compare.json,stats.json,config.yaml}`。

## Full 官方训练（资源受限）

- 30k 跑到 38%（11,500/30,000）时 CUDA OOM；日志显示外部进程占 30.8GB，GPU 只剩 2.5GB；
- 低显存 80 帧/res4 在加载相机时被系统杀死；
- 当前云机 SSH 暂时不可达；已挂 `tools/run_opensplat3d_full_when_free.sh` 等待 GPU ≥40GB，每 60s 检查，最多 6h；完成标记 `outputs/os3d-20261118/full_done`；
- **full 没有方法结论**；需等独占/空闲 GPU。

## 复现

见 `docs/OpenSplat3D-8e6-2026-11-17.md`；官方代码 `$W/third_party/opensplat3d`；wrapper `tools/opensplat3d_8e6.py`；配置 `configs/opensplat3d/8e6*.yaml`。
