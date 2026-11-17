# 第十五包：OpenSplat3D 8e6 外部形成对照\n\n## Feature-only 结果（已完成）

- 1 hit / 0 absorbed / 11 missed；140 clusters，noise 73.5%；
- 不如 A0（1 hit / 11 absorbed）；
- 证据：`evidence/os3d_feature_only/`。

## Full 官方训练（资源受限，未完成）

- 30k 跑到 38% OOM：外部进程 30.8GB，只剩 2.5GB；
- 低显存 80 帧/res4 在加载相机时被系统杀死；
- **不能作为 OpenSplat3D 方法判决**；需独占 GPU 重跑。
