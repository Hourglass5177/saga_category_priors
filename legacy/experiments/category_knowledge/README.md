# 类别知识系统 v1

从保存的自动 SAM→G2 成员开始，使用真实结构样本、冻结的逐点特征和轻量匹配器，决定原场景高斯的补入、移出或保留。核心实现位于 `category_priors/category_knowledge/`，入口是：

```sh
python -m experiments.category_knowledge prepare --config CONFIG.json
python -m experiments.category_knowledge extract --config CONFIG.json
python -m experiments.category_knowledge train --config CONFIG.json
python -m experiments.category_knowledge infer --config CONFIG.json
python -m experiments.category_knowledge evaluate --config CONFIG.json
```

所有路径显式给出；相对路径默认相对启动目录，结构库和特征索引内的路径相对各自索引文件。新输出放在 `/mnt/data/3dgs-research/outputs/category-knowledge/`。各模型通过 JSON/NPZ 文件串行交换结果，PartField 使用独立环境。CPU 依赖见 `requirements.txt`；预览额外使用 matplotlib，原始网格适配使用 trimesh，H5 适配使用 h5py。

## 当前数据状态

已导入历史灯罩、挂画、水瓶、座机的原始 G2、两张构建照片及可见贡献，保留评价相机排除表。候选数分别为 8240、7965、4065、5917，原 G2 成员数分别为 1675、2408、2035、3558。构建观察与旧人工评价掩码分开读取。`baseline-preview` 只展示这些初始成员，不是结构模型结果。

已从 `scene0191_00`、`scene0119_00` 导出 23 条不同对象／相机的校准观察，涉及 11 个物理对象。它们是已知像素投影得到的归属弱监督，未知区域忽略，没有部件或三维真值。

公开 PartField 权重已完成四个历史对象和六个 Tiny 对象的冻结特征提取；Tiny 六对象也已编码 AlphaCLIP 动态文本。适配小试使用 Daily-Used、Electronics 各两个训练对象和一个验证对象，五个 epoch，另接上述真实归属校准。验证的遮挡、混入部件和观察量为增强生成，不能当作真实场景效果。三模式都通过同一成员与场景接口，当前两例输出相同，未显示结构额外收益。

正式训练使用 PartNet Chair/Table 的原始层次与官方 train/val 划分。两份原始包已下载至 L40，固定版本和完整 SHA256 均已核对，只提取 11,656 个训练／验证对象的原始树、元数据及标注点云。入口与约 9.30 GB 的提取范围见[结构数据来源检索](../../结构数据来源检索.md)。10 月 24 日完成种子 0 的 100 轮训练，采用第 98 轮模型，并完成场景、历史及全量 CAD 比较。结构提高了 CAD 部件对应准确率，但没有真实成员分割额外收益；具体指标、全收候选的约束原因及三维／照片入口见[完整结果](../../outputs/category-knowledge/partnet-20261022/结果.md)。

本轮数据目录为 `/mnt/data/3dgs-research/datasets/PartNet-hf-e5722b353248`，输出目录为 `/mnt/data/3dgs-research/outputs/category-knowledge/partnet-20261022`。`pipeline-status.json` 保存当前阶段，`bank/` 保存全点结构与文本，`features/` 保存采样特征，`train-seed0/` 保存轻量模型，`scene-study/` 保存冻结的场景输入。用户最新要求直接开始，GPU 阶段改为剩余显存至少 12 GiB 时运行；本轮 `wait_for_idle_gpu=false`，其他进程保持不动。

## 1. 准备目标和结构库

历史目标可使用 `configs/historical-l40-host.json`。它读取本项目迁移后的文件，不需要修改旧路径。自定义目标用 `kind=target`，`arrays` 指向包含 `initial_g2_ids`、可选 `identity_anchor_ids` 的 NPZ，`target` 提供 `target_uid/scene_id/scope_node/scope_kind/category_hypotheses/excluded_camera_ids`，`output` 为目标 bundle 目录。

灯罩的 `scope_kind=part` 和 `scope_node=lampshade` 独立于整灯类别；水瓶包含瓶盖，座机保留机身与话筒的范围。已有 `physical_owner_uid` 时，部件修改只作用于该物理对象的局部范围。

PartNet 示例：

```json
{
  "kind": "partnet",
  "root": "/mnt/data/3dgs-research/datasets/PartNet",
  "split_root": "/mnt/data/3dgs-research/datasets/PartNet/stats/train_val_test_split",
  "categories": ["Chair", "Table"],
  "splits": ["train", "val"],
  "output": "/mnt/data/3dgs-research/outputs/category-knowledge/bank"
}
```

原始布局为 `data/<anno_id>/result.json` 及 `point_sample/` 或 `objs/`；划分行应包含 `anno_id` 和 `model_id`。公开 7z 包解压后为 `Chair/<anno_id>`、`Table/<anno_id>`，可分别设置单类 `categories` 和对应类别目录为 `root`，或整理为统一的 `data/<anno_id>` 布局。缺少物理对象身份时提供 `identity_map` JSON，不用标注文件名代替物理身份。StructureNet 用 `kind=structurenet`，读取 `<category>_hier/*.json`、`<category>_geo/*.npz`，也接受显式 `split_files`。PartNet 仅语义 H5 缺少实例层次，标为 `semantic_adapter_only`，不能进入正式结构训练。

PartObjaverse-Tiny 用 `kind=tiny`，读取原始 mesh、逐面 semantic/instance GT 和语义 JSON。它没有官方训练划分，必须给出对象互斥的 `split_files`；只用于 `adapter_stress_only`。不把聚类或语言模型输出用作监督。

校准数据用 `prepare kind=calibration`，配置 `source_root/output` 及可选 `options.review_path/annotation_root/max_rows/seed`。只导入已有人工审查接受的观察，不将 SAM 掩码外部自动标成外物。

## 2. 提取冻结特征与构建当前区域

先用 `extract kind=candidates`，提供 `target/scene_xyz/observations/output`，可选 `source/baseline/k_neighbors/neighborhood_radius`。候选取 G2、来源、目标和邻物观察以及几何邻域的并集。NPZ 保留 `xyz/original_ids/current_owner`；原 ID 0 有效，坐标不改变。

PartField 配置示例：

```json
{
  "kind": "partfield",
  "input": "/mnt/data/3dgs-research/outputs/category-knowledge/object/candidates.npz",
  "output": "/mnt/data/3dgs-research/outputs/category-knowledge/object/features.npz",
  "python": "/home/hust/3dgs-research/runtime/category-knowledge-partfield/bin/python",
  "source_root": "/home/hust/3dgs-research/runtime/category-knowledge-partfield/source",
  "checkpoint": "/mnt/data/3dgs-research/models/partfield/model_objaverse.ckpt",
  "checkpoint_sha256": "463efc8a3afd3913142aa025e0125c00f16ef452b8de6a132ebe32bbe7877ee4",
  "context_points": 100000,
  "chunk_size": 8192,
  "device": "cuda:0"
}
```

编码上下文只运行一次，再按原坐标分块查询 448 维特征；输出归一化参数、权重校验值和原 ID 顺序摘要。`input` 也可指向结构库单个 graph 目录，提取后更新该图的部件特征及 `feature_index.json`。逐个处理 `bank/index.json` 中的图，所有对象完成后再开始训练。

完整 Chair/Table 库使用 `python -m category_priors.category_knowledge.partfield_batch --config CONFIG.json`。每对象的 10,000 个标注点全部进入编码上下文，缓存最多 2,048 个真实行的 float16 特征；按部件覆盖采样并保存 `.rows.npy`。原点云、标签和几何保持完整，部件池化与训练点质量按原始／采样部件点数加权。标签只决定训练缓存采样，不进入冻结编码器。约 21.4 GB 的特征缓存可断点继续，输入或配置变化时拒绝复用旧缓存；场景候选仍查询全部原 Gaussian 行。

`extract kind=regions` 接收 `target/features/observations/output`，默认 `n_clusters=32`，随后按三维连通和可用二维边界拆分。叶区域不重叠；基于冻结区域特征的粗分组构成只参与结构推断的父层，不新增成员归属变量。缺失特征用显式有效标记，不能用随机值替代。

`extract kind=text` 提供已有 `alpha_spec`、`bank` 或 `regions`、`output`，使用冻结 AlphaCLIP 编码动态部件名称。库编码按对象读取并保留原索引，可原位写回；训练使用相应 `feature_index` 中的逐点文件。`unknown` 区域的文本向量保持缺失。文本维度随编码器保存到检查点，不使用固定类别表。

Qwen 两种入口：

- `kind=qwen_knowledge`：`concept/sources/model/output`，sources JSON 为 `{"sources":[{"source_id":"...","text":"..."}]}`。不输入当前照片，输出假设图及来源引用；缺少测量的几何和频率保持缺失。
- `kind=qwen_observation`：`target/regions/images/model/output`。每张图提供 `camera_uid/image/marked_region_ids`，区域编号应由 `scene.make_region_overlay` 根据同一相机贡献图绘制。输出更新的 target/regions 路径；使用这些新路径继续文本编码和推断。名称或关系不清楚时保留未知。

`extract kind=sam` 提供 `image/camera_uid/phrases/model/output`，可选一次 `refinement`；`kind=measure` 在原渲染器环境读取 `scene_spec/scene_assets/camera_uid/target_masks/external_masks/output`。掩码项为 `{"path":"masks.npz","key":"mask_0"}`。同一相机先合并同类掩码，再计算一次可见贡献；外部掩码需要明确的邻物解释。

## 3. 训练轻量匹配器

全量 Chair/Table 使用 [流式配置](configs/partnet-streaming-l40.json)，执行 `python -m experiments.category_knowledge.train_streaming --config CONFIG.json`，恢复时加 `--resume`。它只缓存少量对象，增强逐对象生成，官方 10,196 个训练对象与 1,460 个验证对象均参与；验证扰动固定，参考库只含训练对象。`last.pt` 保存完整 epoch 后的优化器与恢复状态，`model.pt` 保存全部验证对象上最优的模型。默认按原方案最多 100 个 epoch、连续 10 个 epoch 无改善停止，首轮种子为 0。

下面是小型完整内存库的兼容入口配置；全量稀疏特征索引使用上述流式入口。

```json
{
  "bank": "/mnt/data/3dgs-research/outputs/category-knowledge/bank-text",
  "feature_index": "/mnt/data/3dgs-research/outputs/category-knowledge/bank/feature_index.json",
  "calibration": "/mnt/data/3dgs-research/outputs/category-knowledge/calibration/manifest.json",
  "output": "/mnt/data/3dgs-research/outputs/category-knowledge/train-seed0/model.pt",
  "device": "cpu",
  "augmentations": 4,
  "validation_augmentations": 2,
  "training": {"seed": 0, "learning_rate": 0.0003, "max_epochs": 100, "patience": 10}
}
```

训练在同对象残缺查询的精确部件对应与独立对象的语义对应间交替。验证查询不出现在训练参考库；遮挡、碎裂、混组和同类邻物由真实对象／部件 ID 生成标签，跨对象重复部件采用集合对应。缺失标签屏蔽对应损失。只训练 448→128→64 投影、对应头、关系头和全局归属观测头。

CAD 的遮挡增强施加在整物上下文已编码的冻结特征之后，没有为每种遮挡重新运行 PartField。因此它用于匹配器机制诊断，不能当作端到端遮挡感知或真实场景泛化证据；同一验证集还用于模型选择，独立测试结论需要另行设计。

## 4. 固定观察推断、补观察与整场归属

`infer` 提供 `target/regions/bank/checkpoint/output`；可选 `top_k=3/time_limit=10/change_weight=0.1/pose_hypotheses`。默认一次输出 `generic/node/structure` 三组，它们共享保存的候选图、观测和原 G2。姿态未知时关闭方向项；保留多对一、空对应和未决归属，不按原型强制补齐部件。

10 月 24 日修复归属与对应的单向约束：有参考的 node／structure 使用 `sum(part_match) = target`，接纳目标必须承担对应和关系代价；generic 的观察归属保持不变。无对应可选 unknown，写回只保留该区域原有 G2 点，不因区域含旧成员而整块补入。外物仍须正观察证据。旧检查点可以直接用于这一推理干预，但其 null 头也包含“真实目标在参考中缺少对应部件”，新约束会让这些区域弃权，可能减少正确新增；不能称数值等价变更。

复用第 98 轮模型的 10／60 秒场景比较已完成，见[约束修复结果](../../outputs/category-knowledge/partnet-coupling-20261024/结果.md)。结构已改变成员，但两个预算均未改善椅子、桌子分割；60 秒选中的结构解仍为 feasible。node 分数诊断显示归属收益经常压过无对应偏好。原模型、特征、候选及原始实验保留，新结果单独存放。

成员为 `(G2 ∪ target_ids) − external_ids`。外物需要当前外部观察；无对应、低可见性、缺少原型和冲突本身不构成删除依据。求解失败保留原 G2。固定观察下，结构项可以直接改变成员。

补观察只在 `infer.reobserve` 显式配置后执行。结构组选择一次新相机，所有方法共享新的观察和候选；固定比较留在原目录，新增比较位于 `reobserved/`。

```json
{
  "cameras": [{"camera_uid": "new_camera", "visible_regions": [1, 2]}],
  "scene_spec": "scene_spec.json",
  "scene_assets": "scene_assets.json",
  "scene_xyz": "scene_point_cloud.ply",
  "observations": "observations.json",
  "runtime": {
    "native": {"python": "/native/bin/python", "entry_script": "/code/experiments/category_knowledge/run.py"},
    "sam": {"python": "/sam/bin/python", "entry_script": "/code/experiments/category_knowledge/run.py"},
    "partfield": {"python": "/partfield/bin/python", "entry_script": "/code/experiments/category_knowledge/run.py"},
    "cpu": {"python": "/cpu/bin/python", "entry_script": "/code/experiments/category_knowledge/run.py"}
  },
  "sam": {"model": {"checkpoint_path": "/models/sam3.pt"}},
  "partfield": {"source_root": "/partfield/source", "checkpoint": "/models/model_objaverse.ckpt"},
  "regions": {"n_clusters": 32}
}
```

上面路径是配置格式示例，运行前换成真实环境。实际顺序为投影→SAM 一次局部细化→贡献测量→候选并集→PartField→区域图；提示点来自可见身份锚。缺运行配置、锚点不可见或掩码歧义会写出具体请求和状态，不产生伪完成结果。评价相机不可选。已有观察回放须标记 `kind=precomputed_replay`，并用 `regions_by_camera` 指定每张相机对应的新图。

整场 `infer kind=scene` 使用 `baseline/targets/decisions/output/scene_id`，`decisions` 为每个模式到决定 bundle 路径列表的映射。先由所有目标声明建立统一 `g2-scene.json`，再做一次竞争写回。单一 G2 声明获得归属，多方争议保留可确定的旧 owner；后续转移要求旧 owner 释放且只有一个新声明。部件目标只应用局部增删。

## 5. 评价与看图

完整 CAD 诊断使用 `python -m experiments.category_knowledge.validate_streaming --config CONFIG.json --resume`。配置 `workers=2` 可并行处理两个独立物理对象，每个工作进程使用一个 CPU 线程；默认 `workers=1`。对象、增强、参考检索和各模式求解预算保持一致，由主进程按原对象顺序保存完整结果。中断后跳过已保存对象；首次运行后不要修改配置或选定模型。

对象 `evaluate` 提供 `comparison`，可选 `truth/views/pixel_views/scene_evaluation`。三维 truth NPZ 包含 `truth_target_ids/known_ids`。`pixel_views` 各行包含 `camera_uid/role/truth/predictions`，predictions 映射 `g2/generic/node/structure` 到同相机 NPZ；每个 NPZ 声明标量 `camera_uid`，预测有 `mask`，真值有 `mask/known`。默认 role 为 `heldout`，构建照片只能标为 `construction_diagnostic`。

整场 `evaluate kind=scene` 提供 `comparison/truth/scene_id`；truth NPZ 使用 `instance_ids` 和可选 `known/point_indices/instance_classes`。输出一对一实例匹配指标及 FP、救回和丢失情况，与对象指标分开保存。固定类别映射只在此导出阶段提供。

每个对象报告包含同索引采样的三维旋转视图、原 G2 和修改、原 ID 查询、对应部件、未知／冲突区域以及传入的多视角图片。补入、误加、正确移出、误删分别统计；没有标注就只展示状态，不报告收益。历史三对象是开发诊断，挂画保留为对照。泛化结论需要未参与开发的物理场景。

## 数据来源

- [PartNet 官方格式与注册入口](https://github.com/daerduoCarey/partnet_dataset)
- [StructureNet 处理数据与申请说明](https://github.com/daerduoCarey/structurenet/blob/master/data/partnetdata/README.md)
- [PartObjaverse-Tiny 原始标注格式](https://github.com/Pointcept/SAMPart3D/blob/main/PartObjaverse-Tiny/PartObjaverse-Tiny.md)
- [PartField 官方代码](https://github.com/nv-tlabs/PartField/tree/373025dbd283bb44cc4a6dc78c99994dbc91de32)及[公开权重](https://huggingface.co/mikaelaangel/partfield-ckpt)

扩大检索后确认 [hf-mirror](https://hf-mirror.com/datasets/WeixuanYuan/partnet) 可转取原始格式 Chair/Table 包，目录与真实样例保留原层次和物理身份，完整覆盖官方划分；最终文件来自 HF CDN，未证明国内存储或下载速度。[ModelScope OpenDataLab/PartNet](https://modelscope.cn/datasets/OpenDataLab/PartNet) 实际为带网格的 Symh 再组织版，可作结构补充。PartNeXt、3DCoMPaT200 及其他来源的实际适用范围见[检索报告](../../结构数据来源检索.md)，保持原始 PartNet 为当前主监督。
