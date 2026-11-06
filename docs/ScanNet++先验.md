# ScanNet++ 尺寸先验（v3）：建成了，但在 ScanNet 上验证不了

2026-11-06。这份文档记录阶段 A 的结果：把类别尺寸先验的知识源从 ScanNet200 换成 ScanNet++，
以及换完之后为什么在现有评测上得到**负结果**、这个负结果说明了什么。

## 一、为什么要换

现有先验（v2，`metric-priors-train-v2.json`）来自 ScanNet200 训练集的**观测网格**：
一个物体被扫到多少就算多大，因此既受遮挡截断，也受"粘连"影响；而且稀有类样本极少
（cup 52 个、socket 6 个）。

ScanNet++ 的实例是**人工标注在激光扫描上**的，每条标注带一个米制 OBB（`obb.axesLengths`），
既有真实尺寸又有充足样本。

## 二、v3 怎么建

`tools/scannetpp_priors.py`：扫 **784 个** `segments_anno.json`，取每个 segGroup 的
`label` 与 OBB 三维长度，做三重清洗（最短轴 <5 mm 丢弃、最长轴 >20 m 丢弃、类内 1%–99% 分位去离群），
按 `RAW_TO_CANONICAL` 映射到 SAGA 类名，输出与 v2 **完全同 schema** 的文件
`configs/baseline/scannetpp-priors-v3.json`（`load_fusion_priors` 无需改动即可读）。

**规模对照**：

| 类别 | v2 样本 | v3 样本 |
|---|---:|---:|
| cup | 52 | **592** |
| socket | 6 | **220** |
| speaker | 9 | **170** |
| book | 564 | **2069** |
| trash can | 347 | **666** |
| switch | 0 | **137** |

27 类中 26 类有效（key 只有 3 个样本，标为 invalid）；清洗掉 93 个退化标注（最短轴 <5 mm）。
测试：`tests/test_scannetpp_priors.py`（8 项，含合成尺寸恢复与 schema 兼容）。

## 三、尺寸对比：旧先验在小物体上系统性偏大

| 类别 | v2 对角 | v3 对角 | v2/v3 |
|---|---:|---:|---:|
| book | 0.756 | 0.324 | **2.33×** |
| speaker | 0.647 | 0.357 | 1.81× |
| plant | 0.850 | 0.545 | 1.56× |
| cabinet | 1.784 | 1.220 | 1.46× |
| cup | 0.238 | 0.170 | 1.40× |
| lamp | 0.656 | 0.490 | 1.34× |
| trash can | 0.768 | 0.575 | 1.34× |
| floor | 1.732 | 5.581 | **0.31×**（反向） |
| ceiling | 2.468 | 4.362 | 0.57×（反向） |

**规律**：对"物体"旧先验偏大 1.2–2.3 倍；对"建筑表面"旧先验偏小 1.7–3 倍。
两者都符合同一个原因——ScanNet200 的实例是"逐房间的表面段"和"单视角碎片"。

## 四、判类对照：v3 更差（这就是负结果）

同一批 GT（397 个可评实例）、**同一候选类集**（两个先验共有的类）、同一打分规则：

| 指标 | v2 | v3 |
|---|---:|---:|
| 全部 | **49.9%** | 34.0% |
| 小实例 | **52.2%** | 47.8% |
| 目标 8 类 | **43.5%** | 24.7% |

按事先定死的判据（v3 必须比 v2 高 3 个绝对点），**这一条不通过**。

## 五、为什么不通过：GT 本身被放大了

把 GT 实例的实测对角与两个先验对照：

| 类别 | GT 数 | GT 实测对角 | v2 对角 | v3（真实） | GT/真实 |
|---|---:|---:|---:|---:|---:|
| cup | 8 | **0.275 m** | 0.238 | 0.170 | **1.62×** |
| lamp | 18 | **0.879 m** | 0.656 | 0.490 | **1.79×** |
| trash can | 37 | **0.819 m** | 0.768 | 0.575 | **1.42×** |
| book | 21 | 0.504 m | 0.756 | 0.324 | 1.56× |

**ScanNet 的 GT 实例本身比真实物体大 1.4–1.8 倍。** 原因是我们把 GT 关联到高斯的规则是
"取 5 cm 内最近网格顶点"，杯子会连同它所在的桌面、柜面一起被纳入同一个实例。

所以 v3 不是"更差的先验"，而是**在一个被系统性放大的尺子上量出来的"更差"**。
v2 之所以在这个测试里赢，是因为它和 GT 来自同一个源、带着同样的偏差——**这是同源偏差，不是正确性**。

## 六、这条负结果的价值

1. **它把"先验不准"和"GT 不准"分开了。** 之前所有"尺寸先验没用"的结论，都建立在这个被放大的 GT 上。
2. **它解释了最刺眼的那个失败**：scene0607_00 的 271 点块（GT 标为 cup，实测 0.28 m）——
   真实杯子只有 0.17 m，这个块根本不是杯子大小，它是"杯子 + 周围表面"。
3. **它给下一步定了方向**：要验证修正后的先验，必须用**尺寸无偏**的 GT，
   而 ScanNet++ 的标注（人工 + 激光扫描 + 米制 OBB）正是这样的 GT。

## 七、结论与下一步

- **判据 A 未通过**：不在 ScanNet 数据集上把默认先验换成 v3。
- v3 文件保留（`configs/baseline/scannetpp-priors-v3.json`），供 ScanNet++ 场景上验证。
- 下一步进入阶段 B：把 ScanNet++ 场景接入管线，在它的 GT 上重做判类与长尾评测。
  届时"换知识源有没有用"才有一个无偏的答案。

## 八、复现

```bash
W=/mnt/data/3dgs-research/project/work/scale; cd $W/saga
$W/venv/bin/python tools/scannetpp_priors.py \
  --output configs/baseline/scannetpp-priors-v3.json \
  --report $W/outputs/prior-v2-vs-v3.json
$W/venv/bin/python tools/prior_comparison.py \
  --v2 configs/baseline/metric-priors-train-v2.json \
  --v3 configs/baseline/scannetpp-priors-v3.json \
  --scenes $W/scenes48.json --output $W/outputs/prior-accuracy.json
```
