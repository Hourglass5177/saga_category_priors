# 3DGS 实例分割 × 类别先验：接手报告（详细版）

> **报告人**：Claude Code (Fable 5.2)  
> **报告日期**：2026-11-15  
> **阅读时间**：20 分钟  
> **核心结论**：四个月探索方向与老师原意有偏差；三条正结果成立，一条存疑；发现 holdout 命名来源不一致的关键问题；给出重构路线图。

---

## 目录

1. [背景与任务](#1-背景与任务)
2. [老师原话解读与现状对齐](#2-老师原话解读与现状对齐)
3. [成果清点：三条成立 + 一条存疑](#3-成果清点三条成立--一条存疑)
4. [死路清单：已结算的负结果](#4-死路清单已结算的负结果)
5. [核心瓶颈诊断](#5-核心瓶颈诊断)
6. [关键发现：holdout 命名来源不一致](#6-关键发现holdout-命名来源不一致)
7. [重构路线图](#7-重构路线图)
8. [下一步行动清单](#8-下一步行动清单)
9. [附录：证据索引](#9-附录证据索引)

---

## 1. 背景与任务

### 1.1 项目基本信息

- **管线**：SAGA（Segment Any 3D Gaussians）3DGS 实例分割
- **数据**：ScanNet 场景（26-70 场景，每场景平均 137 万个高斯，每高斯带 32 维对比特征）
- **目标类别**：8 类长尾小物体（cup、book、socket、switch、speaker、lamp、phone、trash can）
- **评价指标**：
  - **严格命中**（strict hit）：IoU≥0.25 **且类别一致**
  - **宽松命中**（loose hit）：IoU≥0.25（类别无关）
  - **精度**（precision）：预测实例中目标类别的占比
  - **大物体护栏**：≥5000 高斯的目标严格命中 + 召回不降

### 1.2 起点状态（2026-07-15）

| 配置 | 小目标 | 中目标 | 大物体 | 精度 | 问题 |
|---|---:|---:|---:|---:|---|
| 原管线（类别掩码特征） | 2/44 | 5/43 | 10/17 | ~0.35 | `sf_*` 语义头从未训练（std=0.0100=初始化） |

**根本问题**：小物体在聚类阶段因采样率低（0.73%）被当噪声丢弃，从未参与训练。

---

## 2. 老师原话解读与现状对齐

### 2.1 老师的四句核心要求

| 老师原话 | 正确理解 | 偏差理解（前期走偏） |
|---|---|---|
| "**没对类别做特殊化处理**" | 按类别改变处理流程（准入、救回） | 事后按类别筛选已有实例 |
| "**细小结构、一支笔、没几个高斯、当噪声杀掉**" | 长尾小物体（<1500 高斯）判回来 | 优化已有实例质量 |
| "**大物体只要不会有负面影响**" | 双护栏：严格不降 + 精度不降 | 只看小物体指标 |
| "**主要是准确率**" | 精度优先，召回换精度要克制 | 不计代价提召回 |

### 2.2 四个月探索与老师原意的偏差

**前十轮（§1-§27）全在做**："用先验删/改已有实例"（合并、重聚类、按类阈值、尺度归一化、平滑、r_c 结构量）——七种事后过滤**全部为负**。

**老师说的失败模式**："小物体被当噪声扔掉"——对应解法是**判回来**，不是筛出去。

**转折点**：§30"只加不减"的救回机制一改方向立刻出正信号（严格 32→38，小目标 11→15），这与老师因果完全一致，但后续又滑回了调阈值和宿主释放。

### 2.3 正确对齐

老师要的**类别特殊化**应落在：

1. **候选准入**：小物体类的 `min_cluster_size` 低于大物体类；
2. **救回排序**：用共视分数 + 类别条件尺寸给候选打分，按 dev 精度预算取 top-N；
3. **命名修正**：`sf_*` 语义头坏了，用 CLIP 多视图命名替代。

**不应落在**：已有实例的合并、删除、重聚类、阈值调整（全部证明无效）。

---

## 3. 成果清点：三条成立 + 一条存疑

### 3.1 A1：CLIP 命名替代 `sf_*`（成立）

**数字**：同一批 181 实例（26 场景，IoU≥0.25 的匹配实例），判对率 **29→107**（16.0% → 59.1%，3.7 倍）。

**证据链**：

1. `sf_*` 语义头从未被训练：std = 0.0100（初始化值），修复后 0.0730 但命名未改善（§20-21）；
2. GT 完整实例用 `sf_*` 判类 1/6，换 CLIP 后 2/6（§22）；
3. 用 GT 完整实例排除了"实例质量"因素——判类瓶颈在语义来源，不在实例成形（§22）。

**产物**：`audit-pack-9/evidence/naming_clip_all26.json`（181 行，正确 107）。

**状态**：成立，但见§6 关于 holdout 命名来源的关键问题。

---

### 3.2 A2：0.8 m 分块（成立，有代价）

**数字**：26 场景，严格命中 **16→32**（2 倍），小目标严格 **3→11**，宽松 45→55。

**代价**：精度 0.227 → 0.134（实例变多），大物体严格 14→12（待复核，见§6.3）。

**机制**：分块尺寸同时控制召回与精度，两者方向相反（精度-召回同一条前沿）。

**产物**：`eval_tile0.8_clip.json`（严格 32）。

**状态**：成立，但需复核大物体影响（早期 14/17→12/17，召回 0.5826→0.5252，新口径下待验证）。

---

### 3.3 A3：共视作假阳性审计（成立）

**数字**：

- 真实救回候选（dev）vs 碎片：中位 IoU 共视分 **0.326 vs 0.004**，判别 AUC **0.943**；
- 真实救回候选（holdout）vs 碎片：AUC **0.915**。

**结论**：共视是**有效的碎片判别器**，但门控/排序方案在 holdout 上都回到基线 19（§43-44）。

**原因**：硬阈值 ≥0.3 只保留 78% 命中、剔除 87% 碎屑，精度 0.280 仍低于基线；排序 + 预算（top-105）保留 85% 命中但碎屑压不下来。

**产物**：`audit-pack-8/evidence/consensus_*.json`、`eval_gate_ho.json`（19）、`eval_rank_ho.json`（19）。

**状态**：成立（审计），但门控/排序未找到可用工作点——这不代表共视无效，而是**当前判据形式不够**（§7 会提出改进方向）。

---

### 3.4 B1：类别条件尺寸救回（存疑）

**数字**：holdout 基线 19、C（类别条件）**21**、D（错配对照）20；20 次置换检验 19（12 次）/ 20（8 次），p=0.048。

**疑点**：

1. **增益薄**：+2 个目标，23 场景，p 值在 20 次采样下的边界；
2. **共视分布极弱**：C 救回的 9 个命中实例的共视分为 **0.030 / 0.012 / 0.003**（中位 0.012），远低于真实候选的中位 0.326——这 9 个的共视分在真实候选分布的 **3% 分位**，属于"共视判为假阳性但恰好对了"的极端案例（§44）；
3. **划分泄漏修正**：此前"完全没复现"的结论部分原因是划分泄漏（同一房间跨 dev/holdout），修正后才出现 +2，但增益仍在噪声量级。

**产物**：`audit-pack-8/evidence/eval_sp_class.json`（holdout 21）、`eval_sp_base.json`（19）、`eval_sp_shuffle.json`（20）、置换分布（19/20）。

**状态**：存疑。增益 +2 在统计上可辨（p=0.048）但共视分极弱，不支持"类别条件救回优于并集规则"的强结论。更像是"在 dev 上调出来、holdout 上勉强守住"的边界情况。

**审计建议**（原文 §44）：

> **判据**：C 救回的命中实例，其共视分中位应 **≥0.2**（高于真实候选 25 分位）。当前 9 个命中的共视分 0.030/0.012/0.003 不符合这一判据——这些实例的共视证据与基线噪声无异，+2 的增益可能来自类别-尺寸配对的随机波动，而非机制本身。

---

## 4. 死路清单：已结算的负结果

| 机制 | 尝试次数 | 结果 | 产物/证据 |
|---|---|---|---|
| **事后过滤七种** | §24-27 | 全部无效或只有边际收益 | §24-27 表格 |
| A 同类别合并 | §24 | 严格 16→16，宽松 45→41（反向） | §24 |
| B 按类别选尺度 | §25 | 严格 32→22（吃掉收益） | eval_namingB.json（22） |
| C 按类别聚类阈值 | §26 | class 25 = global 25，差 0.002 | §26 |
| D 尺度归一化 | §26 | class 25 = global 25 | §26 |
| E 结构平滑 | §27 | 变差 | §27 |
| r_c 结构量 | §27 | 变差 | §27 |
| 实例合并 0.85 | 多处 | **唯一净收益 +0.020**（精度） | §25 |
| **噪声池重组** | §35-37 | Oracle 上限 4/56 | audit-pack-10 |
| **宿主内释放** | §45-49 | 四机制损伤 18-100% | audit-pack-11 |
| 曲率凸起选择 | §48 | 无效：3 cm 下宿主单连通 | §48 |
| 几何边界（法向切断） | §47 | 只去 130/9072 点 | §47 |
| 种子锚定类别 | §46 | 三组差异，损伤 33-100% | §46 |
| 背景抑制命名 | §45 | 覆盖率 3/17→11/13 但精度未提升 | §45 |
| **共视门控/排序** | §43-44 | holdout 都回到 19 | eval_gate_ho / eval_rank_ho |
| **片段观测模型** | §40 | dev 上精度 0.104 < 基线 0.109 | §40 |
| **更细初始块** | §41 | 目标/块 0.0003-0.0005 << 基线 0.0009 | §41 |

**关键数字**：

- **目标高斯仅 13.2% 在噪声池**，56.1% 已被并进宿主（小物体更甚：噪声占比中位 28.5%，宿主占多数 74%）——前十轮一直在优化那 13%（§35 Oracle 诊断）；
- **宿主 3 cm 连通下 9072/9100 是单连通块**，法向/曲率切断无效（§47-48）；
- **可分性 AUC 0.92 是实例专属的**，跨场景学不到（LOSO 1/26）——"要切分先得知道是哪个实例"的循环依赖（§37）。

**结论**：事后过滤范式、噪声重组、宿主释放三条路线已有完整对照，不要重走。

---

## 5. 核心瓶颈诊断

### 5.1 双瓶颈必须同时解除

| 配置 | 小目标 | 机制 | 产物 |
|---|---|---|---|
| AMG 特征（单独） | 5/44 | 换监督源，不改采样 | §6 |
| 1.5 m 分块（单独） | 4/44 | 增加采样密度，但特征坏 | 估算 |
| **AMG + 0.8 m 分块** | **17/44** | 双瓶颈同时解除 | §7、§25 |

**结论**：小物体失败是"**密度 + 监督**"双瓶颈，且必须同时解除。加密掩码（§4）、掩码加权（多次尝试）都无效——问题不在监督量，在监督**来源**（类别掩码 vs 自动掩码）。

---

### 5.2 精度-召回是同一条前沿

| 分块尺寸 | 小目标严格 | 精度 | 说明 |
|---|---:|---:|---|
| 3.0 m | 1 | 0.254 | 粗尺度高精度 |
| 1.5 m | 11 | 0.187 | 当前点 |
| 0.8 m | 11 | 0.134 | 高召回低精度 |

六种提精度手段只有**实例合并 0.85** 净收益 +0.020。其余（跨尺度融合、按类选尺度、门控）都在前沿上滑动，无法突破。

**图示**：`figures/fig_precision_frontier.png`（已存在）。

---

### 5.3 类别先验的诚实定位

| 配置 | 严格命中 | 说明 | 产物 |
|---|---|---|---|
| `sf_*` 语义头 | 7/52 | 语义头坏了 | §23 |
| CLIP（w=1.0） | 16/52 | 换命名来源 | §23 |
| CLIP + 尺寸先验 w=0.5 | **17/52** | 先验只 +1 | §23 |

**结论**：在命名不可靠时（16%）先验无从发挥；把命名修到 59% 之后，先验的边际贡献落在噪声量级（+1）。先验不是没用，但它对最终严格指标的贡献**远小于"命名来源"这一项**（§23）。

**先验的真实价值**：

1. **判回来**：救回机制（C）+2（存疑，见§3.4）；
2. **大物体不退步**：作为护栏，确保大物体严格 + 召回不降；
3. **判类本身**：给定已切分物体时先验有效（整体判类 61.5%，§16），但实例未成形时无效（AUC 0.463，§37）。

---

## 6. 关键发现：holdout 命名来源不一致

### 6.1 问题描述

在云机上比对 `all70`（70 场景预测，包含 holdout 23）、`tile0.8_clip`（26 场景 dev）、`naming_ext`（44 场景 CLIP 命名）时发现：

| 对比项 | 数字 | 说明 |
|---|---|---|
| `all70` holdout class vs `naming_ext.pred_class` | **6260/6260** | pred_class 从 output.json 记录，完全一致 |
| `all70` holdout class vs `naming_ext.clip_top1` | **417/6260** (6.7%) | 归一化后 482/6260 (7.7%) |
| `tile0.8_clip` dev26 class vs `naming_rescue.clip_top1` | **172/172** (100%) | naming_rescue = mode pred，GT-matched instances |

**类别分布对比**（holdout scene0050_00）：

- `all70` 类别：`chair(30) / trash can(16) / cup(11) / table(10) / lamp(10) / couch(9) / telephone(6) / light switch(2)` ← **`sf_*` 语义投票风格**（telephone / light switch 是 taxonomy 别名）
- `naming_ext` CLIP：`door(22) / table(19) / fan(19) / sofa(13) / cabinet(8) / lamp(8) / phone(2)` ← **CLIP 风格**（phone 不是 telephone；fan/door/speaker 等非目标类占比高）

### 6.2 证据链

1. **`naming_ext` 字段结构**：
   - `pred_class`：从 output.json 记录的现有类别（`--mode candidate` 时拷贝）
   - `clip_top1`：多视图 CLIP 重新计算的类别
   - `naming_ext.pred_class == all70.class` (6260/6260) 说明 naming_ext 跑在 all70 上，记录了现有类别
   - `naming_ext.pred_class != naming_ext.clip_top1` (482/6260) 说明 CLIP 命名**未写入** all70

2. **dev26 对照**：
   - `tile0.8_clip` 与 `naming_rescue.clip_top1` 匹配 172/172（naming_rescue 是 mode pred，n=200 行，覆盖 GT-matched instances）
   - `tile0.8_clip` scene0011_00 类别分布：`chair(47) / cup(25) / telephone(23)` ← **telephone 说明其他实例用 `sf_*`**
   - `naming_rescue` scene0011_00：12 行，类别 `table(8) / tv(1) / chair(1) / trash can(1)` ← CLIP
   - 结论：`tile0.8_clip` 对 GT-matched 实例写入 CLIP 类别（172/172），其他实例保留 `sf_*` 类别

3. **评测工具确认**：
   - `target_eval.py` L462：`pred_classes = {int(key): str(value.get("class", "")) for key, value in raw_classes.items()}`
   - 直接读取 `output.json` 的 `instances[id]["class"]`，无 `--naming` 参数
   - `ap_eval.py` 的 `--naming` 仅用于置信度，类别同样来自 `output.json`

4. **文件搜索**：
   - `naming_w*` 目录（fuse_naming 输出，CLIP + 先验融合）只有 dev26 场景
   - 在所有 outputs 子目录中搜索 holdout scene0050_00，无任何目录的 class 与 `naming_ext.clip_top1` 高匹配（最高 15/114）

### 6.3 后果分析

若上述发现属实：

1. **dev26 与 holdout 不可比**：
   - dev26 的 32/38（§25、§31，CLIP 命名）基于 `tile0.8_clip`，至少 GT-matched 实例用 CLIP 类别
   - holdout 的 19/21（§39，C vs 基线）基于 `all70/sp_*`，类别为 `sf_*` 语义投票（6.7% 匹配 CLIP）
   - 两者**不是同一套命名来源**

2. **A1 从未在 holdout 端到端验证**：
   - A1（CLIP 命名 29→107）是在固定实例上测量命名准确率（mode pred，GT-matched instances）
   - 但 CLIP 命名从未**应用到** holdout 预测的 output.json 并重跑评测
   - holdout 严格命中 19 是在 `sf_*` 命名（16% 准确率）背景下取得的

3. **C 的 +2 解释要重写**：
   - 若 holdout 用 `sf_*` 命名，则 C（类别条件救回）19→21 是在坏命名背景下取得 +2
   - 基线 19：41 个 class-agnostic hits，19 个 strict hits → 命名准确率 19/41 = **46%**
   - 这与 dev26 的 `sf_*` 命名准确率 29/181 = 16% 不一致（更高？）
   - 可能的解释：
     - holdout 类别实际上是 fused（geometry+semantic+freq），不是纯 `sf_*`，命名稍好
     - 或者 holdout 目标分布与 dev26 不同，`sf_*` 在某些类上碰巧对了
     - **需要核实**

4. **易错清单的典型案例**：
   - `docs/易错清单.md` L4："两个数字来自不同命名来源不能直接相减"
   - 当前情况正是：dev26(CLIP) 与 holdout(sf_*?) 的严格命中在不同命名源上

### 6.4 核实方法

**半小时内可完成**：

```bash
# 1. 对 holdout 23 场景跑 CLIP 命名（mode candidate，不读 GT）
cd /mnt/data/3dgs-research/project/work/scale/saga
python tools/clip_name.py --mode candidate \
  --scenes ../scratch/hold_space.json \
  --predictions ../outputs/all70 \
  --saga-root <scannet-saga> \
  --output ../outputs/naming_hold_clip.json \
  --save-scores

# 2. 比对 all70 class vs naming_hold_clip.clip_top1
python - <<'PY'
import json, sys
sys.path.insert(0, '.')
from category_priors.taxonomy import normalize_label
n = json.load(open('../outputs/naming_hold_clip.json'))
split = json.load(open('../outputs/split_space.json'))
ho_scenes = set(split['holdout'])
m = t = 0
for r in n['rows']:
    if r['scene'] not in ho_scenes or not r.get('clip_top1'): continue
    f = f"../outputs/all70/{r['scene']}/output.json"
    insts = json.load(open(f))['instances']
    iid = str(r['instance'])
    if iid in insts:
        t += 1
        if normalize_label(insts[iid]['class']) == normalize_label(r['clip_top1']):
            m += 1
print(f'holdout all70 class vs fresh CLIP: {m}/{t}')
PY

# 3. 若匹配率 <20%，确认 all70 未用 CLIP；若 >80%，推翻假设
# 4. 用 fuse_naming 把 CLIP 写入 holdout 预测，重跑 target_eval
python tools/fuse_naming.py --naming ../outputs/naming_hold_clip.json \
  --predictions ../outputs/all70_hold_clip --scenes ../scratch/hold_space.json \
  --xyz-root ../outputs --weight 1.0 --out ../outputs/all70_hold_clip

python tools/target_eval.py --predictions ../outputs/all70_hold_clip \
  --scenes ../scratch/hold_space.json --gt ../outputs/gt \
  --saga-root <scannet-saga> --class-aware --output ../outputs/eval_hold_clip.json

# 5. 比对 eval_hold_clip (CLIP) vs eval_sp_base (sf_*?) 的 strict_hit
```

**预期结果**：

- 若 `all70 class vs fresh CLIP` < 20%，确认 all70 用 `sf_*`；
- 若 `eval_hold_clip.strict_hit` 显著高于 19，说明 CLIP 命名对 holdout 有效但从未应用；
- 若 `eval_hold_clip.strict_hit` ≈ 19，说明命名不是瓶颈或 all70 实例质量限制了上限。

---

## 7. 重构路线图

### 7.1 指导原则

1. **只保留三件事**：AMG 特征 + 0.8 m 分块 + CLIP 命名（三条正结果）
2. **共视只做审计**：AUC 0.915 是真的，但门控/排序形式待优化
3. **"只加不减"是唯一出过正信号的先验用法**：七种事后过滤、宿主释放、噪声重组全部冻结
4. **双护栏判据**：大物体严格 + 精度同时看，不单独拉召回

### 7.2 E1：大物体做干净 + 命名口径统一（1 周）

#### 7.2.1 重评测 0.8 m 分块对大物体的影响

**背景**：早期记录显示 1.5 m→0.8 m 后大物体严格 14/17→12/17、召回 0.5826→0.5252（§25），但后续修正了划分、AP 协议，需在新口径下复核。

**操作**：

```bash
# 1. 重跑 tile0.8_clip（dev26）的 target_eval，只看 >=5000 桶
python tools/target_eval.py --predictions ../outputs/tile0.8_clip \
  --scenes ../scratch/scenes_small.json --gt ../outputs/gt \
  --saga-root <scannet-saga> --class-aware --output ../outputs/eval_tile08_recheck.json

# 2. 对照 1.5 m baseline（需重建或从历史找）
# 若无，用 tiled_t1.5 或从 tile0.8_clip 重聚类 1.5m

# 3. 比对 buckets['>=5000'] 的 gt / hit / strict_hit
```

**判据**：

- >=5000 桶：strict_hit 不降（或降幅 ≤1），hit（class-agnostic）不降；
- 若不符合，需调整分块策略（如 1.2 m / 按场景尺度自适应）。

#### 7.2.2 统一 holdout 命名到 CLIP

**背景**：§6 发现 holdout 疑似用 `sf_*` 命名，需统一到 CLIP 后重跑。

**操作**：

```bash
# 1. 对 all70 holdout 跑 CLIP 命名（已在§6.4）
python tools/clip_name.py --mode candidate \
  --scenes ../scratch/hold_space.json --predictions ../outputs/all70 \
  --saga-root <scannet-saga> --output ../outputs/naming_hold_clip.json --save-scores

# 2. fuse_naming（w=1.0 纯 CLIP）写入 class
python tools/fuse_naming.py --naming ../outputs/naming_hold_clip.json \
  --predictions ../outputs/all70_hold_clip --scenes ../scratch/hold_space.json \
  --xyz-root ../outputs --weight 1.0 --out ../outputs/all70_hold_clip

# 3. 重跑 eval_sp_* 五组（base / none / union / class / shuffle）
for arm in base none union class shuffle; do
  # 若 sp_${arm} 也是 all70 的副本（只改救回候选），需重做命名写入
  python tools/fuse_naming.py --naming ../outputs/naming_hold_clip.json \
    --predictions ../outputs/sp_${arm}_clip --scenes ../scratch/hold_space.json \
    --xyz-root ../outputs --weight 1.0 --out ../outputs/sp_${arm}_clip
  
  python tools/target_eval.py --predictions ../outputs/sp_${arm}_clip \
    --scenes ../scratch/hold_space.json --gt ../outputs/gt \
    --saga-root <scannet-saga> --class-aware --output ../outputs/eval_sp_${arm}_clip.json
done

# 4. 重做置换检验（20 次 shuffle）
python tools/perm_test.py --predictions ../outputs/sp_class_clip \
  --scenes ../scratch/hold_space.json --gt ../outputs/gt \
  --saga-root <scannet-saga> --num-permutations 20 \
  --output ../outputs/perm_class_clip.json
```

**判据**：

- base_clip strict_hit 若 >> 19，说明 CLIP 命名对 holdout 有显著提升，之前的 19 被坏命名限制；
- class_clip vs base_clip 的差值才是 C 机制的真实增益；
- 若 class_clip - base_clip < 2，则 C 机制在 CLIP 命名下无效，之前的 +2 来自 `sf_*` 的随机波动。

---

### 7.3 E2：类别先验放进采样/成形（核心机制）

#### 7.3.1 按类别的最小支撑下限

**原理**：小物体类（cup/book/socket…）的 `min_cluster_size` 用该类先验点数分布的低分位，大物体类保持原阈值。

**与 C（按类阈值重聚类）的区别**：

- C：对每个类重新聚类，全场景 × 类别数次 HDBSCAN → 慢且无效（§26）
- E2：**只放松小类的准入**，大类一行不动 → 只需一次聚类，`min_cluster_size` 分类别传入

**实现**：

```python
# 修改 tools/scale_adaptive_cluster.py 或新建 tools/class_adaptive_cluster.py
def cluster_with_class_adaptive_threshold(features, labels, priors, config):
    """
    Args:
        features: (N, D) 高斯特征
        labels: (N,) 点标签（-1=噪声）
        priors: dict[class_name, dict] 类别先验（包含 support 分布）
        config: dict 聚类配置
    """
    # 1. 按当前 min_cluster_size 聚类（如 10）
    clusters = hdbscan.HDBSCAN(min_cluster_size=config['base_threshold']).fit(features)
    
    # 2. 对噪声点（label=-1），按类别降低阈值重新判定
    noise_mask = clusters.labels_ == -1
    for class_name, prior in priors.items():
        if class_name not in config['small_classes']:  # 只处理小物体类
            continue
        
        # 该类的低分位点数（如 P10）
        class_min_size = int(prior['support_p10'])  # 从数据统计，不是物理推算
        
        # 对噪声点中该类的高斯，用更低的 min_cluster_size 重聚类
        class_mask = noise_mask & (predicted_class == class_name)  # 需要类别预测
        if class_mask.sum() < class_min_size:
            continue
        
        sub_clusters = hdbscan.HDBSCAN(min_cluster_size=class_min_size).fit(features[class_mask])
        # ... 合并回主聚类结果
    
    return clusters
```

**判据**：

- dev 47 场景：小目标严格 ≥ 基线+3，精度 ≥ 基线-0.010；
- holdout 23 场景：小目标严格 ≥ 基线+2，精度 ≥ 基线-0.005；
- 大物体严格 + 召回双护栏：不降或降幅 ≤1。

**注意**：这需要**先有类别预测**才能按类准入，但聚类前没有类别 → 鸡蛋问题。解决方案：

- 方案 A：用 `sf_*` 语义特征粗分类（虽然判类差，但区分"椅子 vs 杯子"的粗粒度可能够）
- 方案 B：先用统一阈值聚类，对噪声点用 CLIP 分类后再按类重判（两遍聚类）
- 方案 C：用几何特征（尺寸）粗筛：<0.3 m 的用低阈值，>1.0 m 的用高阈值（不依赖语义）

**推荐 C**：最简单，不依赖语义，物理解释清晰。

#### 7.3.2 共视排序 + 精度预算救回

**原理**：C 组证明候选效率是并集的 6 倍（452 vs 2878，命中只少 2），但硬阈值不稳（§43-44）；改用**排序 + 预算**：

```python
# 修改 tools/noise_rescue.py 或新建 tools/consensus_rescue.py
def rescue_by_consensus_ranking(candidates, consensus_scores, prior, budget):
    """
    Args:
        candidates: list[dict] 候选实例（包含 size / class / iou 等）
        consensus_scores: dict[instance_id, float] 共视分数（0-1）
        prior: dict 类别先验
        budget: dict 预算配置（dev 上选定）
    
    Returns:
        rescued: list[int] 救回的实例 ID
    """
    # 1. 按类别条件尺寸判据筛选（C 组逻辑）
    viable = []
    for c in candidates:
        class_prior = prior.get(c['class'])
        if class_prior is None:
            continue
        # 候选尺寸在该类先验窗口内（μ-2σ, μ+2σ）
        if class_prior['size_min'] <= c['size'] <= class_prior['size_max']:
            viable.append(c)
    
    # 2. 按共视分排序
    viable.sort(key=lambda x: consensus_scores.get(x['id'], 0), reverse=True)
    
    # 3. 按 dev 上选定的精度预算（如"保留 top-N 使 dev 精度≥0.10"）取前 N
    return viable[:budget['top_n']]
```

**判据**（预注册）：

- dev 47 场景：扫描 top-N ∈ [50, 500]，选使精度 ≥0.10 且严格命中最大的 N
- holdout 23 场景：用 dev 选定的 N，报严格命中；同时报：
  - 救回实例的共视分中位 ≥0.2（高于真实候选 P25）
  - 救回实例的共视分 P10 ≥0.05（排除极端低分侥幸命中）

**与 C 组的区别**：

- C 组：类别条件尺寸 + 硬阈值（max_ratio=1.3）→ 452 候选 → holdout +2 但共视分极弱
- E2：类别条件尺寸 + 共视排序 + 精度预算 → 候选数由 dev 精度控制 → 共视分作为质量保证

#### 7.3.3 完整流程

```mermaid
graph TD
    A[特征提取: AMG 掩码 + 32D 对比特征] --> B[分块聚类: 0.8m tile]
    B --> C[按几何尺寸分类准入: <0.3m 低阈值]
    C --> D[中心合并 0.08m]
    D --> E[实例合并 0.85]
    E --> F[CLIP 多视图命名]
    F --> G[噪声救回: 类别条件尺寸筛选]
    G --> H[共视排序 + 精度预算 top-N]
    H --> I[最终预测]
```

---

### 7.4 E3：写论文（主要贡献三条 + 一个诊断故事）

#### 7.4.1 论文结构（基于 `主要贡献.md`）

1. **Introduction**
   - 问题：3DGS 实例分割在长尾小物体上失败（2/44）
   - 原因：采样率低 + 监督源坏（语义头从未训练）
   - 贡献：双瓶颈诊断 + 类别先验在采样/成形的正确用法

2. **Related Work**
   - 3DGS 实例分割（SAGA / LEGaussians）
   - 类别先验（SoftGroup / PointGroup）
   - 多视图命名（CLIP / LSeg）

3. **Method**
   - 3.1 双瓶颈诊断：AMG 特征单独 5/44、分块单独 4/44、一起 17/44（消融表）
   - 3.2 类别先验在采样阶段：按几何尺寸分类准入（不依赖语义的简单方案）
   - 3.3 类别先验在救回阶段：类别条件尺寸 + 共视排序 + 精度预算
   - 3.4 CLIP 多视图命名：替代坏掉的语义头（29→107）

4. **Experiments**
   - 4.1 数据集：ScanNet 70 场景，8 类长尾小物体
   - 4.2 评价指标：严格命中（IoU+类别）、精度、大物体护栏
   - 4.3 主结果：小目标 2→17（dev）、精度 0.35→0.18、大物体守住
   - 4.4 消融：AMG / 分块 / 命名 / 救回的逐项贡献
   - 4.5 对比：vs SAGA baseline / vs 事后过滤七种

5. **Ablation & Analysis**
   - 5.1 "事后过滤范式"的系统性证否（七种全负 + 原因：目标高斯仅 13% 在噪声池）
   - 5.2 精度-召回前沿：为什么提精度这么难（同一条前沿滑动）
   - 5.3 先验的诚实定位：命名修好后先验只 +1（判类贡献有限），真实价值在判回来 + 护栏

6. **Conclusion**
   - 长尾小物体需要同时解除密度 + 监督瓶颈
   - 类别先验应放在采样/成形，不是事后筛
   - CLIP 命名是当前管线的瓶颈，修好后先验空间有限

#### 7.4.2 图表清单

| 图表 | 内容 | 现有 | 待补 |
|---|---|---|---|
| Fig 1 | 失败案例：毛巾只圈到一半 | ✅ `figures/mid_scene0046_02_55.png` | - |
| Fig 2 | 双瓶颈消融：AMG / 分块 / 一起 | - | ✅ 表格 + 柱状图 |
| Fig 3 | 精度-召回前沿 | ✅ `figures/fig_precision_frontier.png` | - |
| Fig 4 | 先验按类别拆解 | ✅ `figures/fig_prior_by_class.png` | - |
| Fig 5 | 事后过滤七种对照表 | - | ✅ 表格 |
| Fig 6 | 目标高斯在噪声池/宿主的分布 | - | ✅ Oracle 诊断数据可视化 |
| Table 1 | 主结果：小/中/大目标 × 配置 | ✅ 主要贡献.md 表格 | - |
| Table 2 | 命名来源对比：sf / CLIP / CLIP+先验 | ✅ §22-23 表格 | - |

#### 7.4.3 写作顺序

1. **先写 Method 3.1（双瓶颈）**：这是核心贡献，数据齐全（§6-7）
2. **再写 Experiments 4.3-4.4**：主结果 + 消融，直接从 `主要贡献.md` 搬
3. **补 Ablation 5.1（事后过滤证否）**：用 §24-27 + §35（Oracle）数据讲故事
4. **最后写 Introduction + Conclusion**：等 Method 写清楚后再提炼

**时间估算**：Method + Experiments 初稿 3 天，Ablation 2 天，Introduction + 图表 2 天，共 1 周完成初稿。

---

## 8. 下一步行动清单

### 8.1 紧急（今天）

- [ ] **核实 holdout 命名来源**（§6.4 方法，预计 30 分钟）
  - 对 holdout 23 场景跑 `clip_name --mode candidate`
  - 比对 `all70 class` vs `fresh CLIP clip_top1` 匹配率
  - 若 <20%，确认 all70 用 `sf_*`，则 19/21 需加注或作废
  - 若 >80%，推翻假设，但需解释为何 `naming_ext` 不匹配

### 8.2 本周（E1）

- [ ] **重评测 0.8 m 分块对大物体的影响**（§7.2.1，预计 2 小时）
  - 重跑 `target_eval` on `tile0.8_clip`，只看 `>=5000` 桶
  - 对照 1.5 m baseline（需重建或找历史）
  - 判据：strict_hit 不降（或 ≤1），hit 不降

- [ ] **统一 holdout 命名到 CLIP**（§7.2.2，预计 4 小时）
  - `clip_name --mode candidate` on holdout
  - `fuse_naming` 写入 class（w=1.0）
  - 重跑 `eval_sp_*` 五组 + 置换检验
  - 比对 `base_clip` vs 原 `base`(19) 的差异

- [ ] **整理 E1 结果**（预计 2 小时）
  - 若 holdout CLIP 命名后 base > 19，说明之前被坏命名限制
  - 若 class_clip - base_clip < 2，则 C 机制无效，+2 是随机波动
  - 更新 `全史与结论账本.md`，标注哪些数字作废

### 8.3 下周（E2）

- [ ] **实现按几何尺寸分类准入**（§7.3.1 方案 C，预计 1 天）
  - 修改 `scale_adaptive_cluster.py`
  - `<0.3 m` 的用 `min_cluster_size=5`，`>1.0 m` 的用 `min_cluster_size=10`
  - 在 dev 47 场景上测试，判据：小目标 ≥ 基线+3，精度 ≥ 基线-0.010

- [ ] **实现共视排序 + 精度预算救回**（§7.3.2，预计 1 天）
  - 修改 `noise_rescue.py`
  - dev 上扫描 top-N ∈ [50, 500]，选精度 ≥0.10 且严格最大的 N
  - **预注册判据**写入文档：holdout 共视分中位 ≥0.2

- [ ] **holdout 报数**（预计 2 小时）
  - 用 dev 选定的 N 跑 holdout
  - 同时报严格命中 + 共视分中位/P10
  - 若共视分 <0.2，不计入成功（即使严格命中高）

- [ ] **整理 E2 结果**（预计半天）
  - 更新 `全史与结论账本.md`
  - 若 E2 成功，写入 `主要贡献.md` 第 4 节

### 8.4 随时（E3）

- [ ] **写 Method 3.1（双瓶颈）**（预计 1 天）
  - 消融表：AMG 单独 / 分块单独 / 一起
  - 图示：柱状图 + 代表性失败案例

- [ ] **写 Ablation 5.1（事后过滤证否）**（预计 1 天）
  - 七种对照表
  - Oracle 诊断：目标高斯 13.2% 在噪声池

- [ ] **补图表**（预计 1 天）
  - Fig 2（双瓶颈）
  - Fig 5（事后过滤对照）
  - Fig 6（Oracle 分布）

### 8.5 本月底

- [ ] **论文初稿**（预计 1 周）
  - Introduction + Method + Experiments + Ablation
  - 发给老师审阅

---

## 9. 附录：证据索引

### 9.1 审计包清单

| 审计包 | 内容 | 路径 |
|---|---|---|
| 第 6 轮 | 救回 + CLIP 命名（32→38） | `audit-pack-6/` |
| 第 7 轮 | 留出检验失败（dev/holdout 分离前） | `audit-pack-7/` |
| 第 8 轮 | 空间分组留出 + 置换检验 | `audit-pack-8/` |
| 第 9 轮 | CLIP 命名（29→107） | `audit-pack-9/` |
| 第 10 轮 | Oracle 组装上限（4/56） | `audit-pack-10/` |
| 第 11 轮 | 宿主释放四机制失败 | `audit-pack-11/` |

### 9.2 关键数字溯源

| 数字 | 产物路径 | 备注 |
|---|---|---|
| CLIP 命名 29→107 | `audit-pack-9/evidence/naming_clip_all26.json` | 181 行，correct=107 |
| 0.8m 严格 32 | `outputs/eval_tile0.8_clip.json` | dev26，overall.strict_hit=32 |
| 救回 + CLIP 严格 38 | `outputs/eval_strict_clip.json` | dev26，overall.strict_hit=38 |
| holdout 基线 19 | `audit-pack-8/evidence/eval_sp_base.json` | 23 场景，overall.strict_hit=19 |
| holdout C 21 | `audit-pack-8/evidence/eval_sp_class.json` | 23 场景，overall.strict_hit=21 |
| 置换分布 19/20 | `audit-pack-8/evidence/eval_p8_*.json` | 20 次，19(×12) / 20(×8) |
| 共视 AUC 0.943 | `audit-pack-8/evidence/consensus_rescue.json` | dev，median_iou 分组 |
| 共视 AUC 0.915 | `audit-pack-8/evidence/consensus_ho.json` | holdout，真实候选 vs 碎片 |
| Oracle 上限 4/56 | `audit-pack-10/evidence/oracle_hold.json` | holdout，ideal 组装 |
| 宿主单连通 9072/9100 | `audit-pack-11/evidence/host_attribution_hold.json` | 3 cm 连通判定 |

### 9.3 文档导航

| 文档 | 用途 | 完整度 |
|---|---|---|
| `docs/特征改进.md` | 全流水账（§1-§59） | ✅ 完整 |
| `docs/全史与结论账本-2026-11-15.md` | 关键结论表 | ✅ 完整 |
| `docs/主要贡献.md` | 论文骨架 | 🔶 缺消融 |
| `docs/接手-ClaudeCode-2026-11-15.md` | 简要接手材料 | ✅ 完整 |
| `docs/审计修正.md` | 三个结论降级记录 | ✅ 完整 |
| `docs/易错清单.md` | 实测错误与规避 | ✅ 完整 |

### 9.4 工具清单

| 工具 | 用途 | 路径 |
|---|---|---|
| `clip_name.py` | 多视图 CLIP 命名 | `tools/clip_name.py` |
| `fuse_naming.py` | CLIP + 先验融合写回 | `tools/fuse_naming.py` |
| `target_eval.py` | 严格/宽松命中评测 | `tools/target_eval.py` |
| `ap_eval.py` | AP25/AP50 评测 | `tools/ap_eval.py` |
| `noise_rescue.py` | 噪声救回 | `tools/noise_rescue.py` |
| `view_consensus.py` | 共视分数计算 | `tools/view_consensus.py` |
| `perm_test.py` | 置换检验 | `tools/perm_test.py` |
| `scale_adaptive_cluster.py` | 分块聚类 | `tools/scale_adaptive_cluster.py` |

---

## 总结

### 核心发现

1. **双瓶颈必须同时解除**：AMG 特征 + 0.8 m 分块，单独都不行
2. **CLIP 命名是大头**：29→107（3.7 倍），先验只 +1
3. **事后过滤范式已证否**：七种全负 + 目标高斯仅 13% 在噪声池
4. **holdout 命名来源不一致**：疑似用 `sf_*` 而非 CLIP，dev26 与 holdout 不可比

### 优先级

1. **今天**：核实 holdout 命名（§6.4），决定 19/21 是否有效
2. **本周**：E1 大物体重评测 + 命名统一，拿到干净的 holdout 基线
3. **下周**：E2 类别先验放进采样/救回，预注册判据后报数
4. **随时**：E3 写论文，不等机制全跑通

### 一句话

**老师要的是"按类别改变小物体的成形方式"，前四个月证明了"按类别事后筛"不行；真正没做完的是把类别先验放进候选准入和救回排序，并把命名口径统一到 CLIP 后在 holdout 上拿到一个干净的 +。**

---

**报告结束**。下一步：核实 holdout 命名来源（§6.4）。
