# 第十二轮审计包：基线修复（2026-11-15）

## 这一包回答什么

旧 holdout 19/21 是否可信。结论：**不可信，作废**。原因有三层：

1. **命名混合**：`all70` = 26 场景 `tile0.8_clip`（CLIP，GT 选实例；18 dev + 8 holdout）+ 44 场景
   `tile0.8_ext`（fused；29 dev + 15 holdout）。
2. **划分错配**：`split71`（dev70/hold70）与 `split_space`（dev_space/hold_space）是两套不同划分；
   `dev70 ∩ hold_space = 19/23`。C 的阈值 0.4 在 `dev70` 选、在 `hold_space` 报。
3. **小目标无干净留出**：`unseen15`（不在旧 26 场景里）小目标 GT = 0；全部 10 个小目标在 `seen8`（旧 26 开发集内）。

## 新的 interim CLIP base（不依赖 GPU）

| 场景集 | strict | loose | low strict | precision | AP25 | AP50 | naming cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| hold23 | 26 | 41 | 5 | 0.1224 | 0.0564 | 0.0158 | 0.6318 |
| seen8 | 14 | 20 | 5 | 0.1307 | 0.0730 | 0.0490 | 0.0409 |
| unseen15 | 12 | 21 | 0 | 0.1177 | 0.1306 | 0.0306 | 0.9706 |

- 旧 19 → 新 26 是同一 23 场景、同一批实例成员、只把 15 个 fused 场景写回 CLIP 的结果。
- 低支撑 strict 仍是 5；unseen15 为 0，因为它的 `<1500` GT 为 0。
- 旧 AP25 0.0734 是 `naming_probe`（26 dev）缺行、confidence=0 的退化排序；新 0.0564 才有效，不能相减。

## C/D 描述性对照（同一批成员，统一 CLIP 命名）

| arm | strict | Δstrict | loose | low strict | precision | AP25 | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 26 | 0 | 41 | 5 | 0.1224 | 0.0564 | 0.0158 |
| C class | 28 | +2 | 43 | 7 | 0.1183 | 0.0290 | 0.0067 |
| D shuffle | 27 | +1 | 42 | 6 | 0.1154 | 0.0313 | 0.0088 |

- 旧 +2 模式仍在（C−base=+2，C−D=+1，low 5→7），但 **AP25 腰斩**；按“准确率优先”不是净收益。
- **这不是 B1 证据**：阈值 0.4 来自 `dev70`（与 hold_space 重叠 19/23），且 8/23 holdout 在旧 26 开发集里。
- `check_predictions` 两臂均通过，`base_instances_changed=0`；成员与旧臂逐点一致，只有 base 类名变化。

## 证据文件

| 文件 | 内容 |
|---|---|
| `evidence/evals/eval_base_clip_hold.json` | hold23：strict 26 / loose 41 / low 5 / precision 0.1224 |
| `evidence/evals/eval_base_clip_seen8.json` | seen8：strict 14；`<1500` GT 10 |
| `evidence/evals/eval_base_clip_unseen15.json` | unseen15：strict 12；`<1500` GT **0** |
| `evidence/evals/apfix_base_clip_*.json` | 三组 AP25/50 与 `naming_coverage` |
| `evidence/evals/check_base_clip.json` | `check_predictions`：0 failed；base 成员不变；命名覆盖完整 |
| `evidence/evals/baseline_summary.json` | 汇总（base + C/D 描述性） |
| `evidence/evals/eval_sp_class_clip.json` / `eval_sp_shuffle_clip.json` | C/D 描述性：28 / 27 |
| `evidence/evals/apfix_class_clip.json` / `apfix_shuffle_clip.json` | C/D AP25：0.0290 / 0.0313 |
| `evidence/evals/check_sp_class_clip_interim.json` / `check_sp_shuffle_clip_interim.json` | 两臂成员/命名断言通过 |
| `evidence/evals/eval_large08_seen8_prelim.json` | 0.8 m seen8：大物体 6/6 |
| `evidence/evals/eval_large15_seen8_prelim.json` | 1.5 m seen8：大物体 5/6 |
| `evidence/full/evals/*.json` | full candidate：base 22 / C 24 / D 23、dev、seen8/unseen15、AP、置换 |
| `evidence/full/all70_clip/manifest.json` | full `all70_clip` 的 70 场景源与命名 |
| `evidence/full/naming_dev26_candidate.meta.json` | 26 场景 candidate CLIP 的元数据（4656 实例） |
| `evidence/all70_clip_interim/manifest.json` | 70 场景的源目录与命名来源 |
| `evidence/ext44_clip/manifest.json` | ext44 写回 CLIP 的 fuse manifest |

## Full candidate baseline（2026-11-16 20:14，deployable）

- 26 场景 candidate CLIP（4656 实例）+ 44 场景 candidate CLIP，组装 `all70_clip`；
  `check_all70_clip`：70 场景、12030 实例、0 failed、base 成员 0 变化、命名覆盖完整。
- 这是**可部署**的基线；此前的 interim 26 是上界，因为 8 个 seen 场景用了 GT-selected 的 `tile0.8_clip`。

| 场景集 | 配置 | strict | loose | low strict | precision | AP25 | AP50 | naming cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hold23 | base | **22** | 41 | 3 | 0.1224 | 0.0701 | 0.0187 | 0.9787 |
| hold23 | C class | **24** | 43 | 5 | 0.1183 | 0.0513 | 0.0072 | 0.9150 |
| hold23 | D shuffle | **23** | 42 | 4 | 0.1154 | 0.0403 | 0.0096 | 0.9118 |
| dev47 | base | 40 | 74 | 6 | 0.1089 | 0.0514 | 0.0206 | 0.9290 |
| dev47 | C class | 42 | 77 | 7 | 0.1038 | 0.0206 | 0.0031 | 0.8585 |
| dev47 | D shuffle | 40 | 74 | 6 | 0.0997 | 0.0230 | 0.0069 | 0.8383 |

- C 的 +2 **全部来自小目标 strict（3→5）**；中目标 12、大物体 7 不变。C−D=+1。方向与“类别条件救回”一致。
- 但 AP25 从 0.0701 降到 0.0513（−27%），precision −0.004；按“准确率优先”不是净收益。
- `seen8` full strict 10（interim 14）、`unseen15` strict 12，且 **unseen15 小目标 GT=0**；小目标仍无干净留出。
- 置换（仓库 `perm_test`，21 类）：true 69，draws 68–69，均值 68.25，p=0.2857；**这不是 8 类 B1 的 p**，且 B1 仍因 split71 污染不可判定。
- 结论：full candidate 下 base 22 / C 24 / D 23；旧 19/21 作废；C 有小目标 +2 但 AP 代价大，不能当净收益或留出证据。

## P1 大物体护栏（2026-11-16）

正确 `hold23` 上 0.8 m 的 `>=5000` 桶：**hit 16/17、missed 0、recall 0.9412、strict 8/17**。
旧“14→12”是旧 26 混合集（18 dev + 8 holdout）上的数，不是正确划分上的大物体退化。

在 8 个 seen 场景（旧 26 开发集内）上：

| 配置 | precision | 小目标 hit | 中目标 hit | 大物体 hit |
|---|---:|---:|---:|---:|
| 0.8 m CLIP | 0.1307 | 6/10 | 8/10 | **6/6** |
| 1.5 m | 0.1874 | 3/10 | 6/10 | **5/6** |

- 1.5 m 用精度换召回，大物体也没有恢复；`unseen15` 的 1.5 m 重建在 2/15 场景后停止（约 40 分钟/场景，ETA ~10 h），不再继续。
- 结论：**0.8 m 大物体 hit 已通过护栏**；剩余问题是 strict 命名（8/17），不是分块。取消 1.2/1.5 m 大物体扫描。

## 复现

```bash
W=/mnt/data/3dgs-research/project/work/scale
cd $W/saga
bash tools/run_holdout_fix.sh     # interim base（CPU；26 GT-selected + 44 candidate）
bash tools/run_large_guardrail.sh # P1；已停掉 unseen15 的 1.5 m 重建，见 §P1
python audit-pack-12/verify_claims.py
```

完整候选 CLIP（26 场景 candidate）在 GPU 空闲后由 `run_baseline_fix.sh` 重做；届时 8 个 seen holdout 的命名
会从 GT-selected 变为 candidate，base 数字可能小幅变化，但本包的划分/留出结论不变。
