# 证据文件清单

| 文件 | 内容 |
|---|---|
| host_hold.json / host_hold8.json | holdout 236 / 八类 52 个目标的高斯归属（噪声、最大宿主、第二宿主） |
| host_dev8.json | dev 135 个目标的同口径复核 |
| oracle_hold_v2.json | 用真实 IoU 修正后的 Oracle 三分法（170 / 58 / 8） |
| release5_*.json | 3 cm 连通分量的释放结果（三组 A/B/C 与损伤） |
| release6_*.json | 噪声种子锚定类别的释放结果 |
| release8_*.json | 曲率凸起选择的释放结果 |
| host_naming3/4/5.json | 命名取景三版对比（原始 / 隔离渲染 / 加背景抑制） |

## 口径说明

- **损伤** = 从宿主拿走的高斯中不属于该目标的比例，判据 ≤5%；
- **恢复** = 释放出的候选与该 GT 的 IoU ≥0.25；
- 宿主归属中的 GT 仅用于诊断，不进入任何自动流程。
