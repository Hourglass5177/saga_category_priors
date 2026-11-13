# 证据文件清单

| 文件 | 内容 |
|---|---|
| oracle_hold.json | holdout 236 个目标的三分法（170 unreachable / 56 assembly / 10 ranking） |
| oracle_hold8.json | 八类长尾子集（52 个目标：34 / 14 / 4） |
| feasibility.json | 26 个 assembly 层目标的碎片最小间距（中位 0.037 m） |
| asm3_hold.json | 共面组装（表面间距 5 cm、法向 30°）holdout：34 达标 / 21 过尺寸校验 / Oracle 3 |
| asm5_10.json / asm5_15.json | 加类别尺度上限 1.0 / 1.5：35 达标 / 24 过校验 / Oracle 4 |
| cop2_005_30.json | 共面组装在 dev 上的逐假设明细（111 达标） |
| gran_A..D.json | 粒度扫描（3/2/2/1.5 cm）的逐块明细 |

## 口径说明

- "达标目标"指存在覆盖率≥0.25 且纯度≥0.5 的假设；
- "过尺寸校验"指该假设的尺度落在其类别先验（片段条件或完整）允许范围内；
- gran_* 是 16 场景 dev 子集，与 holdout 无关。
