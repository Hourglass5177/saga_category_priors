# 证据文件清单

## 阶段 A：置信度敏感性（26 场景批）
| 文件 | 内容 |
|---|---|
| ap_{cos,margin,support,combined}_{base,A,B,C,D}.json | 4 种置信度 × 5 组臂的 AP25/AP50 |

## 阶段 B：9 场景留出（第一次失败）
| 文件 | 内容 |
|---|---|
| eval_ho_base.json | holdout 基线（严格 9、低支撑严格 0、精度 0.140） |
| eval_ho_ho_none.json | 二值窗，冻结阈值 t=0.40 |
| eval_ho_ho_gauss.json | 每类 σ，冻结阈值 t=0.30 |

## 阶段 C：70 场景 dev/holdout（决定性检验）
| 文件 | 内容 |
|---|---|
| split71.json | sha1 确定性划分（dev 47 / holdout 23） |
| thresholds70.json | dev 上扫 7 个阈值的结果与选中值 |
| eval70_dev_base.json | dev 基线（严格 31、精度 0.109，选参用） |
| eval70_ho_base.json | holdout 基线（严格 17、精度 0.121） |
| eval70_ho_{none,union,class,shuffle}.json | holdout 四组救回（严格 17/17/17/18） |

## 仍然成立的独立结果
| 文件 | 内容 |
|---|---|
| naming_clip_all26.json | 181 个实例的 CLIP 命名，判对 107 |
| eval_s0_sf26.json / eval_w10.json | `sf_*` 命名严格 7 vs CLIP 命名严格 16 |
