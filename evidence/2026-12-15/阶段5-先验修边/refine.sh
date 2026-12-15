# 阶段 5：先验修边（剪 + 补）。基线 B = 阶段 4 冻结版，基线 A = 老师原管线 t1 B1。
# 1) 开发集网格（按数据集各选一次 = 把先验校准到高斯实测尺寸）：放宽倍数 1.0/1.5/2.0 x 余量 2/5 cm x 补的来源（背景 / 背景+大实例）
# 2) 选中配置下的对照：打乱 x3、类无关、通用剪法（分位数 / 最大连通块）、只剪不补
# 3) holdout 跑一次：B 与 A 上的选中配置和对照，配对自助法（200 轮）比基线和各对照
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
S4=/home/hust/3dgs-research/runtime/s4proj; S7=/home/hust/3dgs-research/runtime/s7refine
export W T R S4 S7 PY=$W/env-saga/bin/python HF_HUB_OFFLINE=1
cd $W/saga-restart; mkdir -p $S7
# 基线输出、先验、评测口径
base() { case $1-$2-$3 in B-sn-dev) echo $S4/sndev/s-p-c100-k0;; B-sn-holdout) echo $S4/snhold/s-p-c100-k0;;
  B-pp-dev) echo $S4/ppdev/s-p-c100-k0;; B-pp-holdout) echo $S4/pphold/s-p-c100-k0;;
  A-sn-*) echo /home/hust/3dgs-research/runtime/teacher/sn-t1/b1;; A-pp-*) echo $T/spp-t1h/b1;; esac; }
geo() { if [ $1 = sn ]; then echo "--gt $W/outputs/gt --saga-root $T/sn-t1/saga_root --scenes $S4/sn-$2.json"; else echo "--gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$2.json --min-mapped 0.85"; fi; }
prior() { if [ $1 = sn ]; then echo configs/baseline/metric-priors-train-v2.json; else echo configs/priors/scannetpp-v3-holdout.json; fi; }
# 一档：基线 数据集 划分 名字 修边参数（名字为 base 时只评测基线）
arm() {
  local b=$1 d=$2 s=$3 n=$4; shift 4; local G=$(geo $d $s) dir=$S7/$b$d$s/$n
  if [ $n = base ]; then dir=$(base $b $d $s); else
    $PY tools/prior_refine.py --predictions $(base $b $d $s) --out $dir $(echo $G | sed 's/--gt [^ ]* //; s/--min-mapped [^ ]*//') --prior $(prior $d) "$@" > $S7/$b$d$s-$n.log 2>&1; fi
  $PY tools/eval_protocol.py --predictions $dir $G --skip-strata --output $S7/eval-$b$d$s-$n.json > $S7/eval-$b$d$s-$n.log 2>&1
  echo "$b $d $s $n $?"
}
export -f arm base geo prior
run_jobs() { while read -r line; do while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 5; done; bash -c "$line" < /dev/null & done < $1; wait; }
val() { python3 -c "import json;d=json.load(open('$S7/eval-$1.json'));print(d['$2']['value'])"; }
# ---- 1) 开发集网格（基线 B）
rm -f $S7/jobs1
for d in sn pp; do echo "B $d dev base" >> $S7/jobs1; for t in 1.0 1.5 2.0; do for m in 0.02 0.05; do for f in background large; do
  echo "B $d dev t$t-m$m-$f --tau $t --margin $m --fill $f" >> $S7/jobs1; done; done; done; done
sed -i 's/^/arm /' $S7/jobs1; run_jobs $S7/jobs1
# 按数据集选：开发集小物体 mAP 最高的一档
for d in sn pp; do
  PICK=$(python3 -c "
import json,glob,os
best=max((json.load(open(f))['small']['value'],os.path.basename(f)[len('eval-B${d}dev-'):-5]) for f in glob.glob('$S7/eval-B${d}dev-t*.json'))
print(best[1])")
  echo "$d PICK=$PICK"; echo $PICK > $S7/pick-$d
done
# ---- 2) 对照（开发集，选中配置）
flags() { local p=$(cat $S7/pick-$1); local t=${p#t}; t=${t%%-*}; local m=${p#*-m}; m=${m%%-*}; local f=${p##*-}; echo "--tau $t --margin $m --fill $f"; }
rm -f $S7/jobs2
for d in sn pp; do F=$(flags $d); P=$(cat $S7/pick-$d)
  for c in "shuffle0 --size shuffle --seed 0" "shuffle1 --size shuffle --seed 1" "shuffle2 --size shuffle --seed 2" "agnostic --size agnostic" \
           "quantile --size quantile" "component --size component" "cutonly"; do
    set -- $c; n=$1; shift
    if [ $n = cutonly ]; then echo "B $d dev cutonly $(echo $F | sed 's/--fill [a-z]*/--fill none/')" >> $S7/jobs2
    else echo "B $d dev $n $F $*" >> $S7/jobs2; fi
  done
  echo "A $d dev base" >> $S7/jobs2; echo "A $d dev $P $F" >> $S7/jobs2
  echo "A $d dev quantile $F --size quantile" >> $S7/jobs2; echo "A $d dev agnostic $F --size agnostic" >> $S7/jobs2; echo "A $d dev shuffle0 $F --size shuffle --seed 0" >> $S7/jobs2
done
sed -i 's/^/arm /' $S7/jobs2; run_jobs $S7/jobs2
echo DEV-DONE
# ---- 3) holdout（每档一次）
rm -f $S7/jobs3
for d in sn pp; do F=$(flags $d); P=$(cat $S7/pick-$d)
  echo "B $d holdout base" >> $S7/jobs3; echo "B $d holdout $P $F" >> $S7/jobs3
  for c in "shuffle0 --size shuffle --seed 0" "shuffle1 --size shuffle --seed 1" "shuffle2 --size shuffle --seed 2" "agnostic --size agnostic" "quantile --size quantile" "component --size component"; do
    set -- $c; n=$1; shift; echo "B $d holdout $n $F $*" >> $S7/jobs3; done
  echo "B $d holdout cutonly $(echo $F | sed 's/--fill [a-z]*/--fill none/')" >> $S7/jobs3
  echo "A $d holdout base" >> $S7/jobs3; echo "A $d holdout $P $F" >> $S7/jobs3
  echo "A $d holdout quantile $F --size quantile" >> $S7/jobs3; echo "A $d holdout agnostic $F --size agnostic" >> $S7/jobs3; echo "A $d holdout shuffle0 $F --size shuffle --seed 0" >> $S7/jobs3
done
sed -i 's/^/arm /' $S7/jobs3; run_jobs $S7/jobs3
echo HOLDOUT-EVAL-DONE
# 配对自助法：选中配置 vs 基线、vs 每个对照
rm -f $S7/jobs4
for b in B A; do for d in sn pp; do P=$(cat $S7/pick-$d); G=$(geo $d holdout)
  for c in base shuffle0 shuffle1 shuffle2 agnostic quantile component cutonly; do
    [ $b = A ] && case $c in shuffle1|shuffle2|component|cutonly) continue;; esac
    if [ $c = base ]; then cb=$(base $b $d holdout); else cb=$S7/${b}${d}holdout/$c; fi
    echo "$PY tools/paired_bootstrap.py --base $cb --method $S7/${b}${d}holdout/$P $G --rounds 200 --output $S7/paired-$b$d-vs-$c.json > $S7/paired-$b$d-vs-$c.log 2>&1; echo paired $b $d $c \$?" >> $S7/jobs4
  done; done; done
run_jobs $S7/jobs4
echo REFINEDONE
