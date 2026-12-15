source /tmp/rh.sh
G="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
rm -f $S7/jobs-g10
for s in dev holdout; do
  for c in "g-shuffle0 --size shuffle --seed 0" "g-shuffle1 --size shuffle --seed 1" "g-shuffle2 --size shuffle --seed 2" "g-agnostic --size agnostic" "g-quantile --size quantile" "g-component --size component"; do
    set -- $c; n=$1; shift; echo "arm B pp $s $n $G $*" >> $S7/jobs-g10; done
done
run_jobs $S7/jobs-g10
# 合并 dev + holdout 成 10 场景目录（软链），供配对自助法
for a in base g-t1.5-r1-s1 g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component; do
  mkdir -p $S7/Bpp10/$a
  for s in dev holdout; do
    if [ $a = base ]; then src=$(base B pp $s); else src=$S7/Bpp$s/$a; fi
    for d in $src/*/; do ln -sfn $d $S7/Bpp10/$a/$(basename $d); done
  done
done
G10=$(geo pp all)
C=""; for a in base g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component; do [ $a = base ] || C="$C --control $a=$S7/Bpp10/$a"; done
$PY tools/paired_bootstrap.py --method $S7/Bpp10/g-t1.5-r1-s1 --base $S7/Bpp10/base $C $G10 --rounds 200 --output $S7/paired-pp10-g.json > $S7/paired-pp10-g.log 2>&1
echo "paired $?"
echo G10DONE
