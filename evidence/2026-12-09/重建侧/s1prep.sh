#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
cd $W/saga-restart; PY=../env-saga/bin/python
ROOT=$T/spp-t1h/saga_root; SC=$R/refin/spp-dev.json; V2=configs/baseline/metric-priors-train-v2.json
for c in prior off; do
  $PY tools/make_focus_masks.py --saga-root $ROOT --work $T/spp-t1h/work --scenes $SC --sh-degree 3 --size-check $c --prior-path $V2 --output $V/focus/$c > $V/focus-$c.log 2>&1; echo "focus $c $?"
done
SRC=$W/outputs/scannetpp/prepared_small/scenes/8e6ff28354; SP=$SRC/fastRecon/dense/sparse/0
mkdir -p /tmp/v5smoke
for cfg in "r2mask -r 2 --focus-mode mask --focus-masks $V/focus/prior/8e6ff28354.npz" "r2rand -r 2 --focus-mode random --focus-masks $V/focus/prior/8e6ff28354.npz" "r1off -r 1"; do
  set -- $cfg; name=$1; shift
  start=$(date +%s)
  $PY train_scene.py -s $SRC -m /tmp/v5smoke/$name --sparse_path $SP --images_path $SP/images --iterations 1000 --densify_until_iter 15000 --save_iterations 1000 --test_iterations 99999 --quiet "$@" > /tmp/v5smoke/$name.log 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v p=$pid -F", " "\$1==p{print \$2}"); [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m; sleep 5; done
  wait $pid; rc=$?
  echo "smoke $name rc=$rc secs=$(( $(date +%s)-start )) peakMiB=$peak"
done
echo S1PREPDONE
