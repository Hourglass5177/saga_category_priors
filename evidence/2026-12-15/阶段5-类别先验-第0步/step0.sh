# stage 5 step 0: room for a category prior on baseline A (t1 B1) and B (stage-4 additive), dev only
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
S4=/home/hust/3dgs-research/runtime/s4proj; S5=/home/hust/3dgs-research/runtime/s5prior; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
SNG="--gt $W/outputs/gt --saga-root $T/sn-t1/saga_root --scenes $S4/sn-dev.json"
PPG="--gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85"
evsn() { $PY tools/eval_protocol.py --predictions $1 $SNG --skip-strata --output $S5/eval-sn-$2.json > $S5/eval-sn-$2.log 2>&1; echo "eval sn $2 $?"; }
evpp() { $PY tools/eval_protocol.py --predictions $1 $PPG --skip-strata --output $S5/eval-pp-$2.json > $S5/eval-pp-$2.log 2>&1; echo "eval pp $2 $?"; }
# shape references from dev GT objects (one per dataset)
$PY tools/prior_headroom.py --make-shape-ref $S5/shape-ref-sn.json $SNG > $S5/shape-ref-sn.log 2>&1; tail -1 $S5/shape-ref-sn.log
$PY tools/prior_headroom.py --make-shape-ref $S5/shape-ref-pp.json $PPG > $S5/shape-ref-pp.log 2>&1; tail -1 $S5/shape-ref-pp.log
# baseline B without --protect-large (room for "permitted cuts")
$PY tools/detect_first_3d.py --pred $R/sn/S --saga-root $T/sn-t1/saga_root --sh-degree 0 --lift project --overlap 0.3 --route size --base /home/hust/3dgs-research/runtime/teacher/sn-t1/b0 --cache $S4/cache-sn-S-project --scenes $S4/sn-dev.json --df-max-diag 100 --df-score-scale 0.3 --out $S5/sndev/Bn > /dev/null 2>&1
$PY tools/detect_first_3d.py --pred $R/S --saga-root $T/spp-t1h/saga_root --lift project --overlap 0.3 --route size --base $T/spp-t1h/b0 --cache $S3/cache-Sp --scenes $R/dev.json --df-max-diag 100 --df-score-scale 0.3 --out $S5/ppdev/Bn > /dev/null 2>&1
hr() {  # name dataset predictions judge
  if [ $2 = sn ]; then G="$SNG --priors configs/baseline/metric-priors-train-v2.json --shape-ref $S5/shape-ref-sn.json"; else G="$PPG --priors configs/priors/scannetpp-v3-holdout.json --shape-ref $S5/shape-ref-pp.json"; fi
  $PY tools/prior_headroom.py --predictions $3 $G --judge $4 --records $S5/rec-$2-$1.json --oracle-out $S5/oracle/$2-$1 > $S5/rec-$2-$1.log 2>&1; echo "headroom $2 $1 $?"
}
hr A sn /home/hust/3dgs-research/runtime/teacher/sn-t1/b1 small-classes
hr A pp $T/spp-t1h/b1 small-classes
hr B sn $S4/sndev/s-p-c100-k0 below-score
hr B pp $S4/ppdev/s-p-c100-k0 below-score
hr Bn sn $S5/sndev/Bn below-score
hr Bn pp $S5/ppdev/Bn below-score
# no-op check: keep everything -> must reproduce baseline A
$PY tools/prior_headroom.py --predictions /home/hust/3dgs-research/runtime/teacher/sn-t1/b1 $SNG --priors configs/baseline/metric-priors-train-v2.json --judge small-classes --records $S5/rec-noop.json --oracle-out $S5/oracle/sn-noop --oracle-keep all > /dev/null 2>&1
evsn /home/hust/3dgs-research/runtime/teacher/sn-t1/b1 A; evpp $T/spp-t1h/b1 A
evsn $S4/sndev/s-p-c100-k0 B; evpp $S4/ppdev/s-p-c100-k0 B
evsn $S5/sndev/Bn Bn; evpp $S5/ppdev/Bn Bn
for x in A B Bn; do evsn $S5/oracle/sn-$x oracle-$x; evpp $S5/oracle/pp-$x oracle-$x; done
evsn $S5/oracle/sn-noop noop
echo STEP0DONE
