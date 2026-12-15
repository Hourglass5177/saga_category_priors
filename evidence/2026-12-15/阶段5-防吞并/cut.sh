# stage 5, anti-absorption ("先验许可切分") on baseline B (stage-4 frozen additive, s-p-c100-k0)
# A detection-first (DF) instance may take Gaussians from a protected large base instance only
# when --cut allows it. Arms: none (= B), all (= Bn, no protection), oracle (true DF only,
# diagnosis), prior (class size prior, range gate tau 2/3), controls shuffle 0/1/2 + agnostic.
#
# Round 2 (2026-12-15): round 1 (same script without --cut-max-diag, kept in s6cut-r1) stopped at
# rule 1 on ScanNet dev: the DF branch keeps instances up to 100 m, so large DF instances (tables,
# cabinets) were allowed to cut too and large AP fell 16.06 -> 9.90 even for the oracle. Anti-
# absorption is about small objects, so now only DF instances with diagonal <= 0.886 m (the
# metric's small threshold) may cut. Nothing else changed; "all" = every small DF instance.
#
# Pre-registered rule (written before any number of this script exists):
# 0. consistency: none == B byte for byte on every dev scene.
# 1. room: oracle small mAP on ScanNet dev >= 1.2 x B, not_small drop <= 0.005; else stop.
# 2. pick: among prior tau 2/3 with not_small >= B - 0.005 on ScanNet dev, highest small;
#    it must beat each of shuffle 0/1/2 and agnostic (same tau) on ScanNet dev small, and beat
#    "all" unless "all" breaks the large guard; else stop.
# 3. holdout once (ScanNet 24 primary, ScanNet++ 5 secondary): B, pick, its controls, all;
#    success = paired bootstrap (200) small difference vs B with CI low > 0 on ScanNet,
#    small above every control, not_small drop <= 0.005.
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
S3=/home/hust/3dgs-research/runtime/s3vlm; S4=/home/hust/3dgs-research/runtime/s4proj
S5=/home/hust/3dgs-research/runtime/s5prior; S6=/home/hust/3dgs-research/runtime/s6cut
export HF_HUB_OFFLINE=1
cd $W/saga-restart; PY=$W/env-saga/bin/python; mkdir -p $S6
SNF="--pred $R/sn/S --saga-root $T/sn-t1/saga_root --sh-degree 0 --lift project --overlap 0.3 --route size --base /home/hust/3dgs-research/runtime/teacher/sn-t1/b0 --cache $S4/cache-sn-S-project --df-max-diag 100 --df-score-scale 0.3 --protect-large --cut-max-diag 0.886 --cut-prior configs/baseline/metric-priors-train-v2.json --cut-gt $W/outputs/gt"
PPF="--pred $R/S --saga-root $T/spp-t1h/saga_root --lift project --overlap 0.3 --route size --base $T/spp-t1h/b0 --cache $S3/cache-Sp --df-max-diag 100 --df-score-scale 0.3 --protect-large --cut-max-diag 0.886 --cut-prior configs/priors/scannetpp-v3-holdout.json --cut-gt $W/outputs/benchmark/gt_saga20"
SNG="--gt $W/outputs/gt --saga-root $T/sn-t1/saga_root"
PPG="--gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --min-mapped 0.85"
flags() { case $1 in none) echo "--cut none";; all) echo "--cut all";; oracle) echo "--cut oracle";;
  p2) echo "--cut prior --cut-tau 2";; p3) echo "--cut prior --cut-tau 3";;
  s0-2|s1-2|s2-2|s0-3|s1-3|s2-3) echo "--cut prior --cut-mode shuffle --cut-seed ${1:1:1} --cut-tau ${1:3:1}";;
  ag-2|ag-3) echo "--cut prior --cut-mode agnostic --cut-tau ${1:3:1}";; esac; }
arm() {  # dataset split arm [rounds]
  if [ $1 = sn ]; then F=$SNF; G=$SNG; SC=$S4/sn-$2.json; else F=$PPF; G=$PPG; SC=$R/$2.json; fi
  $PY tools/detect_first_3d.py $F $(flags $3) --scenes $SC --out $S6/$1$2/$3 > $S6/$1$2-$3.log 2>&1
  $PY tools/eval_protocol.py --predictions $S6/$1$2/$3 $G --scenes $SC --skip-strata ${4:+--bootstrap $4} --output $S6/eval-$1$2-$3.json > $S6/eval-$1$2-$3.log 2>&1
  echo "$1 $2 $3 $?"
}
DEV="none all oracle p2 p3 s0-2 s1-2 s2-2 ag-2 s0-3 s1-3 s2-3 ag-3"
(for a in $DEV; do arm sn dev $a; done) & (for a in $DEV; do arm pp dev $a; done) & wait
# 0. consistency
for s in $(python3 -c "import json;print(' '.join(json.load(open('$S4/sn-dev.json'))['scenes']))"); do
  cmp -s $S6/sndev/none/$s/output.json $S4/sndev/s-p-c100-k0/$s/output.json || echo "DIFF none sn $s"
done
for s in $(python3 -c "import json;print(' '.join(json.load(open('$R/dev.json'))['scenes']))"); do
  cmp -s $S6/ppdev/none/$s/output.json $S4/ppdev/s-p-c100-k0/$s/output.json || echo "DIFF none pp $s"
done
echo CONSISTENCY-DONE
PICK=$(python3 - <<PYEOF
import json
v = lambda a, k: json.load(open(f"$S6/eval-sndev-{a}.json"))[k]["value"]
b_small, b_large = v("none", "small"), v("none", "not_small")
ok_room = v("oracle", "small") >= 1.2 * b_small and v("oracle", "not_small") >= b_large - 0.005
import sys
print(f"room oracle {v('oracle','small'):.4f} vs B {b_small:.4f} large {v('oracle','not_small'):.4f} vs {b_large:.4f} -> {ok_room}", file=sys.stderr)
pick = "STOP"
if ok_room:
    cands = [(v(p, "small"), p) for p in ("p2", "p3") if v(p, "not_small") >= b_large - 0.005]
    if cands:
        s, p = max(cands); t = p[1]
        ctrl = max(v(c, "small") for c in (f"s0-{t}", f"s1-{t}", f"s2-{t}", f"ag-{t}"))
        all_ok = v("all", "not_small") >= b_large - 0.005
        beats = s > ctrl and (s > v("all", "small") or not all_ok)
        print(f"pick {p} small {s:.4f} best control {ctrl:.4f} all {v('all','small'):.4f} (guard {all_ok}) -> {beats}", file=sys.stderr)
        if beats: pick = p
print(pick)
PYEOF
)
echo "PICK=$PICK"
if [ "$PICK" != STOP ]; then
  t=${PICK:1:1}
  for d in sn pp; do
    arm $d holdout none 200; arm $d holdout $PICK 200
    for c in s0-$t s1-$t s2-$t ag-$t all; do arm $d holdout $c; done
  done
  $PY tools/paired_bootstrap.py --base $S6/snholdout/none --method $S6/snholdout/$PICK $SNG --scenes $S4/sn-holdout.json --rounds 200 --output $S6/paired-sn.json > $S6/paired-sn.log 2>&1; echo "paired sn $?"
  $PY tools/paired_bootstrap.py --base $S6/ppholdout/none --method $S6/ppholdout/$PICK $PPG --scenes $R/holdout.json --rounds 200 --output $S6/paired-pp.json > $S6/paired-pp.log 2>&1; echo "paired pp $?"
fi
echo CUTDONE
