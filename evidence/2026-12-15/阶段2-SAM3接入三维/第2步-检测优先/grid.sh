W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; D=/home/hust/3dgs-research/runtime/df3d; R=/home/hust/3dgs-research/runtime/ovd2d
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
PY=$W/env-saga/bin/python
$PY tools/detect_first_3d.py --pred $R/S --saga-root $T/spp-t1h/saga_root --scenes $R/all.json --cache $D/cache > $D/lift.log 2>&1; echo "lift $?"
for ov in 0.3 0.5 0.7; do for c in on off; do
  arm=o${ov}-$c; flag=""; [ $c = on ] && flag=--consistency
  $PY tools/detect_first_3d.py --pred $R/S --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $D/cache --out $D/dev/$arm --overlap $ov $flag > $D/dev-$arm.log 2>&1
  $PY tools/eval_protocol.py --predictions $D/dev/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85 --skip-strata --output $D/eval-dev-$arm.json > /dev/null 2>&1
  python3 -c "
import json; d=json.load(open(\"$D/eval-dev-$arm.json\")); o,s=d[\"overall\"],d[\"small\"]
print(\"$arm\".ljust(10), \"AP %.2f/%.2f/%.2f\"%(100*o[\"value\"],100*o[\"ap50\"],100*o[\"ap25\"]), \"| small %.2f/%.2f/%.2f\"%(100*s[\"value\"],100*s[\"ap50\"],100*s[\"ap25\"]))"
done; done
for p in $T/spp-t1h/b0; do $PY tools/eval_protocol.py --predictions $p --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85 --skip-strata --output $D/eval-dev-base-b0.json > /dev/null 2>&1; done
python3 -c "
import json; d=json.load(open(\"$D/eval-dev-base-b0.json\")); o,s=d[\"overall\"],d[\"small\"]
print(\"base-b0\".ljust(10), \"AP %.2f/%.2f/%.2f\"%(100*o[\"value\"],100*o[\"ap50\"],100*o[\"ap25\"]), \"| small %.2f/%.2f/%.2f\"%(100*s[\"value\"],100*s[\"ap50\"],100*s[\"ap25\"]))"
echo GRIDDONE
