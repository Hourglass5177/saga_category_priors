# stage 1 queue: G -> S -> R -> V, each = 3-frame smoke, all 10 scenes, dev evaluation
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
SAGA=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO
cd $W/saga-restart
SMOKE="8e6ff28354/frame_000500 618310ed87/frame_000780 6855e1ac32/frame_001080"
until grep -q GTDONE $R/prep.log; do sleep 60; done
for s in 4e0b8cbd33 66ba53719a 8e22c48c20; do   # first pass hit a GPU OOM next to our own smoke test
  test -f $R/masks_all/$s.npz || $SAGA tools/make_gt_object_masks.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scene $s --output $R/masks_all --include-large > $R/masks_all/$s.log 2>&1; echo "gt $s $?"
done

arm() {   # name python need_mib extra-args...
  local name=$1 py=$2 need=$3; shift 3
  $py tools/open_vocab_2d.py --need-mib $need --out $R/smoke/$name --frames $SMOKE "$@" > $R/logs/$name-smoke.log 2>&1
  echo "$name smoke $?"
  $py tools/open_vocab_2d.py --need-mib $need --out $R/$name --scenes $R/all.json "$@" > $R/logs/$name.log 2>&1
  echo "$name run $?"
  evaluate $name
}
evaluate() {   # name [extra args]
  local name=$1; shift
  $SAGA tools/mask_recall_2d.py --object-masks $R/masks_all --saga-root $T/spp-t1h/saga_root \
    --pred $R/$name --scenes $R/dev.json --output $R/eval/$name-dev.json "$@" > $R/logs/$name-eval.log 2>&1
  echo "$name eval $?"
}
mkdir -p $R/logs $R/eval
# baseline on the large-object GT maps (dev) for the guardrail
evaluate base
arm G $SAGA 4300 --method gdino --score-threshold 0.25
until grep -q ENVDONE /home/hust/3dgs-research/envs/build_vlm.log && grep -q FETCHDONE /home/hust/3dgs-research/models/fetch.log; do sleep 120; done
arm S $VLM 4300 --method sam3
arm R $VLM 12000 --method rex
$VLM tools/open_vocab_2d.py --method tags --need-mib 20000 --out $R/smoke/tags --frames $SMOKE > $R/logs/tags-smoke.log 2>&1; echo "tags smoke $?"
$VLM tools/open_vocab_2d.py --method tags --need-mib 20000 --out $R/tags --scenes $R/all.json > $R/logs/tags.log 2>&1; echo "tags run $?"
$VLM tools/open_vocab_2d.py --method namemap --need-mib 20000 --tags $R/tags --out $R --scenes $R/all.json > $R/logs/namemap.log 2>&1; echo "namemap $?"
$VLM tools/open_vocab_2d.py --method sam3 --tags $R/tags --need-mib 4300 --out $R/V --scenes $R/all.json > $R/logs/V.log 2>&1; echo "V run $?"
evaluate V --name-map $R/name_map.json
echo QUEUEDONE
