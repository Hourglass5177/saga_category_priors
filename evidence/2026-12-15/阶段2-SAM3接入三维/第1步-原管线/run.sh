# stage 2 step 1: SAM 3 masks through the unchanged teacher pipeline (scale -> features -> postprocess)
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; V=$T/v5/s3; R=/home/hust/3dgs-research/runtime/ovd2d
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
wait_gpu() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt $1 ]; do sleep 60; done; }
common() {  # work dir
  echo --base-path $W/outputs/benchmark/scenes_half/$sid --python $PY --sh-degree 3 --seed 42 \
    --masks-path $1/masks --labels-path $1/labels --label-features-path $1/labels/label_features.pt \
    --mask-scales-path $1/mask_scales --contrastive-feature-point-cloud-path $1/contrastive_feature_point_cloud.ply \
    --scale-gate-path $1/scale_gate.pt --progress-path $1/progress --render-path $1/render \
    --sam-checkpoint-path $WT/sam_vit_h_4b8939.pth --groundingdino-checkpoint-path $WT/groundingdino_swint_ogc.pth \
    --groundingdino-config-path $WT/GroundingDINO_SwinT_OGC.py --feature-iterations 0 --rotate none --label-mode span
}
post() {  # arm work-dir extra...
  local arm=$1 wd=$2; shift 2; mkdir -p $V/$arm/$sid
  bash run_pipeline.sh $(common $wd) --stage postprocess "$@" --json-path $V/$arm/$sid/output.json \
    --stage-trace-path $V/$arm/$sid/stage_trace.npz > $V/logs/$sid-$arm.log 2>&1; echo "$sid $arm $?"
}
FIX="--disable-other-classes --postprocess-arg --merge-synonyms --postprocess-arg --export-low-threshold --postprocess-arg 0.2"
mkdir -p $V/logs
for sid in 618310ed87 6855e1ac32 69922a42d8 80ffca8a48 8e6ff28354 4e0b8cbd33 66ba53719a 8e22c48c20 909a9ea5fc 928c9da20c; do
  NW=$V/work/$sid; start=$(date +%s)
  $PY tools/open_vocab_to_saga.py --pred $R/S/$sid --out $NW 2>/dev/null
  cp $T/spp-t1h/work/$sid/labels/label_features.pt $NW/labels/
  wait_gpu 9000; bash run_pipeline.sh $(common $NW) --stage scale > $V/logs/$sid-scale.log 2>&1 || { echo "$sid scale failed"; continue; }
  wait_gpu 9000; bash run_pipeline.sh $(common $NW) --stage train > $V/logs/$sid-train.log 2>&1 || { echo "$sid train failed"; continue; }
  post b0 $NW --disable-other-classes
  post fix $NW $FIX
  post basefix $T/spp-t1h/work/$sid $FIX
  echo "$sid done secs=$(( $(date +%s)-start ))"
done
for arm in b0 fix basefix; do for sp in dev holdout all; do
  $PY tools/eval_protocol.py --predictions $V/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root \
    --scenes $R/$sp.json --min-mapped 0.85 --bootstrap 200 --skip-strata --output $V/eval_${arm}_$sp.json > $V/logs/eval_${arm}_$sp.log 2>&1; echo "eval $arm $sp $?"
done; done
echo S3DONE
