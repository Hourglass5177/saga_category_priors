#!/bin/bash
# usage (via tools/with_masks.py): v5stages.sh --masks-path <masks> <arm> <sid> <ply>
# downstream teacher pipeline on a reconstruction variant: scale -> features -> postprocess (fix, cstar)
set -u
masks=$2; arm=$3; sid=$4; ply=$5
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; V=$T/v5
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights; SRCW=$T/spp-t1h/work/$sid
ROOT=$V/root/$arm/$sid; WK=/tmp/v5w/$arm/$sid
mkdir -p $ROOT/output_models/point_cloud/iteration_30000 $WK
[ -e $ROOT/fastRecon ] || ln -s $W/outputs/benchmark/scenes_half/$sid/fastRecon $ROOT/fastRecon
ln -sfn $ply $ROOT/output_models/point_cloud/iteration_30000/scene_point_cloud.ply
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO
cd $W/saga-restart
COMMON=(--base-path $ROOT --python $W/env-saga/bin/python --sh-degree 3 --seed 42 --masks-path $masks --labels-path $SRCW/labels --label-features-path $SRCW/labels/label_features.pt --mask-scales-path $WK/mask_scales --contrastive-feature-point-cloud-path $WK/contrastive_feature_point_cloud.ply --scale-gate-path $WK/scale_gate.pt --progress-path $WK/progress --render-path $WK/render --sam-checkpoint-path $WT/sam_vit_h_4b8939.pth --groundingdino-checkpoint-path $WT/groundingdino_swint_ogc.pth --groundingdino-config-path $WT/GroundingDINO_SwinT_OGC.py --feature-iterations 0 --rotate none --label-mode span)
FIX=(--disable-other-classes --postprocess-arg --merge-synonyms --postprocess-arg --export-low-threshold --postprocess-arg 0.2)
CSTAR=(--postprocess-arg --gvote-take --postprocess-arg host --postprocess-arg --gvote-score --postprocess-arg s3 --postprocess-arg --gvote-rank --postprocess-arg append --postprocess-arg --gvote-candidates --postprocess-arg prior)
LOG=$V/down/$arm/logs; mkdir -p $LOG
start=$(date +%s)
bash run_pipeline.sh "${COMMON[@]}" --stage scale > $LOG/$sid-scale.log 2>&1 || { echo "$arm $sid scale failed"; exit 1; }
bash run_pipeline.sh "${COMMON[@]}" --stage train > $LOG/$sid-train.log 2>&1 || { echo "$arm $sid train failed"; exit 1; }
for a in fix cstar; do
  extra=("${FIX[@]}"); [ $a = cstar ] && extra+=("${CSTAR[@]}")
  mkdir -p $V/down/$arm/$a/$sid
  bash run_pipeline.sh "${COMMON[@]}" --stage postprocess "${extra[@]}" --json-path $V/down/$arm/$a/$sid/output.json --stage-trace-path $V/down/$arm/$a/$sid/stage_trace.npz > $LOG/$sid-$a.log 2>&1 || { echo "$arm $sid $a failed"; exit 1; }
done
echo "$arm $sid done secs=$(( $(date +%s)-start ))"
case "$WK" in /tmp/v5w/*) rm -rf "$WK";; esac
