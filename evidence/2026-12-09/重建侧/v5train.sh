#!/bin/bash
# usage: v5train.sh <arm> <sid> <train_scene args...>   -> $V/recon/<arm>/<sid>, skip if done
set -u
W=/mnt/data/3dgs-research/project/work/scale; V=$W/outputs/teacher/v5
arm=$1; sid=$2; shift 2
if [ "$sid" = 8e6ff28354 ]; then SRC=$W/outputs/scannetpp/prepared_small/scenes/$sid; else SRC=$W/outputs/benchmark/prepared/scenes/scenes/$sid; fi
SP=$SRC/fastRecon/dense/sparse/0; OUT=$V/recon/$arm/$sid
if [ -f $OUT/point_cloud/iteration_30000/scene_point_cloud.ply ]; then echo "$arm $sid exists"; exit 0; fi
mkdir -p $OUT; cd $W/saga-restart
start=$(date +%s)
../env-saga/bin/python train_scene.py -s $SRC -m $OUT --sparse_path $SP --images_path $SP/images --iterations 30000 --densify_until_iter 15000 --save_iterations 30000 --test_iterations 99999 --quiet "$@" > $OUT/train.log 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v p=$pid -F", " "\$1==p{print \$2}"); [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m; sleep 10; done
wait $pid; rc=$?
n=$(head -c 400 $OUT/point_cloud/iteration_30000/scene_point_cloud.ply 2>/dev/null | grep -a "element vertex" | cut -d" " -f3)
echo "{\"arm\": \"$arm\", \"scene\": \"$sid\", \"rc\": $rc, \"secs\": $(( $(date +%s)-start )), \"peak_mib\": $peak, \"gaussians\": ${n:-0}}" | tee $OUT/train_stats.json
