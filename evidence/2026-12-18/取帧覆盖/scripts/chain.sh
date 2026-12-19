#!/bin/bash
D=/home/hust/3dgs-research/runtime/s10mem; W=/mnt/data/3dgs-research/project/work/scale
while pgrep -f rfetch.py > /dev/null; do sleep 20; done
n=$(ls $W/outputs/scannetpp/mirror/anno/scannet++/data/*/iphone/pose_intrinsic_imu.json | wc -l)
echo "poses $n" > $D/cov/chain.log
$W/env-saga/bin/python $D/scripts/posecheck.py >> $D/cov/chain.log 2>&1
bash $D/scripts/cov.sh
echo CHAINDONE >> $D/cov/chain.log
