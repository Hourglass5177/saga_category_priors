#!/bin/bash
L=/mnt/data/3dgs-research/project/work/scale/outputs/benchmark/logs_val50sp; S=/home/hust/3dgs-research/runtime/s11spread
until grep -q BUILDDONE $L/build.out; do pgrep -f sp_build.sh > /dev/null || { echo "build 没了" >> $S/prior.out; exit 1; }; sleep 60; done
bash $S/scripts/sp_prior.sh >> $S/prior.out 2>&1
