#!/bin/bash
# cloud1：两个训练进程并行，都结束后写 TRAINDONE
bash /root/autodl-tmp/v50train-cloud1.sh & sleep 90
bash /root/autodl-tmp/v50train-cloud1.sh &
wait
echo TRAINDONE
