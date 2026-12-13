#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; V=$T/v5; O=$V/objfirst
cd $W/saga-restart; PY=../env-saga/bin/python
for s in 618310ed87 8e6ff28354; do
  $PY tools/make_gt_object_masks.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scene $s --output $O/masks > $O/masks-$s.log 2>&1; tail -n 1 $O/masks-$s.log
done
# smoke: 1000 steps on 618
s=618310ed87; SRC=$W/outputs/benchmark/prepared/scenes/scenes/$s; SP=$SRC/fastRecon/dense/sparse/0
rm -rf /tmp/objsmoke; mkdir -p /tmp/objsmoke
$PY train_scene.py -s $SRC -m /tmp/objsmoke --sparse_path $SP --images_path $SP/images -r 2 --iterations 1000 --densify_until_iter 15000 --save_iterations 1000 --test_iterations 99999 --quiet --object-masks $O/masks/$s.npz > /tmp/objsmoke.log 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v p=$pid -F", " "\$1==p{print \$2}"); [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m; sleep 5; done
wait $pid; echo "smoke rc=$? peakMiB=$peak"
cat /tmp/objsmoke/object_log.jsonl
python3 - <<PY
import numpy as np
ids=np.load("/tmp/objsmoke/point_cloud/iteration_1000/object_id.npy")
n=int(open("/tmp/objsmoke/point_cloud/iteration_1000/scene_point_cloud.ply","rb").read(400).split(b"element vertex ")[1].split(b"\n")[0])
print("ids", len(ids), "ply", n, "object gaussians", int((ids>=0).sum()), "objects", len(np.unique(ids[ids>=0])))
PY
echo SMOKEDONE
