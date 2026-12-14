cd /mnt/data/3dgs-research/project/work/scale/saga-restart
for s in 4e0b8cbd33 66ba53719a 6855e1ac32 69922a42d8 80ffca8a48 8e22c48c20 909a9ea5fc 928c9da20c; do
  ../env-saga/bin/python tools/make_gt_object_masks.py --gt /mnt/data/3dgs-research/project/work/scale/outputs/benchmark/gt_saga20 --saga-root /mnt/data/3dgs-research/project/work/scale/outputs/teacher/spp-t1h/saga_root --scene $s --output /mnt/data/3dgs-research/project/work/scale/outputs/teacher/v5/recall2d/masks > /mnt/data/3dgs-research/project/work/scale/outputs/teacher/v5/recall2d/masks-$s.log 2>&1; echo "$s $?"
done
echo GENDONE
