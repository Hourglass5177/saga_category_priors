import json, sys, numpy as np
sys.path.insert(0, "/mnt/data/3dgs-research/project/work/scale/saga-restart")
from tools.scannetpp_scene_prep import qvec2rotmat
W = "/mnt/data/3dgs-research/project/work/scale/outputs"
scenes = json.load(open(W + "/v50xfer/val50.json"))["scenes"]
worst = 0
for s in scenes:
    P = json.load(open(f"{W}/scannetpp/mirror/anno/scannet++/data/{s}/iphone/pose_intrinsic_imu.json"))
    lines = [l.split() for l in open(f"{W}/benchmark/prepared_val50/scenes/{s}/fastRecon/dense/sparse/0/images.txt") if l[0].isdigit()]
    lines = [l for l in lines if len(l) == 10]
    err = 0
    for l in lines:
        R = qvec2rotmat([float(x) for x in l[1:5]]); t = np.array([float(x) for x in l[5:8]])
        w2c = np.linalg.inv(np.asarray(P[l[9][:-4]]["aligned_pose"]))
        err = max(err, np.abs(w2c[:3, :3] - R).max(), np.abs(w2c[:3, 3] - t).max())
    worst = max(worst, err)
    print(s, len(lines), f"{err:.2e}")
print("WORST", worst)
