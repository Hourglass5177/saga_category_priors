import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, map_gaussians_to_gt
O = Path("/mnt/data/3dgs-research/project/work/scale/outputs")
root = O / "teacher/spp-v50/saga_root"
scenes = json.load(open(sys.argv[1]))
scenes = scenes["scenes"] if isinstance(scenes, dict) else scenes
out = {}
for s in scenes:
    coords, _ = load_ground_truth_npz(O / "benchmark/gt_saga20_val50" / f"{s}.npz", s)
    xyz = load_ply_xyz(root / s / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    _, d = map_gaussians_to_gt(coords, xyz, np.zeros(len(xyz), dtype=np.int64), 0.05)
    out[s] = round(d["mapped_fraction"], 4)
    print(s, out[s], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
