# 只保留高斯中心坐标，写成精简 ply，供 l40 上评测的坐标映射使用（load_ply_xyz 只读 x/y/z）
import json, sys, numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
scenes = json.load(open(sys.argv[3]))["scenes"]
for s in scenes:
    p = src / s / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    v = PlyData.read(str(p))["vertex"]
    arr = np.empty(len(v["x"]), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for k in "xyz":
        arr[k] = v[k]
    out = dst / s / "output_models/point_cloud/iteration_30000"
    out.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(out / "scene_point_cloud.ply"))
    print(s, len(arr), flush=True)
