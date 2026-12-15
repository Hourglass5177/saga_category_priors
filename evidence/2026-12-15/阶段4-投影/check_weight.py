# alpha*T weights read off the rasterizer backward must sum (over Gaussians) to the rendered alpha
import sys
from argparse import ArgumentParser
import torch
sys.path.insert(0, ".")
from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from postprocess import _load_cameras
from scene.gaussian_model import GaussianModel
base = sys.argv[1]
p = ArgumentParser(); ModelParams(p), PipelineParams(p)
a = p.parse_args(["--sh_degree", "3", "--images_path", base + "/fastRecon/dense/sparse/0/images",
                  "--sparse_path", base + "/fastRecon/dense/sparse/0",
                  "--point_cloud_path", base + "/output_models/point_cloud/iteration_30000/scene_point_cloud.ply"])
gs = GaussianModel(3); gs.load_ply(a.point_cloud_path)
bg = torch.zeros(3, device="cuda")
for cam in _load_cameras(a)[:3]:
    ones = torch.ones(len(gs.get_xyz), 3, device="cuda", requires_grad=True)
    img = render(cam, gs, a, bg, override_color=ones)["render"]
    g = torch.zeros_like(img); g[0] = 1
    w = torch.autograd.grad(img, ones, grad_outputs=g)[0][:, 0]
    half = torch.zeros_like(img); half[0, : img.shape[1] // 2] = 1
    print(cam.image_name, img.shape, "alpha sum", float(img[0].sum()), "weight sum", float(w.sum()),
          "rel err", float((w.sum() - img[0].sum()).abs() / img[0].sum()), "n>0.01", int((w > 0.01).sum()))
