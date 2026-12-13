# 一次性诊断：物体优先模型里，用物体编号（而非 2cm 支撑集）算三种 IoU
import sys, json, numpy as np, torch
from argparse import ArgumentParser
sys.path.insert(0, ".")
from arguments import ModelParams, PipelineParams
from gaussian_renderer import render, render_with_max_contributor
from postprocess import _load_cameras
from scene.gaussian_model import GaussianModel
W="/mnt/data/3dgs-research/project/work/scale"; V=W+"/outputs/teacher/v5"; T=W+"/outputs/teacher"
out={}
for sid in ["618310ed87","8e6ff28354"]:
    base=f"{T}/spp-t1h/saga_root/{sid}"; mdir=f"{V}/recon/objfirst/{sid}/point_cloud/iteration_30000"
    p=ArgumentParser(); ModelParams(p); PipelineParams(p)
    a=p.parse_args(["--sh_degree","3","--images_path",base+"/fastRecon/dense/sparse/0/images","--sparse_path",base+"/fastRecon/dense/sparse/0","--point_cloud_path",mdir+"/scene_point_cloud.ply"])
    g=GaussianModel(3); g.load_ply(mdir+"/scene_point_cloud.ply")
    oid=torch.from_numpy(np.load(mdir+"/object_id.npy")).long().cuda()
    d=np.load(f"{V}/objfirst/masks/{sid}.npz"); objs=json.loads(str(d["objects"]))
    K=len(objs); res={k:{"own":[],"soft":[],"frac_obj":[]} for k in range(K)}
    bg=torch.zeros(3,device="cuda")
    for cam in _load_cameras(a):
        if cam.image_name not in d.files: continue
        gm=torch.from_numpy(d[cam.image_name].astype(np.int64)).cuda()
        with torch.no_grad():
            r=render_with_max_contributor(cam,g,a,bg); c=r["max_contributor"].long()
            valid=(c>=0)&(c<len(oid))&(r["max_contribute"]>0)
            own=torch.full_like(c,-1); own[valid]=oid[c[valid]]
            ks=[int(k) for k in torch.unique(gm[gm>=0]) if int((gm==k).sum())>=20]
            for i in range(0,len(ks),3):
                ch=ks[i:i+3]; col=torch.zeros((len(oid),3),device="cuda")
                for j,k in enumerate(ch): col[:,j]=(oid==k).float()
                soft=render(cam,g,a,bg,override_color=col)["render"]
                for j,k in enumerate(ch):
                    t=gm==k; s=soft[j]>0.5; o=own==k
                    res[k]["soft"].append(float((s&t).sum()/(s|t).sum().clamp_min(1)))
                    res[k]["own"].append(float((o&t).sum()/(o|t).sum().clamp_min(1)))
                    res[k]["frac_obj"].append(float(soft[j][t].mean()))
    rows=[{"class":objs[k]["class"],**{m:round(float(np.median(v[m])),3) for m in v}} for k,v in res.items() if v["own"]]
    out[sid]=rows
    print(sid, "n",len(rows), {m:round(float(np.median([r[m] for r in rows])),3) for m in ["own","soft","frac_obj"]}, flush=True)
    del g; torch.cuda.empty_cache()
allr=[r for v in out.values() for r in v]
print("ALL", len(allr), {m:round(float(np.median([r[m] for r in allr])),3) for m in ["own","soft","frac_obj"]})
json.dump(out,open(f"{V}/objfirst/diag.json","w"),indent=1)
