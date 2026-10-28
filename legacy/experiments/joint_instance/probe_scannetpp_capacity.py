"""One forward/backward per complete original scene, excluded from learning steps."""
import argparse
import json
from pathlib import Path
import time
import resource
import torch
from category_priors.joint_instance.data import load_scene
from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.observations import ObservationRoleModel
from category_priors.joint_instance.streaming import StreamedScene

ROOT=Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',required=True,choices=['00777c41d4','00a231a370'])
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    output=ROOT/'learning/capacity'
    output.mkdir(parents=True,exist_ok=True)
    path=output/(args.scene+'.json')
    if path.exists():
        raise FileExistsError(path)
    start=time.monotonic()
    def progress(stage,**kwargs):
        print(json.dumps(dict(stage=stage,scene=args.scene,seconds=time.monotonic()-start,**kwargs)),flush=True)
    progress('cuda_forward_gradient_equivalence')
    import runpy
    check=runpy.run_path('/saga-runtime/joint-instance/tests/category_priors/test_joint_instance_streaming.py')['check_equivalence']
    check('cuda')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    progress('loading_complete_original_input')
    scene=load_scene(ROOT/'inputs-full-image'/(args.scene+'.npz'))
    count=json.loads((ROOT/'targets'/(args.scene+'.json')).read_text())['foreground_objects']
    model=JointInstanceModel(JointInstanceConfig(input_dim=scene.features.shape[1],num_classes=84,
        num_objects=142,num_regions=4,hidden_dim=32,iterations=2,point_chunk_size=8192,
        structure_mode='generic'),ObservationRoleModel()).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    progress('preparing_complete_spatial_indices',points=len(scene.xyz),objects=count,slots=142)
    runner=StreamedScene(model,scene)
    torch.cuda.reset_peak_memory_stats()
    progress('forward')
    result=runner.forward()
    torch.cuda.synchronize()
    forward=time.monotonic()
    progress('backward',allocated=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated())
    # Arbitrary differentiable probe only; not GT targets or a learning result.
    weights=torch.linspace(.1,1.,143,device='cuda')
    loss=(result.ray_mass*weights).mean()+result.class_logits.square().mean()*.01+result.diagnostics['observation_loss']
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    record=dict(scene_id=args.scene,gaussians=len(scene.xyz),objects_retained=count,slots=142,
        full_original_geometry=True,all_point_features=True,all_observation_hypotheses=True,
        forward_seconds=forward-start,total_seconds=time.monotonic()-start,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gradient_norm=float(norm),finite_gradients=True,probe_loss=float(loss.detach()),
        formal_learning_steps=0,probe_updates=1,checkpoint_used_for_learning=False)
    path.write_text(json.dumps(record,indent=2))
    progress('complete',**record)


if __name__=='__main__':
    main()
