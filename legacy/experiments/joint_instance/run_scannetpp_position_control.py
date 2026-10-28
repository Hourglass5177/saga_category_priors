"""Isolate center motion with the original RGB reconstruction implementation.

Both arms retain the same 100k initialization points and optimize appearance,
opacity, scale and rotation. Densification/pruning are disabled in BOTH arms;
only the XYZ learning rate differs. This is a geometry diagnostic, not a new
instance model, and never reads instance labels during optimization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', choices=['00777c41d4', '00a231a370'], required=True)
    parser.add_argument('--arm', choices=['free', 'fixed_centers'], required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(8*1024**3 / torch.cuda.get_device_properties(0).total_memory)
    source = Path('/root/autodl-tmp/saga/workspace/saga')
    sys.path.insert(0, str(source))
    import train_scene as original
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from utils.general_utils import safe_state
    from plyfile import PlyData

    scene_root = args.root/args.arm/'scenes'/args.scene
    output = scene_root/'output_models'
    if output.exists():
        raise FileExistsError('Preserve prior attempt: '+str(output))
    preparation = json.loads((scene_root/'scene_preparation_manifest.json').read_text())
    if args.scene not in Path(preparation['official_train_list']).read_text().split():
        raise ValueError('Not an official training scene')
    sparse = scene_root/'fastRecon/dense/sparse/0'
    config = argparse.ArgumentParser()
    lp, op, pp = ModelParams(config), OptimizationParams(config), PipelineParams(config)
    argv = ['--source_path', str(scene_root), '--model_path', str(output),
            '--images_path', str(sparse/'images'), '--sparse_path', str(sparse),
            '--point_cloud_path', str(sparse/'points3D.ply'), '--sh_degree', '0',
            '--resolution', '1', '--allow_principle_point_shift',
            '--iterations', '5001', '--densify_until_iter', '0']
    if args.arm == 'fixed_centers':
        argv += ['--position_lr_init', '0', '--position_lr_final', '0']
    options = config.parse_args(argv)
    safe_state(False)  # Original Python/NumPy/Torch seed 0, same camera order.
    render = original.render
    cameras, camera_sequence, holder = {}, [], {}

    def traced_render(camera, model, *render_args, **render_kwargs):
        camera_sequence.append(camera.image_name)
        cameras[camera.image_name] = camera
        holder['model'] = model
        return render(camera, model, *render_args, **render_kwargs)

    original.render = traced_render
    # No GUI listener is initialized: try_connect remains a no-op.
    started = time.time()
    # Original loop saves before each optimizer update and omits the last
    # optimizer step: iteration 1/1001/5001 means 0/1000/5000 updates.
    original.training(lp.extract(options), op.extract(options), pp.extract(options),
                      [], [1, 1001, 5001], [1001, 5001], None, -1)
    torch.cuda.synchronize()
    training_seconds = time.time()-started
    if len(camera_sequence) != 5001 or len(cameras) != 64:
        raise RuntimeError('Unexpected training camera sequence')
    model = holder['model']
    tensors = [model._xyz, model._features_dc, model._scaling, model._rotation, model._opacity]
    if any(not bool(torch.isfinite(x).all()) for x in tensors):
        raise RuntimeError('Nonfinite reconstruction parameters')
    if any(x.grad is not None and not bool(torch.isfinite(x.grad).all()) for x in tensors):
        raise RuntimeError('Nonfinite final gradients')
    initial = PlyData.read(output/'point_cloud/iteration_1/scene_point_cloud.ply')['vertex']
    initial_xyz = np.column_stack([initial[k] for k in ('x', 'y', 'z')])
    final_xyz = model.get_xyz.detach().cpu().numpy()
    if initial_xyz.shape != final_xyz.shape or len(final_xyz) != 100000:
        raise RuntimeError('Diagnostic changed point capacity')
    fixed = np.array_equal(initial_xyz, final_xyz)
    if args.arm == 'fixed_centers' and not fixed:
        raise RuntimeError('Frozen centers moved')
    photometric = []
    with torch.no_grad():
        for name, camera in sorted(cameras.items()):
            predicted = render(camera, model, pp.extract(options), torch.zeros(3, device='cuda'))['render'].clamp(0, 1)
            target = camera.original_image.to('cuda').clamp(0, 1)
            mse = float((predicted-target).square().mean())
            photometric.append(dict(view=name, mse=mse, psnr=-10*np.log10(max(mse, 1e-30)),
                                    l1=float((predicted-target).abs().mean())))
    result = dict(scene_id=args.scene, arm=args.arm, optimizer_updates=5000, points=len(final_xyz),
                  camera_sequence=camera_sequence,
                  camera_sequence_sha256=hashlib.sha256('\n'.join(camera_sequence).encode()).hexdigest(),
                  original_source=str(source/'train_scene.py'), argv=argv,
                  center_fixed_exactly=fixed, center_motion_median=float(np.median(np.linalg.norm(final_xyz-initial_xyz, axis=1))),
                  training_seconds=training_seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), photometric=photometric,
                  finite_parameters_and_final_gradients=True, instance_labels_used=False,
                  limitation='Fixed topology in both arms: isolates center motion but not the old densification/pruning effect.')
    (output/'control-result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:result[k] for k in ('scene_id','arm','optimizer_updates','points','center_motion_median','training_seconds','peak_allocated_bytes')}), flush=True)


if __name__ == '__main__':
    main()
