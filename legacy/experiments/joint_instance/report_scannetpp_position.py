"""CPU comparison of center motion, fixed-distance labels and surface geometry."""
import json
from pathlib import Path
import numpy as np
import torch
from plyfile import PlyData

from category_priors.joint_instance.scannetpp_targets import prepare_scannetpp_targets
from diagnose_scannetpp_surface import compare

PILOT = Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
ROOT = PILOT/'position-control'
SCENES = ('00777c41d4','00a231a370')
ARMS = ('free','fixed_centers')


def main():
    torch.set_num_threads(4)
    if (ROOT/'comparison.json').exists():
        raise FileExistsError('Comparison already complete')
    summary = {}
    for sid in SCENES:
        results, starts = {}, {}
        for arm in ARMS:
            model = ROOT/arm/'scenes'/sid/'output_models'
            results[arm] = json.loads((model/'control-result.json').read_text())
            starts[arm] = PlyData.read(model/'point_cloud/iteration_1/scene_point_cloud.ply')['vertex'].data
        if not np.array_equal(starts['free'],starts['fixed_centers']):
            raise ValueError('Initial Gaussian state differs')
        if results['free']['camera_sequence'] != results['fixed_centers']['camera_sequence']:
            raise ValueError('Camera sequence differs')
        summary[sid] = dict(identical_initial_gaussians=True, identical_camera_sequence=True,
                           arms={arm:{k:v for k,v in results[arm].items() if k not in ('camera_sequence','argv','photometric')}
                                 for arm in ARMS})
        for arm in ARMS:
            target = ROOT/arm/'targets'/(sid+'.json')
            if not target.exists():
                prepare_scannetpp_targets(ROOT/arm/'scenes'/sid,ROOT/arm/'targets',geometry_path=
                    ROOT/arm/'scenes'/sid/'output_models/point_cloud/iteration_5001/scene_point_cloud.ply')
            target_summary = json.loads(target.read_text())
            with np.load(target.with_suffix('.npz')) as data:
                distances = data['correspondence_distance']
            summary[sid]['arms'][arm].update(center_to_mesh_vertex_median_m=float(np.median(distances)),
                centers_outside_5cm_fraction=float(np.mean(distances>.05)),
                retained_objects=target_summary['foreground_objects'],
                objects_without_members=target_summary['no_reconstructed_member_ids'],
                mean_training_psnr_db=float(np.mean([v['psnr'] for v in results[arm]['photometric']])))
    for arm in ARMS:
        destination = ROOT/arm/'surface-diagnosis'
        if not (destination/'summary.json').exists():
            compare(root=ROOT/arm,out=destination,geometry_iteration=5001,
                    ray_reference=PILOT/'alignment-review/surface-diagnosis')
        surface = json.loads((destination/'summary.json').read_text())['scenes']
        for sid in SCENES:
            summary[sid]['arms'][arm]['surface'] = {k:v for k,v in surface[sid].items() if k not in ('views','sums')}
    result = dict(scenes=summary, scope='training-only geometry diagnostic, not instance-learning improvement',
        protocol=json.loads((ROOT/'protocol.json').read_text()),
        original_targets_unchanged=True, mapping_distance_unchanged_m=.05,
        independent_reference='Reuse original per-frame ray/mesh intersections; no GT is used to optimize reconstruction')
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2))
    lines = ['# ScanNet++ 中心位置对照','',
        '两组初始Gaussian参数和全部5001次渲染相机序列逐项相同，各完成5000次优化。两组都保留10万个点、不增密裁剪；只有位置学习率不同，颜色、不透明度、尺度、旋转继续按原RGB目标优化。这里只分离中心移动的影响，不代表原500万点重建的完整因果分解，也不是实例分割成绩。', '',
        '|场景|位置|照片PSNR(dB)|中心到网格中位(mm)|中心超5cm|贡献峰值深度平均绝对差(cm)|物体表面贡献未标|错贴其他实例/背景|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for sid,v in summary.items():
        for arm,d in v['arms'].items():
            s=d['surface']
            lines.append(f"|{sid}|{'可移动' if arm=='free' else '固定中心'}|{d['mean_training_psnr_db']:.2f}|{1000*d['center_to_mesh_vertex_median_m']:.2f}|{100*d['centers_outside_5cm_fraction']:.2f}%|{100*s['peak_depth_mean_absolute_error']:.2f}|{100*s['object_surface_unlabeled_fraction']:.2f}%|{100*s['object_surface_wrong_label_fraction']:.2f}%|")
    lines += ['', '照片指标来自原CUDA渲染器的全部64张训练RGB；表面与贴标签检查复用原16视角、固定网格像素和逐帧射线，标签仍采用原5厘米范围，没有放宽。峰值深度是椭球几何诊断，不是官方深度或实例分割收益。物体对象名单完整保留，10万个初始化点是否给每个对象留下成员另见comparison.json；不得把这一几何诊断的点数当作解决142／53对象学习容量。', '',
              '固定中心不会固定Gaussian的尺度、旋转或实际贡献峰值；即使中心距离变小，也必须同时看贡献表面和错误标签。共享网格与原标注的历史顶点顺序尚缺独立字节复验，本对照没有消除这项来源限制。', '']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for sid in SCENES:
        fig,axes=plt.subplots(8,3,figsize=(12,19),constrained_layout=True)
        for i in range(8):
            arrays=[]
            for arm in ARMS:
                with np.load(ROOT/arm/'surface-diagnosis'/sid/(str(i)+'-comparison.npz')) as d:
                    arrays.append({k:d[k] for k in ('mesh_depth','peak_depth','mass','grid_shape')})
            valid=np.isfinite(arrays[0]['mesh_depth']) & (arrays[0]['mesh_depth']>.2)
            vmax=float(np.percentile(arrays[0]['mesh_depth'][valid],98))
            for j,(label,z) in enumerate([('Mesh reference',arrays[0]['mesh_depth']),('Movable centers',arrays[0]['peak_depth']),('Fixed centers',arrays[1]['peak_depth'])]):
                z=z.copy(); ok=valid.copy()
                if j:ok &= arrays[j-1]['mass']>0
                z[~ok]=np.nan
                axes[i,j].imshow(z.reshape(tuple(arrays[0]['grid_shape'])),vmin=0,vmax=vmax,cmap='viridis')
                axes[i,j].set_title(f'View {i}: {label}');axes[i,j].axis('off')
        fig.suptitle(sid+' / camera-depth meters / same per-row color range / blank=unavailable')
        path=ROOT/(sid+'-depth-comparison.png');fig.savefig(path,dpi=130);plt.close(fig)
        lines += [f'![固定视角深度对照]({path.name})','']
    (ROOT/'结果.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(stage='position_comparison_complete',report=str(ROOT/'结果.md'))),flush=True)


if __name__ == '__main__':
    main()
