"""CPU reconstruction/RGB alignment and complete-object evidence diagnostics.

Images are reconstruction renders, never GT-derived observations. Annotation
membership is used only to count visible/unseen training objects separately.
Colors use the stored input's per-Gaussian clipped SH0 RGB: these panels test
coarse alignment, not exact CUDA reconstruction quality or segmentation.
"""
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from category_priors.joint_instance.data import read_cameras, read_gaussians
from category_priors.joint_instance.full_image import fingerprint
from category_priors.joint_instance.native_rendering import (
    camera_at_reconstruction_resolution, rasterize_native_gaussians,
    read_reconstruction_camera_settings,
)
from category_priors.scannetpp_saga import official_training_scene

ROOT = Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
OUT = ROOT / 'alignment-review'


def status(stage, **extra):
    record = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **extra)
    (OUT / 'status.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if (OUT / 'summary.json').exists():
        raise FileExistsError('Completed review exists; inspect instead of overwriting')
    summaries = {}
    for sid in ('00777c41d4', '00a231a370'):
        status('reviewing_scene', scene_id=sid)
        selection = json.loads((ROOT / 'evidence' / sid / 'selected-views.json').read_text())
        root = Path(selection['scene_root'])
        prep = json.loads((root / 'scene_preparation_manifest.json').read_text())
        official_training_scene(Path(prep['official_train_list']).parent.parent, sid)
        cache = ROOT / 'full-image' / sid
        meta = json.loads((cache / 'cache.json').read_text())
        targets = json.loads((ROOT / 'targets' / (sid + '.json')).read_text())
        xyz, covariance, opacity, features = read_gaussians(targets['source_geometry'])
        if fingerprint(xyz.numpy()) != meta['xyz_sha256']:
            raise ValueError('Geometry/cache order mismatch')
        visible = np.zeros(len(xyz), bool)
        for v in range(len(meta['views'])):
            visible[np.load(cache / str(v) / 'indices.npy')] = True
        with np.load(ROOT / 'targets' / (sid + '.npz')) as data:
            offsets = data['allowed_instance_offsets']
            members = data['allowed_instance_ids']
            distance = data['correspondence_distance']
        # CSR expansion counts all possible memberships; ambiguous points are
        # not silently assigned to the first object. No object is filtered out.
        visible_members = np.repeat(visible, np.diff(offsets))
        counts = np.bincount(members, minlength=len(targets['objects']) + 1)
        seen = np.bincount(members[visible_members], minlength=len(counts))
        rows = []
        for obj in targets['objects']:
            i = obj['instance_id']
            rows.append(dict(instance_id=i, annotation_id=obj['annotation_id'],
                raw_label=obj['raw_label'], class_id=obj['class_id'],
                possible_gaussians=int(counts[i]), visible_gaussians=int(seen[i]),
                visible_fraction=float(seen[i] / counts[i]) if counts[i] else None,
                no_selected_view_evidence=bool(seen[i] == 0)))
        with (OUT / (sid + '-instances.csv')).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        del offsets, members, visible_members
        settings = read_reconstruction_camera_settings(root / 'output_models')
        if settings.get('sh_degree') != 0:
            raise ValueError('RGB review currently requires the pilot SH0 reconstruction')
        cameras = dict(read_cameras(root / 'fastRecon/dense/sparse/0'))
        views = []
        for v, name in enumerate(selection['views']):
            camera = camera_at_reconstruction_resolution(cameras[name], settings)
            color = torch.zeros(camera.height * camera.width, 3)

            def accumulate(ri, ids, weight):
                color.index_add_(0, ri, weight[:, None] * features[ids, :3])

            rays = rasterize_native_gaussians(xyz, covariance, opacity, [camera],
                principal_point_shift=settings['allow_principle_point_shift'],
                contribution_sink=accumulate)
            if settings.get('white_background', False):
                color.add_(rays.residual[:, None])
            rendered = color.reshape(camera.height, camera.width, 3).numpy().clip(0, 1)
            source = ROOT / 'evidence' / sid / 'images' / name
            with Image.open(source) as image:
                real = np.asarray(image.convert('RGB').resize((camera.width, camera.height),
                    Image.Resampling.BILINEAR), dtype=np.float32) / 255
            error = np.abs(rendered - real)
            mse = float(np.mean((rendered - real) ** 2))
            panels = [real, rendered, np.clip(error * 4, 0, 1)]
            width = min(camera.width, 480)
            height = round(camera.height * width / camera.width)
            canvas = Image.new('RGB', (width * 3, height + 30), 'white')
            draw = ImageDraw.Draw(canvas)
            for col, (pixels, label) in enumerate(zip(panels,
                    ['Real RGB', 'Clipped SH0 RGB projection', 'Absolute RGB difference x4'])):
                canvas.paste(Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).resize(
                    (width, height), Image.Resampling.BILINEAR), (col * width, 30))
                draw.text((col * width + 5, 7), label, fill='black')
            filename = sid + '-' + str(v) + '.jpg'
            canvas.save(OUT / filename, quality=92)
            views.append(dict(view=name, figure=filename, mae=float(error.mean()),
                psnr=float(-10 * np.log10(max(mse, 1e-12))),
                mean_transmittance=float(rays.residual.mean())))
            status('rendered_view', scene_id=sid, view=v)
        summaries[sid] = dict(gaussians=len(xyz), objects=len(rows),
            gaussian_coverage=float(visible.mean()),
            no_selected_view_evidence_ids=[r['instance_id'] for r in rows if r['no_selected_view_evidence']],
            nearest_mesh_distance_quantiles=dict(zip(['p50', 'p90', 'p99'],
                map(float, np.quantile(distance, [.5, .9, .99])))), views=views)
        del xyz, covariance, opacity, features, visible, distance
    (OUT / 'summary.json').write_text(json.dumps(dict(
        scope='training_scene_input_review_not_segmentation_evaluation', scenes=summaries,
        color_method='Native Talpha compositing of per-Gaussian clipped SH0 input RGB; coarse alignment only, not exact CUDA photometric quality',
        image_evidence_from_gt=False, learning_started=False,
        alignment_accepted=False, next='Inspect RGB/render panels; full-capacity GPU test remains queued after A/B'), indent=2))
    status('ready_for_visual_review', learning_started=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if OUT.exists():
            status('failed', error=repr(error))
        raise
