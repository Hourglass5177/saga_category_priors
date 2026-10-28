"""Supervised offline resource probes; never write formal predictions or read GT."""
import argparse
import gc
import numpy as np
from PIL import Image

from .common import OUTPUT, SCENES, read, write, runtime_path, view_folder, load_regions
from .memory import profile_memory


def cases():
    sources = read(OUTPUT/'sources.json')['sources']
    for sid in SCENES:
        for source in sources:
            if source['scene_id'] != sid:
                continue
            for view in source['views']:
                data, masks = load_regions(view_folder(OUTPUT, 'bootstrap', source['uid'], view))
                if len(masks) and data.get('anchor_xy'):
                    yield source, view, data, masks
                    break
            else:
                continue
            break


def run(kind):
    import torch
    from .models import Sam3Adapter
    from .legacy import LegacyRuntime
    manifest = read(OUTPUT/'manifest.json')
    rows = []
    if kind == 'sam3':
        model = Sam3Adapter()
    elif kind == 'legacy':
        model = LegacyRuntime(OUTPUT, manifest, 'observe_a')
    for source, view, data, masks in cases():
        rgb = np.asarray(Image.open(runtime_path(data['image_path'])).convert('RGB'))
        category = data['regions'][0].get('semantics', {}).get('top1') or 'object'
        if kind == 'sam3':
            model.set_image(rgb)
            proposals = model.segment_text(category)
            refined = model.refine([data['anchor_xy']], [1])
            result = dict(text_masks=len(proposals), point_masks=len(refined))
        elif kind == 'legacy':
            model.image(view, data['image_path'])
            boxes = model.boxes(rgb, category)
            refined, scores = model.predict(points=[data['anchor_xy']], labels=[1])
            result = dict(text_boxes=len(boxes), point_masks=len(refined))
        else:
            from .lift import load_assets
            from category_priors.object_verification.frozen_scene import NativeMeasurementRenderer
            assets = load_assets(manifest, source['scene_id'])
            renderer = NativeMeasurementRenderer(assets)
            camera = next(c for c in assets.cameras if c.uid == view)
            selected = masks[:3]
            measured = renderer.alpha(camera, selected, np.any(selected, axis=0))
            result = dict(gaussians=len(assets.xyz_scene), mask_count=len(selected),
                          contribution_shape=list(measured.inside_mass.shape))
            del measured, renderer, assets
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(dict(scene_id=source['scene_id'], camera_uid=view, category=category, **result))
        print(rows[-1], flush=True)
    if kind == 'sam3':
        model.close()
    write(OUTPUT/'memory'/f'offline-{kind}-probe.json', dict(complete=True, rows=rows,
        scope='API and memory probe only; no formal predictions or GT evaluation.'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['sam3', 'legacy', 'native'], required=True)
    kind = parser.parse_args().kind
    with profile_memory('offline-' + kind):
        run(kind)


if __name__ == '__main__':
    main()
