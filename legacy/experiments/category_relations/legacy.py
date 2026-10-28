"""Old SAM1/DINO bridge, run one stage at a time by the existing supervisor.

All prompts use full original RGB coordinates. Importing this file is CPU-only;
there are no GT, model acquisition, scene modification, or GPU launch helpers.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .common import (OUTPUT, load_regions, read, runtime_path,
                     save_regions, view_folder, write)


def raise_if_system_error(error):
    """Do not turn exhausted GPU memory or broken runtime state into a case miss."""
    message = str(error).lower()
    if isinstance(error, (MemoryError, OSError, ImportError)) or any(word in message for word in
            ('out of memory', 'cuda error', 'cuda out of', 'cudnn', 'cublas', 'device-side assert',
             'illegal memory access', 'no kernel image', 'driver version', 'disk quota', 'no space left')):
        raise error


def source_inputs(source, camera_uid):
    value = source['view_inputs'][camera_uid]
    if 'image_path' not in value:
        raise ValueError('Missing original RGB path for ' + camera_uid)
    return value


def camera_ordered(records):
    """Keep SAM's expensive original-image encoding across adjacent objects."""
    tasks = []
    for row in records:
        if len(row['views']) > 4:
            raise ValueError('Source/object exceeds the four frozen observation views: ' + row['uid'])
        for view in row['views']:
            camera = view if isinstance(view, str) else view['camera_uid']
            tasks.append((camera, row['uid'], dict(row, views=[view])))
    return [row for _, _, row in sorted(tasks, key=lambda item: item[:2])]


class LegacyRuntime:
    """Load only models used by this stage; reuse the original classifier code."""
    def __init__(self, output, manifest, stage):
        import torch
        from category_priors.object_scope.native_models import load_sam

        self.np, self.torch = np, torch
        self.out = Path(output) / 'model-cache' / 'legacy'
        self.out.mkdir(parents=True, exist_ok=True)
        self.plan = manifest
        self.stats = dict(semantic_count=0, semantic_seconds=0.)
        self.data_cache = OrderedDict()
        self.image_paths = {}
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.predictor = load_sam(read(manifest['sam_spec']), device='cuda').predictor
        self.current_image = None
        self.dino = None
        if stage == 'bootstrap':
            from category_priors.object_scope.alpha_clip_model import load_local_alpha_clip
            self.alpha = load_local_alpha_clip(read(manifest['alpha_spec']), device='cuda')
            with torch.inference_mode():
                tokens = self.alpha.tokenize(['a photo of a ' + name + '.' for name in manifest['classes32']]).to('cuda')
                self.text_features = self.alpha.model.encode_text(tokens).float().cpu().numpy()
        if stage == 'observe_a':
            import sys
            # Missing legacy-only dependencies live separately; keep the frozen
            # DEV2 torch/numpy packages ahead of them and leave shared envs alone.
            extra = runtime_path('/saga-runtime/category-relations/extra-dev2')
            if extra.is_dir() and str(extra) not in sys.path:
                sys.path.append(str(extra))
            dino_root = runtime_path('/saga-runtime/category-relations/groundingdino')
            if not dino_root.is_dir():
                dino_root = runtime_path('/root/autodl-tmp/saga/workspace/instance-recheck-e56b220/third_party/GroundingDINO')
            if dino_root.is_dir():
                sys.path.insert(0, str(dino_root))
            from groundingdino.util.inference import Model
            pairs = set()
            weights = '/root/autodl-tmp/saga/workspace/saga/weights/'
            for binding in manifest['bindings'].values():
                spec = read(binding['spec']['path'])
                pairs.add((str(runtime_path(spec.get('groundingdino_config_path', weights + 'GroundingDINO_SwinT_OGC.py'))),
                           str(runtime_path(spec.get('groundingdino_checkpoint_path', weights + 'groundingdino_swint_ogc.pth')))))
            if len(pairs) != 1:
                raise ValueError('The old paired bridge requires one shared original GroundingDINO')
            config, checkpoint = pairs.pop()
            if not Path(config).is_file() or not Path(checkpoint).is_file():
                raise FileNotFoundError('Original GroundingDINO config/checkpoint is missing')
            self.dino = Model(model_config_path=config, model_checkpoint_path=checkpoint, device='cuda')

    def data(self, camera_uid):
        if camera_uid not in self.data_cache:
            with Image.open(runtime_path(self.image_paths[camera_uid])) as image:
                self.data_cache[camera_uid] = dict(rgb=np.asarray(image.convert('RGB')))
        self.data_cache.move_to_end(camera_uid)
        while len(self.data_cache) > 2:
            self.data_cache.popitem(last=False)
        return self.data_cache[camera_uid]

    def image(self, camera_uid, image_path):
        if camera_uid in self.image_paths and self.image_paths[camera_uid] != image_path:
            raise ValueError('A frozen camera was given two RGB paths')
        self.image_paths[camera_uid] = image_path
        rgb = self.data(camera_uid)['rgb']
        if self.current_image != camera_uid:
            self.predictor.set_image(rgb)
            self.current_image = camera_uid
        return rgb

    def classify(self, camera_uid, mask):
        from run_effective_repair import Runtime
        return Runtime.classify(self, camera_uid, mask)

    def predict(self, *, points=None, labels=None, box=None):
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=None if points is None else np.asarray(points, np.float32).reshape(-1, 2),
                point_labels=None if labels is None else np.asarray(labels, np.int32),
                box=None if box is None else np.asarray(box, np.float32), multimask_output=True)
        return np.asarray(masks, bool), np.asarray(scores, float).reshape(-1)

    def boxes(self, rgb, query):
        from torchvision.ops import nms
        with self.torch.inference_mode():
            detections = self.dino.predict_with_classes(image=np.ascontiguousarray(rgb[:, :, ::-1]),
                classes=[query], box_threshold=.35, text_threshold=.35)
        boxes, confidence = np.asarray(detections.xyxy), np.asarray(detections.confidence)
        if not len(boxes):
            return []
        keep = nms(self.torch.from_numpy(boxes.copy()).float(),
                   self.torch.from_numpy(confidence.copy()).float(), .8).cpu().numpy().tolist()
        height, width = rgb.shape[:2]
        result = []
        for index in keep:
            if detections.class_id[index] is None:
                continue
            box = np.asarray(boxes[index], float).copy()
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            if np.isfinite(box).all() and box[0] < box[2] and box[1] < box[3]:
                result.append((box.tolist(), float(confidence[index])))
        return result


def _point(value, shape):
    if value is None:
        return None
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all() or not (0 <= point[0] < shape[1] and 0 <= point[1] < shape[0]):
        raise ValueError('Prompt is outside the original RGB image')
    return point.tolist()


def bootstrap(runtime, output, sources):
    rows = []
    for source in camera_ordered(sources):
        for camera_uid in source['views']:
            folder = view_folder(output, 'bootstrap', source['uid'], camera_uid)
            if (folder / 'regions.json').is_file():
                rows.append(read(folder / 'regions.json'))
                continue
            inputs = source_inputs(source, camera_uid)
            rgb = runtime.image(camera_uid, inputs['image_path'])
            metadata = dict(source_uid=source['uid'], camera_uid=camera_uid,
                image_path=inputs['image_path'], anchor_xy=None, status='no_anchor', calls=0,
                sam_calls=0, alpha_calls=0, coordinate_frame='full_original_RGB')
            proposals = []
            try:
                anchor = _point(inputs.get('anchor_xy'), rgb.shape[:2])
                metadata['anchor_xy'] = anchor
                if anchor is not None:
                    metadata.update(calls=1, sam_calls=1)
                    masks, scores = runtime.predict(points=[anchor], labels=[1])
                    for index, (mask, score) in enumerate(zip(masks, scores)):
                        if not mask.any():
                            continue
                        semantics = runtime.classify(camera_uid, mask)
                        metadata['alpha_calls'] += 1
                        proposals.append(dict(mask=mask, score=float(score), source='sam1_bootstrap_point',
                            query='shared_source_anchor', alternative=index, semantics=semantics))
                    metadata['status'] = 'complete' if proposals else 'no_masks'
            except Exception as error:
                raise_if_system_error(error)
                metadata.update(status='failed', error=f'{type(error).__name__}: {error}')
            rows.append(save_regions(folder, proposals, rgb.shape[:2], metadata=metadata))
            print('BOOTSTRAP', source['uid'], camera_uid, metadata['status'], flush=True)
    return rows


def observe_a(runtime, output, objects, source_by_uid):
    rows = []
    for obj in camera_ordered(objects):
        if len(obj['views']) > 4:
            raise ValueError('Physical object has more than four frozen cameras: ' + obj['uid'])
        for view in obj['views']:
            camera_uid, source_uid = view['camera_uid'], view['source_uid']
            folder = view_folder(output, 'observations/A', obj['uid'], camera_uid)
            if (folder / 'regions.json').is_file():
                rows.append(read(folder / 'regions.json'))
                continue
            inputs = source_inputs(source_by_uid[source_uid], camera_uid)
            rgb = runtime.image(camera_uid, inputs['image_path'])
            anchor = _point(inputs.get('anchor_xy'), rgb.shape[:2])
            query = str(obj.get('class') or 'unknown').strip()
            unknown = query.lower() in ('unknown', 'none', 'null', '')
            if unknown:
                query = 'object'
            metadata = dict(object_uid=obj['uid'], source_uid=source_uid, camera_uid=camera_uid,
                image_path=inputs['image_path'], anchor_xy=anchor, status='complete', calls=0,
                dino_queries=0, sam_box_calls=0, sam_point_calls=0,
                class_query=query, class_unknown=unknown, coordinate_frame='full_original_RGB',
                box_threshold=.35, text_threshold=.35, nms_threshold=.8)
            proposals = []
            try:
                metadata['dino_queries'] = 1
                detections = runtime.boxes(rgb, query)
                for box, detector_score in detections:
                    metadata['sam_box_calls'] += 1
                    masks, scores = runtime.predict(box=box)
                    if len(scores):
                        chosen = int(np.argmax(scores))
                        proposals.append(dict(mask=masks[chosen], score=float(scores[chosen]),
                            query=query, source='dino_class_sam1_box', detector_score=detector_score,
                            detector_box_xyxy=box, selected_alternative=chosen))
                common = read(view_folder(output, 'common', source_uid, camera_uid) / 'judgement.json')
                prompts = common.get('generic_prompts', [])
                if not isinstance(prompts, list):
                    prompts = []
                rejected = []
                for index, prompt in enumerate(prompts[:5]):
                    try:
                        point = _point(prompt.get('point_xy'), rgb.shape[:2])
                        label = prompt.get('label')
                        if point is None or type(label) is not int or label not in (0, 1):
                            raise ValueError('Generic prompt needs point_xy and binary integer label')
                        if anchor is None and label == 0:
                            raise ValueError('Negative generic prompt has no positive source anchor')
                        points, labels = ([anchor, point], [1, label]) if anchor is not None else ([point], [label])
                        metadata['sam_point_calls'] += 1
                        masks, scores = runtime.predict(points=points, labels=labels)
                        for alternative, (mask, score) in enumerate(zip(masks, scores)):
                            proposals.append(dict(mask=mask, score=float(score),
                                query='shared_generic_prompt_' + str(index), source='sam1_generic_point',
                                point_coords=points, point_labels=labels, alternative=alternative))
                    except (ValueError, TypeError, KeyError) as error:
                        rejected.append(dict(index=index, error=f'{type(error).__name__}: {error}'))
                metadata['rejected_generic_prompts'] = rejected
                if not proposals:
                    metadata['status'] = 'no_masks'
            except Exception as error:
                raise_if_system_error(error)
                metadata.update(status='failed', error=f'{type(error).__name__}: {error}')
            metadata['calls'] = metadata['dino_queries'] + metadata['sam_box_calls'] + metadata['sam_point_calls']
            rows.append(save_regions(folder, proposals, rgb.shape[:2], metadata=metadata))
            print('OBSERVE_A', obj['uid'], camera_uid, metadata['status'], flush=True)
    return rows


def refine_a(runtime, output, objects):
    from .runner import refinement_points, validate_relations
    rows = []
    for obj in camera_ordered(objects):
        for view in obj['views']:
            camera_uid = view['camera_uid']
            folder = view_folder(output, 'refined/A', obj['uid'], camera_uid)
            if (folder / 'result.json').is_file():
                rows.append(read(folder / 'result.json'))
                continue
            observation, masks = load_regions(view_folder(output, 'observations/A', obj['uid'], camera_uid))
            judgement = read(view_folder(output, 'relations/A', obj['uid'], camera_uid) / 'judgement.json')
            rgb = runtime.image(camera_uid, observation['image_path'])
            empty = np.zeros(rgb.shape[:2], bool)
            target, external, conflict = empty.copy(), empty.copy(), empty.copy()
            result = dict(object_uid=obj['uid'], source_uid=view['source_uid'], camera_uid=camera_uid,
                image_path=observation['image_path'], anchor_xy=observation.get('anchor_xy'),
                status='no_positive_relation', calls=0, sam_calls=0, point_coords=[], point_labels=[],
                box=None, coordinate_frame='full_original_RGB')
            try:
                validated = judgement.get('validated') or validate_relations(None, len(masks))
                points, labels, selected, external, conflict = refinement_points(masks,
                    validated, observation.get('anchor_xy'))
                result.update(point_coords=points, points=points, point_labels=labels,
                              target_regions=validated['target_regions'],
                              external_regions=validated['external_regions'] + validated['other_instance_regions'])
                if 1 in labels:
                    result.update(calls=1, sam_calls=1)
                    alternatives, scores = runtime.predict(points=points, labels=labels)
                    if len(scores):
                        chosen = int(np.argmax(scores))
                        target = alternatives[chosen]
                        result.update(status='complete' if target.any() else 'empty_refinement',
                                      selected_alternative=chosen, qualities=scores.tolist(), score=float(scores[chosen]))
                    else:
                        result['status'] = 'no_masks'
                conflict |= target & external
                target &= ~conflict
                external &= ~conflict
            except Exception as error:
                raise_if_system_error(error)
                result.update(status='failed', error=f'{type(error).__name__}: {error}')
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / 'masks.npz', target=target, external=external, conflict=conflict)
            result.update(target_pixels=int(target.sum()), external_pixels=int(external.sum()), conflict_pixels=int(conflict.sum()))
            write(folder / 'result.json', result)
            rows.append(result)
            print('REFINE_A', obj['uid'], camera_uid, result['status'], flush=True)
    return rows


def run(stage, output):
    output = Path(output)
    manifest = read(output / 'manifest.json')
    sources = read(output / 'sources.json')
    if sources.get('view_selection_complete') is not True or manifest.get('view_selection_complete') is not True:
        raise RuntimeError('Complete the common observation views and caches before model inference')
    if manifest.get('predictions_complete'):
        raise RuntimeError('Predictions are already frozen; do not run another inference stage')
    source_by_uid = {row['uid']: row for row in sources['sources']}
    objects = read(output / 'objects.json')['objects'] if stage != 'bootstrap' else None
    began = time.monotonic()
    runtime = LegacyRuntime(output, manifest, stage)
    if stage == 'bootstrap':
        rows = bootstrap(runtime, output, sources['sources'])
    elif stage == 'observe_a':
        rows = observe_a(runtime, output, objects, source_by_uid)
    else:
        rows = refine_a(runtime, output, objects)
    summary = dict(stage=stage, complete=True, views=len(rows), failures=sum(row['status'] == 'failed' for row in rows),
                   calls=sum(row.get('calls', 0) for row in rows), seconds=time.monotonic() - began,
                   statuses={status: sum(row['status'] == status for row in rows) for status in sorted({row['status'] for row in rows})})
    write(output / ('legacy-' + stage + '.json'), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('bootstrap', 'observe_a', 'refine_a'), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    from .memory import profile_memory
    with profile_memory(args.stage):
        print(run(args.stage, args.output), flush=True)


if __name__ == '__main__':
    main()
