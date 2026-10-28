"""Frozen shared identity, SAM3 observations, and paired relation decisions.

No evaluation annotation is imported by this prediction entry point.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import traceback

import numpy as np
from PIL import Image

from .common import (OUTPUT, ARMS, SCENES, read, write, freeze_json, runtime_path,
                     view_folder, load_regions, save_regions, marked_image,
                     mask_box, interior_point, slug)
from .knowledge import shuffled


COMMON_PROMPT = '''Identify the single physical object indicated by the red anchor.
The first image is the original photograph; the second shows candidate masks with
numbered outlines. A third image, when supplied, is a context crop. Regions are
alternative proposals and may overlap. Select one visible whole-object mask, not
merely a texture fragment or adjacent object. If no region represents this object,
whole_region must be null. The anchor itself is only a locator, not ground truth.
Plan up to five useful spatial point prompts for recovering this object's complete
visible boundary: label 1 for a clearly visible missing part of the same physical
object, label 0 for clearly separate attached-looking neighbours. Do not invent
hidden parts. Coordinates use ORIGINAL image absolute x,y pixels, never crop or
normalized coordinates. Do not repeat the anchor or duplicate points. Return only
JSON: {"anchor_is_object":true|false|null,"whole_region":integer|null,
"generic_prompts":[{"point_xy":[x,y],"label":0|1}],"evidence":"brief visual reason"}.
'''

RELATION_PROMPT = '''Segment the one physical object indicated by the red anchor.
The original photograph, numbered region outlines, and a common context crop are
provided. Each region is a separate mask proposal; masks may overlap. Names are
query hints, never proof of identity. Judge actual visible attachment and identity.
Assign region IDs to the target whole object or its visible intrinsic parts,
clearly external objects/support surfaces, a different instance, or unknown.
A region mixing target and external pixels must be unknown; do not force a label.
Missing or unseen parts are unknown, not negative evidence. Do not absorb adjacent
instances merely because they share a class. Optional structures are not required.
Return only JSON: {"target_regions":[IDs],"external_regions":[IDs],
"other_instance_regions":[IDs],"unknown_regions":[IDs],"evidence":"brief visual reason"}.
'''


def system_error(error):
    text = str(error).lower()
    return isinstance(error, (ImportError, OSError, MemoryError)) or any(
        token in text for token in ('out of memory', 'cuda error', 'device-side assert',
                                    'no space left', 'checkpoint has missing', 'qwen inference api failure'))


def failure(path, error, **metadata):
    if system_error(error):
        raise error
    write(path, dict(status='failed', error=repr(error), traceback=traceback.format_exc(), **metadata))


def progress(root, stage, done, total):
    write(root / (stage + '-progress.json'), dict(stage=stage, completed=done, total=total,
          complete=done == total))
    print(stage, done, '/', total, flush=True)


def image_inputs(rgb, masks, rows, anchor, reference=None):
    marked = marked_image(rgb, masks, rows, anchor)
    images = [Image.fromarray(rgb), marked]
    box = mask_box(reference) if reference is not None else None
    if box:
        x1, y1, x2, y2 = box
        side = max(x2-x1, y2-y1) * 2
        cx, cy = (x1+x2)/2, (y1+y2)/2
        crop = (max(0, int(cx-side/2)), max(0, int(cy-side/2)),
                min(rgb.shape[1], int(cx+side/2)), min(rgb.shape[0], int(cy+side/2)))
        images.append(Image.fromarray(rgb).crop(crop))
    return images


def valid_points(parsed, shape, anchor):
    result, seen = [], {tuple(anchor)} if anchor else set()
    for row in (parsed or {}).get('generic_prompts', []) if isinstance((parsed or {}).get('generic_prompts', []), list) else []:
        if not isinstance(row, dict):
            continue
        point, label = row.get('point_xy'), row.get('label')
        if (not isinstance(point, list) or len(point) != 2 or
                any(isinstance(x, bool) or not isinstance(x, (float, int)) or not np.isfinite(x) for x in point)
                or type(label) is not int or label not in (0, 1)):
            continue
        x, y = point
        if not (0 <= x < shape[1] and 0 <= y < shape[0]):
            continue
        xy = (int(round(x)), int(round(y)))
        if xy[0] >= shape[1] or xy[1] >= shape[0] or xy in seen:
            continue
        seen.add(xy)
        result.append(dict(point_xy=list(xy), label=label))
        if len(result) == 5:
            break
    return result


def validate_relations(parsed, count):
    keys = ('target_regions', 'external_regions', 'other_instance_regions', 'unknown_regions')
    groups = {key: set() for key in keys}
    invalid = []
    for key in keys:
        values = (parsed or {}).get(key, [])
        if not isinstance(values, list):
            invalid.append(key)
            continue
        for value in values:
            if type(value) is int and 1 <= value <= count:
                groups[key].add(value)
            else:
                invalid.append([key, value])
    repeated = {value for value in range(1, count+1) if sum(value in group for group in groups.values()) > 1}
    assigned = set().union(*groups.values())
    for key in keys:
        groups[key] -= repeated
    groups['unknown_regions'] |= repeated | (set(range(1, count+1))-assigned)
    return {**{key: sorted(values) for key, values in groups.items()}, 'invalid': invalid,
            'contradictory_region_ids': sorted(repeated)}


def relation_masks(masks, judgement):
    shape = masks.shape[1:]
    def union(ids):
        return np.any(masks[np.asarray(ids, int)-1], axis=0) if ids else np.zeros(shape, bool)
    target = union(judgement['target_regions'])
    external = union(judgement['external_regions'] + judgement['other_instance_regions'])
    conflict = target & external
    return target & ~conflict, external & ~conflict, conflict


def refinement_points(masks, judgement, anchor=None):
    target, external, conflict = relation_masks(masks, judgement)
    points, labels = [], []
    for ids, label, domain in ((judgement['target_regions'], 1, target),
            (judgement['external_regions']+judgement['other_instance_regions'], 0, external)):
        for rid in ids:
            point = interior_point(masks[rid-1] & domain)
            if point is not None and point not in points:
                points.append(point); labels.append(label)
    # The locator only becomes a positive after visual target confirmation.
    if anchor and target[int(anchor[1]), int(anchor[0])] and anchor not in points:
        points.insert(0, anchor); labels.insert(0, 1)
    return points, labels, target, external, conflict


def shared(root):
    from .models import QwenRelationAdapter
    sources = read(root/'sources.json')['sources']
    tasks = [(source, view) for source in sources for view in source['views']]
    model = QwenRelationAdapter(max_new_tokens=1024)
    for index, (source, view) in enumerate(tasks, 1):
        folder = view_folder(root, 'common', source['uid'], view)
        dest = folder/'judgement.json'
        if not dest.exists():
            try:
                data, masks = load_regions(view_folder(root, 'bootstrap', source['uid'], view))
                if not len(masks) or data.get('anchor_xy') is None:
                    write(dest, dict(status='no_observation', parsed=None, valid_whole_region=None, generic_prompts=[]))
                else:
                    rgb = np.asarray(Image.open(runtime_path(data['image_path'])).convert('RGB'))
                    anchor = data['anchor_xy']
                    prompt = COMMON_PROMPT + '\nImage width,height: ' + str([rgb.shape[1], rgb.shape[0]])
                    prompt += '\nRegions: ' + json.dumps([{k:r[k] for k in ('region_id','box_xyxy')} for r in data['regions']])
                    output = model.infer_json(image_inputs(rgb, masks, data['regions'], anchor, masks[np.argmax([r.get('score',0) for r in data['regions']])]), prompt)
                    parsed = output.get('parsed') or {}
                    region = parsed.get('whole_region')
                    good = parsed.get('anchor_is_object') is True and type(region) is int and 1 <= region <= len(masks)
                    output.update(valid_whole_region=region if good else None,
                                  generic_prompts=valid_points(parsed, rgb.shape[:2], anchor),
                                  source_uid=source['uid'], camera_uid=view)
                    write(dest, output)
            except Exception as error:
                failure(dest, error, source_uid=source['uid'], camera_uid=view)
        progress(root, 'shared', index, len(tasks))
    model.close()


def identity(root):
    """Explicit same-object decisions for overlapping common whole observations."""
    from .models import QwenRelationAdapter
    sources = read(root/'sources.json')['sources']
    by_view = defaultdict(list)
    observations = []
    for source in sources:
        for view in source['views']:
            judged = read(view_folder(root, 'common', source['uid'], view)/'judgement.json')
            rid = judged.get('valid_whole_region')
            observations.append(dict(source_uid=source['uid'], camera_uid=view,
                observation_uid=str(view_folder(root, 'common', source['uid'], view)), whole=bool(rid)))
            if rid:
                by_view[view].append((source['uid'], rid))
    tasks = []
    # Pair screening uses only 2D overlap to request a judgment, never to merge.
    for view, entries in sorted(by_view.items()):
        loaded = {}
        for uid, rid in entries:
            meta, masks = load_regions(view_folder(root, 'bootstrap', uid, view))
            loaded[uid] = (meta, masks[rid-1])
        for left, right in combinations(sorted(loaded), 2):
            a, b = loaded[left][1], loaded[right][1]
            overlap = int((a & b).sum()) / max(1, int((a | b).sum()))
            if overlap >= .5:
                tasks.append((view, left, right))
    model = QwenRelationAdapter(max_new_tokens=512) if tasks else None
    judgments = []
    for index, (view, left, right) in enumerate(tasks, 1):
        dest = root/'identity-judgements'/slug(view)/(slug(left)+'--'+slug(right)+'.json')
        if not dest.exists():
            try:
                values = []
                for uid in (left, right):
                    rid = read(view_folder(root, 'common', uid, view)/'judgement.json')['valid_whole_region']
                    meta, masks = load_regions(view_folder(root, 'bootstrap', uid, view))
                    values.append((meta, masks[rid-1]))
                rgb = np.asarray(Image.open(runtime_path(values[0][0]['image_path'])).convert('RGB'))
                images = [Image.fromarray(rgb)] + [marked_image(rgb, mask[None],
                    [dict(region_id=i+1, interior_xy=interior_point(mask))], meta['anchor_xy'])
                    for i,(meta,mask) in enumerate(values)]
                prompt = ('The second and third images mark two proposed visible whole objects and their red anchors in the same photograph. '
                    'Do these two anchors refer to exactly the SAME physical object, DIFFERENT objects, or is identity UNKNOWN? '
                    'Overlap, matching categories, touching, and part-whole attachment alone are insufficient. '
                    'Return only JSON {"relation":"same|different|unknown","evidence":"brief visual evidence"}.')
                output = model.infer_json(images, prompt)
                relation = (output.get('parsed') or {}).get('relation', 'unknown')
                output.update(left=left, right=right, camera_uid=view,
                              relation=relation if relation in ('same','different','unknown') else 'unknown')
                write(dest, output)
            except Exception as error:
                failure(dest, error, left=left, right=right, camera_uid=view, relation='unknown')
        result = read(dest)
        judgments.append({key:result[key] for key in ('left','right','camera_uid','relation')})
        progress(root, 'identity', index, len(tasks))
    if model:
        model.close()
    write(root/'identity-evidence.json', dict(observations=observations, judgments=judgments))
    if not tasks:
        progress(root, 'identity', 0, 0)


def freeze_objects(root):
    from category_priors.category_relations import group_identities, select_common_views
    from category_priors.effective_repair_core import mean32
    sources = read(root/'sources.json')['sources']
    manifest = read(root/'manifest.json')
    by_uid = {source['uid']:source for source in sources}
    evidence = read(root/'identity-evidence.json')
    grouped = group_identities(list(by_uid), evidence['observations'], evidence['judgments'],
        {u:s['camera_geometry'] for u,s in by_uid.items()},
        b0_uids=[s['uid'] for s in sources if s['kind']=='B0'])
    objects = []
    for group in grouped['groups']:
        available = defaultdict(list)
        for uid in group['source_uids']:
            for view in by_uid[uid]['views']:
                available[view].append(uid)
        representative, ranked = {}, []
        for view, uids in available.items():
            # Prefer a visually confirmed whole observation, with UID tie break.
            options = []
            for uid in uids:
                judged = read(view_folder(root, 'common', uid, view)/'judgement.json')
                options.append((not bool(judged.get('valid_whole_region')), uid, judged))
            _, uid, judged = min(options, key=lambda r:r[:2])
            representative[view] = (uid, judged)
            # Multiple source fragments must not count as extra visibility.
            # Every value remains an actual original positive-contributor count.
            ranked.append(dict(camera_uid=view, count=max(
                by_uid[source]['selected_visible_counts'][view] for source in uids)))
        geometry = {view:by_uid[uid]['camera_geometry'][view]
                    for view,(uid,_) in representative.items()}
        selected = select_common_views(ranked, geometry)
        vectors, views = [], []
        for view in selected:
            uid, judged = representative[view]
            data = read(view_folder(root, 'bootstrap', uid, view)/'regions.json')
            rid = judged.get('valid_whole_region')
            vectors.append(data['regions'][rid-1].get('semantics',{}).get('cosines') if rid else None)
            views.append(dict(source_uid=uid, camera_uid=view))
        semantic = mean32(vectors, manifest['classes32'])
        objects.append(dict(**group, scene_id=group['uid'].split(':')[0], views=views,
                            **{'class':semantic['class'], 'score':semantic['score']}, semantics=semantic))
    freeze_json(root/'objects.json', dict(objects=objects, source_to_uid=grouped['source_to_uid'],
        identity_decisions=grouped['decisions'], source_count=len(sources), c0_count=374))
    freeze_json(root/'prompt-templates.json', dict(common=COMMON_PROMPT, relation=RELATION_PROMPT,
        decoding='greedy', max_views=4, supplementary_queries=5, sam3_threshold=.5))


def object_tasks(root):
    return sorted([(obj, view) for obj in read(root/'objects.json')['objects'] for view in obj['views']],
                  key=lambda row:(row[0]['scene_id'],row[1]['camera_uid'],row[0]['uid']))


def observe_modern(root):
    from .models import Sam3Adapter
    model = Sam3Adapter()
    tasks = object_tasks(root)
    knowledge = read(root/'knowledge-cards.json')
    if 'cards' in knowledge:
        knowledge = knowledge['cards']
    current_camera = None
    text_cache = {}
    for index, (obj, view) in enumerate(tasks, 1):
        uid, camera = obj['uid'], view['camera_uid']
        source = view['source_uid']
        common = read(view_folder(root, 'common', source, camera)/'judgement.json')
        base = read(view_folder(root, 'bootstrap', source, camera)/'regions.json')
        for arm in ('B','C'):
            folder = view_folder(root, 'observations/'+arm, uid, camera)
            if (folder/'regions.json').exists():
                continue
            try:
                rgb = np.asarray(Image.open(runtime_path(base['image_path'])).convert('RGB'))
                if current_camera != camera:
                    model.set_image(rgb); current_camera = camera; text_cache = {}
                category = obj['class'] or 'object'
                if category not in text_cache:
                    text_cache[category] = model.segment_text(category)
                proposals = list(text_cache[category])
                queries = [dict(kind='whole', query=category)]
                if arm == 'B':
                    for prompt in common.get('generic_prompts', []):
                        points, labels = [prompt['point_xy']], [prompt['label']]
                        anchor = base.get('anchor_xy')
                        if anchor and anchor != prompt['point_xy']:
                            points.insert(0,anchor); labels.insert(0,1)
                        if 1 not in labels:
                            continue
                        additions = model.refine(points, labels)
                        for value in additions:
                            value.phrase = 'generic spatial boundary'
                            value.metadata['point_prompt'] = dict(points=points,labels=labels)
                        proposals.extend(additions)
                        queries.append(dict(kind='spatial',points=points,labels=labels))
                else:
                    card = knowledge.get(category, {})
                    words = card.get('parts',[])[:3] + card.get('external',[])[:2]
                    for word in words:
                        if word not in text_cache:
                            text_cache[word] = model.segment_text(word)
                        proposals.extend(text_cache[word])
                        queries.append(dict(kind='text',query=word))
                save_regions(folder, proposals, rgb.shape[:2], metadata=dict(status='complete',
                    source_uid=source, object_uid=uid, camera_uid=camera, image_path=base['image_path'],
                    anchor_xy=base.get('anchor_xy'), queries=queries, calls=len(queries),
                    shared_text_embeddings=True, model=model.metadata))
            except Exception as error:
                if system_error(error):
                    raise
                save_regions(folder, [], (base['shape'][0],base['shape'][1]), metadata=dict(
                    status='failed', error=repr(error), image_path=base['image_path'],
                    anchor_xy=base.get('anchor_xy'), calls=0, source_uid=source, camera_uid=camera))
        progress(root, 'observe-modern', index, len(tasks))
    model.close()


def judge_relations(root):
    from .models import QwenRelationAdapter
    model = QwenRelationAdapter(max_new_tokens=1024)
    knowledge = read(root/'knowledge-cards.json')
    if 'cards' in knowledge:
        knowledge = knowledge['cards']
    tasks = object_tasks(root)
    for index, (obj, view) in enumerate(tasks, 1):
        uid, camera = obj['uid'], view['camera_uid']
        for arm in ARMS:
            dest = view_folder(root, 'relations/'+arm, uid, camera)/'judgement.json'
            if dest.exists():
                continue
            try:
                inventory = arm if arm in ('A','B') else 'C'
                data, masks = load_regions(view_folder(root, 'observations/'+inventory, uid, camera))
                if not len(masks) or data.get('anchor_xy') is None:
                    write(dest, dict(status='no_observation', parsed=None,
                        validated=validate_relations(None, len(masks)), inventory=inventory))
                    continue
                rgb = np.asarray(Image.open(runtime_path(data['image_path'])).convert('RGB'))
                base, initial = load_regions(view_folder(root, 'bootstrap', view['source_uid'], camera))
                common = read(view_folder(root, 'common', view['source_uid'], camera)/'judgement.json')
                rid = common.get('valid_whole_region')
                reference = initial[rid-1] if rid else None
                prompt = RELATION_PROMPT + '\nAutomatic category: ' + str(obj['class'])
                prompt += '\nRegions: ' + json.dumps([{k:r.get(k) for k in ('region_id','query','box_xyxy','also_queries')} for r in data['regions']])
                # No correctly-labelled parts/external headings leak into E.
                if arm in ('D','E') and obj['class'] in knowledge:
                    card = knowledge[obj['class']]
                    if arm == 'E':
                        card = shuffled(card)
                    prompt += '\nOptional category relations: ' + json.dumps(dict(category=card['category'],
                        relations=card['relations'], optional_parts=True, unseen_parts='unknown'))
                result = model.infer_json(image_inputs(rgb, masks, data['regions'], data['anchor_xy'], reference), prompt)
                result.update(validated=validate_relations(result.get('parsed'), len(masks)),
                              inventory=inventory, object_uid=uid, camera_uid=camera, arm=arm)
                write(dest, result)
            except Exception as error:
                failure(dest, error, validated=validate_relations(None,0), inventory=arm if arm in ('A','B') else 'C')
        progress(root, 'relations', index, len(tasks))
    model.close()


def refine_modern(root):
    from .models import Sam3Adapter
    model = Sam3Adapter()
    tasks = object_tasks(root)
    current_camera = None
    for index, (obj, view) in enumerate(tasks, 1):
        uid, camera = obj['uid'], view['camera_uid']
        for arm in ('B','C','D','E'):
            folder = view_folder(root, 'refined/'+arm, uid, camera)
            if (folder/'result.json').exists():
                continue
            inventory = 'B' if arm == 'B' else 'C'
            data, masks = load_regions(view_folder(root, 'observations/'+inventory, uid, camera))
            judgement = read(view_folder(root, 'relations/'+arm, uid, camera)/'judgement.json')
            points, labels, selected, external, conflict = refinement_points(masks,
                judgement['validated'], data.get('anchor_xy'))
            target = np.zeros(masks.shape[1:], bool)
            result = dict(status='unknown', points=points, point_labels=labels, calls=0,
                          image_path=data['image_path'], camera_uid=camera, inventory=inventory)
            try:
                if 1 in labels:
                    rgb = np.asarray(Image.open(runtime_path(data['image_path'])).convert('RGB'))
                    if current_camera != camera:
                        model.set_image(rgb); current_camera=camera
                    proposals = model.refine(points, labels)
                    if proposals:
                        chosen = max(range(len(proposals)), key=lambda i:proposals[i].score)
                        target = proposals[chosen].mask
                        result.update(status='complete', chosen=chosen, scores=[p.score for p in proposals])
                    result['calls'] = 1
                # Positive/negative contradictions remain explicit for 3D abstention.
                conflict |= target & external
                target &= ~conflict; external &= ~conflict
            except Exception as error:
                if system_error(error):
                    raise
                result.update(status='failed', error=repr(error))
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder/'masks.npz', target=target, external=external, conflict=conflict)
            write(folder/'result.json', result)
        progress(root, 'refine-modern', index, len(tasks))
    model.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--stage', required=True, choices=['shared','identity','freeze','observe-modern','relations','refine-modern'])
    args = parser.parse_args()
    from .memory import profile_memory
    with profile_memory(args.stage):
        {'shared':shared,'identity':identity,'freeze':freeze_objects,'observe-modern':observe_modern,
         'relations':judge_relations,'refine-modern':refine_modern}[args.stage](args.output)


if __name__ == '__main__':
    main()
