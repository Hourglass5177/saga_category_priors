"""One frozen phone-bank replay: remove only foreground dominance filtering.

No training, candidate generation, model calls, or GPU use. Evaluation is read
only after the selected and written memberships have been saved.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def erode(mask):
    # scipy.ndimage.binary_erosion's default 2-D cross, two iterations.
    for _ in range(2):
        p = np.pad(mask, 1, constant_values=False)
        mask = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask


def xyz_from_ply(path):
    with Path(path).open('rb') as stream:
        fields = []
        count = None
        vertex = False
        while True:
            line = stream.readline().decode('ascii').strip()
            if line == 'end_header':
                break
            if line.startswith('format '):
                assert line == 'format binary_little_endian 1.0'
            if line.startswith('element '):
                _, kind, n = line.split()
                vertex = kind == 'vertex'
                if vertex:
                    count = int(n)
            if vertex and line.startswith('property '):
                _, dtype, name = line.split()
                assert dtype == 'float'
                fields.append((name, '<f4'))
        vertices = np.fromfile(stream, dtype=np.dtype(fields), count=count)
    return np.column_stack([vertices[k] for k in ('x', 'y', 'z')])


def camera(spec, name, shape, resolve):
    intrinsics = {}
    for line in (resolve(spec['sparse_path']) / 'cameras.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            row = line.split()
            assert row[1] == 'PINHOLE'
            intrinsics[int(row[0])] = list(map(float, row[2:]))
    lines = iter((resolve(spec['sparse_path']) / 'images.txt').read_text().splitlines())
    for line in lines:
        if not line.strip() or line.startswith('#'):
            continue
        row = line.split()
        next(lines)
        if Path(row[9]).stem != name:
            continue
        w, x, y, z = map(float, row[1:5])
        rotation = np.array([[1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                             [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                             [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]])
        ow, oh, fx, fy, _, _ = intrinsics[int(row[8])]
        h, width = shape
        return rotation, np.array(list(map(float, row[5:8]))), [fx*width/ow, fy*h/oh]
    raise ValueError('Missing frozen camera: ' + name)


def hidden_points(xyz, cam, ids, reliable, scale):
    rotation, translation, focal = cam
    value = xyz @ rotation.T + translation
    z = value[:, 2]
    h, w = ids.shape
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = value[:, :2] / z[:, None] * focal + [(w-1)/2, (h-1)/2]
    depth = z * scale
    finite = np.isfinite(xy).all(1) & np.isfinite(depth) & (depth > 0)
    ij = np.zeros((len(xyz), 2), np.int64)
    ij[finite] = np.floor(xy[finite]+.5).astype(np.int64)
    inside = finite & (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    front = np.zeros(ids.shape, np.float32)
    valid = ids >= 0
    front[valid] = depth[ids[valid]]
    k = np.flatnonzero(inside)
    x, y = ij[k].T
    hidden = np.zeros(len(xyz), bool)
    hidden[k] = reliable[y, x] & (front[y, x] > 0) & (depth[k] > 1.05*front[y, x])
    hidden[np.unique(ids[reliable])] = False
    return hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host-root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def resolve(path):
        for prefix, local in [('/root/autodl-tmp/saga/', 'cloud-root/autodl-tmp/saga'),
                              ('/saga-validation/', 'validation')]:
            if str(path).startswith(prefix):
                return args.host_root / local / str(path)[len(prefix):]
        return Path(path)

    def members(row):
        with np.load(resolve(row['members_file']), allow_pickle=False) as data:
            return data['members'].copy()

    source = args.source
    plan = read(source/'plan.json')
    bank = read(source/'category/local/original-C4-04/bank.json')
    case = next(c for c in plan['local_cases'] if c['case_id'] == 'original-C4-04')
    spec = read(resolve(plan['bindings'][case['scene_id']]['spec']['path']))
    assets = read(resolve(plan['bindings'][case['scene_id']]['assets']['path']))['scene']
    xyz = xyz_from_ply(resolve(spec['point_cloud_path']))
    n = len(xyz)
    frame_counts = {}
    coverage = []
    for view in bank['views']:
        with np.load(resolve(plan['contributor_files'][view]['path']), allow_pickle=False) as data:
            ids = data['contributor_ids'].copy()
            maximum = data['max_contribution'].copy()
            opacity = data['opacity'].copy()
        positive = (ids >= 0) & (maximum > 0) & (opacity > 0)
        old_reliable = positive & (opacity >= .5) & (maximum >= .5*opacity)
        new_visible = positive & (opacity >= .5)  # The sole scoring change.
        cam = camera(spec, view.split(':')[1], ids.shape, resolve)
        hidden = hidden_points(xyz, cam, ids, old_reliable, assets['scene_scale_m_per_unit'])
        pixel_hidden = hidden[np.maximum(ids, 0)] & (ids >= 0)
        old_fg = np.zeros(ids.shape, bool)
        new_fg = old_fg.copy()
        sam_union = old_fg.copy()
        for path in bank['reference_pool']:
            path = resolve(path)
            row = read(path/'observation.json')
            while row.get('replay_of'):
                path = resolve(row['replay_of'])
                row = read(path/'observation.json')
            if row['camera_uid'] != view or row['status'] != 'complete':
                continue
            with np.load(path/'prediction.npz', allow_pickle=False) as data:
                mask = data['sam'].astype(bool)
                observed = data['actual_observed_pixels'] if 'actual_observed_pixels' in data else data['observed_pixels']
            interior = erode(observed) & (erode(mask) | erode(~mask)) & ~pixel_hidden
            old_fg |= mask & interior & old_reliable
            new_fg |= mask & interior & new_visible
            sam_union |= mask & observed
        assert np.all(~old_fg | new_fg)
        frame_counts[view] = (np.bincount(ids[old_fg], minlength=n), np.bincount(ids[new_fg], minlength=n))
        row = dict(view=view, sam_foreground=int(sam_union.sum()), old_scored=int(old_fg.sum()),
                   new_scored=int(new_fg.sum()), hidden_ids=int(hidden.sum()),
                   opacity_threshold=.5, foreground_dominance_threshold_removed=True)
        coverage.append(row)
        print(json.dumps(row), flush=True)
    del xyz

    rows = []
    for candidate in bank['candidates']:
        m = members(candidate)
        before, after = [], []
        for view, (old_counts, new_counts) in frame_counts.items():
            before.append(1-float(old_counts[m].sum())/old_counts.sum())
            after.append(1-float(new_counts[m].sum())/new_counts.sum())
        q = candidate['quality']
        if not np.isclose(np.mean(before), q['missing_loss'], rtol=0, atol=1e-12):
            raise ValueError('Cached foreground replay differs: ' + candidate['id'])
        missing = float(np.mean(after))
        rows.append(dict(id=candidate['id'], member_count=len(m), old_missing=q['missing_loss'],
                         new_missing=missing, background=q['background_loss'], size=q['size_penalty'],
                         old_energy=q['energy'], new_energy=(missing+q['background_loss']+q['size_penalty'])/3,
                         separation_conflict=q['separation_conflict'], members_file=candidate['members_file']))
    allowed = [r for r in rows if r['old_energy'] is not None and not r['separation_conflict'] and r['member_count'] >= 3]
    ranked = sorted(allowed, key=lambda r: (r['new_energy'], r['id'] != 'baseline', r['member_count'], r['id']))
    winner = ranked[0]
    selected = members(winner)
    uid = bank['uid']
    old_scene = read(source/'category/local-scenes'/case['scene_id']/'scene.json')
    labels = np.asarray(old_scene['point_labels'], np.int64)
    own_label = next(int(k) for k, v in old_scene['instances'].items() if v['object_uid'] == uid)
    before_actual = np.flatnonzero(labels == own_label)
    # With all other proposals fixed, existing exclusive ownership removes only
    # those disputed claims. There is no new candidate or member completion.
    other_owner = (labels >= 0) & (labels != own_label)
    after_actual = selected[~other_owner[selected]]
    baseline = members(next(r for r in bank['candidates'] if r['id'] == 'baseline'))
    old_selected = members(next(r for r in bank['candidates'] if r['id'] == bank['selected_id']))
    predictions = dict(baseline=baseline, before_selected=old_selected, before=before_actual,
                       after_selected=selected, after=after_actual)
    np.savez_compressed(out/'members.npz', **predictions)
    decision = dict(case='original-C4-04', candidate_count=len(rows), old_selected=bank['selected_id'],
                    new_selected=winner['id'], winner=winner, foreground_domains=coverage,
                    old_scoring_reproduced=True, only_change='Foreground maximum >= 0.5 * opacity removed',
                    retained='opacity >= 0.5, actual crop, two-pixel erosion, original occlusion IDs; cached background, size and separation terms; equal weights and tie-break',
                    ownership='Other instances frozen at original category output; retain exact selected membership except their existing exclusive claims',
                    new_conflicting_claims_removed=int(len(selected)-len(after_actual)),
                    training=False, gpu=False, new_candidates=False, evaluation_read=False)
    write(out/'selection.json', decision)
    with (out/'scores.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('SELECTION FROZEN ' + json.dumps(winner), flush=True)

    # Original evaluation view and denominator, opened only after freezing.
    annotations = read(resolve(plan['reference_output'])/'offline-evaluation-inputs.json')
    annotation = next(a for a in annotations if a['case_id'] == 'original-C4-04')['views'][2]
    evaluation = case['views'][2]
    assert evaluation['camera_uid'] not in bank['views']
    foreground = np.asarray(Image.open(resolve(annotation['foreground']))) > 0
    uncertain = np.asarray(Image.open(resolve(annotation['uncertain']))) > 0
    with np.load(resolve(evaluation['contributors']), allow_pickle=False) as data:
        ids = data['contributor_ids'].copy()
        valid_projection = (ids >= 0) & (data['max_contribution'] > 0) & (data['opacity'] > 0)
    rgb = np.asarray(Image.open(resolve(evaluation['rgb'])).convert('RGB'))
    valid = ~uncertain
    total = int((foreground & valid).sum())
    metrics, masks = {}, {}
    for name, m in predictions.items():
        mask = valid_projection & np.isin(ids, m)
        masks[name] = mask
        tp = int((mask & foreground & valid).sum())
        fp = int((mask & ~foreground & valid).sum())
        fn = total-tp
        metrics[name] = dict(iou=tp/max(1,tp+fp+fn), recall=tp/max(1,tp+fn),
                             false_discovery=fp/max(1,tp+fp), tp=tp, fp=fp, fn=fn,
                             members=int(len(m)))
    recovery = dict(recovered_foreground_pixels=int((masks['after'] & ~masks['before'] & foreground & valid).sum()),
                    newly_lost_foreground_pixels=int((masks['before'] & ~masks['after'] & foreground & valid).sum()),
                    added_background_pixels=int((masks['after'] & ~masks['before'] & ~foreground & valid).sum()),
                    removed_background_pixels=int((masks['before'] & ~masks['after'] & ~foreground & valid).sum()))
    result = dict(selection=decision, metrics=metrics, recovery=recovery,
                  evaluation_view=evaluation['camera_uid'], gt_foreground_pixels=total,
                  interpretation='Known failure-case intervention, not unseen-scene generalization or category benefit',
                  restored_to_baseline=metrics['after']['iou'] >= metrics['baseline']['iou'] and
                      metrics['after']['false_discovery'] <= metrics['baseline']['false_discovery'])
    write(out/'result.json', result)
    np.savez_compressed(out/'evaluation.npz', rgb=rgb, foreground=foreground, uncertain=uncertain, **masks)
    render(out, rgb, foreground, uncertain, masks, metrics)
    print(json.dumps(dict(metrics=metrics, recovery=recovery, restored_to_baseline=result['restored_to_baseline'])), flush=True)


def render(out, rgb, foreground, uncertain, masks, metrics):
    font_paths = [Path('/home/hust/3dgs-research/runtime/fonts/msyh.ttc'), Path('C:/Windows/Fonts/msyh.ttc')]
    font_path = next((p for p in font_paths if p.exists()), None)
    font = ImageFont.truetype(str(font_path), 21) if font_path else ImageFont.load_default()
    entries = [('原照片', None), ('人工标注', foreground),
               ('修改前', masks['before']), ('去掉占比筛选后', masks['after']), ('原起点', masks['baseline'])]
    yy, xx = np.where(foreground)
    pad = max(45, int(max(np.ptp(xx), np.ptp(yy))*.4))
    x0, x1 = max(0, xx.min()-pad), min(rgb.shape[1], xx.max()+pad+1)
    y0, y1 = max(0, yy.min()-pad), min(rgb.shape[0], yy.max()+pad+1)
    def row(crop, title):
        photo = rgb[y0:y1, x0:x1] if crop else rgb
        width = 400
        height = round(photo.shape[0]*width/photo.shape[1])
        canvas = Image.new('RGB', (len(entries)*width, height+115), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), title, fill='black', font=font)
        for i, (label, mask) in enumerate(entries):
            p = photo.copy()
            if mask is not None:
                m = mask[y0:y1, x0:x1] if crop else mask
                p[m] = (.48*p[m]+.52*np.array([0,220,255])).astype(np.uint8)
            draw.text((i*width+8, 42), label, fill='black', font=font)
            if i >= 2:
                key = ['before','after','baseline'][i-2]
                values = metrics[key]
                draw.text((i*width+8, 75), f"IoU {values['iou']*100:.2f}% / 召回 {values['recall']*100:.2f}%", fill='black', font=font)
            canvas.paste(Image.fromarray(p).resize((width,height)), (i*width,115))
        return canvas
    whole = row(False, '电话固定候选对照 · 同一留出照片，全图计分')
    detail = row(True, '局部放大 · 青色为预测成员投影')
    panel = Image.new('RGB',(whole.width,whole.height+detail.height),'white')
    panel.paste(whole,(0,0));panel.paste(detail,(0,whole.height));panel.save(out/'phone-before-after.jpg',quality=95)
    delta = rgb.copy()
    recovered = masks['after'] & ~masks['before'] & foreground & ~uncertain
    lost = masks['before'] & ~masks['after'] & foreground & ~uncertain
    added_bg = masks['after'] & ~masks['before'] & ~foreground & ~uncertain
    delta[recovered] = (.25*delta[recovered]+.75*np.array([30,220,90])).astype(np.uint8)
    delta[lost] = (.25*delta[lost]+.75*np.array([255,50,50])).astype(np.uint8)
    delta[added_bg] = (.25*delta[added_bg]+.75*np.array([220,50,220])).astype(np.uint8)
    detail = Image.fromarray(delta[y0:y1,x0:x1])
    detail = detail.resize((1000, round(detail.height*1000/detail.width)))
    panel = Image.new('RGB',(max(1000,detail.width),detail.height+80),'white')
    ImageDraw.Draw(panel).text((10,15),'绿色：救回真实表面  红色：新增漏失  紫色：新增误收',fill='black',font=font)
    panel.paste(detail,(0,80));panel.save(out/'phone-surface-changes.jpg',quality=95)


if __name__ == '__main__':
    main()
