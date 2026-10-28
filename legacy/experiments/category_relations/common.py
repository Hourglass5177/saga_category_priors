"""Small file and image helpers shared by the frozen inference stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path('/mnt/data/3dgs-research/outputs/category-relations-20261018')
SCENES = ('scene0025_01', 'scene0645_00')
ARMS = ('A', 'B', 'C', 'D', 'E')
LEGACY = Path('/root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/effective-repair-01')
DIAGNOSTICS = LEGACY.parent / 'multiview-repair-20260918'


def runtime_path(value):
    p = Path(value)
    try:
        if p.exists():
            return p
    except PermissionError:
        # The host user cannot traverse /root; it still has the original
        # read-only project through the explicit host/container path mapping.
        pass
    text = str(value)
    for old, new in (('/root/autodl-tmp/saga', '/home/hust/3dgs-research/cloud-root/autodl-tmp/saga'),
                     ('/saga-validation', '/home/hust/3dgs-research/validation'),
                     ('/saga-runtime', '/home/hust/3dgs-research/runtime')):
        if text == old or text.startswith(old + '/'):
            return Path(new + text[len(old):])
    return p


def read(path):
    return json.loads(runtime_path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    temporary.replace(path)


def slug(value):
    return str(value).replace(':', '_').replace('/', '_')


def mask_box(mask):
    yy, xx = np.nonzero(mask)
    return [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None


def interior_point(mask):
    from scipy.ndimage import distance_transform_edt
    if not np.any(mask):
        return None
    distances = distance_transform_edt(np.pad(np.asarray(mask, bool), 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distances)), distances.shape)
    return [int(x), int(y)]


def save_regions(folder, proposals, shape, *, metadata=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    masks, rows, seen = [], [], {}
    for proposal in proposals:
        if isinstance(proposal, dict):
            mask = np.asarray(proposal['mask'], bool)
            row = {k: v for k, v in proposal.items() if k != 'mask'}
        else:
            mask = np.asarray(proposal.mask, bool)
            row = dict(score=float(proposal.score), query=proposal.phrase, source=proposal.source,
                       box_xyxy=list(proposal.box_xyxy), **proposal.metadata)
        if mask.shape != tuple(shape):
            raise ValueError('region mask must use original RGB coordinates')
        if not mask.any():
            continue
        key = hashlib.blake2b(mask.tobytes(), digest_size=16).hexdigest()
        if key in seen:
            rows[seen[key]]['also_queries'].append(str(row.get('query', '')))
            continue
        row.update(region_id=len(masks) + 1, mask_key=key, box_xyxy=mask_box(mask),
                   also_queries=[], interior_xy=interior_point(mask))
        seen[key] = len(rows)
        rows.append(row)
        masks.append(mask)
    array = np.stack(masks) if masks else np.empty((0, *shape), dtype=bool)
    np.savez_compressed(folder / 'regions.npz', masks=array)
    result = dict(regions=rows, shape=list(shape), **(metadata or {}))
    write(folder / 'regions.json', result)
    return result


def load_regions(folder):
    folder = runtime_path(folder)
    rows = read(folder / 'regions.json')
    with np.load(folder / 'regions.npz', allow_pickle=False) as z:
        masks = z['masks'].astype(bool)
    return rows, masks


def marked_image(rgb, masks, rows, anchor_xy=None):
    """Keep the original pixels visible; draw numbered outlines, not opaque fills."""
    from scipy.ndimage import binary_erosion
    out = np.asarray(rgb, np.uint8).copy()
    for mask, row in zip(masks, rows):
        key = int(row['region_id'])
        color = np.asarray(((53 * key + 91) % 192 + 63, (97 * key + 17) % 192 + 63,
                            (151 * key + 37) % 192 + 63), np.uint8)
        outline = mask & ~binary_erosion(mask, iterations=2)
        out[outline] = color
    im = Image.fromarray(out)
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', max(16, im.width // 65))
    except OSError:
        font = ImageFont.load_default()
    occupied = []
    if anchor_xy is not None:
        x, y = anchor_xy
        occupied.append((x-16,y-16,x+16,y+16))
    for mask, row in zip(masks, rows):
        point = row.get('interior_xy')
        if point:
            label = str(row['region_id'])
            extent = draw.textbbox((0,0), label, font=font)
            width, height = extent[2]-extent[0]+6, extent[3]-extent[1]+6
            candidates = [tuple(point)]
            # SAM alternatives often have the same medial point. Spread their
            # numbered tags so overlapping masks do not hide each other's IDs.
            for radius in (height+4, 2*(height+4), 4*(height+4), 8*(height+4)):
                candidates.extend((point[0]+dx*radius,point[1]+dy*radius)
                                  for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)))
            chosen = None
            for x, y in candidates:
                x,y=int(x),int(y)
                if not (0<=x<im.width and 0<=y<im.height and mask[y,x]):
                    continue
                box=(min(max(0,x),max(0,im.width-width)),min(max(0,y),max(0,im.height-height)))
                box=(*box,box[0]+width,box[1]+height)
                if not any(box[0]<b[2] and box[2]>b[0] and box[1]<b[3] and box[3]>b[1] for b in occupied):
                    chosen=box
                    break
            if chosen is None:
                x=min(max(0,int(point[0])),max(0,im.width-width))
                y=min(max(0,int(point[1])),max(0,im.height-height))
                chosen=(x,y,x+width,y+height)
            occupied.append(chosen)
            key=int(row['region_id'])
            color=((53*key+91)%192+63,(97*key+17)%192+63,(151*key+37)%192+63)
            draw.rectangle(chosen, fill=color, outline='black', width=1)
            draw.text((chosen[0]+3-extent[0],chosen[1]+3-extent[1]), label, fill='black', font=font)
    if anchor_xy is not None:
        x, y = anchor_xy
        draw.ellipse((x-9, y-9, x+9, y+9), outline='red', width=4)
        draw.line((x-14,y,x+14,y), fill='red', width=3)
        draw.line((x,y-14,x,y+14), fill='red', width=3)
    return im


def view_folder(root, stage, source_uid, camera_uid):
    return Path(root) / stage / source_uid.split(':')[0] / slug(source_uid) / slug(camera_uid)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('Fixed experiment input changed: ' + str(path))
        return
    write(path, value)
