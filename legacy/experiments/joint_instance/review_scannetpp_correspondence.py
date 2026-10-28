"""CPU diagnosis of the fixed 5 cm correspondence; never changes targets."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from plyfile import PlyData

ROOT = Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')


def triangle_distance(points, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u, v, w = b-a, c-a, points-a
    uu, uv, vv = (u*u).sum(1), (u*v).sum(1), (v*v).sum(1)
    wu, wv = (w*u).sum(1), (w*v).sum(1)
    denom = uu*vv-uv*uv
    safe = np.maximum(denom, 1e-30)
    s, t = (wu*vv-wv*uv)/safe, (wv*uu-wu*uv)/safe
    inside = (denom > 1e-20) & (s >= 0) & (t >= 0) & (s+t <= 1)
    projected = a+s[:, None]*u+t[:, None]*v
    result = np.where(inside, ((points-projected)**2).sum(1), np.inf)
    for start, end in ((a, b), (a, c), (b, c)):
        edge = end-start
        f = np.clip(((points-start)*edge).sum(1)/np.maximum((edge*edge).sum(1), 1e-30), 0, 1)
        result = np.minimum(result, ((points-start-f[:, None]*edge)**2).sum(1))
    return np.sqrt(result)


def main():
    # Interior, exterior and degenerate triangles have different nearest points.
    tri = np.asarray([[[0., 0, 0], [1, 0, 0], [0, 1, 0]]]*2 + [[[0., 0, 0]]*3])
    assert np.allclose(triangle_distance(np.array([[.2, .2, 2], [1, 1, 0], [0, 0, 3]]), tri), [2, np.sqrt(.5), 3])
    out = ROOT / 'alignment-review/correspondence.json'
    if out.exists():
        raise FileExistsError(out)
    result = {}
    for sid in ('00777c41d4', '00a231a370'):
        targets = json.loads((ROOT/'targets'/(sid+'.json')).read_text())
        prep = json.loads((ROOT/'scenes'/sid/'scene_preparation_manifest.json').read_text())
        cloud = PlyData.read(targets['source_geometry'], mmap='r')['vertex']
        xyz = np.column_stack([cloud[k] for k in ('x', 'y', 'z')])
        with np.load(ROOT/'targets'/(sid+'.npz')) as data:
            distance = data['correspondence_distance']
        mass = np.zeros(len(xyz), np.float64)
        cache = ROOT/'full-image'/sid
        for v in range(len(json.loads((cache/'cache.json').read_text())['views'])):
            mass[np.load(cache/str(v)/'indices.npy')] += np.load(cache/str(v)/'mass.npy')
        far = distance > .05
        mesh = PlyData.read(prep['source']['mesh'], mmap='r', known_list_len={'face': {'vertex_indices': 3}})
        vertices = np.column_stack([mesh['vertex'][k] for k in ('x', 'y', 'z')])
        faces = np.asarray(mesh['face']['vertex_indices'])
        tree = cKDTree(vertices)
        rng = np.random.default_rng(0)
        vertex_samples = rng.choice(len(vertices), min(8192, len(vertices)), replace=False)
        spacing = tree.query(vertices[vertex_samples], k=2, workers=4)[0][:, 1]
        # Candidate faces incident to the nearest 8 vertices. This is a surface
        # distance upper bound, not an exact global nearest-triangle search.
        flat = faces.reshape(-1)
        order = np.argsort(flat, kind='stable')
        boundaries = np.r_[0, np.cumsum(np.bincount(flat, minlength=len(vertices)))]
        subsets = {}
        for name, pool in [('all', np.arange(len(xyz))), ('visible', np.flatnonzero(mass > 0))]:
            ids = rng.choice(pool, min(4096, len(pool)), replace=False)
            distances = []
            for first in range(0, len(ids), 256):
                selected = ids[first:first+256]
                neighbors = tree.query(xyz[selected], k=8, workers=4)[1]
                for point, near in zip(xyz[selected], neighbors):
                    candidates = np.unique(np.concatenate([order[boundaries[n]:boundaries[n+1]]//3 for n in near]))
                    value = triangle_distance(point[None].astype(np.float64), vertices[faces[candidates]].astype(np.float64)).min() if len(candidates) else np.inf
                    distances.append(float(value))
            surface = np.asarray(distances)
            subsets[name] = dict(count=len(ids), seed=0,
                vertex_distance_median=float(np.median(distance[ids])),
                candidate_surface_distance_median=float(np.median(surface)),
                vertex_outside_5cm_fraction=float(np.mean(distance[ids] > .05)),
                candidate_surface_outside_5cm_fraction=float(np.mean(surface > .05)))
        result[sid] = dict(all_outside_5cm_fraction=float(far.mean()),
            visible_outside_5cm_fraction=float(far[mass > 0].mean()),
            visible_talpha_mass_outside_5cm_fraction=float(mass[far].sum()/mass.sum()),
            mesh_neighbor_spacing_median=float(np.median(spacing)), samples=subsets)
        print(json.dumps({sid: result[sid]}), flush=True)
        del cloud, xyz, mass, mesh, vertices, faces, tree, flat, order, boundaries
    out.write_text(json.dumps(dict(scenes=result, targets_changed=False,
        surface_method='upper bound from faces incident to 8 nearest mesh vertices; deterministic 4096-point samples',
        conclusion='Diagnostic only. No threshold, geometry, annotation or training configuration changed.'), indent=2))


def trace_initialization():
    """Locate when off-surface centers appear without changing geometry."""
    out = ROOT / 'alignment-review/geometry-trace.json'
    if out.exists():
        raise FileExistsError(out)
    result = {}
    for sid in ('00777c41d4', '00a231a370'):
        root = ROOT/'scenes'/sid
        prep = json.loads((root/'scene_preparation_manifest.json').read_text())
        mesh = PlyData.read(prep['source']['mesh'], mmap='r', known_list_len={'face': {'vertex_indices': 3}})['vertex']
        vertices = np.column_stack([mesh[k] for k in ('x', 'y', 'z')])
        tree = cKDTree(vertices)
        stages = {}
        for name, path in [('initial', root/'fastRecon/dense/sparse/0/points3D.ply'),
                ('15000', root/'output_models/point_cloud/iteration_15000/scene_point_cloud.ply'),
                ('30000', root/'output_models/point_cloud/iteration_30000/scene_point_cloud.ply')]:
            if not path.exists():
                stages[name] = dict(available=False)
                continue
            cloud = PlyData.read(path, mmap='r')['vertex']
            ids = np.random.default_rng(0).choice(len(cloud), min(8192, len(cloud)), replace=False)
            points = np.column_stack([cloud[k][ids] for k in ('x', 'y', 'z')])
            distance = tree.query(points, workers=4)[0]
            stages[name] = dict(available=True, path=str(path), point_count=len(cloud),
                sample_count=len(ids), seed=0, distance_p50=float(np.median(distance)),
                distance_p90=float(np.quantile(distance, .9)), outside_5cm_fraction=float((distance > .05).mean()))
        result[sid] = stages
        print(json.dumps({sid: stages}), flush=True)
    out.write_text(json.dumps(dict(scenes=result, targets_changed=False,
        scope='independently sampled center-to-vertex distances, not point trajectories or segmentation metrics'), indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-initialization', action='store_true')
    args = parser.parse_args()
    trace_initialization() if args.trace_initialization else main()
