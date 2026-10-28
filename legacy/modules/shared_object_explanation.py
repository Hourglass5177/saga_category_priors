"""Observation-only identity ranking; all members face the same boundary test.

No candidate memberships, source labels, or evaluation data enter evidence_rank.
Semantic distances are compatibility evidence, not calibrated probabilities.
"""
import numpy as np

from .common_geometry_selector import pixel_evidence
from .regional_evidence import semantic_vector


def evidence_terms(family):
    rows = family['observations']
    pair_set = {frozenset(p) for p in family['pairs']}
    semantic, absent = [], 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if frozenset((a['camera'], b['camera'])) not in pair_set:
                continue
            x, y = semantic_vector(a), semantic_vector(b)
            if x is None or y is None or x.shape != y.shape:
                absent += 1
            else:
                semantic.append(float(np.clip((1 - x @ y) / 2, 0, 1)))
    domains = family.get('domains', {})
    uncovered = sum(d['uncovered'] for d in domains.values())
    common = sum(d['common_pixels'] for d in domains.values())
    coverage = uncovered / max(1, common)
    missing = 1 - (1 - family['missing_loss']) * (1 - coverage)
    terms = dict(geometry=family['cross_loss'], missing=missing,
                 semantics=float(np.mean(semantic)) if semantic else None)
    available = [x for x in terms.values() if x is not None]
    return dict(**terms, score=float(np.mean(available)),
                semantic_pairs=len(semantic), missing_semantic_pairs=absent,
                coverage_missing=coverage)


def evidence_rank(family):
    terms = evidence_terms(family)
    return (family['cross_loss'] is None or not family['pairs'],
            terms['score'], -len(family['pairs']), family['key'])


def shared_family(families):
    # A declared verification camera is never silently replaced with a
    # construction camera. Without its mask there is no independent comparison.
    validation = {o['camera'] for f in families for o in f['observations']
                  if o.get('role') == 'validation'}
    valid = [f for f in families if f['cross_loss'] is not None and f['pairs'] and not f.get('separation_witnesses')
             and (not validation or any(o['camera'] in validation for o in f['observations']))]
    return min(valid, key=evidence_rank) if valid else None


def shared_quality(project, families):
    family = shared_family(families)
    if family is None:
        return None, []
    validation = [o for o in family['observations'] if o.get('role') == 'validation']
    scored_rows = validation or family['observations']
    counts = []
    for o in scored_rows:
        d = family['domains'][o['key']]
        # Validation labels cannot be filled from construction observations.
        known = o['known'] if validation else d['known']
        mask = o['mask'] if validation else d['mask']
        counts.append(dict(camera=o['camera'], uncovered=d['uncovered'],
            common_pixels=d['common_pixels'],
            **pixel_evidence(project(o['camera']), known & mask, known & ~mask)))
    tp = sum(c['tp'] for c in counts); fp = sum(c['fp'] for c in counts)
    fn = sum(c['fn'] for c in counts); n = tp + fp + fn
    boundary = (fp + fn) / n if n else None
    terms = evidence_terms(family)
    row = dict(family=family, energy=boundary, boundary_loss=boundary,
        counts=counts, coverage_missing=terms['coverage_missing'], missing_loss=terms['missing'],
        core_ids=family['core_ids'], negative_ids=family['negative_ids'], tp=tp, fp=fp, fn=fn,
        evidence_terms=terms, evaluation_domain='independent_validation' if validation else 'in_sample',
        comparison_views=[o['camera'] for o in scored_rows])
    return (row if boundary is not None else None), [row]


def generation_observations(family):
    """Validation data cannot generate, expand, or trim a candidate."""
    return [o for o in family['observations'] if o.get('role') != 'validation']


def mark_bridging_families(families, observations, pairs):
    """Only localized, two-camera separation removes a merge witness.

    Nested same-prompt SAM masks cannot meet reciprocal observed exclusion.
    This changes observation selection, never erases Gaussian members itself.
    """
    by_camera={}
    for o in observations:by_camera.setdefault(o['camera'],[]).append(o)
    separate={}
    for c,rows in by_camera.items():
        separate[c]=[]
        for i,a in enumerate(rows):
            for b in rows[i+1:]:
                ax=np.intersect1d(a.get('anchor_ids',[]),a['positive_ids'])
                bx=np.intersect1d(b.get('anchor_ids',[]),b['positive_ids'])
                if len(ax) and len(bx) and np.intersect1d(ax,b['negative_ids']).size and np.intersect1d(bx,a['negative_ids']).size:
                    separate[c].append((a,b,ax,bx))
    witnesses=[]
    for ca,cb in pairs:
        for a,b,ax,bx in separate.get(ca,[]):
            for x,y,xx,yx in separate.get(cb,[]):
                for x,y,xx,yx in ((x,y,xx,yx),(y,x,yx,xx)):
                    core_a=np.intersect1d(a['positive_ids'],x['positive_ids'])
                    core_b=np.intersect1d(b['positive_ids'],y['positive_ids'])
                    if len(core_a) and len(core_b) and not np.intersect1d(core_a,core_b).size:
                        witnesses.append((ca,cb,ax,bx,xx,yx))
    for f in families:
        by={o['camera']:o for o in f['observations']};found=[]
        for ca,cb,ax,bx,xx,yx in witnesses:
            if ca not in by or cb not in by:continue
            if all(np.intersect1d(anchor,by[c]['positive_ids']).size for c,anchor in ((ca,ax),(ca,bx),(cb,xx),(cb,yx))):
                found.append((ca,cb))
        f['separation_witnesses']=sorted(set(found))


def _member_array(values):
    return np.unique(np.asarray(values, dtype=np.int64))


def _bit_indices(bits):
    packed=np.frombuffer(bits.to_bytes((bits.bit_length()+7)//8,'little'),dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(packed,bitorder='little')).astype(np.int64,copy=False)


def _bits(indices):
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)>64:
        values=np.zeros(int(indices.max())+1,dtype=np.uint8)
        values[indices]=1
        return int.from_bytes(np.packbits(values,bitorder='little').tobytes(),'little')
    value = 0
    for index in indices:
        value |= 1 << int(index)
    return value


def partial_mask_domain(rows):
    """One camera vote: alternatives support foreground, not mutual negatives."""
    foreground = np.logical_or.reduce([r['mask'] & r['known'] for r in rows])
    # A mask's uncertain edge must not become background through another crop.
    possible = np.logical_or.reduce([r['mask'] & r['observed'] for r in rows])
    known = np.logical_or.reduce([r['known'] for r in rows])
    return foreground, known & ~possible


def separated_parts(observations, pairs):
    """Only reciprocal, independently seen objects constrain a part merge.

    A parent mask containing both prompts makes the separation ambiguous.
    Thus two pieces of one nested mask cannot certify two different objects.
    """
    by_camera = {}
    for o in observations:
        by_camera.setdefault(o['camera'], []).append(o)
    localized = {}
    for camera, rows in by_camera.items():
        found = {}
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                ax, bx = a['anchors'], b['anchors']
                if not ax or not bx or ax & bx:
                    continue
                if not ax <= b['negative_set'] or not bx <= a['negative_set']:
                    continue
                if any(ax & o['positive_set'] and bx & o['positive_set'] for o in rows):
                    continue
                key = (tuple(sorted(ax)), tuple(sorted(bx)))
                found[key] = (a, b)
        localized[camera] = list(found.values())
    result = {}
    for ca, cb in pairs:
        for a, b in localized.get(ca, []):
            for c, d in localized.get(cb, []):
                for c, d in ((c, d), (d, c)):
                    x = a['positive_set'] & c['positive_set']
                    y = b['positive_set'] & d['positive_set']
                    if x and y and not x & y:
                        xx, yy = _member_array(list(x)), _member_array(list(y))
                        result[(xx.tobytes(), yy.tobytes())] = (xx, yy)
    return list(result.values())


class PartEvidence:
    """Cached local observations, used by generation, selection and ownership.

    A small mask is a positive observation of a part. Its complement is not a
    whole-object boundary when another alternative observes foreground there.
    There are no model calls or evaluation inputs in this class.
    """

    def __init__(self, rt, pool, excluded=()):
        from scipy.ndimage import binary_erosion
        from .regional_evidence_runtime import cached_region_semantics
        from .observation_evidence import actual_observed_domain, coverage_foreground, coverage_counts
        self.rt = rt
        self.xyz = rt.assets.xyz_scene * rt.assets.scale_m_per_unit
        self.count = len(self.xyz)
        self.priors = rt.scale_priors
        self.classes = rt.plan['classes32']
        self.observations = []
        self.frames = {}
        self.score_cache = {}
        self.shape_cache = {}
        seen = {}
        excluded = set(excluded)
        roles = rt.plan.get('observation_roles', {})
        for path in sorted(set(pool)):
            row, arrays, _ = rt.observation(path)
            if arrays is None or row['camera_uid'] in excluded:
                continue
            camera = row['camera_uid']
            data = rt.data(camera)
            observed = np.asarray(arrays['actual_observed_pixels']
                if 'actual_observed_pixels' in arrays else arrays['observed_pixels'], bool)
            mask = arrays['sam'].astype(bool)
            actual = row.get('actual_input', {})
            unknown = rt.occlusion_unknown(camera)
            coverage = coverage_foreground(mask, actual_observed_domain(arrays, actual),
                data['ids'], data['maximum'], data['opacity'], unknown)
            role = roles.get(str(path), roles.get(camera, 'construction'))
            key = (camera, np.packbits(mask).tobytes(), np.packbits(observed).tobytes())
            if key in seen:
                # Legacy aliases can share a filtered domain but record
                # different actual RGB crops. Merge only their coverage.
                seen[key]['coverage_foreground'] |= coverage
                # A validation image never becomes construction through an alias.
                if role == 'validation':
                    seen[key]['role'] = role
                continue
            known = binary_erosion(observed, iterations=2) & data['reliable']
            known &= binary_erosion(mask, iterations=2) | binary_erosion(~mask, iterations=2)
            known &= ~np.isin(data['ids'], unknown)
            ids = data['ids']
            positive = np.union1d(np.unique(ids[known & mask]), arrays.get('alpha_ids', []))
            positive = np.setdiff1d(positive[positive >= 0], unknown).astype(np.int64)
            negative = np.unique(ids[known & ~mask]); negative = negative[negative >= 0]
            points = actual.get('positive_points_image') or [actual.get('point_image')]
            anchors = set()
            for point in points:
                if point is None:
                    continue
                x, y = np.floor(np.asarray(point) + .5).astype(int)
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and known[y, x] and mask[y, x]:
                    anchors.add(int(ids[y, x]))
            sem = cached_region_semantics(rt, camera, mask, row.get('semantics'))
            item = dict(camera=camera, path=str(path), mask=mask, known=known,
                observed=observed, role=role, positive_ids=positive,
                positive_set=set(positive.tolist()), negative_set=set(negative.tolist()),
                anchors=anchors, semantics=sem, coverage_foreground=coverage)
            self.observations.append(item); seen[key] = item
            self.frames[camera] = dict(ids=data['ids'], reliable=data['reliable'],
                positive=data['positive'], camera=rt.cameras[camera])
        validation = {o['camera'] for o in self.observations if o['role'] == 'validation'}
        for o in self.observations:
            if o['camera'] in validation:
                o['role'] = 'validation'
        self.construction = [o for o in self.observations if o['role'] != 'validation']
        self.views = sorted(self.frames)
        self.generation_views = sorted({o['camera'] for o in self.construction})
        support = np.unique(np.concatenate([o['positive_ids'] for o in self.observations])) if self.observations else np.array([], np.int64)
        pairs = rt.pairs(self.views, support) if len(support) else []
        self.pairs = pairs
        self.separation = separated_parts(self.observations, pairs)
        generation_support = np.unique(np.concatenate([o['positive_ids'] for o in self.construction])) if self.construction else np.array([], np.int64)
        self.generation_pairs = rt.pairs(self.generation_views, generation_support) if len(generation_support) else []
        self.generation_separation = separated_parts(self.construction, self.generation_pairs)
        self.domains = {}
        self.positive_counts = {}; self.negative_counts = {}
        self.coverage_counts = {}
        for camera in self.views:
            rows = [o for o in self.observations if o['camera'] == camera]
            fg, bg = partial_mask_domain(rows)
            self.domains[camera] = (fg, bg)
            ids = self.frames[camera]['ids']
            self.positive_counts[camera] = np.bincount(ids[fg & (ids >= 0)], minlength=self.count)
            self.negative_counts[camera] = np.bincount(ids[bg & (ids >= 0)], minlength=self.count)
            coverage = np.logical_or.reduce([o['coverage_foreground'] for o in rows])
            self.coverage_counts[camera] = coverage_counts(coverage, ids, self.count)
        self.positive_totals = {camera: counts.sum() for camera, counts in self.positive_counts.items()}
        self.coverage_totals = {camera: counts.sum() for camera, counts in self.coverage_counts.items()}
        self.hypotheses = self._hypotheses()

    def _hypotheses(self):
        votes = {}
        valid_views = 0
        for camera in self.views:
            vectors = [np.asarray(o['semantics']['cosines'], float) for o in self.observations
                if o['camera'] == camera and o['semantics'].get('cosines') is not None]
            if not vectors:
                continue
            # Crop alternatives cannot create extra camera votes.
            vector = np.mean(vectors, axis=0)
            top = np.argsort(-vector, kind='stable')[:2]
            for i in top:
                name = self.classes[int(i)]
                votes[name] = votes.get(name, 0.) + .5
            valid_views += 1
        return {k: v / valid_views for k, v in sorted(votes.items())} if valid_views else {}

    def violates_separation(self, members, *, construction=False):
        constraints = self.generation_separation if construction else self.separation
        return any(np.intersect1d(members, a).size and np.intersect1d(members, b).size for a, b in constraints)

    def observation_loss(self, members, *, generation=False, region=None):
        rows = []
        for camera in self.generation_views if generation else self.views:
            positive, negative = self.positive_counts[camera], self.negative_counts[camera]
            coverage = self.coverage_counts[camera]
            total = self.positive_totals[camera] if region is None else positive[region].sum()
            coverage_total = self.coverage_totals[camera] if region is None else coverage[region].sum()
            candidate = members if region is None else np.intersect1d(members, region)
            tp, fp = float(positive[candidate].sum()), float(negative[candidate].sum())
            coverage_tp = float(coverage[candidate].sum())
            if total <= 0:
                # No foreground is lack of evidence, not a perfect match.
                if fp > 0:
                    rows.append(dict(camera=camera, missing=None, background=1., tp=0., fp=fp, fn=0.))
                continue
            # Coverage changes only the missing term. Keep the old foreground
            # count in the background denominator, view eligibility, shape
            # domain and generation.
            rows.append(dict(camera=camera,
                missing=float(1 - coverage_tp / coverage_total) if coverage_total > 0 else None,
                background=fp / max(1., tp + fp), tp=tp, fp=fp, fn=float(total-tp),
                coverage_tp=coverage_tp, coverage_fn=float(coverage_total-coverage_tp)))
        missing = [r['missing'] for r in rows if r['missing'] is not None]
        if not missing:
            return dict(energy=None, missing=None, background=None, per_view=rows)
        miss = float(np.mean(missing))
        bg = float(np.mean([r['background'] for r in rows]))
        return dict(energy=(miss+bg)/2, missing=miss, background=bg, per_view=rows)

    def _shape(self, members):
        from .scannet import pca_obb
        key = members.tobytes()
        if key in self.shape_cache:
            return self.shape_cache[key]
        if len(members) < 3:
            result = (np.zeros(3), np.zeros(3, bool))
        else:
            if not hasattr(self, 'voxel_index'):
                keys = np.floor(self.xyz/.02+.5).astype(np.int64)
                self.voxel_index = np.unique(keys, axis=0, return_inverse=True)[1]
            # Keep the same first point and order as voxelize, without sorting
            # three-coordinate keys again for every candidate.
            _, first = np.unique(self.voxel_index[members], return_index=True)
            points = self.xyz[members[np.sort(first)]]
            extents, center, axes = pca_obb(points)
            order = np.argsort(extents)
            extents, axes = extents[order], axes[:, order]
            local = (points-center) @ axes
            closed = np.zeros(3, bool)
            for axis in range(3):
                if extents[axis] <= 0:
                    continue
                extrema = points[[int(np.argmin(local[:,axis])), int(np.argmax(local[:,axis]))]]
                for camera in self.views:
                    cam = self.frames[camera]['camera']
                    xy, depth = cam.project(extrema / self.rt.assets.scale_m_per_unit)
                    if not np.isfinite(xy).all() or (depth <= 0).any():
                        continue
                    ij = np.floor(xy+.5).astype(int)
                    fg, bg = self.domains[camera]
                    h,w = fg.shape
                    if not ((ij[:,0] >= 3)&(ij[:,0] < w-3)&(ij[:,1] >= 3)&(ij[:,1] < h-3)).all():
                        continue
                    direction = xy[1]-xy[0]
                    length = np.linalg.norm(direction)
                    if length < 2:
                        continue
                    direction = direction/length
                    inward = np.floor(xy + np.array([direction,-direction])*2+.5).astype(int)
                    outward = np.floor(xy + np.array([-direction,direction])*3+.5).astype(int)
                    if (fg[inward[:,1],inward[:,0]].all() and bg[outward[:,1],outward[:,0]].all()):
                        closed[axis] = True
                        break
            result = (extents, closed)
        self.shape_cache[key] = result
        return result

    def size_loss(self, members, mode):
        from .category_scale import resolve_prior
        extents, closed = self._shape(members)
        classes = self.hypotheses or {'global': 1.}
        output = []
        for name, weight in classes.items():
            resolved = resolve_prior(self.priors, name, mode)
            source = resolved['source']
            node = self.priors['global'] if source == 'global' else self.priors.get('categories', {}).get(source, self.priors.get('parents', {}).get(source))
            geometry = node.get('shrunk', node.get('raw', {})).get('geometry', {})
            penalties = []
            for i, axis in enumerate(('short', 'mid', 'long')):
                stats = geometry.get('log_extent_'+axis+'_m')
                if stats is None:
                    continue
                value = float(np.log(max(extents[i], 1e-8)))
                below = max(0., stats['q25']-value) if closed[i] else 0.
                above = max(0., value-stats['q75'])
                span = max(float(stats['q95']-stats['q05']), 1e-8)
                penalties.append(float(np.clip((below+above)/span, 0, 1)))
            if not penalties:
                # Older size-only caches use the existing diagonal statistic.
                stats = geometry['log_bbox_diag_m']; value = float(np.log(max(np.linalg.norm(extents),1e-8)))
                below = max(0.,stats['q25']-value) if closed.all() else 0.
                penalties = [float(np.clip((below+max(0.,value-stats['q75']))/max(stats['q95']-stats['q05'],1e-8),0,1))]
            output.append(dict(category=name, weight=weight, source=source, penalty=float(np.mean(penalties))))
        return dict(loss=float(sum(r['weight']*r['penalty'] for r in output)),
            extents_m=extents.tolist(), closed_axes=closed.tolist(), priors=output)

    def score(self, members, mode, *, region=None):
        members = _member_array(members)
        key = (members.tobytes(), mode, None if region is None else np.asarray(region).tobytes())
        if key in self.score_cache:
            return self.score_cache[key]
        obs = self.observation_loss(members, region=region)
        shape = self.size_loss(members, mode)
        separated = bool(self.violates_separation(members))
        energy = (obs['missing']+obs['background']+shape['loss'])/3 if obs['energy'] is not None else None
        row = dict(energy=energy, score=1-energy if energy is not None else 0.,
            missing_loss=obs['missing'], background_loss=obs['background'],
            size_penalty=shape['loss'], size_details=shape, per_view=obs['per_view'],
            separation_conflict=separated, prior_mode=mode,
            evaluation_domain='cached_observations', comparison_views=self.views)
        self.score_cache[key] = row
        return row

    def generate(self, original_rows, width=32):
        """Make one shared bank with additions, connected unions and removals.

        All raw masks seed generation. Search never reads validation masks,
        category priors, semantic classes, or evaluation labels.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        old = []; old_keys = set()
        for row in original_rows:
            members = _member_array(row['members'])
            if len(members) < 3 or members.tobytes() in old_keys:
                continue
            old_keys.add(members.tobytes()); old.append(dict(row, members=members))
        raw = [o['positive_ids'] for o in self.construction if len(o['positive_ids'])]
        if not raw:
            return old, dict(parts=0, generated=0, reason='没有可用构造前景')
        sources = raw + [r['members'] for r in old]
        union = np.unique(np.concatenate(sources))
        count = len(union)
        positions = self.xyz[union]
        index = np.full(self.count, -1, np.int64); index[union] = np.arange(count)
        # Membership signatures preserve every original candidate exactly.
        signature = np.zeros((count, (len(sources)+7)//8), np.uint8)
        for j, m in enumerate(sources):
            signature[index[m], j//8] |= np.uint8(1 << (j%8))
        _, signatures = np.unique(signature, axis=0, return_inverse=True)
        del signature
        neighbours = min(9, count)
        distances, nearest = cKDTree(positions).query(positions, k=neighbours, workers=4)
        if neighbours == 1:
            distances, nearest = distances[:,None], nearest[:,None]
        spacing = np.maximum(distances[:,-1], .002)
        edge_rows = []; dominant = np.zeros(count, bool)
        for camera in self.generation_views:
            frame = self.frames[camera]; ids = frame['ids']
            local = np.full(ids.shape, -1, np.int64)
            valid = (ids >= 0) & frame['positive']
            local[valid] = index[ids[valid]]
            dominant[local[local >= 0]] = True
            for a, b in ((local[:,:-1], local[:,1:]), (local[:-1], local[1:])):
                good = (a >= 0) & (b >= 0) & (a != b)
                if good.any():
                    edge_rows.append(np.stack((a[good], b[good]), axis=1))
        # Alpha contributors can lack a dominant pixel. Attach only measured
        # contributors to nearby supports; never invent unobserved members.
        alpha_only = np.flatnonzero(~dominant)
        if len(alpha_only) and neighbours > 1:
            edge_rows.append(np.stack((np.repeat(alpha_only, neighbours-1), nearest[alpha_only,1:].ravel()),axis=1))
        if edge_rows:
            edges = np.unique(np.sort(np.concatenate(edge_rows),axis=1),axis=0)
            length = np.linalg.norm(positions[edges[:,0]]-positions[edges[:,1]],axis=1)
            edges = edges[(edges[:,0] != edges[:,1]) & (length <= 3*np.maximum(spacing[edges[:,0]],spacing[edges[:,1]]))]
        else:
            edges = np.empty((0,2),np.int64)
        same = edges[signatures[edges[:,0]] == signatures[edges[:,1]]]
        graph = coo_matrix((np.ones(len(same),bool),(same[:,0],same[:,1])),shape=(count,count)).tocsr()
        part_count, labels = connected_components(graph, directed=False)
        groups = np.argsort(labels, kind='stable'); breaks = np.flatnonzero(np.diff(labels[groups]))+1
        parts = [union[g] for g in np.split(groups,breaks)]
        # connected_components labels are contiguous; order follows labels.
        raw_signature = np.zeros((part_count,len(raw)),bool)
        for j,m in enumerate(raw):
            raw_signature[np.unique(labels[index[m]]),j] = True
        view_support = np.zeros((part_count,len(self.generation_views)),bool)
        for j,o in enumerate([o for o in self.construction if len(o['positive_ids'])]):
            view_support[:,self.generation_views.index(o['camera'])] |= raw_signature[:,j]
        pairs = np.unique(np.sort(labels[edges],axis=1),axis=0) if len(edges) else np.empty((0,2),np.int64)
        pairs = pairs[pairs[:,0] != pairs[:,1]]
        compatible = np.zeros(len(pairs),bool)
        # Avoid an edge-by-mask dense tensor for large images.
        for start in range(0,len(pairs),10000):
            pp = pairs[start:start+10000]
            cooccur = np.any(raw_signature[pp[:,0]] & raw_signature[pp[:,1]],axis=1)
            for ca,cb in self.generation_pairs:
                a,b = self.generation_views.index(ca),self.generation_views.index(cb)
                cooccur |= (view_support[pp[:,0],a]&view_support[pp[:,1],b]) | (view_support[pp[:,0],b]&view_support[pp[:,1],a])
            compatible[start:start+len(pp)] = cooccur
        pairs = pairs[compatible]
        adjacency = [set() for _ in parts]
        for a,b in pairs:
            adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
        region_graph = coo_matrix((np.ones(len(pairs),bool),(pairs[:,0],pairs[:,1])),shape=(part_count,part_count)).tocsr()
        _, components = connected_components(region_graph,directed=False)
        positive_parts = raw_signature.any(axis=1)
        positive_bits = _bits(np.flatnonzero(positive_parts))
        components_bits = {}
        for label in np.unique(components):
            components_bits[int(label)] = _bits(np.flatnonzero((components==label)&positive_parts))
        constraints = []
        for a,b in self.generation_separation:
            ai,bi = index[a],index[b]; ai,bi = ai[ai>=0],bi[bi>=0]
            constraints.append((_bits(np.unique(labels[ai])),_bits(np.unique(labels[bi]))))
        def valid(bits):
            return not any(bits&a and bits&b for a,b in constraints)
        gp=[];gn=[]
        for camera in self.generation_views:
            gp.append(np.bincount(labels,weights=self.positive_counts[camera][union],minlength=part_count))
            gn.append(np.bincount(labels,weights=self.negative_counts[camera][union],minlength=part_count))
        gp,gn = np.asarray(gp),np.asarray(gn)
        totals=gp.sum(axis=1); observed=totals>0
        background_parts = (gn.sum(axis=0)>0)&~positive_parts
        background_bits = _bits(np.flatnonzero(background_parts))
        adjacent_bits = [_bits(sorted(a)) for a in adjacency]
        loss_cache = {}
        retained_losses = {}
        cache_bytes = (part_count+7)//8
        def loss(bits, counts=None):
            cache_key = bits.to_bytes(cache_bytes, 'little')
            if cache_key in retained_losses:
                return retained_losses[cache_key]
            if cache_key not in loss_cache:
                if not bits or not observed.any() or not valid(bits):
                    loss_cache[cache_key]=float('inf')
                else:
                    if counts is None:
                        indices = _bit_indices(bits)
                        tp=gp[:,indices].sum(axis=1);fp=gn[:,indices].sum(axis=1)
                    else:
                        tp,fp=counts
                    recall_loss=1-np.divide(tp,totals,out=np.zeros_like(tp),where=totals>0)
                    precision_loss=np.divide(fp,tp+fp,out=np.zeros_like(fp),where=tp+fp>0)
                    loss_cache[cache_key]=float((recall_loss[observed].mean()+precision_loss[observed].mean())/2)
            return loss_cache[cache_key]
        def encode(m):
            return _bits(np.unique(labels[index[m]]))
        def additions(state, border, tp, fp):
            indices=_bit_indices(border)
            candidates=[state|(1<<int(p)) for p in indices]
            # Integer hashes collapse many single-part changes onto the same
            # buckets. Byte keys preserve exact equality without those chains.
            cache_keys=[bits.to_bytes(cache_bytes, 'little') for bits in candidates]
            fresh=[i for i,bits in enumerate(candidates) if cache_keys[i] not in loss_cache and cache_keys[i] not in retained_losses]
            if fresh:
                pp=indices[fresh]
                positive=tp[:,None]+gp[:,pp];negative=fp[:,None]+gn[:,pp]
                missing=1-np.divide(positive,totals[:,None],out=np.zeros_like(positive),where=totals[:,None]>0)
                background=np.divide(negative,positive+negative,out=np.zeros_like(negative),where=positive+negative>0)
                # Contiguous camera rows retain the scalar mean's summation order.
                values=(missing[observed].T.copy().mean(axis=1)+background[observed].T.copy().mean(axis=1))/2
                for i,value in zip(fresh,values):
                    bits=candidates[i]
                    loss_cache[cache_keys[i]]=float(value) if observed.any() and valid(bits) else float('inf')
            return candidates
        seeds = list(dict.fromkeys(encode(m) for m in sources if len(m)>=3))
        retained = {bits.to_bytes(cache_bytes, 'little'):bits for bits in seeds}
        retained_losses.update({key:loss(bits) for key,bits in retained.items()})
        loss_cache.clear()
        def search(selected_seeds, progress=True):
            rounds=0
            for searches,initial in enumerate(selected_seeds,1):
                beam=[initial];seen={initial.to_bytes(cache_bytes, 'little')}
                best=loss(initial)
                while beam:
                    proposals={}
                    def propose(bits):
                        proposals[bits.to_bytes(cache_bytes, 'little')]=bits
                    for state in beam:
                        chosen=_bit_indices(state)
                        tp=gp[:,chosen].sum(axis=1);fp=gn[:,chosen].sum(axis=1)
                        border=0
                        for p in chosen:
                            border |= adjacent_bits[int(p)]
                        border &= positive_bits & ~state
                        # Add individual boundary parts and whole connected support.
                        singles = additions(state,border,tp,fp)
                        for bits in sorted(singles,key=lambda b:(loss(b),b))[:width]:
                            propose(bits)
                        for component in np.unique(components[chosen]):
                            propose(state|components_bits[int(component)])
                        if state&background_bits:
                            propose(state&~background_bits)
                            for p in _bit_indices(state&background_bits):
                                candidate=state&~(1<<int(p))
                                loss(candidate,(tp-gp[:,p],fp-gn[:,p]))
                                propose(candidate)
                    proposals={key:bits for key,bits in proposals.items() if key not in seen}
                    seen.update(proposals)
                    beam=sorted((b for b in proposals.values() if b and valid(b)),key=lambda b:(loss(b),b))[:width]
                    retained.update({bits.to_bytes(cache_bytes, 'little'):bits for bits in beam});rounds+=1
                    retained_losses.update({bits.to_bytes(cache_bytes, 'little'):loss(bits) for bits in beam})
                    # Discarded proposal scores can be recomputed exactly. Retaining
                    # them across every seed exhausts memory for large objects.
                    loss_cache.clear()
                    if not beam or loss(beam[0]) >= best-1e-12:
                        break
                    best=loss(beam[0])
                if progress and (searches==1 or searches%10==0 or searches==len(selected_seeds)):
                    print('部件搜索',searches,'/',len(selected_seeds),'保留组合',len(retained),flush=True)
            return rounds

        # Each seed has its own beam and visited set. Forked workers share the
        # read-only observation arrays; their unions are sorted identically below.
        import multiprocessing as mp
        import os
        from queue import Empty
        workers=min(12,max(1,(os.cpu_count() or 1)//2)) if len(seeds)>=64 and 'fork' in mp.get_all_start_methods() else 1
        if workers==1:
            rounds_total=search(seeds)
        else:
            context=mp.get_context('fork');results=context.Queue()
            groups=[seeds[i::workers] for i in range(workers)]
            def work(group):
                try:
                    rounds=search(group,False)
                    values=[(bits,retained_losses[key]) for key,bits in retained.items()]
                    results.put((len(group),rounds,values,None))
                except BaseException:
                    import traceback
                    results.put((0,0,[],traceback.format_exc()))
            processes=[context.Process(target=work,args=(group,)) for group in groups]
            for process in processes:process.start()
            rounds_total=0;finished=0;received=0
            try:
                while received<len(processes):
                    try:completed,rounds,values,error=results.get(timeout=1)
                    except Empty:
                        if any(p.exitcode not in (None,0) for p in processes):
                            raise RuntimeError('A part search worker exited before returning its candidates')
                        continue
                    if error:raise RuntimeError(error)
                    for bits,value in values:
                        key=bits.to_bytes(cache_bytes,'little')
                        retained[key]=bits;retained_losses[key]=value
                    received+=1;finished+=completed;rounds_total+=rounds
                    print('完成搜索起点',finished,'/',len(seeds),'保留组合',len(retained),flush=True)
            finally:
                for process in processes:
                    if process.is_alive():process.terminate()
                for process in processes:process.join()
                results.close()
        result=list(old);keys=set(old_keys);generated=0
        for bits in sorted(retained.values(),key=lambda b:(loss(b),b)):
            members=np.sort(np.concatenate([parts[i] for i in _bit_indices(bits)]))
            if len(members)<3 or members.tobytes() in keys:
                continue
            # Distinct part bitsets have distinct members because the parts
            # are disjoint. Only duplication with original rows needs checking.
            generated+=1
            result.append(dict(id='assembled-'+str(generated),kind='assembled',members=members,
                paths=[],generation_loss=loss(bits) if np.isfinite(loss(bits)) else None))
        self.part_summary=dict(parts=part_count,links=len(pairs),generation_views=self.generation_views,
            seed_count=len(seeds),search_rounds=rounds_total,generated=generated,
            separation_constraints=len(constraints),original_candidates=len(old))
        return result,self.part_summary
