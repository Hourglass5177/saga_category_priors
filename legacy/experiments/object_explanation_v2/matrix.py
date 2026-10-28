"""Frozen paired predictions. This module never imports the GT evaluators."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from replay_common_geometry import GeometryReplay, ROOT
from run_effective_repair import read, save, slug
from category_priors.regional_evidence_assembly import assemble_selected
from category_priors.regional_evidence_runtime import object_bank

OUT=Path('/saga-validation/object-explanation-v2-20261013')
SOURCE=ROOT/'object-explanation-semantic-v2-20260919/before'
INCUMBENT=ROOT/'regional-decision-query-neutral-v2/after'
CONDITIONS={'R0':'object-explanation-v1','R1':'object-explanation-v2',
            'R2':'object-explanation-v1','R3':'object-explanation-v2'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PairedRuntime(GeometryReplay):
    def scene(self,sid):
        if getattr(self,'sid',None)==sid:return
        super().scene(sid)
        self.data_cache.clear();self.obs_cache.clear();self.descriptor_cache.clear();self.occluded_cache.clear()
        self.scale_priors=read(self.plan['scale_priors'])
        if self.scale_priors.get('provenance',{}).get('splits')!=['train']:raise ValueError('train-only priors required')
        # Some frozen tail contributor maps were carried by directory links,
        # rather than explicitly listed in the old plan. Reuse those exact maps.
        for root in (SOURCE/'category',SOURCE/'global',self.reference,self.shared):
            for camera in self.cameras:
                f=root/'contributors'/sid/(slug(camera)+'.npz')
                if f.exists():self.plan['contributor_files'].setdefault(camera,dict(path=str(f),kind='old_npz'))

    def classify(self,view,mask):
        key=hashlib.blake2b(mask.tobytes(),digest_size=16).hexdigest()
        f=OUT/'model-cache/semantics'/slug(view)/(key+'.json')
        if f.exists():return read(f)
        return super().classify(view,mask)


def contexts(mode):
    source=SOURCE/mode;plan=read(source/'plan.json');rows=[]
    for case in plan['local_cases']:
        rows.append(dict(kind='local',name=case['case_id'],sid=case['scene_id'],uid=case['candidate_uid'],
            bank=str(source/'local'/case['case_id']/'bank.json'),
            relative='local/'+case['case_id'],excluded=[v['camera_uid'] for v in case['views'][2:]]))
    for file in sorted(source.glob('tail-cache-replay/*/banks/*/bank.json')):
        bank=read(file);sid=bank['uid'].split(':')[0]
        panel=ROOT/'core-v7'/mode/'diagnostic-scenes'/sid/'panels.json'
        p=read(panel).get(bank['uid'],{}) if panel.exists() else {}
        rows.append(dict(kind='tail',name=file.parent.name,sid=sid,uid=bank['uid'],bank=str(file),
            relative=str(file.parent.relative_to(source)),excluded=[p['heldout']] if p.get('heldout') else []))
    assert len(rows)==15
    return rows


def setup(condition,mode):
    dest=OUT/condition/mode;dest.mkdir(parents=True,exist_ok=True)
    plan=dict(read(SOURCE/mode/'plan.json'),selector=CONDITIONS[condition],
        object_verification_output=None,regional_verification_output=None,
        fixed_source=str(SOURCE/mode),condition=condition,
        object_evidence_revision='paired-shared-explanation-20261013',observation_roles={})
    if condition in ('R2','R3'):
        answers=read(OUT/'feedback-manifest.json')
        plan['observation_roles']=answers['roles']
        plan['contributor_files'].update(answers.get('contributor_files',{}))
    existing=dest/'plan.json'
    if existing.exists() and read(existing)!=plan:raise ValueError('Changed plan needs a new output directory')
    save(existing,plan)
    # New cached contributors are shared; original assets remain read-only.
    for name in ('contributors','semantics'):
        target=OUT/'model-cache'/name;target.mkdir(parents=True,exist_ok=True)
        link=dest/name
        if not link.exists():link.symlink_to(target,target_is_directory=True)
    return PairedRuntime(dest)


def freeze():
    files={};cohort={}
    for mode in ('category','global'):
        cohort[mode]=contexts(mode)
        for row in cohort[mode]:files[row['bank']]=sha(row['bank'])
        files[str(SOURCE/mode/'plan.json')]=sha(SOURCE/mode/'plan.json')
        for sid in sorted({r['sid'] for r in cohort[mode]}):
            for kind in ('local','tail'):
                f=baseline(mode,sid,kind);files[str(f)]=sha(f)
    payload=dict(cohort=cohort,inputs=files,conditions=CONDITIONS,seed=0,
        thresholds={'category':.6455128233412062,'global':.6377841788188796},
        inference_gt_reads=0,max_feedback_rounds=1,new_generation_quantile='q50')
    file=OUT/'frozen-inputs.json'
    if file.exists() and read(file)!=payload:raise ValueError('Frozen inputs changed')
    save(file,payload)


def baseline(mode,sid,kind):
    return INCUMBENT/mode/('local-scenes/'+sid+'/scene.json' if kind=='local' else
        'tail-cache-replay/'+sid+'/scene/scene.json')


def run(condition,mode):
    freeze();rt=setup(condition,mode);rows=contexts(mode);completed=[]
    answers=read(OUT/'feedback-manifest.json') if condition in ('R2','R3') else None
    for sid in sorted({r['sid'] for r in rows}):
        rt.scene(sid)
        for kind in ('local','tail'):
            banks={};expanded={};excluded={}
            for context in (r for r in rows if r['sid']==sid and r['kind']==kind):
                old=read(context['bank']);uid=old['uid'];paths=list(old['reference_pool']);views=list(old['views'])
                response=(answers or {}).get('contexts',{}).get(mode+':'+context['relative'],{})
                paths+=response.get('paths',[]);views=sorted(set(views+response.get('views',[])))
                if set(views)&set(context['excluded']):raise ValueError('Heldout camera in evidence')
                metadata=dict(baseline_id=old['baseline_id'],frozen_bank=context['bank'],
                    condition=condition,feedback_status=response.get('status','original_observations'))
                dest=rt.out/context['relative']
                if answers is not None and not response.get('paths') and not (dest/'bank.json').exists():
                    control=OUT/('R0' if condition=='R2' else 'R1')/mode/context['relative']
                    cached=dict(read(control/'bank.json'),**metadata,cpu_reuse_from=str(control/'bank.json'))
                    save(dest/'bank.json',cached)
                    for name in ('reference.json','selection.json'):
                        if (control/name).exists():save(dest/name,read(control/name))
                bank=object_bank(rt,uid,rt.rows_from_bank(old),old['pool'],views,dest,metadata,paths)
                banks[uid]=bank;expanded[uid]=bank;excluded[uid]=context['excluded']
                if response.get('generated_rows'):
                    generated=[]
                    for row in response['generated_rows']:
                        with np.load(row['members_file']) as z:m=z['members'].copy()
                        generated.append(dict(row,members=m))
                    expanded[uid]=object_bank(rt,uid,rt.rows_from_bank(old)+generated,
                        old['pool']+response.get('generation_paths',[]),views,dest/'expanded',metadata,paths)
                completed.append(dict(context=context['relative'],uid=uid,selected=bank['selected_id'],
                    candidates=len(bank['candidates']),expanded_candidates=len(expanded[uid]['candidates']),
                    feedback_status=metadata['feedback_status']))
            start=read(baseline(mode,sid,kind))
            scene_dir=rt.out/('local-scenes' if kind=='local' else 'tail-scenes')
            assemble_selected(rt,banks,scene_dir/(sid+'-pure'),baseline=start,excluded_views=excluded)
            assemble_selected(rt,expanded,scene_dir/(sid+'-composed'),baseline=start,excluded_views=excluded,include_regional=True)
    save(rt.out/'predictions-complete.json',dict(complete=len(completed)==15,objects=completed,
        fixed_baseline=True,evaluation_read=False,model_calls=0))
    print('PREDICTIONS COMPLETE',condition,mode,len(completed),flush=True)


def run_parts(output):
    """One CPU-only paired run using the complete saved observation pool."""
    from category_priors.regional_evidence_runtime import part_banks
    from category_priors.multiview_repair_experiment import ids_file
    output=Path(output)
    if (output/'predictions-complete.json').exists():
        print('固定样本预测已经完成',output,flush=True);return
    roles=read(OUT/'feedback-manifest.json')['roles']
    plan=dict(read(OUT/'R3/global/plan.json'),observation_roles=roles,
        prior_mode='global',object_verification_output=None,regional_verification_output=None)
    output.mkdir(parents=True,exist_ok=True)
    save(output/'plan.json',plan)
    rt=PairedRuntime(output)
    if not (output/'contributors').exists():
        (output/'contributors').symlink_to(OUT/'model-cache/contributors',target_is_directory=True)
    cohort={m:contexts(m) for m in ('category','global')}
    canonical=lambda u:u.split(':B0:')[0]+':B0:'+str(int(u.split(':B0:')[1])) if ':B0:' in u else u
    excluded={}
    for rows in cohort.values():
        for c in rows:excluded.setdefault(canonical(c['uid']),set()).update(c['excluded'])
    local_rows=cohort['global'];completed=[]
    for sid in sorted({c['sid'] for c in local_rows}):
        rt.scene(sid)
        for kind in ('local','tail'):
            start=read(baseline('global',sid,kind));banks={'category':{},'global':{}};evidence={};forbidden={}
            for c in (c for c in local_rows if c['sid']==sid and c['kind']==kind):
                print('开始组装',c['relative'],flush=True)
                uid=c['uid'];skip=excluded[canonical(uid)];rows=[];pool=set();views=set();path_views={}
                for mode in ('category','global'):
                    cc=next(x for x in cohort[mode] if x['relative']==c['relative'])
                    file=OUT/'R3'/mode/cc['relative']/'bank.json'
                    if (file.parent/'expanded/bank.json').exists():file=file.parent/'expanded/bank.json'
                    bank=read(file);pool.update(bank['reference_pool'])
                    for r in bank['candidates']:
                        paths=r.get('paths',[]);allowed=True
                        for path in paths:
                            if path not in path_views:path_views[path]=read(Path(path)/'observation.json')['camera_uid']
                            if path_views[path] in skip or roles.get(path)=='validation':allowed=False
                        if allowed:rows.append(dict(r,members=ids_file(r['members_file'])))
                filtered=[]
                for path in sorted(pool):
                    camera=path_views.setdefault(path,read(Path(path)/'observation.json')['camera_uid'])
                    if camera not in skip:filtered.append(path);views.add(camera)
                initial=rt.actual_for(start,'B0:'+str(int(uid.rsplit(':',1)[1])) if ':B0:' in uid else uid)
                destinations={mode:output/mode/c['relative'] for mode in banks}
                built,context=part_banks(rt,uid,rows,filtered,skip,output/'shared'/c['relative'],destinations,
                    baseline_members=initial)
                for mode in banks:banks[mode][uid]=built[mode]
                evidence[uid]=context;forbidden[uid]=sorted(skip)
                completed.append(dict(c,excluded=sorted(skip),views=sorted(views),
                    shared_bank=str(output/'shared'/c['relative']/'bank.json'),
                    baseline_scene=str(baseline('global',sid,kind))))
                print('部件组装完成',uid,context.part_summary if hasattr(context,'part_summary') else {},flush=True)
            for mode in banks:
                dest=output/mode/('local-scenes' if kind=='local' else 'tail-scenes')/sid
                rt.mode=mode
                assemble_selected(rt,banks[mode],dest,baseline=start,excluded_views=forbidden,
                    part_evidence=evidence,prior_mode=mode,classify=False)
                print('场景归属完成',mode,sid,kind,flush=True)
            del evidence,banks
    save(output/'predictions-complete.json',dict(complete=len(completed)==15,contexts=completed,
        modes=['category','global'],shared_candidate_pool=True,common_start='previous_global_start',
        model_calls=0,evaluation_read=False,classification_requested=False))
    print('固定样本预测完成',len(completed),output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--conditions',nargs='+',default=['R0','R1'])
    p.add_argument('--modes',nargs='+',default=['category','global'])
    p.add_argument('--assemble-parts',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.assemble_parts:
        if args.output is None:p.error('--assemble-parts requires --output')
        run_parts(args.output)
    else:
        for condition in args.conditions:
            for mode in args.modes:run(condition,mode)
