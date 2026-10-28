"""Freeze construction-only G0/G2 libraries before any validation selection."""
from pathlib import Path
import hashlib
import numpy as np
from matrix import OUT,contexts,setup
from queries import physical
from run_effective_repair import read,save,slug
from category_priors.regional_evidence_runtime import object_observations
from category_priors.shared_object_explanation import evidence_rank
from category_priors.regional_evidence import compose_observed_regions
from category_priors.multiview_repair_experiment import ids_file


def main():
    requests=read(OUT/'verification-requests.json');byuid={r['uid']:r for r in requests['requests']}
    result=dict(roles={},contexts={},contributor_files={},generation_uses_validation=False)
    for file in (OUT/'model-cache/contributors').glob('*/*.npz'):
        # These cache files are also found through runtime's shared output link.
        pass
    for mode in ('category','global'):
        rt=setup('R1',mode)
        for context in contexts(mode):
            uid=physical(context['uid']);r=byuid.get(uid);key=mode+':'+context['relative']
            receipt=OUT/'answers'/slug(uid)/'result.json'
            if r is None or not receipt.exists():
                reason=next((s['reason'] for s in requests['skipped'] if s['uid']==uid),'budget_not_executed')
                result['contexts'][key]=dict(status=reason);continue
            answer=read(receipt)
            if not answer['complete']:raise ValueError('Unpaired source')
            rt.scene(context['sid']);old=read(context['bank']);gpaths=answer['generation'][mode];vpaths=answer['validation']
            if any(v in context['excluded'] for v in answer['views']):raise ValueError('Evaluation leak')
            for path in gpaths:result['roles'][path]='generation'
            for path in vpaths:result['roles'][path]='validation'
            paths=sorted(set(old['reference_pool']+gpaths));views=sorted(set(old['views']+[r['generation']]))
            obs,families,_=object_observations(rt,paths,views)
            # One best observation-only construction explanation per raw G mask.
            # All raw masks remain available as alternative evidence to R2/R3.
            selected={}
            for path in gpaths:
                choices=[f for f in families if any(path in o.get('origins',[o['path']]) for o in f['observations'])]
                if choices:
                    f=min(choices,key=evidence_rank);selected[f['key']]=f
            generated=[];seen=set();dest=OUT/'generated'/mode/slug(context['uid'])/context['kind'];dest.mkdir(parents=True,exist_ok=True)
            original=next(c for c in old['candidates'] if c['id']==old['baseline_id']);base=ids_file(original['members_file'])
            for f in selected.values():
                generation_paths=[o['path'] for o in f['observations']]
                assert not set(generation_paths)&set(vpaths)
                for rule,m in rt.family_members(generation_paths,f['core_ids']).items():
                    composed,decisions=compose_observed_regions(base,m,f['observations'],f['pairs'],
                        [rt.data(o['camera'])['ids'] for o in f['observations']])
                    for kind,members in [('new',m),('regional_repair',composed)]:
                        members=np.unique(members).astype(np.int64)
                        digest=hashlib.sha256(members.tobytes()).hexdigest()
                        if len(members)<3 or digest in seen:continue
                        seen.add(digest);name='feedback-'+kind+'-'+rule+'-'+digest[:12];file=dest/(name+'.npz')
                        np.savez_compressed(file,members=members)
                        generated.append(dict(id=name,kind=kind,members_file=str(file),member_count=len(members),
                            paths=generation_paths,rule=rule,branch='q50-feedback',
                            construction_family=list(f['key']),generation_views=views,validation_used=False))
            result['contexts'][key]=dict(status='paired_feedback_complete',paths=gpaths+vpaths,views=answer['views'],
                generation_paths=gpaths,generated_rows=generated,receipt=str(receipt),new_raw_masks=len(gpaths)+len(vpaths))
            print('FROZEN GENERATION',key,len(generated),flush=True)
    save(OUT/'feedback-manifest.json',result)


if __name__=='__main__':main()
