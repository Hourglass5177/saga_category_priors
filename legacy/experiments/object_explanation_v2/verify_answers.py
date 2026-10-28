"""Actual raw answers must reproduce frozen library selection and joint writeback."""
from pathlib import Path
import numpy as np
from matrix import OUT,SOURCE,contexts,PairedRuntime,baseline
from run_effective_repair import read,save
from category_priors.regional_evidence_runtime import object_observation,preview_object_answer
from category_priors.decision_verification import content_id
from category_priors.multiview_repair_experiment import ids_file


def main():
    manifest=read(OUT/'feedback-manifest.json');rows=[]
    for condition in ('R2','R3'):
        for mode in ('category','global'):
            rt=PairedRuntime(OUT/condition/mode);cohort=contexts(mode)
            for c in cohort:
                answer=manifest['contexts'][mode+':'+c['relative']]
                if not answer.get('paths'):continue
                rt.scene(c['sid']);old=read(c['bank']);actual=read(rt.out/c['relative']/'bank.json')
                trial=dict(old,views=actual['views']);observations=[]
                for path in answer['paths']:
                    row=read(Path(path)/'observation.json')
                    with np.load(Path(path)/'prediction.npz') as z:mask=z['sam'].copy();observed=z['actual_observed_pixels'].copy()
                    observations.append(object_observation(rt,row['camera_uid'],mask,observed,path,
                        row['actual_input']['positive_points_image'],row['semantics']))
                companions={o['uid']:read(rt.out/o['relative']/'bank.json') for o in cohort if o['sid']==c['sid'] and o['kind']==c['kind'] and o['uid']!=c['uid']}
                excluded={o['uid']:o['excluded'] for o in cohort if o['sid']==c['sid'] and o['kind']==c['kind']}
                preview=preview_object_answer(rt,trial,read(baseline(mode,c['sid'],c['kind'])),observations,
                    excluded_views=excluded,companion_banks=companions)
                chosen=next(r for r in actual['candidates'] if r['id']==actual['selected_id'])
                scene=read(rt.out/('local-scenes' if c['kind']=='local' else 'tail-scenes')/(c['sid']+'-pure')/'scene.json')
                real=dict(selected_members=content_id(ids_file(chosen['members_file'])),actual_members=content_id(rt.actual_for(scene,c['uid'])))
                match=all(preview[k]==v for k,v in real.items())
                rows.append(dict(condition=condition,mode=mode,context=c['relative'],match=match,preview=preview,actual=real))
                print('ACTUAL ANSWER REPLAY',condition,mode,c['relative'],match,flush=True)
                expanded=read(rt.out/c['relative']/'expanded/bank.json')
                xtrial=dict(trial,candidates=expanded['candidates'],assembly_candidates=[],identity_candidates=[])
                xcompanions={}
                for o in cohort:
                    if o['sid']!=c['sid'] or o['kind']!=c['kind'] or o['uid']==c['uid']:continue
                    file=rt.out/o['relative']/'expanded/bank.json'
                    xcompanions[o['uid']]=read(file if file.exists() else rt.out/o['relative']/'bank.json')
                xp=preview_object_answer(rt,xtrial,read(baseline(mode,c['sid'],c['kind'])),observations,
                    excluded_views=excluded,companion_banks=xcompanions,writeback_include_regional=True)
                xr=next(r for r in expanded['candidates'] if r['id']==expanded['selected_id'])
                xs=read(rt.out/('local-scenes' if c['kind']=='local' else 'tail-scenes')/(c['sid']+'-composed')/'scene.json')
                truth=dict(selected_members=content_id(ids_file(xr['members_file'])),actual_members=content_id(rt.actual_for(xs,c['uid'])))
                equal=all(xp[k]==v for k,v in truth.items())
                rows.append(dict(condition=condition,mode=mode,context=c['relative'],bank='expanded',match=equal,preview=xp,actual=truth))
                print('EXPANDED ANSWER REPLAY',condition,mode,c['relative'],equal,flush=True)
    save(OUT/'actual-answer-equivalence.json',dict(rows=rows,all_match=all(r['match'] for r in rows),gt_reads=0))
    if not all(r['match'] for r in rows):raise ValueError('Preview/actual writeback mismatch')


if __name__=='__main__':main()
