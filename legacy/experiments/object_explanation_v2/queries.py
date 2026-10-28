"""Prepare physical-source questions and validate actual decision counterfactuals."""
import argparse
import itertools
from pathlib import Path
import numpy as np

from matrix import OUT, SOURCE, PairedRuntime, contexts, setup, baseline
from run_effective_repair import read,save,slug
from category_priors.multiview_repair_experiment import ids_file
from category_priors.regional_evidence_runtime import object_observations,object_observation,preview_object_answer
from category_priors.shared_object_explanation import shared_family
from category_priors.decision_verification import positions,best_shared_point,content_id
from category_priors.object_verification.observation import cameras_independent


def physical(uid):
    if ':B0:' in uid:return uid.split(':B0:')[0]+':B0:'+str(int(uid.split(':B0:')[1]))
    return uid


def prepare():
    grouped={}
    for mode in ('global','category'):
        for c in contexts(mode):grouped.setdefault(physical(c['uid']),[]).append(dict(c,mode=mode))
    rt=setup('R1','global');requests=[];skipped=[]
    for uid,group in sorted(grouped.items()):
        sid=group[0]['sid'];rt.scene(sid)
        forbidden=set(v for c in group for v in c['excluded']);used=set();allrows=[]
        for c in group:
            b=read(c['bank']);used.update(b['views'])
            for path in sorted(set(p for r in b['candidates'] for p in r.get('paths',[]))):
                row=read(Path(path)/'observation.json');used.add(row['camera_uid'])
        context=next((c for c in group if c['mode']=='global' and c['kind']=='local'),group[0])
        bank=read(OUT/'R1'/context['mode']/context['relative']/'bank.json')
        byid={r['id']:r for r in bank['candidates']};winner=byid[bank['selected_id']]
        w=ids_file(winner['members_file']);rivals=[]
        for cid in bank['ranked_ids']:
            r=byid[cid];m=ids_file(r['members_file'])
            if not np.array_equal(w,m):rivals.append((r,m))
            if len(rivals)==3:break
        if not rivals:
            skipped.append(dict(uid=uid,reason='no_distinct_member_proposal'));continue
        # The largest top-three material disagreement is observable query utility,
        # not an oracle-based ranking of expected correctness.
        rival,c=max(rivals,key=lambda x:(len(np.setxor1d(w,x[1])),x[0]['id']))
        delta=np.setxor1d(w,c);anchor=np.intersect1d(w,c)
        if not len(anchor):anchor=w.copy()
        if not len(anchor):
            skipped.append(dict(uid=uid,reason='no_projectable_provisional_support'));continue
        support=np.union1d(anchor,delta);camera_rows=[]
        for v,cam in sorted(rt.cameras.items()):
            if v in forbidden or v in used:continue
            xy,z=cam.project(rt.assets.xyz_scene[support]);ok=np.isfinite(xy).all(axis=1)&(z>0)&(xy[:,0]>2)&(xy[:,0]<cam.width-3)&(xy[:,1]>2)&(xy[:,1]<cam.height-3)
            visible=support[ok];d=np.intersect1d(visible,delta);a=np.intersect1d(visible,anchor)
            if not len(d) or not len(a):continue
            geometry=rt.camera_geometry(v,support)
            if geometry is not None:camera_rows.append((len(d),len(a),v,geometry,visible))
        camera_rows=sorted(camera_rows,key=lambda x:(-x[0],-x[1],x[2]))[:16]
        pairs=[]
        for a,b in itertools.combinations(camera_rows,2):
            if not cameras_independent(a[3],b[3]):continue
            common=np.intersect1d(a[4],b[4]);n=len(np.intersect1d(common,delta))
            k=len(np.intersect1d(common,anchor))
            if n and k:pairs.append((-n,-k,a[2],b[2]))
        if not pairs:
            skipped.append(dict(uid=uid,reason='no_independent_nonconstruction_camera_pair'));continue
        _,_,generation,validation=min(pairs)
        obs,fs,trace=object_observations(rt,bank['reference_pool'],bank['views']);f=shared_family(fs)
        signatures=[np.asarray(o['semantics']['cosines']) for o in (f['observations'] if f else obs)
                    if o.get('semantics',{}).get('cosines') is not None]
        hypothesis=rt.plan['classes32'][int(np.argmax(np.mean(signatures,axis=0)))] if signatures else None
        request=dict(uid=uid,sid=sid,contexts=group,context=context,bank=str(OUT/'R1'/context['mode']/context['relative']/'bank.json'),
            winner=winner['members_file'],challenger=rival['members_file'],generation=generation,validation=validation,
            excluded=sorted(forbidden),construction_views=sorted(used),hypothesis=hypothesis,
            anchor_ids=anchor.tolist(),region_ids=delta.tolist(),camera_roles={generation:'generation',validation:'validation'},
            id=slug(uid),potential_visible_members=-min(pairs)[0])
        requests.append(request)
    requests.sort(key=lambda r:(-r['potential_visible_members'],r['uid']))
    save(OUT/'query-preparation.json',dict(requests=requests,skipped=skipped,model_calls=0))
    print('QUERY PREPARATION',len(requests),'skipped',len(skipped),flush=True)


def preflight():
    preparation=read(OUT/'query-preparation.json');rt=setup('R1','global');requests=[];skipped=list(preparation['skipped'])
    for r in preparation['requests']:
        rt.scene(r['sid']);bank=read(r['bank']);views=[r['generation'],r['validation']]
        try:data=[rt.data(v) for v in views]
        except (AttributeError,FileNotFoundError) as error:
            skipped.append(dict(uid=r['uid'],reason='visibility_unavailable',detail=str(error)));continue
        allowed=[d['reliable']&~np.isin(d['ids'],rt.occlusion_unknown(v)) for v,d in zip(views,data)]
        pa=best_shared_point([positions(d['ids'],a,r['anchor_ids']) for d,a in zip(data,allowed)],r['anchor_ids'])
        pb=best_shared_point([positions(d['ids'],a,r['region_ids']) for d,a in zip(data,allowed)],r['region_ids'])
        if pa is None or pb is None:
            skipped.append(dict(uid=r['uid'],reason='no_visible_A_B_pair_after_occlusion'));continue
        r.update(a_id=pa['id'],b_id=pb['id'],a_xy=pa['xy'],b_xy=pb['xy'])
        responses={};extended=dict(bank,views=sorted(set(bank['views']+views)))
        context=r['context'];kind=context['kind'];scene_dir='local-scenes' if kind=='local' else 'tail-scenes'
        scene=read(baseline(context['mode'],r['sid'],kind))
        old_roles=dict(rt.plan.get('observation_roles',{}));rt.plan['observation_roles']={views[1]:'validation'}
        for name,path in [('winner',r['winner']),('challenger',r['challenger'])]:
            members=ids_file(path);answers=[]
            for i,(v,d,a) in enumerate(zip(views,data,allowed)):
                mask=rt.project(v,members)
                for endpoint,xy in zip(('a','b'),(pa['xy'][i],pb['xy'][i])):
                    x,y=xy
                    fullmask=mask if mask[y,x] else np.isin(d['ids'],r['region_ids'])
                    answers.append(object_observation(rt,v,fullmask,np.ones_like(a),
                        'counterfactual/'+name+'/'+v+'/'+endpoint,[xy],None))
            responses[name]=preview_object_answer(rt,extended,scene,answers,
                excluded_views={bank['uid']:r['excluded']},include_composed=True)
        rt.plan['observation_roles']=old_roles
        material=lambda a:(a['selected_members'],a['actual_members'],a['composed_members'])
        if material(responses['winner'])==material(responses['challenger']):
            skipped.append(dict(uid=r['uid'],reason='no_material_decision_change',counterfactuals=responses));continue
        r['counterfactuals']=responses;r['anchor_status']='provisional_observed_surface'
        requests.append(r);print('QUERY ELIGIBLE',r['uid'],flush=True)
    save(OUT/'verification-requests.json',dict(requests=requests,skipped=skipped,model_calls=0,
        preflight='full_mask_shared_selector_actual_writeback',hypothetical_not_model_prediction=True))
    print('QUERY PREFLIGHT',len(requests),'skipped',len(skipped),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','preflight']);a=p.parse_args()
    (prepare if a.stage=='prepare' else preflight)()
