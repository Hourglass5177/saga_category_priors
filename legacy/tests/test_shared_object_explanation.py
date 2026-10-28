from types import SimpleNamespace
import numpy as np

from category_priors.regional_evidence import competing_families, explanation_quality, select_object_members, OBJECT_V2
from category_priors.shared_object_explanation import shared_family, evidence_terms, generation_observations
from category_priors.regional_evidence_assembly import assemble_selected
from test_object_explanation import observation


def families():
    rows=[]
    for camera in ('a','b'):
        whole=observation(camera,[1]*6+[0]*3,'whole')
        whole['semantics']={'cosines':[1,0,-1]}
        part=observation(camera,[1]*3+[0]*6,'part')
        part['semantics']={'cosines':[1,0,-1] if camera=='a' else [-1,0,1]}
        rows.extend([whole,part])
    return competing_families(rows,[('a','b')],selector=OBJECT_V2)


def test_shared_explanation_prevents_candidate_specific_rank_reversal():
    fs=families();members={'base':np.arange(5),'part':np.arange(3)}
    project=lambda c,m:np.isin(np.arange(9),m)[None]
    before=shared_family(fs)['key']
    old_a=explanation_quality(lambda c:project(c,members['base']),fs)[0]
    old_b=explanation_quality(lambda c:project(c,members['part']),fs)[0]
    assert old_b['energy']<old_a['energy']
    winner,trace,evaluations=select_object_members(members,'base',project,fs,selector=OBJECT_V2)
    assert winner=='base'
    assert {r[0]['family']['key'] for r in evaluations.values()}=={before}
    assert evaluations['part'][0]['energy']>evaluations['base'][0]['energy']


def test_semantics_ranks_without_distinct_anchors_and_missing_is_not_zero():
    fs=families()
    assert all(not o.get('anchor_ids') for f in fs for o in f['observations'])
    assert all('whole' in k for k in shared_family(fs)['key'])
    f=next(f for f in fs if set(f['key'])=={'apart','bpart'})
    assert np.isclose(evidence_terms(f)['semantics'],1)
    unknown=dict(f,observations=[dict(o,semantics={}) for o in f['observations']])
    assert evidence_terms(unknown)['semantics'] is None
    assert evidence_terms(unknown)['missing_semantic_pairs']==1


def test_validation_scores_members_but_cannot_generate_them():
    fs=families()
    for f in fs:
        for o in f['observations']:o['role']='validation' if o['camera']=='b' else 'construction'
    called=[]
    best,_=explanation_quality(lambda v:(called.append(v) or np.ones((1,9),bool)),fs,selector=OBJECT_V2)
    assert called==['b'] and best['evaluation_domain']=='independent_validation'
    assert all(o['camera']=='a' for o in generation_observations(best['family']))


def test_unselected_runner_does_not_create_real_conflict(tmp_path,monkeypatch):
    import category_priors.regional_evidence_runtime as runtime
    monkeypatch.setattr(runtime,'score_object',lambda *a:({}, {}, [], [], []))
    class RT:
        plan={'selector':OBJECT_V2,'local_cases':[]};assets=SimpleNamespace(saga20=['cup'])
        b0={'point_labels':[0,0,0,1,1,1,-1,-1],
            'instances':{'0':{'class':'cup','score':1.,'object_uid':'x'},
                         '1':{'class':'cup','score':1.,'object_uid':'y'}}}
        def classify_members(self,*a):return {'class':'cup','status':'complete','score':1.}
        def actual_for(self,p,u):
            ids=[int(k) for k,v in p['instances'].items() if v['object_uid']==u]
            return np.flatnonzero(np.isin(p['point_labels'],ids))
    banks={}
    for u,chosen,runner in [('x',[0,1,2,6],[0,1,2,3]),('y',[3,4,5,7],[2,3,4,5])]:
        rows=[]
        for cid,m in [('chosen',chosen),('runner',runner)]:
            f=tmp_path/(u+cid+'.npz');np.savez(f,members=m)
            rows.append(dict(id=cid,members_file=str(f)))
        banks[u]=dict(selected_id='chosen',candidates=rows,views=['a','b'],reference_pool=[],ranked_ids=['chosen','runner'])
    rt=RT();result=assemble_selected(rt,banks,tmp_path/'out')
    assert rt.actual_for(result,'x').tolist()==[0,1,2,6]
    assert rt.actual_for(result,'y').tolist()==[3,4,5,7]


def test_bridge_cannot_witness_merge_and_new_identity_needs_no_old_core():
    from category_priors.regional_evidence import identity_partitions
    obs=[]
    for c in ('a','b'):
        for name,mask,anchor in [('x',[1,1,1,0,0,0],1),('y',[0,0,0,1,1,1],4),('bridge',[1]*6,1)]:
            o=observation(c,mask,name);o['anchor_ids']=np.array([anchor]);obs.append(o)
    fs=competing_families(obs,[('a','b')],selector=OBJECT_V2)
    bridge=next(f for f in fs if set(f['key'])=={'abridge','bbridge'})
    assert bridge['separation_witnesses']
    assert shared_family(fs)['key']!=bridge['key']
    unrelated=dict(bridge,core_ids=np.array([100]))
    assert not identity_partitions(fs,unrelated)
    assert identity_partitions(fs,unrelated,require_selected_core=False)


def test_validation_never_calls_member_generator(tmp_path):
    from category_priors.regional_evidence_runtime import object_bank,evidence_key
    obs=[observation(c,[1,1,1,0,0,0],'x') for c in ('a','b')]
    for o in obs:o['role']='validation' if o['camera']=='b' else 'generation'
    fs=competing_families(obs,[('a','b')],selector=OBJECT_V2)
    class RT:
        sid='scene';plan={'selector':OBJECT_V2}
        object_observation_overrides={('scene',evidence_key([],['a','b'])):(obs,fs,{})}
        def project(self,c,m):return np.isin(np.arange(6),m)[None]
        def classify_members(self,*a):return {'status':'pending_model','class':None}
        def family_members(self,*a):raise AssertionError('Validation influenced generation')
    bank=object_bank(RT(),'x',[dict(id='original',kind='old',members=np.arange(3))],[],['a','b'],tmp_path,{},[])
    assert bank['generation_frozen_before_validation']


def test_actual_conflict_cannot_steal_external_members_or_erase_free_additions(tmp_path,monkeypatch):
    import category_priors.regional_evidence_runtime as runtime
    monkeypatch.setattr(runtime,'score_object',lambda *a:({}, {}, [], [], []))
    class RT:
        plan={'selector':OBJECT_V2,'local_cases':[]};assets=SimpleNamespace(saga20=['cup'])
        b0={'point_labels':[0,0,0,1,1,1,2,2,2,-1,-1],
            'instances':{str(i):{'class':'cup','score':1.,'object_uid':u} for i,u in enumerate(('x','y','z'))}}
        def classify_members(self,*a):return {'class':'cup','status':'complete','score':1.}
        def actual_for(self,p,u):
            ids=[int(k) for k,v in p['instances'].items() if v['object_uid']==u]
            return np.flatnonzero(np.isin(p['point_labels'],ids))
    banks={}
    # x/y truly dispute member 3; an unused alternative also reaches z at 6.
    for u,chosen,runner in [('x',[0,1,2,3,9],[0,1,2,6]),('y',[3,4,5,10],[3,4,5])]:
        rows=[]
        for cid,m in [('chosen',chosen),('runner',runner)]:
            f=tmp_path/(u+cid+'.npz');np.savez(f,members=m);rows.append(dict(id=cid,members_file=str(f)))
        banks[u]=dict(selected_id='chosen',candidates=rows,views=['a','b'],reference_pool=[],ranked_ids=['chosen','runner'])
    rt=RT();result=assemble_selected(rt,banks,tmp_path/'out')
    assert rt.actual_for(result,'x').tolist()==[0,1,2,9]
    assert rt.actual_for(result,'y').tolist()==[3,4,5,10]
    assert rt.actual_for(result,'z').tolist()==[6,7,8]


def test_v1_default_preview_retains_current_baseline_unless_fixed_source_requested(tmp_path,monkeypatch):
    import category_priors.regional_evidence_runtime as runtime
    from category_priors.decision_verification import content_id
    monkeypatch.setattr(runtime,'score_object',lambda *a:({}, {}, [], [], []))
    class RT:
        plan={'local_cases':[]};sid='scene';assets=SimpleNamespace(saga20=['cup'])
        b0={'point_labels':[0,0,0,-1],'instances':{'0':{'class':'cup','score':1.,'object_uid':'x'}}}
        object_observation_overrides={('scene',runtime.evidence_key([],[])):([],[],{})}
        def project(self,c,m):return np.isin(np.arange(4),m)[None]
        def classify_members(self,*a):return {'class':'cup','status':'complete','score':1.}
        def actual_for(self,p,u):
            ids=[int(k) for k,v in p['instances'].items() if v['object_uid']==u]
            return np.flatnonzero(np.isin(p['point_labels'],ids))
    rows=[]
    for cid,m in [('original',[0,1,3]),('current',[0,1,2])]:
        file=tmp_path/(cid+'.npz');np.savez(file,members=m);rows.append(dict(id=cid,members_file=str(file)))
    bank=dict(uid='x',candidates=rows,selected_id='current',baseline_id='original',reference_pool=[],views=[])
    rt=RT();normal=runtime.preview_object_answer(rt,bank,rt.b0,[])
    assert normal['selected_members']==content_id(np.array([0,1,2]))
    rt.plan=dict(rt.plan,fixed_source='frozen')
    fixed=runtime.preview_object_answer(rt,bank,rt.b0,[])
    assert fixed['selected_members']==content_id(np.array([0,1,3]))
def test_partial_masks_do_not_call_the_other_part_background():
    import numpy as np
    from category_priors.shared_object_explanation import partial_mask_domain
    known=np.ones((2,3),bool)
    small=np.array([[1,0,0],[1,0,0]],bool)
    whole=np.array([[1,1,0],[1,1,0]],bool)
    foreground,background=partial_mask_domain([
        dict(mask=small,known=known,observed=known),dict(mask=whole,known=known,observed=known)])
    assert np.array_equal(foreground,whole)
    assert not background[:,1].any()
    assert background[:,2].all()


def test_independently_separated_neighbours_are_not_parts_of_a_parent_mask():
    from category_priors.shared_object_explanation import separated_parts
    def observation(camera,positive,anchor,negative):
        return dict(camera=camera,positive_set=set(positive),anchors=set(anchor),negative_set=set(negative))
    rows=[observation(v,[1],[1],[2]) for v in ('a','b')]
    rows += [observation(v,[2],[2],[1]) for v in ('a','b')]
    assert len(separated_parts(rows,[('a','b')]))>0
    rows.append(observation('a',[1,2],[1],[]))
    assert separated_parts(rows,[('a','b')])==[]


def test_paired_selection_changes_only_priors_and_builds_the_pool_once(tmp_path,monkeypatch):
    import numpy as np
    import category_priors.shared_object_explanation as shared
    from category_priors.regional_evidence_runtime import part_banks
    class Evidence:
        calls=0
        views=['a','b'];generation_views=['a'];construction=[];hypotheses={'painting':1.}
        def __init__(self,*args):
            self.score_cache={};self.shape_cache={}
        def generate(self,rows):
            Evidence.calls+=1
            return rows,{'generated':0}
        def score(self,members,mode):
            energy=(.2 if len(members)==4 else .6) if mode=='category' else (.6 if len(members)==4 else .2)
            return dict(energy=energy,separation_conflict=False)
    monkeypatch.setattr(shared,'PartEvidence',Evidence)
    source=[dict(id='other',kind='original',members=np.arange(4),paths=[])]
    banks,_=part_banks(None,'object',source,[],[],tmp_path/'shared',
        {m:tmp_path/m for m in ('category','global')},baseline_members=np.arange(3))
    assert Evidence.calls==1
    assert banks['category']['selected_id']!=banks['global']['selected_id']
    assert [r['members_file'] for r in banks['category']['candidates']]==[r['members_file'] for r in banks['global']['candidates']]

