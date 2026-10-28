"""Posthoc fixed-denominator evaluation; never called during inference."""
import csv
import hashlib
import html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from matrix import OUT,ROOT,SOURCE,CONDITIONS,contexts,PairedRuntime,baseline,sha
from run_effective_repair import read,save,slug
from category_priors.multiview_repair_experiment import ids_file


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def selected(bank):
    r=next(r for r in bank['candidates'] if r['id']==bank['selected_id'])
    return r,ids_file(r['members_file'])


def canon(uid):return 'B0:'+str(int(uid.rsplit(':',1)[1])) if ':B0:' in uid else uid


def scene_class(scene,uid):
    return next((m.get('class') for m in scene['instances'].values() if m['object_uid']==canon(uid)),None)


def scene_status(scene,uid):
    return next((m.get('classification_status','complete') for m in scene['instances'].values() if m['object_uid']==canon(uid)),'absent')


def actual(rt,scene,uid):return rt.actual_for(scene,canon(uid))


def metric(mask,fg,uncertain):
    valid=~uncertain;tp=int((mask&fg&valid).sum());fp=int((mask&~fg&valid).sum());fn=int((~mask&fg&valid).sum())
    return tp/max(1,tp+fp+fn)


def panel(rgb,entries,path,title):
    rgb=np.asarray(rgb,np.uint8);h,w=rgb.shape[:2];scale=min(1.,450/w);size=(int(w*scale),int(h*scale))
    canvas=Image.new('RGB',(size[0]*3,(size[1]+35)*((len(entries)+2)//3)+35),'white');draw=ImageDraw.Draw(canvas);draw.text((8,8),title,fill='black')
    for i,(label,mask) in enumerate(entries):
        im=rgb.copy()
        if mask is not None:im[mask]=(.48*im[mask]+.52*np.array([0,220,255])).astype(np.uint8)
        im=Image.fromarray(im).resize(size);x=(i%3)*size[0];y=(i//3)*(size[1]+35)+35
        canvas.paste(im,(x,y+30));draw.text((x+5,y+6),label,fill='black')
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)


def freeze_predictions():
    receipts={}
    for c in CONDITIONS:
        for m in ('category','global'):
            root=OUT/c/m
            if not read(root/'predictions-complete.json')['complete']:raise ValueError('Unfinished '+str(root))
            for file in sorted(root.rglob('bank.json')):
                bank=read(file);receipts[str(file)]=dict(selected=bank['selected_id'],
                    members={r['id']:sha(r['members_file']) for r in bank['candidates']})
            for file in sorted(list(root.glob('local-scenes/*/scene.json'))+list(root.glob('tail-scenes/*/scene.json'))):
                scene=read(file);receipts[str(file)]=hashlib.sha256(np.asarray(scene['point_labels'],np.int64).tobytes()).hexdigest()
    file=OUT/'predictions-frozen-before-evaluation.json'
    if file.exists() and read(file)!=receipts:raise ValueError('Frozen geometry changed during classification')
    save(file,receipts)


def input_audit(report):
    rows=[];pictures=[];rt=PairedRuntime(OUT/'R3/category')
    for file in sorted((OUT/'answers').glob('*/result.json')):
        answer=read(file);rt.scene(answer['sid'])
        for endpoint in ('a','b'):
            c=next(x for x in answer['inputs'] if x['mode']=='category' and x['endpoint']==endpoint)
            g=next(x for x in answer['inputs'] if x['mode']=='global' and x['endpoint']==endpoint)
            rows.append(dict(uid=answer['uid'],endpoint=endpoint,hypothesis=c['prior']['hypothesis'],
                category_prior=c['prior']['source'],category_q50=c['prior']['diagonal_m'],global_q50=g['prior']['diagonal_m'],
                category_requested=c['crop']['requested_side'],global_requested=g['crop']['requested_side'],
                category_actual=str(c['crop']),global_actual=str(g['crop']),identical_model_input=c['key']==g['key'],
                actual_window_differs=any(c['crop'][k]!=g['crop'][k] for k in ('left','top','width','height'))))
        for i,item in enumerate(answer['inputs']):
            camera=answer['views'][0 if item['role']=='generation' else 1];rgb=rt.data(camera)['rgb'].copy()
            base=Image.fromarray(rgb);draw=ImageDraw.Draw(base);crop=item['crop'];x,y=item['point']
            draw.rectangle((crop['left'],crop['top'],crop['left']+crop['width'],crop['top']+crop['height']),outline=(255,60,60),width=4)
            draw.ellipse((x-5,y-5,x+5,y+5),fill=(255,255,0));entries=[]
            for j,path in enumerate(item['paths']):
                with np.load(Path(path)/'prediction.npz') as z:mask=z['sam'].astype(bool)
                row=read(Path(path)/'observation.json');entries.append(('raw '+str(j)+' '+str(row.get('boundaries')),mask))
            image=report/'inputs'/slug(answer['uid'])/(str(i)+'.jpg')
            panel(np.asarray(base),entries,image,item['mode']+' '+item['role']+' '+item['endpoint']+' crop '+str((crop['width'],crop['height'])))
            pictures.append(str(image.relative_to(report)))
    write_csv(report/'prior-intervention.csv',rows)
    return pictures


def main():
    freeze_predictions()
    # Evaluators and annotation paths are first accessed after every prediction.
    from category_priors.multiview_repair_report import TAIL
    from category_priors.category_scale_diagnostics import gaussian_overlap_index,member_overlaps
    from category_priors.evaluator import load_ground_truth_npz,load_ply_xyz,apply_transform,map_gaussians_to_gt
    from category_priors.recheck_evaluation import ground_truth_objects
    from category_priors.taxonomy import load_taxonomy
    from run_effective_repair_evaluation import resolve
    report=OUT/'report';report.mkdir(exist_ok=True);rows=[];perview=[];figures=[];geometry={}
    rt0=PairedRuntime(OUT/'R0/category');manifest=read(rt0.reference/'evaluation-manifest.json')
    for spec in manifest['scenes']:
        sid=spec['scene_id'];gx,gt=load_ground_truth_npz(resolve(rt0.reference,spec['gt_npz']),sid)
        xyz=apply_transform(load_ply_xyz(resolve(rt0.reference,spec['gaussian_ply'])),spec['gaussian_to_gt_transform'])
        mapping,_=map_gaussians_to_gt(gx,xyz,np.arange(len(xyz)),.05)
        objects=ground_truth_objects(gt,gx,load_taxonomy().canonical_classes,100)
        geometry[sid]=(objects,gaussian_overlap_index(mapping,objects,len(xyz)))
    for condition in CONDITIONS:
        for mode in ('category','global'):
            rt=PairedRuntime(OUT/condition/mode);annotations={r['case_id']:r for r in read(rt.reference/'offline-evaluation-inputs.json')}
            cases={r['case_id']:r for r in rt.plan['local_cases']}
            for context in contexts(mode):
                sid,uid,kind=context['sid'],context['uid'],context['kind'];rt.scene(sid)
                bank=read(rt.out/context['relative']/'bank.json');expanded_path=rt.out/context['relative']/'expanded/bank.json'
                expanded=read(expanded_path) if expanded_path.exists() else bank
                chosen,m=selected(bank);ex,em=selected(expanded)
                directory=rt.out/('local-scenes' if kind=='local' else 'tail-scenes')
                pure=read(directory/(sid+'-pure')/'scene.json');composed=read(directory/(sid+'-composed')/'scene.json')
                start=read(baseline(mode,sid,kind));baseline_row=next(r for r in bank['candidates'] if r['id']==bank['baseline_id'])
                members=dict(baseline=ids_file(baseline_row['members_file']),selected=m,pure_writeback=actual(rt,pure,uid),
                    expanded=em,composed_writeback=actual(rt,composed,uid))
                secondary=rt.actual_for(composed,canon(uid)+'#identity2')
                if len(secondary):members['secondary_identity']=secondary
                row=dict(condition=condition,mode=mode,kind=kind,context=context['relative'],sid=sid,uid=uid,
                    selected_id=bank['selected_id'],expanded_id=expanded['selected_id'],selected_class=chosen['semantics'].get('class'),
                    expanded_class=ex['semantics'].get('class'),pure_class=scene_class(pure,uid),composed_class=scene_class(composed,uid),
                    selected_classification_status=chosen['semantics'].get('status'),expanded_classification_status=ex['semantics'].get('status'),
                    pure_writeback_classification_status=scene_status(pure,uid),composed_writeback_classification_status=scene_status(composed,uid),
                    pure_classification_complete=pure.get('classification_complete',False),
                    composed_classification_complete=composed.get('classification_complete',False),
                    feedback_status=bank['feedback_status'],original_candidates=len(bank['candidates']),expanded_candidates=len(expanded['candidates']),
                    comparison_domain=chosen['quality'].get('evaluation_domain','in_sample'),
                    selected_family=str(chosen['quality'].get('family_key')),pure_writeback_exact=np.array_equal(m,members['pure_writeback']),
                    composed_writeback_exact=np.array_equal(em,members['composed_writeback']),secondary_identity_members=len(secondary))
                for k,mm in members.items():row[k+'_members']=len(mm);row[k+'_hash']=hashlib.sha256(mm.tobytes()).hexdigest()
                if kind=='local':
                    case=cases[context['name']]
                    for i,v in enumerate(case['views']):
                        camera=v['camera_uid'];ann=annotations[case['case_id']]['views'][i]
                        fg=np.asarray(Image.open(ann['foreground']))>0;uncertain=np.asarray(Image.open(ann['uncertain']))>0
                        projections={k:rt.project(camera,mm) for k,mm in members.items()}
                        scores={k:metric(mask,fg,uncertain) for k,mask in projections.items()}
                        oracle=max(metric(rt.project(camera,ids_file(c['members_file'])),fg,uncertain) for c in bank['candidates'])
                        xoracle=max(metric(rt.project(camera,ids_file(c['members_file'])),fg,uncertain) for c in expanded['candidates'])
                        perview.append(dict(condition=condition,mode=mode,context=context['relative'],view=i,camera=camera,
                            role='heldout' if i==2 else 'construction',**scores,original_oracle=oracle,expanded_oracle=xoracle))
                        if i==2:
                            row.update({k+'_iou':v for k,v in scores.items()});row.update(original_oracle=oracle,expanded_oracle=xoracle,metric='heldout_2d')
                            rgb=rt.data(camera)['rgb'];figure_masks=[('GT',fg)]+[(k+' '+format(scores[k]*100,'.1f')+'%',projections[k]) for k in members]
                else:
                    _,target,cls,_=next(t for t in TAIL if t[0]==sid and uid==f'{sid}:C0:{t[3]:06d}')
                    objects,index=geometry[sid];g=next(i for i,o in enumerate(objects) if o.gt_id==target)
                    totals,sparse,sizes=index;a=sparse.getrow(g).toarray().ravel();positive=np.flatnonzero(a>0)
                    negatives=totals[positive]-a[positive]
                    order=np.argsort(-np.divide(a[positive],negatives,out=np.full(len(positive),np.inf),where=negatives>0),kind='stable')
                    ceilings=np.cumsum(a[positive][order])/(sizes[g]+np.cumsum(negatives[order]))
                    representation_ceiling=float(ceilings.max()) if len(ceilings) else 0.
                    scores={k:float(member_overlaps(mm,index)[g]) if len(mm)>=3 else 0. for k,mm in members.items()}
                    row.update({k+'_iou':v for k,v in scores.items()});row.update(target=target,target_class=cls,metric='fixed_source_3d',
                        representation_ceiling=representation_ceiling,source_identities_best_iou=max(scores['composed_writeback'],scores.get('secondary_identity',0.)),
                        original_oracle=max(float(member_overlaps(ids_file(c['members_file']),index)[g]) for c in bank['candidates']),
                        expanded_oracle=max(float(member_overlaps(ids_file(c['members_file']),index)[g]) for c in expanded['candidates']))
                    for k,pred in [('selected','selected_class'),('expanded','expanded_class'),('pure_writeback','pure_class'),('composed_writeback','composed_class')]:
                        row[k+'_class_aware_iou']=None if row[k+'_classification_status']=='pending_model' else (scores[k] if row[pred]==cls else 0.)
                    camera=bank['views'][0];rgb=rt.data(camera)['rgb']
                    figure_masks=[('RGB - construction view',None)]+[(k+' 3D '+format(scores[k]*100,'.1f')+'%',rt.project(camera,mm)) for k,mm in members.items()]
                row['selection_gap']=row['original_oracle']-row['selected_iou']
                row['writeback_delta']=row['pure_writeback_iou']-row['selected_iou']
                row['generation_gain']=row['expanded_oracle']-row['original_oracle']
                row['candidate_coverage_below50']=row['expanded_oracle']<.5
                row['representation_below50']=row['representation_ceiling']<.5 if 'representation_ceiling' in row else None
                row['ownership_loss']=row['writeback_delta']< -1e-9
                row['evidence_classification']=('no_new_independent_observation' if row['feedback_status']!='paired_feedback_complete' else 'paired_observation')
                path=report/'figures'/condition/mode/(slug(context['relative'])+'.jpg')
                panel(rgb,figure_masks,path,condition+' '+mode+' '+uid+' '+kind)
                figure=dict(condition=condition,mode=mode,context=context['relative'],path=str(path.relative_to(report)))
                if kind=='local' and fg.any():
                    yy,xx=np.where(fg);pad=max(40,int(max(xx.max()-xx.min(),yy.max()-yy.min())*.5))
                    x0=max(0,int(xx.min())-pad);x1=min(rgb.shape[1],int(xx.max())+pad+1)
                    y0=max(0,int(yy.min())-pad);y1=min(rgb.shape[0],int(yy.max())+pad+1)
                    zoom=path.with_name(path.stem+'-detail.jpg')
                    panel(rgb[y0:y1,x0:x1],[(label,None if mask is None else mask[y0:y1,x0:x1]) for label,mask in figure_masks],
                        zoom,'Posthoc GT detail; full image retained above: '+uid)
                    figure['detail']=str(zoom.relative_to(report))
                figures.append(figure)
                rows.append(row);print('EVALUATED',condition,mode,context['relative'],flush=True)
    assert len(rows)==120 and sum(r['kind']=='local' for r in rows)==80
    summary=[]
    for condition in CONDITIONS:
        for mode in ('category','global'):
            rr=[r for r in rows if r['condition']==condition and r['mode']==mode];summary_row=dict(condition=condition,mode=mode,n_local=10,n_tail=5)
            for kind in ('local','tail'):
                subset=[r for r in rr if r['kind']==kind]
                for metric_name in ('baseline_iou','selected_iou','pure_writeback_iou','expanded_iou','composed_writeback_iou','original_oracle','expanded_oracle'):
                    summary_row[kind+'_'+metric_name]=float(np.mean([r[metric_name] for r in subset]))
                for k in ('selected','pure_writeback','expanded','composed_writeback'):
                    summary_row[kind+'_'+k+'_rescued_at50']=sum(r[k+'_iou']>=.5 and r['baseline_iou']<.5 for r in subset)
                    summary_row[kind+'_'+k+'_lost_at50']=sum(r[k+'_iou']<.5 and r['baseline_iou']>=.5 for r in subset)
            threshold=.6455128233412062 if mode=='category' else .6377841788188796
            for k in ('selected','pure_writeback','expanded','composed_writeback'):
                values=[r[k+'_class_aware_iou'] for r in rr if r['kind']=='tail']
                summary_row['tail_'+k+'_class_aware_iou']=float(np.mean(values)) if all(v is not None for v in values) else None
            summary_row['tail_source_identities_best_iou']=float(np.mean([r['source_identities_best_iou'] for r in rr if r['kind']=='tail']))
            summary_row.update(pure_selection_threshold=threshold,pure_selection_pass=summary_row['local_selected_iou']>=threshold,
                completed_feedback_contexts=sum(r['feedback_status']=='paired_feedback_complete' for r in rr),
                classification_complete=all(r['pure_classification_complete'] and r['composed_classification_complete'] for r in rr))
            summary.append(summary_row)
    lookup={(r['condition'],r['mode'],r['context']):r for r in rows};paired=[]
    comparisons=[('R1',m,'R0',m) for m in ('category','global')]+[('R3',m,'R2',m) for m in ('category','global')]
    comparisons += [(c,'category',c,'global') for c in CONDITIONS]+[(a,m,b,m) for a,b in [('R2','R0'),('R3','R1')] for m in ('category','global')]
    for a,am,b,bm in comparisons:
        for r in [r for r in rows if r['condition']==a and r['mode']==am]:
            ref=lookup[(b,bm,r['context'])];p=dict(comparison=a+'/'+am+' minus '+b+'/'+bm,context=r['context'],kind=r['kind'],uid=r['uid'])
            for k in ('selected','pure_writeback','expanded','composed_writeback'):p[k+'_delta']=r[k+'_iou']-ref[k+'_iou'];p[k+'_members_changed']=r[k+'_hash']!=ref[k+'_hash']
            p['explanation_changed']=r['selected_family']!=ref['selected_family'];paired.append(p)
    write_csv(report/'objects.csv',rows);write_csv(report/'views.csv',perview);write_csv(report/'eight-conditions.csv',summary);write_csv(report/'paired.csv',paired)
    save(report/'results.json',dict(summary=summary,objects=rows,paired=paired,figures=figures,
        scope='Fixed DEV2 development cohort: local heldout 2D / five fixed source-target 3D. No 38-GT scene claim.',evaluation_after_all_predictions=True))
    document=['<!doctype html><meta charset="utf-8"><title>Object explanation v2</title><style>body{font:16px system-ui;margin:28px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}img{width:49%}.pair{display:flex;gap:1%}</style>',
        '<h1>DEV2：八条件配对实验</h1><p>每个条件保留 10 个局部对象和 5 个长尾对象。局部为保留视角二维 IoU；长尾为固定来源—目标三维 IoU。DEV2 是开发样本，不代表完整场景或泛化结果。</p>',
        '<p><a href="eight-conditions.csv">八条件表</a> · <a href="objects.csv">120 对象终态</a> · <a href="paired.csv">逐对象配对差</a> · <a href="views.csv">所有局部视角</a></p>',
        '<table><tr><th>条件</th><th>局部原库选择</th><th>局部扩展写回</th><th>长尾原库选择</th><th>长尾扩展写回</th><th>原库门槛</th><th>分类齐全</th></tr>']
    for r in summary:
        document.append('<tr><td>'+r['condition']+'/'+r['mode']+'</td>'+''.join('<td>'+format(100*r[k],'.2f')+'%</td>' for k in ('local_selected_iou','local_composed_writeback_iou','tail_selected_iou','tail_composed_writeback_iou'))+'<td>'+str(r['pure_selection_pass'])+'</td><td>'+str(r['classification_complete'])+'</td></tr>')
    document.append('</table>')
    for condition in CONDITIONS:
        for context in contexts('category'):
            name=context['relative'];document.append('<h2>'+html.escape(condition+' '+name)+'</h2><div class="pair">')
            for mode in ('category','global'):
                f=next(f for f in figures if f['condition']==condition and f['mode']==mode and f['context']==name)
                document.append('<img loading="lazy" src="'+f['path']+'">')
            document.append('</div>')
            if context['kind']=='local':
                document.append('<div class="pair">')
                for mode in ('category','global'):
                    f=next(f for f in figures if f['condition']==condition and f['mode']==mode and f['context']==name)
                    if f.get('detail'):document.append('<img loading="lazy" src="'+f['detail']+'">')
                document.append('</div>')
    (report/'index.html').write_text('\n'.join(document),encoding='utf-8')
    pictures=input_audit(report)
    document.append('<h2>真实反馈输入与裁图</h2><p>红框是实际裁图，黄点是实际提示；青色为保留的各张原始 SAM 备选。<a href="prior-intervention.csv">类别尺寸干预表</a></p>')
    document.extend('<img loading="lazy" src="'+p+'">' for p in pictures)
    (report/'index.html').write_text('\n'.join(document),encoding='utf-8')
    print('REPORT COMPLETE 120 contexts, 120 panels',flush=True)


def compare_parts(output):
    """One paired table and four explanatory pictures, after all predictions."""
    from category_priors.multiview_repair_report import TAIL
    from category_priors.category_scale_diagnostics import gaussian_overlap_index
    from category_priors.evaluator import load_ground_truth_npz,load_ply_xyz,apply_transform,map_gaussians_to_gt
    from category_priors.recheck_evaluation import ground_truth_objects
    from category_priors.taxonomy import load_taxonomy
    from run_effective_repair_evaluation import resolve
    output=Path(output);receipt=read(output/'predictions-complete.json')
    if not receipt['complete']:raise ValueError('Fixed cohort predictions are not complete')
    rt=PairedRuntime(output)
    annotations={r['case_id']:r for r in read(rt.reference/'offline-evaluation-inputs.json')}
    cases={r['case_id']:r for r in rt.plan['local_cases']}
    manifest=read(rt.reference/'evaluation-manifest.json');geometry={};table=[]
    for spec in manifest['scenes']:
        sid=spec['scene_id'];gx,gt=load_ground_truth_npz(resolve(rt.reference,spec['gt_npz']),sid)
        xyz=apply_transform(load_ply_xyz(resolve(rt.reference,spec['gaussian_ply'])),spec['gaussian_to_gt_transform'])
        mapping,_=map_gaussians_to_gt(gx,xyz,np.arange(len(xyz)),.05)
        objects=ground_truth_objects(gt,gx,load_taxonomy().canonical_classes,100)
        geometry[sid]=(objects,gaussian_overlap_index(mapping,objects,len(xyz)))
    for context in receipt['contexts']:
        sid,uid,kind=context['sid'],context['uid'],context['kind'];rt.scene(sid)
        common=read(context['shared_bank']);rows=common['candidates']
        starts=read(context['baseline_scene']);bm=rt.actual_for(starts,canon(uid))
        banks={m:read(output/m/context['relative']/'bank.json') for m in ('category','global')}
        scenes={m:read(output/m/('local-scenes' if kind=='local' else 'tail-scenes')/sid/'scene.json') for m in banks}
        picks={m:selected(banks[m]) for m in banks}
        actuals={m:rt.actual_for(scenes[m],canon(uid)) for m in banks}
        if [r['members_file'] for r in banks['category']['candidates']] != [r['members_file'] for r in banks['global']['candidates']]:
            raise ValueError('Paired candidate pool differs')
        if kind=='local':
            camera=cases[context['name']]['views'][2]['camera_uid'];ann=annotations[context['name']]['views'][2]
            fg=np.asarray(Image.open(ann['foreground']))>0;uncertain=np.asarray(Image.open(ann['uncertain']))>0
            ids=rt.data(camera)['ids'];valid=(ids>=0)&~uncertain&rt.data(camera)['positive']
            positive=np.bincount(ids[valid&fg],minlength=len(rt.assets.xyz_scene))
            negative=np.bincount(ids[valid&~fg],minlength=len(rt.assets.xyz_scene));size=int((fg&~uncertain).sum())
            target_name=context['name'];dimension='留出照片二维';gt_image=fg
        else:
            _,target,cls,_=next(t for t in TAIL if t[0]==sid and uid==f'{sid}:C0:{t[3]:06d}')
            objects,index=geometry[sid];g=next(i for i,o in enumerate(objects) if o.gt_id==target)
            totals,sparse,sizes=index;positive=sparse.getrow(g).toarray().ravel();negative=totals-positive;size=int(sizes[g])
            camera=common['generation_views'][0]
            target_name=uid+' '+{'cup':'杯子','fan':'风扇','phone':'电话'}.get(cls,cls)
            dimension='固定对象三维';gt_image=None
        def measurement(members):
            tp=float(positive[members].sum());fp=float(negative[members].sum())
            return dict(iou=tp/max(1,size+fp),recall=tp/max(1,size),background=fp/max(1,tp+fp))
        base=measurement(bm);metrics={};pool_metrics=[]
        for candidate in rows:
            value=measurement(ids_file(candidate['members_file']))
            pool_metrics.append((candidate,value))
        best=max(pool_metrics,key=lambda r:r[1]['iou']);old=[r for r in pool_metrics if r[0]['kind']!='assembled']
        r={'样本':target_name,'评价范围':dimension,'起点交并比':base['iou'],'起点召回率':base['recall'],
           '起点误收比例':base['background'],
           '原候选最佳交并比':max((x[1]['iou'] for x in old),default=0.),
           '组装后最佳交并比':best[1]['iou'],'组装后最高召回率':max(x[1]['recall'] for x in pool_metrics),
           '具有过半候选':int(best[1]['iou']>.5),'候选数':len(rows),'新增候选数':common['construction'].get('generated',0)}
        for mode,name in (('category','类别'),('global','通用')):
            before=measurement(picks[mode][1]);after=measurement(actuals[mode]);metrics[mode]=after
            q=picks[mode][0]['quality']
            r.update({name+'选择交并比':before['iou'],name+'最终交并比':after['iou'],name+'召回率':after['recall'],
                name+'误收比例':after['background'],name+'所选候选':picks[mode][0]['id'],
                name+'漏选损失':q['missing_loss'],name+'背景损失':q['background_loss'],name+'先验损失':q['size_penalty']})
        r['类别增益']=metrics['category']['iou']-metrics['global']['iou']
        r['先验类别权重']=str(common['hypotheses']);table.append(r)
        important=context['name'] in ('original-C4-02','original-C4-03','original-C4-04') or (kind=='tail' and uid=='scene0025_01:C0:000028')
        if important:
            rgb=rt.data(camera)['rgb']
            entries=[('人工标注' if gt_image is not None else '原照片',gt_image),
                ('共同起点 '+format(base['iou']*100,'.1f')+'%',rt.project(camera,bm)),
                ('类别先验 '+format(metrics['category']['iou']*100,'.1f')+'%',rt.project(camera,actuals['category'])),
                ('通用先验 '+format(metrics['global']['iou']*100,'.1f')+'%',rt.project(camera,actuals['global'])),
                ('候选最佳 '+format(best[1]['iou']*100,'.1f')+'%',rt.project(camera,ids_file(best[0]['members_file'])))]
            overview=None
            if gt_image is not None and gt_image.any():
                overview=(rgb,entries)
                yy,xx=np.where(gt_image);pad=max(45,int(max(np.ptp(xx),np.ptp(yy))*.4))
                x0=max(0,int(xx.min())-pad);x1=min(rgb.shape[1],int(xx.max())+pad+1)
                y0=max(0,int(yy.min())-pad);y1=min(rgb.shape[0],int(yy.max())+pad+1)
                rgb=rgb[y0:y1,x0:x1];entries=[(name,None if m is None else m[y0:y1,x0:x1]) for name,m in entries]
            chinese_panel(rgb,entries,output/'关键图'/(context['name']+'.jpg'),dimension+' · '+target_name,overview=overview)
        print('评价完成',dimension,target_name,'类别',metrics['category']['iou'],'通用',metrics['global']['iou'],flush=True)
    for kind in ('留出照片二维','固定对象三维'):
        subset=[r for r in table if r['评价范围']==kind];mean={'样本':'平均（'+str(len(subset))+'个）','评价范围':kind}
        for key in table[0]:
            if all(isinstance(r.get(key),(int,float)) for r in subset):
                mean[key]=sum(r[key] for r in subset) if key=='具有过半候选' else float(np.mean([r[key] for r in subset]))
        table.append(mean)
    write_csv(output/'对照.csv',table)
    print('固定样本对照完成',output/'对照.csv',flush=True)


def chinese_panel(rgb,entries,path,title,overview=None):
    from PIL import ImageFont
    options=[Path('/saga-runtime/fonts/msyh.ttc'),Path('C:/Windows/Fonts/msyh.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    font_path=next((p for p in options if p.exists()),None)
    font=ImageFont.truetype(str(font_path),18) if font_path else ImageFont.load_default()
    def render(photo,masks,heading):
        h,w=photo.shape[:2];scale=390/w;size=(390,round(h*scale))
        row=Image.new('RGB',(size[0]*len(masks),size[1]+75),'white');draw=ImageDraw.Draw(row)
        draw.text((8,7),heading,fill='black',font=font)
        for i,(label,mask) in enumerate(masks):
            im=photo.copy()
            if mask is not None:im[mask]=(.48*im[mask]+.52*np.array([0,220,255])).astype(np.uint8)
            row.paste(Image.fromarray(im).resize(size),(i*size[0],75))
            draw.text((i*size[0]+8,42),label,fill='black',font=font)
        return row
    if overview is None:
        canvas=render(rgb,entries,title)
    else:
        whole=render(*overview,title+' · 全图')
        detail=render(rgb,entries,'局部细节（分数均按全图计算）')
        canvas=Image.new('RGB',(max(whole.width,detail.width),whole.height+detail.height),'white')
        canvas.paste(whole,(0,0));canvas.paste(detail,(0,whole.height))
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--comparison-output',type=Path);args=parser.parse_args()
    compare_parts(args.comparison_output) if args.comparison_output else main()
