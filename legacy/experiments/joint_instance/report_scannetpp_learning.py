"""Report all objects and every sampled view after the fixed 200-update pilot."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
TRAIN=ROOT/'learning/train'
OUT=ROOT/'learning/results'
SCENES=('00777c41d4','00a231a370')


def main():
    if not (TRAIN/'complete.json').exists():
        raise RuntimeError('Wait for the fixed 200 updates and all saved diagnostics')
    OUT.mkdir(exist_ok=True)
    rows=[];summary={}
    lines=['# ScanNet++ 两场景学习验证','',
        '本轮只检查模型能否在两个官方训练场景上学习实例归属。共200次更新，每场景100次；不代表新场景泛化或类别先验收益。',
        '保留原5354762／972841个Gaussian和142／53个对象。监督使用每场景38400条均匀网格射线的参考表面身份，输入仍只有原RGB产生的DINO、SAM及重建；没有把诊断GT投票写成Gaussian标签。','',
        '| 场景 | 漏检或无监督表面对象（前→后） | 表面遗漏 | 粘连 | 全对象平均IoU | 无单一身份表面样本对象 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    palette=np.random.default_rng(0).integers(40,245,(200,3),dtype=np.uint8)
    palette[0]=[45,45,45]
    for sid in SCENES:
        before=json.loads((TRAIN/f'diagnostics/0000/{sid}/metrics.json').read_text())
        after=json.loads((TRAIN/f'diagnostics/0200/{sid}/metrics.json').read_text())
        a,b=before['surface'],after['surface']
        matched_a=set(a['thresholds']['0.5']['matched_gt_instance_ids'])
        matched_b=set(b['thresholds']['0.5']['matched_gt_instance_ids'])
        summary[sid]=dict(before=a,after=b,rescued=sorted(matched_b-matched_a),lost=sorted(matched_a-matched_b),
            center_correspondence_before=before['center_correspondence'],center_correspondence_after=after['center_correspondence'])
        pct=lambda v:f'{100*v:.2f}%' if v is not None else '未知'
        lines.append(f"| {sid} | {a['thresholds']['0.5']['false_negative']}→{b['thresholds']['0.5']['false_negative']} / {b['gt_instances']} | {pct(a['surface_omission'])}→{pct(b['surface_omission'])} | {a['merged_prediction_count']}→{b['merged_prediction_count']} | {pct(a['mean_matched_iou'])}→{pct(b['mean_matched_iou'])} | {len(b['objects_without_unambiguous_surface_samples'])} |")
        left={r['instance_id']:r for r in a['instances']}
        for r in b['instances']:
            old=left[r['instance_id']]
            rows.append(dict(scene_id=sid,instance_id=r['instance_id'],class_id=r['class_id'],
                before_iou=old['iou'],after_iou=r['iou'],delta_iou=r['iou']-old['iou'],
                before_prediction=old['prediction_id'],after_prediction=r['prediction_id'],
                before_coverage=old['covered_fraction'],after_coverage=r['covered_fraction'],
                surface_samples=r['size'],rescued=r['instance_id'] in matched_b-matched_a,
                lost=r['instance_id'] in matched_a-matched_b))
        with np.load(ROOT/'learning/surface-targets-grid'/(sid+'.npz')) as data:
            truth=data['instance_ids'];views=data['view_index'];pixels=data['pixels']
        predictions=[]
        for step,metrics in [('0000',a),('0200',b)]:
            with np.load(TRAIN/f'diagnostics/{step}/{sid}/surface-predictions.npz') as data:
                predicted=data['instance_ids'].copy()
            mapping={r['prediction_id']:r['instance_id'] for r in metrics['instances'] if r['prediction_id']>0 and r['iou']>0}
            colored=np.full((len(predicted),3),[220,40,180],dtype=np.uint8)
            colored[predicted==0]=palette[0]
            for key,value in mapping.items():
                colored[predicted==key]=palette[value]
            predictions.append(colored)
        gt=palette[np.maximum(truth,0)]
        gt[truth<0]=[110,110,110]
        plan=json.loads((ROOT/'learning/surface-targets-grid'/sid/'plan.json').read_text())
        for v,name in enumerate(plan['views']):
            rgb=Image.open(ROOT/'evidence'/sid/'images'/name).convert('RGB').resize((640,480))
            selected=views==v
            x,y=np.unique(pixels[selected,0]),np.unique(pixels[selected,1])
            if len(x)*len(y)!=selected.sum():
                raise ValueError('Expected complete fixed rectangular sampling grid')
            panels=[rgb]
            for colors in [gt,*predictions]:
                mask=Image.fromarray(colors[selected].reshape(len(y),len(x),3)).resize(rgb.size,Image.Resampling.NEAREST)
                panels.append(Image.blend(rgb,mask,.65))
            board=Image.new('RGB',(1280,1020),'white');draw=ImageDraw.Draw(board)
            for i,(panel,label) in enumerate(zip(panels,['RGB','GT: gray=unknown','Before: magenta=unmatched','After: magenta=unmatched'])):
                ox=(i%2)*640;oy=(i//2)*510
                board.paste(panel,(ox,oy+30));draw.text((ox+8,oy+8),f'{sid} view {v} {label}',fill='black')
            board.save(OUT/f'{sid}-view-{v}.jpg',quality=92)
    lines+=['',
        '“漏检或无监督表面对象”使用完整对象名单作分母，并将没有可评估表面样本的对象单列；这些对象不能据此认定在照片里完全不存在。表面遗漏是已知物体采样表面被输出为背景或未解释部分的比例；跨物体错误另由IoU与粘连反映。',
        '前后结果均在训练视角和固定监督网格上测量，因此主要回答是否学得动。仍未知和多身份的边界没有变成背景，也没有删除未知类别对象。原中心5厘米标签的对应一致率单独保存在comparison.json，不当作可靠表面分割精度。','']
    for sid,result in summary.items():
        lines+=[f"{sid}：救回 {result['rescued']}；丢失 {result['lost']}。所有对象见 instances.csv，全部8个视角的前后图均保留。",'']
    (OUT/'结果.md').write_text('\n'.join(lines),encoding='utf8')
    (OUT/'comparison.json').write_text(json.dumps(summary,indent=2))
    with (OUT/'instances.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(stage='report_complete',output=str(OUT),figures=16,instances=len(rows))),flush=True)


if __name__=='__main__':
    main()
