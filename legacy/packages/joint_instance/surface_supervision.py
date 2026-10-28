"""Training-only set-valued supervision on reference surface rays.

This changes the supervision domain, not the label-free inference model. It
does not transplant diagnostic Gaussian majority labels or treat missing labels
as background. Contradictory views constrain the same physical assignments.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from .losses import linear_sum_assignment
from .types import SceneTargets


@dataclass
class SurfaceTargets:
    allowed: torch.Tensor
    weights: torch.Tensor
    instance_classes: torch.Tensor
    strict_ids: torch.Tensor

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path) as d:
            offsets=d['allowed_instance_offsets'];ids=d['allowed_instance_ids']
            classes=torch.from_numpy(d['instance_classes'].copy()).long()
            allowed=torch.zeros((len(offsets)-1,len(classes)+1),dtype=torch.bool)
            rows=np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
            allowed[torch.from_numpy(rows),torch.from_numpy(ids).long()]=True
            return cls(allowed.to(device),torch.from_numpy(d['weights'].copy()).to(device),classes.to(device),
                torch.from_numpy(d['instance_ids'].copy()).long().to(device))

    def strict(self):
        return SceneTargets(self.strict_ids,self.instance_classes,self.weights)


def surface_loss(result,mass,targets:SurfaceTargets,*,role_loss=None):
    """Hungarian association followed by marginal CE; Dice uses only singleton GT.

    Fractional ambiguous support is used only to associate slots. The actual
    membership loss sums all admissible identities, and never divides that sum
    by the number of alternatives. Unsupported objects retain their table rows;
    unmatched slots are not supervised absent when the image cannot establish it.
    """
    allowed,weights=targets.allowed,targets.weights
    if mass.shape[0]!=len(weights) or allowed.shape[1]!=len(targets.instance_classes)+1:
        raise ValueError('Surface ray/instance domains disagree')
    k=mass.shape[1]-1
    if len(targets.instance_classes)>k:
        raise ValueError('Complete annotated object capacity must fit; no target truncation')
    support=(allowed.to(mass)*weights[:,None]).sum(0)
    ids=torch.where(support[1:]>0)[0]+1
    zero=mass.sum()*0
    with torch.no_grad():
        fractional=allowed.to(mass)/allowed.sum(-1).clamp_min(1)[:,None]
        masks=fractional[:,ids]*weights[:,None]
        intersection=mass[:,1:].T@masks
        denominator=(mass[:,1:]*weights[:,None]).sum(0)[:,None]+masks.sum(0)[None]
        cost=1-(2*intersection+1e-6)/(denominator+1e-6)
        classes=targets.instance_classes[ids-1]
        known=classes>=0
        if known.any():
            cost[:,known]+=.25*-result.class_logits.log_softmax(-1)[:,classes[known]]
        slots,columns=linear_sum_assignment(cost)
        matched_ids=ids[columns]
    mapping=torch.zeros(allowed.shape[1],device=mass.device,dtype=torch.long)
    mapping[matched_ids]=slots+1
    candidates=mass.new_zeros(mass.shape)
    candidates[:,0]=allowed[:,0].to(mass)
    if len(slots):
        candidates[:,slots+1]=allowed[:,matched_ids].to(mass)
    probability=(mass*candidates).sum(-1).clamp_min(torch.finfo(mass.dtype).tiny)
    assignment=-(probability.log()*weights).sum()/weights.sum().clamp_min(1)
    strict_weights=weights*(allowed.sum(-1)==1)
    strict=allowed[:,matched_ids].to(mass)
    if len(slots):
        pred=mass[:,slots+1]
        intersection=(pred*strict*strict_weights[:,None]).sum(0)
        denominator=((pred+strict)*strict_weights[:,None]).sum(0)
        # No singleton evidence is not a negative mask for that object.
        observed=(strict*strict_weights[:,None]).sum(0)>0
        dice=(1-(2*intersection[observed]+1e-6)/(denominator[observed]+1e-6)).mean() if observed.any() else zero
        existence=F.softplus(-result.existence_logits[slots]).mean()
    else:
        dice=existence=zero
    classes=targets.instance_classes[matched_ids-1]
    known=classes>=0
    classification=F.cross_entropy(result.class_logits[slots[known]],classes[known]) if known.any() else zero
    observation=result.diagnostics['observation_loss']
    role=zero if role_loss is None else role_loss
    total=assignment+dice+.25*existence+.25*classification+observation+.25*role
    return dict(total=total,assignment=assignment,dice=dice,existence=existence,
        classification=classification,observation=observation,role=role,
        matched_instances=zero.new_tensor(len(slots)),
        unsupported_instances=zero.new_tensor(len(targets.instance_classes)-len(slots)))


def include_unobserved_objects(metrics,targets):
    """Keep the full annotation denominator beside the measured surface support."""
    metrics=dict(metrics)
    count=len(targets.instance_classes)
    observed={r['instance_id'] for r in metrics['instances']}
    missing=[i for i in range(1,count+1) if i not in observed]
    metrics['observed_gt_instances']=metrics['gt_instances']
    metrics['objects_without_unambiguous_surface_samples']=missing
    metrics['gt_instances']=count
    metrics['unknown_class_gt_instances']=int((targets.instance_classes<0).sum())
    metrics['mean_matched_iou']=sum(r['iou'] for r in metrics['instances'])/count if count else None
    metrics['instances']+= [dict(instance_id=i,class_id=int(targets.instance_classes[i-1]),prediction_id=0,
        prediction_class_id=-1,iou=0.,size=0,split=False,covered_fraction=0.,no_surface_samples=True) for i in missing]
    metrics['instances'].sort(key=lambda r:r['instance_id'])
    for value in metrics['thresholds'].values():
        value['false_negative']=count-value['true_positive']
        value['recall']=value['true_positive']/count if count else None
    return metrics
