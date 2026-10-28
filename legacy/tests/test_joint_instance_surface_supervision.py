"""Actual ambiguity/unknown counterexamples for surface supervision."""
from types import SimpleNamespace
import pytest
torch=pytest.importorskip('torch')
from category_priors.joint_instance.surface_supervision import SurfaceTargets,surface_loss


def test_ambiguous_identity_is_marginalized_and_unknown_ray_has_no_gradient():
    mass=torch.tensor([[.05,.3,.5,.05],[.2,.4,.2,.1]],dtype=torch.float64,requires_grad=True)
    allowed=torch.tensor([[False,True,True,False],[True,False,False,True]])
    targets=SurfaceTargets(allowed,torch.tensor([1.,0.]),torch.tensor([-1,-1,-1]),torch.tensor([-1,-1]))
    result=SimpleNamespace(class_logits=torch.zeros(3,2,dtype=torch.float64),
        existence_logits=torch.zeros(3,dtype=torch.float64),diagnostics={'observation_loss':mass.sum()*0})
    values=surface_loss(result,mass,targets)
    torch.testing.assert_close(values['assignment'],-torch.tensor(.8,dtype=torch.float64).log())
    assert float(values['unsupported_instances'])==1
    values['assignment'].backward()
    torch.testing.assert_close(mass.grad[0,1:3],torch.tensor([-1.25,-1.25],dtype=torch.float64))
    assert mass.grad[1].abs().sum()==0
    assert values['dice']==0  # Ambiguity cannot become two separate full masks.


def test_capacity_counts_unseen_and_unknown_class_objects():
    targets=SurfaceTargets(torch.tensor([[False,True,False,False]]),torch.ones(1),
        torch.tensor([-1,-1,-1]),torch.tensor([1]))
    result=SimpleNamespace(class_logits=torch.zeros(2,2),existence_logits=torch.zeros(2),diagnostics={'observation_loss':torch.tensor(0.)})
    with pytest.raises(ValueError,match='Complete annotated object capacity'):
        surface_loss(result,torch.tensor([[.1,.8,.1]]),targets)
