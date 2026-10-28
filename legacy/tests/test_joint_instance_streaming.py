"""Streaming must preserve full memberships, observations and parameter gradients."""
import copy
import pytest
torch = pytest.importorskip('torch')
from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.observations import ObservationRoleModel
from category_priors.joint_instance.rendering import project_memberships
from category_priors.joint_instance.streaming import StreamedScene
from category_priors.joint_instance.types import SceneInput, RayBundle, ObservationGroup


def specimen():
    torch.manual_seed(12)
    xyz = torch.randn(31,3, dtype=torch.float64)*.12
    feature = torch.randn(31,5, dtype=torch.float64)
    # Overlapping contributors in two views, including zero-observation points.
    ri = torch.arange(16).repeat_interleave(3)
    gi = (torch.arange(48)*7)%29
    rays = RayBundle(ri, gi, torch.full((48,), .25, dtype=torch.float64),
        torch.full((16,), .25, dtype=torch.float64), torch.arange(16)//8)
    observations = [ObservationGroup('a','a',torch.arange(8),
        torch.tensor([[0,1,1,1,0,0,0,0],[0,0,1,1,1,0,0,0]], dtype=torch.float64),
        torch.randn(2,8,dtype=torch.float64))]
    return SceneInput('unit','unit',xyz,feature,rays,observations)


def check_equivalence(device="cpu"):
    device = torch.device(device)
    torch.set_num_threads(2)
    torch.manual_seed(9)
    scene = specimen()
    dense = JointInstanceModel(JointInstanceConfig(input_dim=5,num_classes=3,num_objects=4,
        num_regions=3,hidden_dim=8,iterations=2,point_chunk_size=7), ObservationRoleModel()).double().to(device)
    streamed = copy.deepcopy(dense)
    device_scene = scene.to(device)
    original = dense(device_scene)
    runner = StreamedScene(streamed, scene)
    result = runner.forward()
    chunks = list(runner.assignment_chunks(result))
    assignment = torch.cat([v[0] for v in chunks])
    regions = torch.cat([v[1] for v in chunks])
    torch.testing.assert_close(assignment, original.assignment, atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(regions, original.regions, atol=1e-9,rtol=1e-8)
    mass = project_memberships(device_scene.rays,original.assignment)
    torch.testing.assert_close(result.ray_mass, mass, atol=1e-9,rtol=1e-8)
    extra = runner.project(result, scene.rays)
    torch.testing.assert_close(extra, mass, atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(result.class_logits,original.class_logits,atol=1e-9,rtol=1e-8)
    for key in ('observation_loss','structure_scores'):
        torch.testing.assert_close(result.diagnostics[key],original.diagnostics[key],atol=1e-9,rtol=1e-8)
    target = torch.linspace(.1,.9,mass.numel(),dtype=mass.dtype,device=device).reshape_as(mass)
    def objective(mass, logits, diagnostics):
        return ((mass-target)**2).mean()+logits.square().mean()*.01+diagnostics['observation_loss']+diagnostics['structure_scores'].mean()*.01
    objective(mass,original.class_logits,original.diagnostics).backward()
    objective((result.ray_mass+extra)/2,result.class_logits,result.diagnostics).backward()
    for (name,parameter),(other_name,other) in zip(dense.named_parameters(),streamed.named_parameters()):
        assert name == other_name
        if parameter.grad is None or other.grad is None:
            assert parameter.grad is None and other.grad is None, name
        else:
            torch.testing.assert_close(other.grad,parameter.grad,atol=2e-8,rtol=2e-6,msg=name)



def test_streamed_model_preserves_assignments_projection_and_gradients():
    check_equivalence()
