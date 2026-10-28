"""Stage isolation and reproducible continuation using actual tiny PanSt3R.

Synthetic views exercise training bookkeeping; these are not pretrained results.
"""
import json
from pathlib import Path

import pytest
import torch

from category_priors.instance_formation.model import InstanceFormationModel
from category_priors.instance_formation.panst3r_adapter import SharedQueryPanSt3R, add_upstream_paths
from category_priors.instance_formation.training import FormationTrainer
from experiments.instance_formation.train import ending_epoch, validate_scene_lists
from test_instance_formation_panst3r import tiny_real_model
from test_instance_formation_training_feedback import _views


UPSTREAM = Path(__file__).resolve().parents[3] / '.agents/reference-code/20261027'


def make_trainer(monkeypatch, **overrides):
    if not (UPSTREAM / 'panst3r/src/panst3r/panst3r.py').is_file():
        pytest.skip('Pinned real upstream source is required')
    add_upstream_paths(UPSTREAM / 'panst3r', UPSTREAM / 'must3r')
    torch.set_num_threads(2)
    backbone = tiny_real_model(monkeypatch)
    model = InstanceFormationModel(SharedQueryPanSt3R(backbone, low_resolution=32,
                                    coarse_mask_resolution=8), mask_dim=16)
    config = dict(seed=91, epochs=200, mask_points=16, supervision='perception',
                  gradient_accumulation=2, **overrides)
    return FormationTrainer(model, ['chair', 'table'], config, device='cpu')


class Scenes:
    epoch = 7

    def __init__(self, ply):
        self.ply = str(ply)

    def __len__(self):
        return 3

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        identity = ['scene0000_00', 'scene0000_01', 'scene0001_00'][index]
        views = _views(2)
        for view in views:
            view['scene_id'] = identity
            view['frame_index'] = self.epoch * 100 + view['camera_id']
        return views, dict(scene_id=identity, gaussian_ply=self.ply)


def test_explicit_gaussian_stage_rejects_incomplete_manifest_and_physical_overlap(tmp_path):
    def manifest(name, ply=None):
        p = tmp_path / f'{name}.json'
        p.write_text(json.dumps(dict(scene_id=name, frames=[{}], gaussian_ply=ply)))
        return str(p)

    ply = tmp_path / 'present.ply'
    ply.write_text('Not loaded by this metadata preflight')
    train = [manifest('scene0000_00', str(ply)), manifest('scene0001_00')]
    validate_scene_lists(train, [manifest('scene0002_00')])
    with pytest.raises(FileNotFoundError, match='scene0001_00'):
        validate_scene_lists(train, None, require_gaussians=True)
    with pytest.raises(ValueError, match='physical scenes overlap'):
        validate_scene_lists(train, [manifest('scene0000_01')])
    assert ending_epoch(5, 200, 6) == 6
    with pytest.raises(ValueError):
        ending_epoch(5, 200, 4)
    with pytest.raises(ValueError):
        ending_epoch(0, 200, 201)


def test_perception_training_ignores_present_ply_and_epoch_resume_is_identical(monkeypatch, tmp_path):
    ply = tmp_path / 'invalid.ply'
    ply.write_text('This would fail if perception training attempted Gaussian loading')
    scenes = Scenes(ply)
    trainer = make_trainer(monkeypatch)
    rows = trainer.train_epoch(scenes, 0, output_dir=tmp_path / 'run')
    assert all(not row['has_gaussians'] and row['membership'] == 0 for row in rows)
    assert not (tmp_path / 'run/latest.pt.tmp').exists()
    uninterrupted = trainer.train_epoch(scenes, 1)
    resumed = make_trainer(monkeypatch)
    assert resumed.resume(tmp_path / 'run/latest.pt') == 1
    continued = resumed.train_epoch(scenes, 1)
    assert continued == uninterrupted
    for key, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)
    resumed.config['supervision'] = 'gaussian'
    with pytest.raises(ValueError, match='training stage'):
        resumed.resume(tmp_path / 'run/latest.pt')
    resumed.config['supervision'] = 'perception'
    resumed.config['epochs'] = 201
    with pytest.raises(ValueError, match='total cosine schedule'):
        resumed.resume(tmp_path / 'run/latest.pt')


def test_development_loss_is_fixed_physical_weighted_and_never_updates_model(monkeypatch, tmp_path):
    trainer = make_trainer(monkeypatch)
    scenes = Scenes(tmp_path / 'missing.ply')
    trainer.model.train()
    trainer.model.perception.backbone.dino_encoder.eval()
    before = {key: value.clone() for key, value in trainer.model.state_dict().items()}
    modes = [module.training for module in trainer.model.modules()]
    rng = torch.get_rng_state().clone()
    first = trainer.validate_perception(scenes)
    assert torch.equal(rng, torch.get_rng_state())
    assert scenes.epoch == 7
    assert [module.training for module in trainer.model.modules()] == modes
    torch.manual_seed(3000)
    second = trainer.validate_perception(scenes)
    assert second == first
    assert first['scan_count'] == 3 and first['physical_scene_count'] == 2
    losses = [row['loss'] for row in first['scenes']]
    assert first['physical_scene_mean'] == pytest.approx(((losses[0] + losses[1]) / 2 + losses[2]) / 2)
    assert all(row['frames'] == [0, 1] for row in first['scenes'])
    assert first['three_dimensional_ap'] is False
    assert not trainer.optimizer.state
    for key, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in trainer.model.parameters())
