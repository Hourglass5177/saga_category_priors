"""Unknown pixels must change neither Hungarian assignment nor mask gradients."""
from pathlib import Path

import pytest
import torch

from category_priors.instance_formation.panst3r_adapter import add_upstream_paths
from category_priors.instance_formation.panoptic_supervision import (
    PanopticSupervision, pack_panoptic_supervision,
)


@pytest.fixture(scope='module', autouse=True)
def real_upstream():
    root = Path(__file__).resolve().parents[3] / '.agents/reference-code/20261027'
    if not (root / 'panst3r/src/panst3r/criterion/panoptic.py').is_file():
        pytest.skip('Real patched PanSt3R checkout is required')
    add_upstream_paths(root / 'panst3r', root / 'must3r')


def _example():
    labels = torch.zeros(4, 4, dtype=torch.long)
    labels[:2, :2] = 1
    valid = torch.ones(4, 4, dtype=torch.bool)
    valid[:, 2:] = False
    views = [{'pan_inst_id': labels, 'pan_cls_id': torch.zeros_like(labels), 'pan_valid_mask': valid}]
    masks = torch.tensor([[[4., 4., -8., -8.], [4., 4., -8., -8.], [-4., -4., 8., 8.], [-4., -4., 8., 8.]],
                          [[-4., -4., 8., 8.], [-4., -4., 8., 8.], [4., 4., -8., -8.], [4., 4., -8., -8.]]], requires_grad=True)
    preds = {'pred_masks': [masks], 'pred_logits': torch.zeros(1, 2, 2, requires_grad=True)}
    return preds, views


def test_unknown_pixels_do_not_change_matching_loss_or_gradient():
    criterion = PanopticSupervision(num_points=64)
    preds, views = _example()
    other = {'pred_logits': preds['pred_logits'].detach().clone().requires_grad_(),
             'pred_masks': [preds['pred_masks'][0].detach().clone()]}
    other['pred_masks'][0][:, :, 2:] = torch.tensor([1000., -1000.])[:, None, None]
    other['pred_masks'][0].requires_grad_()
    prepared, gt = pack_panoptic_supervision(preds, views, ['chair', 'table'])
    targets = criterion.loss._prepare_targets(gt, ['chair', 'table'], torch.device('cpu'))
    changed, _ = pack_panoptic_supervision(other, views, ['chair', 'table'])
    torch.manual_seed(12)
    a = criterion.loss.criterion.matcher(prepared, targets)
    torch.manual_seed(12)
    b = criterion.loss.criterion.matcher(changed, targets)
    assert a[0][0].tolist() == b[0][0].tolist() == [0]
    torch.manual_seed(12)
    loss_a, _ = criterion(preds, views, ['chair', 'table'])
    torch.manual_seed(12)
    loss_b, _ = criterion(other, views, ['chair', 'table'])
    torch.testing.assert_close(loss_a, loss_b, atol=0, rtol=0)
    loss_a.backward()
    loss_b.backward()
    assert torch.count_nonzero(preds['pred_masks'][0].grad[:, :, 2:]) == 0
    assert preds['pred_masks'][0].grad[:, :, :2].abs().sum() > 0
    torch.testing.assert_close(preds['pred_masks'][0].grad, other['pred_masks'][0].grad)


@pytest.mark.parametrize('label_mode', ['sigmoid', 'softmax'])
def test_wholly_unknown_scene_has_zero_loss(label_mode):
    criterion = PanopticSupervision(num_points=16, label_mode=label_mode)
    preds, views = _example()
    views[0]['pan_valid_mask'].zero_()
    if label_mode == 'softmax':
        preds['pred_logits'] = torch.randn(1, 2, 3, requires_grad=True)
    loss, _ = criterion(preds, views, ['chair', 'table'])
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(preds['pred_logits'].grad) == 0
    assert torch.count_nonzero(preds['pred_masks'][0].grad) == 0


def test_observed_empty_scene_still_supervises_unmatched_queries():
    criterion = PanopticSupervision(num_points=16)
    preds, views = _example()
    views[0]['pan_inst_id'].zero_()
    loss, _ = criterion(preds, views, ['chair', 'table'])
    assert loss > 0
    loss.backward()
    assert preds['pred_logits'].grad.abs().sum() > 0


def test_variable_view_sizes_and_full_vocabulary_are_retained():
    criterion = PanopticSupervision(num_points=16)
    preds, views = _example()
    views.append({'pan_inst_id': torch.full((2, 3), 2), 'pan_cls_id': torch.ones(2, 3, dtype=torch.long),
                  'pan_valid_mask': torch.ones(2, 3, dtype=torch.bool)})
    preds['pred_masks'].append(torch.randn(2, 2, 3, requires_grad=True))
    packed, gt = pack_panoptic_supervision(preds, views, ['chair', 'table'])
    assert packed['pred_masks'].shape == (1, 2, 2, 4, 4)
    assert not gt[1]['valid_mask'][0, 2:].any()
    targets = criterion.loss._prepare_targets(gt, ['chair', 'table'], torch.device('cpu'))
    assert targets[0]['labels'].tolist() == [0, 1]
    assert targets[0]['output_mask'].tolist() == [True, True]
    loss, _ = criterion(preds, views, ['chair', 'table'])
    loss.backward()
    assert torch.isfinite(loss) and preds['pred_masks'][1].grad.abs().sum() > 0


def test_explicit_unknown_mask_is_required():
    preds, views = _example()
    del views[0]['pan_valid_mask']
    with pytest.raises(ValueError, match='explicit'):
        pack_panoptic_supervision(preds, views, ['chair', 'table'])


def test_tail_class_is_supervised_without_a_category_whitelist():
    classes = [f'class-{index}' for index in range(200)]
    preds, views = _example()
    views[0]['pan_cls_id'].fill_(199)
    preds['pred_logits'] = torch.zeros(1, 2, 200, requires_grad=True)
    criterion = PanopticSupervision(num_points=16)
    packed, gt = pack_panoptic_supervision(preds, views, classes)
    targets = criterion.loss._prepare_targets(gt, classes, torch.device('cpu'))
    assert targets[0]['labels'].tolist() == [199]
    assert targets[0]['output_mask'].sum() == 200
    loss, _ = criterion(preds, views, classes)
    loss.backward()
    assert preds['pred_logits'].grad[0, :, 199].abs().sum() > 0
