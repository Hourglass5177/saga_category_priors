"""Isolated training-step timings and numerical comparisons from a frozen copy.

Never writes a training checkpoint. Every trial restores model, AdamW and RNG;
only training scenes are read. Run serially under the existing GPU supervisor.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from category_priors.joint_instance.augmentation import augment_evidence
from category_priors.joint_instance.data import load_scene, load_targets, read_manifest
from category_priors.joint_instance.losses import JointInstanceCriterion, LossConfig
from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.observations import ObservationRoleModel


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def restore_rng(saved):
    torch.set_rng_state(saved['torch_rng'].cpu())
    np.random.set_state(saved['numpy_rng'])
    random.setstate(saved['python_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])


def instrument(instance, name, label):
    original = getattr(instance, name)
    def measured(*args, **kwargs):
        with torch.profiler.record_function(label):
            return original(*args, **kwargs)
    setattr(instance, name, measured)


def compare(result, reference):
    a, b = result['gradient'].double(), reference['gradient'].double()
    delta = a - b
    pa, pb = result['parameters'].double(), reference['parameters'].double()
    return dict(loss_absolute=abs(result['loss'] - reference['loss']),
                gradient_relative_l2=float(delta.norm() / b.norm().clamp_min(1e-12)),
                gradient_max_absolute=float(delta.abs().max()),
                gradient_cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                parameter_update_max_absolute=float((pa - pb).abs().max()),
                sampled_membership_max_absolute=float((result['membership'] - reference['membership']).abs().max()),
                sampled_instance_agreement=float((result['membership'].argmax(-1) == reference['membership'].argmax(-1)).float().mean()),
                rng_equal=bool(torch.equal(result['cpu_rng'], reference['cpu_rng']) and
                               all(torch.equal(x, y) for x, y in zip(result['cuda_rng'], reference['cuda_rng']))))


def run_trial(saved, row, variant, mode, output, *, profile=False):
    config = JointInstanceConfig(**saved['model_config'])
    config.structure_mode = mode
    if variant == 'chunk32768':
        config.point_chunk_size = 32768
    elif variant == 'no_iteration_checkpoint':
        config.checkpoint_iterations = False
    elif variant not in ('baseline', 'amp_bf16', 'cache_observations'):
        raise ValueError(variant)
    model = JointInstanceModel(config, ObservationRoleModel(feature_dim=saved['observation_dim'])).cuda()
    model.load_state_dict(saved['model'])
    model.observation_model.freeze_calibration(freeze_classifier=False)
    model.train()
    model.observation_model.cache_prepared_groups = variant == 'cache_observations'
    optimizer = torch.optim.AdamW(model.parameters(), lr=saved['optimizer']['param_groups'][0]['lr'])
    optimizer.load_state_dict(saved['optimizer'])
    objective = JointInstanceCriterion(LossConfig(**saved['loss_config']))
    if profile:
        for name in ('encode_points', '_initial_slots', '_decode', '_pool', '_structure_result', '_update_iteration'):
            instrument(model, name, 'model/' + name)
        instrument(model.observation_model, 'evaluate', 'model/observations')
        instrument(objective, 'forward', 'criterion/forward')
    restore_rng(saved)
    timing = {}
    def phase(name, function):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.profiler.record_function('phase/' + name):
            result = function()
        torch.cuda.synchronize()
        timing[name] = time.perf_counter() - start
        print(json.dumps(dict(event='phase', trial=output.name, phase=name, seconds=timing[name])), flush=True)
        return result
    profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False) if profile else nullcontext()
    torch.cuda.reset_peak_memory_stats()
    with profiler as trace:
        scene, target = phase('load_cpu', lambda: (load_scene(row['input']), load_targets(row['target'])))
        scene, target = phase('transfer', lambda: (scene.to('cuda'), target.to('cuda')))
        scene = phase('augmentation', lambda: augment_evidence(scene, *saved['evidence_dropout']))
        optimizer.zero_grad(set_to_none=True)
        precision = torch.autocast('cuda', dtype=torch.bfloat16) if variant == 'amp_bf16' else nullcontext()
        with precision:
            state = phase('forward', lambda: model(scene))
            values = phase('criterion', lambda: objective(model, scene, target, state))
        if not torch.isfinite(values['total']):
            raise FloatingPointError('nonfinite loss')
        phase('backward', lambda: values['total'].backward())
        # Capture BEFORE clipping; numerical comparison includes all parameters.
        gradient = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1).cpu()
                              for p in model.parameters()])
        def update():
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            return norm
        norm = phase('optimizer', update)
        result = dict(loss=float(values['total'].detach()), gradient=gradient,
            parameters=torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()]),
            membership=state.assignment.detach()[::max(1, len(state.assignment)//10000)].float().cpu(),
            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    record = dict(status='complete', variant=variant, mode=mode, scene_id=row['scene_id'],
        checkpoint_step=saved['step'], timing_seconds=timing, total_seconds=sum(timing.values()),
        loss=result['loss'], gradient_norm=float(norm), points=len(scene.xyz), groups=len(scene.observations),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        profile=profile, diagnostic_only=True)
    if profile:
        averages = trace.key_averages()
        events = []
        for event in averages:
            events.append(dict(name=event.key, calls=event.count,
                self_cpu_ms=event.self_cpu_time_total/1000, cpu_ms=event.cpu_time_total/1000,
                self_device_ms=getattr(event, 'self_device_time_total', 0)/1000,
                device_ms=getattr(event, 'device_time_total', 0)/1000))
        write(output.with_suffix('.operators.json'), sorted(events, key=lambda x:x['self_device_ms'], reverse=True))
        write(output.with_suffix('.ranges.json'), [x for x in events if x['name'].startswith(('phase/', 'model/', 'criterion/'))])
    torch.save(result, output.with_suffix('.numerics.pt'))
    write(output.with_suffix('.json'), record)
    return record, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', default=['baseline', 'baseline', 'chunk32768', 'no_iteration_checkpoint', 'amp_bf16', 'baseline'])
    parser.add_argument('--scenes', nargs='+', default=['scene0191_00'])
    parser.add_argument('--modes', nargs='+', default=['category'])
    parser.add_argument('--profile-index', type=int, default=1)
    parser.add_argument('--anomaly', action='store_true', help='Locate a nonfinite backward operation on the frozen diagnostic step')
    args = parser.parse_args()
    torch.autograd.set_detect_anomaly(args.anomaly)
    args.output.mkdir(parents=True, exist_ok=False)
    # At most the original job's approximately 9 GiB PyTorch allocation budget.
    torch.cuda.set_per_process_memory_fraction(9 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    rows = [r for r in read_manifest(args.manifest)['train'] if r['scene_id'] in args.scenes]
    if len(rows) != len(args.scenes):
        raise ValueError('Only explicitly selected training scenes are allowed')
    records = []
    for row in rows:
        for mode in args.modes:
            reference = None
            for index, variant in enumerate(args.variants):
                name = f"{row['scene_id']}-{mode}-{index:02d}-{variant}"
                print(json.dumps(dict(event='trial_start', trial=name)), flush=True)
                try:
                    record, result = run_trial(saved, row, variant, mode, args.output/name,
                                               profile=index == args.profile_index)
                    if reference is None:
                        if variant != 'baseline':
                            raise ValueError('First trial must be the original implementation')
                        reference = result
                    else:
                        record['comparison_to_first_baseline'] = compare(result, reference)
                    records.append(record)
                    write((args.output/name).with_suffix('.json'), record)
                    print(json.dumps(dict(event='trial_complete', **record)), flush=True)
                    del result
                except (RuntimeError, FloatingPointError) as error:
                    record = dict(status='rejected', variant=variant, mode=mode, scene_id=row['scene_id'],
                                  error=f'{type(error).__name__}: {error}')
                    records.append(record)
                    write((args.output/name).with_suffix('.json'), record)
                    print(json.dumps(record), flush=True)
                    if reference is None:
                        raise
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
                write(args.output/'summary.json', records)
    print(json.dumps(dict(event='complete', trials=len(records))), flush=True)


if __name__ == '__main__':
    main()
