import json
import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.category_relations import memory, controller


def test_real_cuda_failure_requires_live_tensors_not_cached_pool():
    row = dict(error='RuntimeError: Qwen inference API failure: CUDA out of memory. Tried to allocate 96.00 MiB.',
               peak_allocated_mib=17738, peak_reserved_mib=26000, non_torch_mib=518)
    assert memory.oom_required_mib(row) == 18496
    assert memory.oom_required_mib(dict(row, error='TypeError: wrong processor content')) is None
    assert memory.oom_required_mib(dict(row, peak_allocated_mib=0)) is None


def profile_does_not_initialize_cuda_or_swallow_failure(tmp_path):
    try:
        with memory.profile_memory('shared'):
            raise ValueError('a real implementation error')
    except ValueError:
        pass
    else:
        assert False, 'profiling must preserve stage errors'
    row = json.loads(next((tmp_path/'memory/shared').glob('*.json')).read_text())
    assert row['status'] == 'failed'
    assert row['peak_allocated_mib'] == 0
    assert 'required_free_mib_from_failure' not in row


def recovery_waits_for_closed_lease_and_changes_resource_requirement(tmp_path):
    (tmp_path/'control').mkdir()
    attempt = dict(task_id='stage', status='failed', started_at=10, lease_id='old-lease')
    state = dict(active=[dict(task_id='stage')], attempts=[attempt])
    ledger = SimpleNamespace(status=lambda: state)
    job = dict(id='stage', measure_memory=True, memory_stage='relations', required_free_mib=19000)
    assert not controller.memory_recovery(job, attempt, ledger)
    state['active'] = []
    assert controller.memory_recovery(job, attempt, ledger)
    assert job['required_free_mib'] == 20500
    assert 'old-lease' in job['recovery_reason']
    saved = json.loads((tmp_path/'control/stage-resources.json').read_text())
    assert saved['required_free_mib'] == 20500
    state['attempts'] += [dict(attempt, recovery_reason=job['recovery_reason']) for _ in range(2)]
    assert not controller.memory_recovery(job, attempt, ledger)


class MemorySchedulingTests(unittest.TestCase):
    def test_cuda_allocation_requirement(self):
        test_real_cuda_failure_requires_live_tensors_not_cached_pool()

    def test_observer_preserves_errors_without_cuda_init(self):
        with TemporaryDirectory() as directory:
            with patch.object(memory, 'OUTPUT', Path(directory)), patch.dict(sys.modules, {
                'torch': SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))}):
                profile_does_not_initialize_cuda_or_swallow_failure(Path(directory))

    def test_recovery_requires_cleanup_and_is_bounded(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(controller, 'OUTPUT', root), patch.object(memory, 'latest_failure',
                return_value=(dict(required_free_mib_from_failure=20500), root/'measurement.json')):
                recovery_waits_for_closed_lease_and_changes_resource_requirement(root)


if __name__ == '__main__':
    unittest.main()
