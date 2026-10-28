"""Read final immutable receipts after workers have exited; no GPU imports."""
import shutil
from matrix import OUT,ROOT,sha
from run_effective_repair import VERSION,read,save
from category_priors.object_verification.study import StudyLedger


def main():
    source=ROOT.parent/'study-ledger.jsonl';snapshot=OUT/'study-ledger-final.jsonl'
    shutil.copyfile(source,snapshot);state=StudyLedger(snapshot,VERSION).status()
    if state['active']:raise ValueError('GPU lease still active')
    ours=[a for a in state['attempts'] if 'object-v2-20261013' in a['task_id']]
    shared=[a for a in state['attempts'] if a['task_id'].startswith('category-scale-') and
        ('shared-regional-verification' in a['task_id'] or 'decision-query-verification' in a['task_id'])]
    calls=[read(p) for p in (OUT/'model-inputs').glob('*/*/model-call.json')]
    receipts=[read(p) for p in (OUT/'answers').glob('*/result.json')]
    result=dict(ledger_sha256=sha(source),active=[],attempts=ours,
        occupied_gpu_seconds=sum(a.get('occupied_gpu_seconds',0) for a in ours),
        shared_remaining_seconds=1080-sum(a.get('occupied_gpu_seconds',0) for a in shared),
        total_remaining_seconds=state['remaining_gpu_seconds'],sam_calls_started=len(calls),
        sam_calls_returned=sum(c['status']=='model_returned' for c in calls),
        sam_inputs_completed=len(list((OUT/'model-inputs').glob('*/*/complete.json'))),
        alpha_encodings_completed=len(list((OUT/'model-cache/semantics').glob('*/*.npz'))),
        paired_sources_completed=sum(r['complete'] for r in receipts),allocation=read(OUT/'gpu-allocation.json'))
    save(OUT/'gpu-receipt.json',result);print({k:v for k,v in result.items() if k!='attempts'},flush=True)


if __name__=='__main__':main()
