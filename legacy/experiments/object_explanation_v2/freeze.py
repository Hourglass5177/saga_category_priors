"""Content receipts for inference code and fixed evidence, without GT reads."""
from pathlib import Path
from matrix import OUT,SOURCE,contexts,sha,freeze
from run_effective_repair import read,save


def main():
    freeze();root=Path(__file__).resolve().parents[2];files=set()
    for mode in ('category','global'):
        plan=read(SOURCE/mode/'plan.json')
        for name in ('scale_priors','sam_spec','alpha_spec'):files.add(Path(plan[name]))
        for binding in plan['bindings'].values():
            files.update(Path(binding[name]['path']) for name in ('assets','spec'))
        for ref in plan['contributor_files'].values():
            files.add(Path(ref['path']))
            if ref['kind']=='npy_record':
                files.update(Path(ref['path']).parents[2]/arr['path'] for arr in ref['arrays'].values())
        for c in contexts(mode):
            bank=read(c['bank'])
            files.update(Path(r['members_file']) for r in bank['candidates'])
            for p in bank['reference_pool']:
                files.update(Path(p)/n for n in ('observation.json','prediction.npz','alpha.npz'))
    for file in (OUT/'model-inputs').glob('*/*/complete.json'):
        files.add(file)
        for p in read(file)['paths']:files.update(Path(p)/n for n in ('observation.json','prediction.npz','alpha.npz'))
    files.update((OUT/'generated').rglob('*.npz'))
    evidence={str(f):sha(f) for f in sorted(files) if f.is_file()}
    code={str(f.relative_to(root)):sha(f) for f in root.rglob('*.py') if '__pycache__' not in str(f)}
    target=OUT/'frozen-content.json'
    if target.exists():
        history=OUT/'freeze-history';history.mkdir(exist_ok=True)
        (history/(sha(target)+'.json')).write_bytes(target.read_bytes())
    save(target,dict(code=code,evidence=evidence,gt_reads=0,
        candidate_generation='construction only; q50; all original candidates retained'))
    print('FROZEN CONTENT',len(code),len(evidence),flush=True)


if __name__=='__main__':main()
