"""Package reviewable results and member outputs; keep model cache on L40."""
import tarfile
from matrix import OUT
from run_effective_repair import read


def main():
    assert len(read(OUT/'report/results.json')['objects'])==120
    assert read(OUT/'actual-answer-equivalence.json')['all_match']
    assert not read(OUT/'gpu-receipt.json')['active']
    file=OUT.with_name(OUT.name+'-delivery.tar.gz')
    entries=list(OUT.glob('*.json'))+list(OUT.glob('*.jsonl'))
    entries += [OUT/n for n in ('report','R0','R1','R2','R3','answers','generated','model-inputs','jobs','freeze-history')]
    with tarfile.open(file,'w:gz',compresslevel=3) as archive:
        for path in entries:
            if path.exists():archive.add(path,arcname=path.relative_to(OUT))
    print('DELIVERY',file,file.stat().st_size,flush=True)


if __name__=='__main__':main()
