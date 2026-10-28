"""Check the CPU acceleration against the immutable original implementation."""
import ast
from pathlib import Path
import time
import numpy as np
from category_priors.regional_evidence import compose_observed_regions,member_regions
from matrix import OUT
from run_effective_repair import save


def main():
    file=Path('/root/autodl-tmp/saga/workspace/object-explanation-corrected-20260919/category_priors/regional_evidence.py')
    source=ast.parse(file.read_text());node=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='compose_observed_regions')
    namespace=dict(np=np,member_regions=member_regions)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),namespace)
    original=namespace['compose_observed_regions'];rng=np.random.default_rng(1729);old_seconds=new_seconds=0.
    for trial in range(20):
        ids=np.arange(1024).reshape(32,32);base=np.flatnonzero(rng.random(1024)<.45);proposal=np.flatnonzero(rng.random(1024)<.6)
        obs=[]
        for c in ('a','b','c'):
            mask=rng.random(ids.shape)<.6;known=rng.random(ids.shape)<.8
            obs.append(dict(camera=c,known=known,positive_ids=ids[mask&known],negative_ids=ids[~mask&known]))
        args=(base,proposal,obs,[('a','b'),('b','c')],[ids,ids,ids])
        start=time.monotonic();expected,et=original(*args);old_seconds+=time.monotonic()-start
        start=time.monotonic();actual,at=compose_observed_regions(*args);new_seconds+=time.monotonic()-start
        assert np.array_equal(expected,actual) and et==at
    result=dict(cases=20,exact_member_and_trace_equality=True,old_seconds=old_seconds,new_seconds=new_seconds)
    save(OUT/'optimization-equivalence.json',result);print(result,flush=True)


if __name__=='__main__':main()
