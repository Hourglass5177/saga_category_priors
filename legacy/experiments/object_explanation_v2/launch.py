"""Use the accepted L40 runtime, with this experiment's isolated source first."""
import os
from pathlib import Path
import runpy
import sys

os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'

CODE = Path('/saga-runtime/object-explanation-v2-20261013')
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE/'experiments/object_explanation_v2'))
os.environ['PYTHONPATH'] = ':'.join([str(CODE),str(CODE/'experiments/object_explanation_v2'),os.environ.get('PYTHONPATH','')])
if sys.argv[1] == 'test':
    import pytest
    raise SystemExit(pytest.main([str(CODE/'tests/category_priors/test_object_explanation.py'),
        str(CODE/'tests/category_priors/test_shared_object_explanation.py'), '-q', '-p', 'no:cacheprovider', *sys.argv[2:]]))
script = sys.argv.pop(1)
sys.argv[0] = str(CODE/'experiments/object_explanation_v2'/script)
runpy.run_path(sys.argv[0], run_name='__main__')
