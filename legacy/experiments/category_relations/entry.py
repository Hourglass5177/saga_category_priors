"""Prepend this deployment while retaining the established native backend path."""
import runpy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
module=sys.argv[1]
sys.argv=sys.argv[1:]
runpy.run_module(module,run_name='__main__')
