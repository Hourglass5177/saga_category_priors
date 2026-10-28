"""Load only this implementation before the existing, accepted runtime paths."""
import os
from pathlib import Path
import runpy
import sys

CODE = Path("/saga-runtime/joint-instance")
if sys.version_info[:2] == (3, 10):
    # The baseline interpreter uses its CUDA 11/PyTorch 2.4 extensions. The
    # outer supervisor's CUDA 12/Python 3.12 overlay is ABI-incompatible.
    sys.path[:] = [p for p in sys.path if not p.startswith("/saga-runtime/overlay/dev2")]
    os.environ["PYTHONPATH"] = ":".join(p for p in os.environ.get("PYTHONPATH", "").split(":")
                                      if not p.startswith("/saga-runtime/overlay/dev2"))
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = str(CODE) + ":" + os.environ.get("PYTHONPATH", "")
kind = sys.argv.pop(1)
if kind == "module":
    sys.argv[0] = "category_priors.joint_instance"
    runpy.run_module(sys.argv[0], run_name="__main__")
elif kind in ("reconstruct", "reconstruct_scannetpp"):
    if kind == "reconstruct_scannetpp":
        import torch
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(9 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    source = Path("/root/autodl-tmp/saga/workspace/saga")
    sys.path.insert(0, str(source))
    sys.argv[0] = str(source / "train_scene.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    sys.argv[0] = str(Path(__file__).with_name(kind))
    runpy.run_path(sys.argv[0], run_name="__main__")
