# MaskClustering graph core (adapted)

Source: [PKU-EPIC/MaskClustering](https://github.com/PKU-EPIC/MaskClustering), CVPR 2024,
[arXiv:2401.07745](https://arxiv.org/abs/2401.07745).

- `construction.py`, `node.py`, `iterative_clustering.py` keep the published graph logic.
- Changes: `.cuda()` -> `.cpu()`, package-local import of the project backprojection,
  lazy Open3D import. The data adapter lives in `tools/mc_backprojection.py`.
- Upstream has no LICENSE file; use is with the project owner's explicit permission.
  Cite the paper in any publication.
