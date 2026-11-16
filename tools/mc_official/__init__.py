"""Adapted MaskClustering graph core (Yan et al., CVPR 2024).

Source: https://github.com/PKU-EPIC/MaskClustering (arXiv:2401.07745).
Changes: CPU execution and a project-specific backprojection adapter; the graph
logic (view-consensus construction and iterative clustering) is kept as published.
The upstream repository has no LICENSE file; this adaptation is used with explicit
permission from the project owner and must cite the paper in any publication.
"""
