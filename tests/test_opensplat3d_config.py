from pathlib import Path

from omegaconf import OmegaConf


def test_8e6_config_contract():
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/opensplat3d/8e6.yaml")
    assert cfg.model.mask_subdir == "sam"
    assert cfg.model.mask_dim == 8
    assert cfg.model.init_ply.endswith("scene_point_cloud.ply")
    assert cfg.opt.only_features is True
    assert cfg.opt.static_xyz is True
    assert cfg.cluster.enabled is True
    assert cfg.cluster.min_size == 32
    assert cfg.lang.enabled is False
    assert cfg.export_scannetpp.enabled is False
