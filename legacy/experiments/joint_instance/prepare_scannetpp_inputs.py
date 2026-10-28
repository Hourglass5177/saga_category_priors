"""CPU full-image input adaptation, no ScanNet200 targets or fixed slot cap."""
import json
import os
from pathlib import Path
import time
import torch
from category_priors.joint_instance.data import prepare_scannetpp_scene, load_scene, save_scene
from category_priors.joint_instance.full_image import prepare_full_image_cache, FullImageCache

ROOT = Path("/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017")


def status(stage, **kwargs):
    record = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **kwargs)
    (ROOT/"input-adaptation-status.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


def main():
    torch.set_num_threads(4)
    for sid in ("00777c41d4", "00a231a370"):
        evidence = ROOT/"evidence"/sid
        selection = json.loads((evidence/"selected-views.json").read_text())
        sparse = ROOT/"inputs-loss-rays"/(sid+".npz")
        status("prepare_loss_rays", scene_id=sid)
        if not sparse.exists():
            scene = prepare_scannetpp_scene(selection["scene_root"], sparse,
                views=len(selection["views"]), rays_per_view=512, dense_features=evidence/"features",
                proposal_dir=evidence/"proposals", excluded_views=tuple(selection["excluded_views"]))
            if scene.metadata["views"] != selection["views"]:
                raise ValueError("Image selection changed")
            del scene
        cache = ROOT/"full-image"/sid
        status("full_image_statistics", scene_id=sid)
        if not (cache/"cache.json").exists():
            prepare_full_image_cache(sparse, evidence, cache)
        scene = load_scene(sparse)
        scene = FullImageCache(cache).aggregate(scene, list(range(len(scene.metadata["views"]))))
        destination = ROOT/"inputs-full-image"/(sid+".npz")
        if destination.exists():
            raise FileExistsError(destination)
        save_scene(scene, destination)
        status("scene_ready_for_alignment_review", scene_id=sid,
               gaussian_coverage=scene.metadata["full_image_coverage"], input=str(destination), learning_started=False)
        del scene
    status("ready_for_alignment_and_capacity_validation", learning_started=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed", error=repr(error))
        raise
