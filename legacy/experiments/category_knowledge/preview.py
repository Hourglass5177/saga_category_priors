"""Inspect imported real G2 objects; no learned inference or evaluation labels."""
from pathlib import Path
import argparse
import numpy as np

from category_priors.category_knowledge.io import load_bundle, read_json, write_json, save_bundle
from category_priors.category_knowledge.types import TargetState, RegionGraph
from category_priors.category_knowledge.historical import load_camera_evidence
from category_priors.category_knowledge.regions import build_region_graph
from category_priors.category_knowledge.solver import preserve_result
from category_priors.category_knowledge.integration import match_to_decision, apply_local_decision
from category_priors.category_knowledge.report import write_object_report


def preview_historical(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    rows = []
    for entry in read_json(root / "index.json")["targets"]:
        dest = (root / entry["target"]).parent
        target = load_bundle(dest / "target", TargetState)
        if (dest / "regions" / "object.json").is_file():
            graph = load_bundle(dest / "regions", RegionGraph)
            graph.metadata.update(preview_only=True, partfield_features="frozen_extracted")
        else:
            with np.load(dest / "candidates.npz", allow_pickle=False) as data:
                graph = build_region_graph(target, data["original_ids"], data["xyz"],
                    camera_evidence=load_camera_evidence(dest / "observations.json"), current_owner=data["current_owner"],
                    metadata={"preview_only": True, "partfield_features": "not_extracted"})
        match = preserve_result(graph, "historical_G2_import_roundtrip_only")
        decision = match_to_decision(target, graph, match)
        members = apply_local_decision(target, decision)
        if not np.array_equal(members, target.initial_g2_ids):
            raise AssertionError("unchanged interpretation lost historical G2 membership")
        preview = dest / "baseline-preview"
        preview.mkdir(parents=True, exist_ok=True)
        save_bundle(graph, preview / "regions")
        views = []
        for i, ref in enumerate(target.observation_refs):
            with np.load(dest / ref["input"], allow_pickle=False) as inputs:
                rgb = inputs["rgb"]
            # G2 is the saved automatic prediction, not manual foreground.
            original = Path(target.metadata["source"])
            local_saved = Path("artifacts/dev2-object-scope-v2-20260909/c4-v1-mask-transfer-01/old_saved") / entry["case_id"]
            source = original if original.is_dir() else local_saved
            with np.load(source / f"view-{i}.npz", allow_pickle=False) as arrays:
                mask = arrays["G2"]
            fig, axis = plt.subplots(figsize=(8, 6))
            axis.imshow(rgb)
            axis.contour(mask, levels=[.5], colors=["#25eea6"], linewidths=1)
            axis.set_title(f"{target.scope_node} | saved G2 | {ref['camera_uid']}", fontsize=10)
            axis.axis("off")
            path = preview / f"construction-{i}.png"
            fig.savefig(path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            views.append({"path": str(path.resolve()), "camera_uid": ref["camera_uid"],
                          "role": "construction", "label": "Saved automatic G2"})
        foreground = np.isin(graph.original_ids, members)
        xyz = graph.xyz
        low, high = xyz.min(0), xyz.max(0)
        center, radius = (low + high) / 2, max(float((high-low).max()) / 2, 1e-4)
        fig = plt.figure(figsize=(15, 5))
        for i, (elevation, azimuth) in enumerate(((20, 45), (20, 135), (75, 45))):
            axis = fig.add_subplot(1, 3, i+1, projection="3d")
            axis.scatter(*xyz[~foreground].T, s=1, c="#b9c1cb", alpha=.2, rasterized=True)
            axis.scatter(*xyz[foreground].T, s=2, c="#197bce", alpha=.85, rasterized=True)
            axis.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
                     zlim=(center[2]-radius, center[2]+radius))
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elevation, azimuth)
            axis.set_title(f"G2 {len(members)} / candidates {len(xyz)}", fontsize=10)
            axis.set_axis_off()
        fig.suptitle(target.scope_node + " — original Gaussian coordinates", fontsize=13)
        static = preview / "three-views.png"
        fig.savefig(static, dpi=140, bbox_inches="tight")
        plt.close(fig)
        views.append({"path": str(static.resolve()), "label": "Same-scale original-coordinate views"})
        html = write_object_report(preview, target, graph, match, decision, views=views)
        rows.append({"case_id": entry["case_id"], "scope": target.scope_node,
                     "g2_count": len(members), "candidate_count": len(xyz),
                     "anchor_count": len(target.identity_anchor_ids), "report": str(html),
                     "roundtrip_exact": True, "learned_inference": False})
    write_json(root / "baseline-preview.json", {"objects": rows})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True)
    print(preview_historical(parser.parse_args().historical))
