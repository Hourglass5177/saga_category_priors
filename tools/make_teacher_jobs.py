"""Write a ``tools/gpu_queue.py`` job list that runs the teacher's 4-step pipeline per scene.

Per scene two jobs:

``<run>-<scene>-b1``  ``run_pipeline.sh --stage all`` (masks -> scale -> features -> B1
                      postprocess with the default ``other_classes`` branch)
``<run>-<scene>-b0``  ``run_pipeline.sh --stage postprocess --disable-other-classes``
                      on the same masks/features

Everything is written under ``--out-root`` (the scene data stays read-only):

    <out-root>/work/<scene>/{masks,labels,mask_scales,contrastive_feature_point_cloud.ply,...}
    <out-root>/b1/<scene>/output.json   (+ stage_trace.{npz,json})
    <out-root>/b0/<scene>/output.json
    <out-root>/saga_root/<scene> -> scene root   (so evaluators take one --saga-root)

Dependencies and VRAM for ``tools/gpu_queue.py --workers N``: b0 runs ``after`` its b1
(it reuses b1's masks/features); after all scenes, two CPU jobs (``need_mib`` 0) write
``<out-root>/eval_b1.json`` and ``eval_b0.json`` with ``tools/eval_protocol.py`` when
``--gt`` is given.

Postprocess-only arms (``--work-from <out-root of an earlier run>``): no masks/features
are recomputed; per scene and per ``--arm NAME "ARGS"`` one ``--stage postprocess`` job
reuses ``<work-from>/work/<scene>`` and writes ``<out-root>/<NAME>/<scene>/output.json``
(+ ``eval_<NAME>.json``). Used for category size-prior arms on fixed features:

    python tools/make_teacher_jobs.py --scenes $SN/sn-t1/scenes.json --saga-root <scannet-saga>         --work-from $SN/sn-t1 --run sn-sp --sh-degree 0         --arm b1-prior "--size-prior prior" --arm b1-agnostic "--size-prior agnostic"         --out-root $SN/prior/sn --jobs $SN/prior/sn/jobs.jsonl --gt $W/outputs/gt

``--scenes`` is either the ScanNet++ config (``{"scenes": {sid: root}}``) or a ScanNet list
(``{"scenes": [sid, ...]}``) together with ``--saga-root``.

    python tools/make_teacher_jobs.py --scenes configs/benchmark/scannetpp_teacher.json \
        --run spp-t1 --sh-degree 3 --rotate none --label-mode span \
        --out-root $W/outputs/teacher/spp-t1 --jobs $W/outputs/teacher/spp-t1/jobs.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=None,
                        help="scene parent directory when --scenes is a plain list")
    parser.add_argument("--run", required=True, help="short run tag used in job names")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="directory with sam_vit_h_4b8939.pth, groundingdino_swint_ogc.pth, "
                             "GroundingDINO_SwinT_OGC.py")
    parser.add_argument("--pythonpath", default="",
                        help="extra PYTHONPATH (e.g. third_party/GroundingDINO)")
    parser.add_argument("--sh-degree", type=int, required=True)
    parser.add_argument("--rotate", choices=("cw", "none"), default=None)
    parser.add_argument("--label-mode", choices=("phrase", "span"), default=None)
    parser.add_argument("--work-from", type=Path, default=None,
                        help="out-root of an earlier run whose work/<scene> is reused "
                             "(postprocess-only arms)")
    parser.add_argument("--arm", nargs=2, action="append", default=[],
                        metavar=("NAME", "ARGS"),
                        help="postprocess-only arm: output sub-directory and extra "
                             "run_pipeline.sh arguments (with --work-from)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-iterations", type=int, default=None,
                        help="0 = adaptive min(10*cameras, 10000) budget of the B0/B1 baseline")
    parser.add_argument("--need-mib", type=int, default=16000,
                        help="free VRAM to start a full-pipeline job")
    parser.add_argument("--postprocess-need-mib", type=int, default=8000)
    parser.add_argument("--gt", type=Path, default=None,
                        help="SAGA20 GT directory; adds the two evaluation jobs")
    parser.add_argument("--min-mapped", type=float, default=0.90,
                        help="eval_protocol GT-vertex coverage gate (ScanNet++ 0.85)")
    args = parser.parse_args()
    if args.work_from is None and (args.rotate is None or args.label_mode is None):
        parser.error("--rotate and --label-mode are required unless --work-from is given")
    if args.work_from is not None and not args.arm:
        parser.error("--work-from needs at least one --arm")
    arm_names = [name for name, _ in args.arm]
    if len(set(arm_names)) != len(arm_names):
        parser.error("--arm names must be unique")

    payload = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if isinstance(payload, dict):
        scenes = {sid: Path(root) for sid, root in payload.items()}
    else:
        if args.saga_root is None:
            parser.error("--saga-root is required when --scenes is a list")
        scenes = {sid: args.saga_root / sid for sid in payload}

    pipeline = str(ROOT / "run_pipeline.sh")
    # the cloud box cannot reach huggingface.co: without offline mode GroundingDINO's BERT
    # load retries for ~250 s per scene before falling back to the local cache
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if args.pythonpath:
        env["PYTHONPATH"] = args.pythonpath
    farm = args.out_root / "saga_root"
    farm.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sid, root in sorted(scenes.items()):
        link = farm / sid
        if not link.exists():
            os.symlink(root, link)
        work = (args.work_from or args.out_root) / "work" / sid
        common = [
            "bash", pipeline, "--base-path", str(root), "--python", args.python,
            "--sh-degree", str(args.sh_degree), "--seed", str(args.seed),
            "--masks-path", str(work / "masks"), "--labels-path", str(work / "labels"),
            "--label-features-path", str(work / "labels" / "label_features.pt"),
            "--mask-scales-path", str(work / "mask_scales"),
            "--contrastive-feature-point-cloud-path",
            str(work / "contrastive_feature_point_cloud.ply"),
            "--scale-gate-path", str(work / "scale_gate.pt"),
            "--progress-path", str(work / "progress"), "--render-path", str(work / "render"),
            "--sam-checkpoint-path", str(args.weights / "sam_vit_h_4b8939.pth"),
            "--groundingdino-checkpoint-path", str(args.weights / "groundingdino_swint_ogc.pth"),
            "--groundingdino-config-path", str(args.weights / "GroundingDINO_SwinT_OGC.py"),
        ]
        if args.feature_iterations is not None:
            common += ["--feature-iterations", str(args.feature_iterations)]
        if args.work_from is not None:
            for name, extra in args.arm:
                target = args.out_root / name / sid
                jobs.append({
                    "name": f"{args.run}-{sid}-{name}", "cwd": str(ROOT), "env": env,
                    "need_mib": args.postprocess_need_mib,
                    "done_when": str(target / "output.json"),
                    # finished scenes may have archived masks (masks.tar.zst); voting needs them
                    "cmd": [args.python, str(ROOT / "tools" / "with_masks.py"),
                            "--scratch", str(args.out_root / "scratch"), "--"]
                           + common + ["--stage", "postprocess", *shlex.split(extra),
                                       "--json-path", str(target / "output.json"),
                                       "--stage-trace-path", str(target / "stage_trace.npz")],
                })
            continue
        b1 = args.out_root / "b1" / sid
        b0 = args.out_root / "b0" / sid
        jobs.append({
            "name": f"{args.run}-{sid}-b1", "cwd": str(ROOT), "env": env,
            "need_mib": args.need_mib,
            "done_when": str(b1 / "output.json"),
            "cmd": common + ["--stage", "all", "--rotate", args.rotate,
                             "--label-mode", args.label_mode,
                             "--json-path", str(b1 / "output.json"),
                             "--stage-trace-path", str(b1 / "stage_trace.npz")],
        })
        jobs.append({
            "name": f"{args.run}-{sid}-b0", "cwd": str(ROOT), "env": env,
            "need_mib": args.postprocess_need_mib, "after": [f"{args.run}-{sid}-b1"],
            "done_when": str(b0 / "output.json"),
            "cmd": common + ["--stage", "postprocess", "--disable-other-classes",
                             "--json-path", str(b0 / "output.json"),
                             "--stage-trace-path", str(b0 / "stage_trace.npz")],
        })
    scene_list = args.out_root / "scenes.json"
    scene_list.write_text(json.dumps({"scenes": sorted(scenes)}), encoding="utf-8")
    if args.gt is not None:
        scene_jobs = [job["name"] for job in jobs]
        for arm in (arm_names if args.work_from is not None else ("b1", "b0")):
            out = args.out_root / f"eval_{arm}.json"
            jobs.append({
                "name": f"{args.run}-eval-{arm}", "cwd": str(ROOT), "env": env,
                "need_mib": 0, "after": scene_jobs, "done_when": str(out),
                "cmd": [args.python, str(ROOT / "tools" / "eval_protocol.py"),
                        "--predictions", str(args.out_root / arm), "--gt", str(args.gt),
                        "--saga-root", str(farm), "--scenes", str(scene_list),
                        "--skip-strata", "--min-mapped", str(args.min_mapped),
                        "--output", str(out)],
            })
    args.jobs.parent.mkdir(parents=True, exist_ok=True)
    args.jobs.write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")
    manifest = {"run": args.run, "scenes": len(scenes), "jobs": len(jobs),
                "sh_degree": args.sh_degree, "rotate": args.rotate,
                "label_mode": args.label_mode, "seed": args.seed,
                "feature_iterations": args.feature_iterations,
                "work_from": str(args.work_from) if args.work_from else None,
                "arms": {name: extra for name, extra in args.arm} or None,
                "gt": str(args.gt) if args.gt else None, "min_mapped": args.min_mapped,
                "out_root": str(args.out_root)}
    (args.out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=1),
                                                     encoding="utf-8")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
