"""Run the public ScanNet AP implementation with an explicit ScanNet200 adapter.

The public ScanNet repository supplies an 18-class, Python-2 instance script,
not its ScanNet200 server evaluator. This adapter calls that script's matching,
AP integration and averaging functions, with the official raw-ID vocabulary
minus wall/floor. It is a protocol reproduction, never an official server score.
No AP or matching algorithm is reimplemented here. The empty ranked-array
IndexError is guarded in memory as proposed in ScanNet/ScanNet#26; the cached
upstream files remain unchanged and the compatibility fix is reported.

Sources:
https://github.com/ScanNet/ScanNet/tree/master/BenchmarkScripts
https://kaldir.vc.in.tum.de/scannet_benchmark/documentation
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from urllib.request import Request, urlopen
import warnings

import numpy as np


_SOURCE_ROOT = "https://raw.githubusercontent.com/ScanNet/ScanNet"
_SOURCE_FILES = (
    "BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py",
    "BenchmarkScripts/util.py", "BenchmarkScripts/util_3d.py",
    "BenchmarkScripts/ScanNet200/scannet200_constants.py",
)
_SCENE_NAME = re.compile(r"scene[0-9]{4}_[0-9]{2}\.txt\Z")


def fetch_scannet_evaluator(cache_dir: str | Path, *, revision: str = "master") -> Path:
    """Fetch four small primary-source files, pinning their resolved commit.

    Use a non-versioned runtime directory. This does not download ScanNet data,
    execute code, or overwrite a previously cached source with different bytes.
    """
    request = Request(f"https://api.github.com/repos/ScanNet/ScanNet/commits/{revision}",
                      headers={"User-Agent": "joint-instance-protocol-adapter"})
    with urlopen(request, timeout=30) as response:
        commit = json.load(response)["sha"]
    destination = Path(cache_dir) / commit
    records = []
    for relative in _SOURCE_FILES:
        url = f"{_SOURCE_ROOT}/{commit}/{relative}"
        with urlopen(url, timeout=30) as response:
            content = response.read()
        target = destination / relative
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Cached evaluator source differs from immutable upstream: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(content)
        records.append(dict(path=relative, url=url, sha256=hashlib.sha256(content).hexdigest()))
    (destination / "source_manifest.json").write_text(json.dumps(
        dict(repository="https://github.com/ScanNet/ScanNet", revision=commit, files=records), indent=2) + "\n",
        encoding="utf-8")
    return destination / _SOURCE_FILES[0]


class _NumpyCompatibility:
    """Legacy names local to upstream globals; never monkey-patch NumPy."""

    def __getattr__(self, name):
        aliases = {"float": np.float64, "int": np.int64, "bool": np.bool_, "in1d": np.isin}
        return aliases[name] if name in aliases else getattr(np, name)


def _parse_source(path: Path) -> ast.Module:
    text = path.read_text(encoding="utf-8")
    try:
        return ast.parse(text, filename=str(path))
    except SyntaxError:
        # Standard syntax migration only: no hand-edited AP or matching code.
        # lib2to3 is included through Python 3.12; newer runtimes must provide
        # an already syntax-converted copy or run this adapter with Python 3.12.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from lib2to3.refactor import RefactoringTool, get_fixers_from_package
        except ImportError as error:
            raise RuntimeError("Legacy ScanNet source needs Python <=3.12 with lib2to3, or a Python-3 syntax-converted source copy") from error
        converter = RefactoringTool(get_fixers_from_package("lib2to3.fixes"))
        return ast.parse(str(converter.refactor_string(text.rstrip() + "\n", str(path))), filename=str(path))


def _load_definitions(path: Path, names: set[str], namespace: dict) -> dict:
    tree = _parse_source(path)
    body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in body} != names:
        raise ValueError(f"Unsupported evaluator API in {path}; required definitions: {sorted(names)}")
    if "evaluate_matches" in names:
        # Exact one-line compatibility fix from ScanNet/ScanNet#26. A class
        # may have valid GT but only ignored predictions, leaving no ranked
        # examples. The unchanged integration then returns AP=0, not an error.
        old = ast.parse("num_true_examples = y_true_sorted_cumsum[-1]").body[0]
        fixed = ast.parse("num_true_examples = y_true_sorted_cumsum[-1] if len(y_true_sorted_cumsum) > 0 else 0").body[0]
        function = next(node for node in body if node.name == "evaluate_matches")
        candidates = [
            node for node in ast.walk(function) if isinstance(node, ast.Assign)
            and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "num_true_examples"]
        if len(candidates) != 1 or ast.dump(candidates[0].value) not in (ast.dump(old.value), ast.dump(fixed.value)):
            raise ValueError("Unsupported upstream empty-ranking assignment")
        candidates[0].value = ast.copy_location(fixed.value, candidates[0].value)
    # CLI parsing, import-time path changes, and unrelated image/PLY dependencies
    # are excluded. The chosen function/class bodies are upstream code verbatim
    # apart from syntax migration and the explicit empty-ranking guard above.
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def _constants(path: Path, names: set[str]) -> dict:
    values = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = ast.literal_eval(node.value)
    if set(values) != names:
        raise ValueError(f"Missing official ScanNet200 constants in {path}")
    return values


def _source_records(paths: list[Path]) -> list[dict]:
    records = []
    manifest_path = paths[0].parents[2] / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict(path=str(path), sha256=digest, origin="caller_supplied_source")
        if manifest:
            relative = path.relative_to(manifest_path.parent).as_posix()
            expected = next((row for row in manifest["files"] if row["path"] == relative), None)
            if expected is None or expected["sha256"] != digest:
                raise ValueError(f"Evaluator source no longer matches its downloaded manifest: {path}")
            record.update(origin="download_manifest_verified", url=expected["url"], revision=manifest["revision"])
        records.append(record)
    return records


def _load_upstream(evaluator_path: Path):
    base = evaluator_path.parent.parent
    util_path, util3d_path = base / "util.py", base / "util_3d.py"
    constants_path = base / "ScanNet200" / "scannet200_constants.py"
    paths = [evaluator_path, util_path, util3d_path, constants_path]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Provide the ScanNet BenchmarkScripts layout, or call fetch_scannet_evaluator(cache_dir)")
    constants = _constants(constants_path, {"VALID_CLASS_IDS_200", "CLASS_LABELS_200"})
    raw_ids, names = constants["VALID_CLASS_IDS_200"], constants["CLASS_LABELS_200"]
    local = json.loads(Path(__file__).with_name("scannet200.json").read_text(encoding="utf-8"))
    if len(raw_ids) != 200 or list(raw_ids) != local["label_ids"] or list(names) != local["class_names"]:
        raise ValueError("Official ScanNet200 vocabulary differs from the model's exact ordered 200-class mapping")
    excluded = [(int(i), name) for i, name in zip(raw_ids, names) if name in {"wall", "floor"}]
    if dict(excluded) != {1: "wall", 3: "floor"}:
        raise ValueError("Unexpected wall/floor raw IDs; never use NYU40 IDs for ScanNet200")
    retained = [(int(i), name) for i, name in zip(raw_ids, names) if name not in {"wall", "floor"}]
    common = dict(np=_NumpyCompatibility(), os=os, sys=sys, math=math, json=json, deepcopy=deepcopy)
    util = SimpleNamespace(**_load_definitions(util_path, {"print_error"}, common.copy()))
    util3d = SimpleNamespace(**_load_definitions(util3d_path,
        {"load_ids", "read_instance_prediction_file", "get_instances", "Instance"}, dict(common, util=util)))
    namespace = dict(common, util=util, util_3d=util3d, opt=SimpleNamespace(),
        CLASS_LABELS=[name for _, name in retained], VALID_CLASS_IDS=np.asarray([i for i, _ in retained]),
        ID_TO_LABEL=dict(retained), LABEL_TO_ID={name: i for i, name in retained})
    _load_definitions(evaluator_path,
        {"assign_instances_for_scan", "evaluate_matches", "compute_averages", "write_result_file"}, namespace)
    # Execute the upstream threshold declarations rather than maintaining a
    # second version. Reject different settings instead of silently accepting a
    # 10-vertex variant found in some downstream repositories.
    settings = {"overlaps", "min_region_sizes", "distance_threshes", "distance_confs"}
    assignments = [node for node in _parse_source(evaluator_path).body if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
        and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == "opt"
        and node.targets[0].attr in settings]
    if {node.targets[0].attr for node in assignments} != settings:
        raise ValueError("Upstream evaluator threshold declarations are not the supported ScanNet API")
    exec(compile(ast.fix_missing_locations(ast.Module(body=assignments, type_ignores=[])),
                 str(evaluator_path), "exec"), namespace)
    options = namespace["opt"]
    if not np.array_equal(options.min_region_sizes, [100]) or not np.allclose(options.overlaps,
            np.append(np.arange(.5, .95, .05), .25)) or not np.array_equal(options.distance_threshes, [np.inf]) \
            or not np.array_equal(options.distance_confs, [-np.inf]):
        raise ValueError("Upstream evaluation parameters differ from the required ScanNet instance protocol")
    return namespace, _source_records(paths), excluded


def _json_values(value):
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_official(predictions_dir: str | Path, gt_dir: str | Path,
                 evaluator_path: str | Path, output: str | Path) -> dict:
    """Call upstream ScanNet AP functions under the named 198-class adapter.

    Both folders must contain exactly the intended scene subset, with one
    ``sceneXXXX_XX.txt`` per scene. GT is raw_semantic_id*1000+instance_id in
    original mesh-vertex order; unknown/unannotated vertices are 0. Prediction
    masks and semantic IDs are supplied by ``export_scannet200``. No prediction
    is selected, changed, or reassigned using GT during this call.

    ``output`` is an audit JSON; an adjacent ``*.classes.csv`` is written by the
    upstream writer. Report this as ``scannet200_protocol_adapter`` AP, not an
    official ScanNet200 server result. The public source is only an 18-class
    evaluator; the class-binding adapter and Python compatibility are explicit.
    """
    prediction_root, target_root = Path(predictions_dir).resolve(), Path(gt_dir).resolve()
    evaluator_path, output = Path(evaluator_path).resolve(), Path(output).resolve()
    if not prediction_root.is_dir() or not target_root.is_dir():
        raise NotADirectoryError("Prediction and GT directories must exist")
    if output == evaluator_path or output.parent in (prediction_root, target_root) and _SCENE_NAME.fullmatch(output.name):
        raise ValueError("Result path must not replace evaluator source, predictions, or ground truth")
    upstream, sources, excluded = _load_upstream(evaluator_path)
    if any(output == Path(row["path"]) for row in sources):
        raise ValueError("Result path must not replace any upstream source file")
    prediction_names = {path.name for path in prediction_root.iterdir() if path.is_file() and _SCENE_NAME.fullmatch(path.name)}
    target_names = {path.name for path in target_root.iterdir() if path.is_file() and _SCENE_NAME.fullmatch(path.name)}
    if not target_names or prediction_names != target_names:
        raise ValueError(f"Explicit evaluation scene sets differ: missing predictions={sorted(target_names-prediction_names)}, "
                         f"missing GT={sorted(prediction_names-target_names)}; stage exactly the intended subset")
    matches = {}
    ignored_prediction_labels = {}
    for name in sorted(target_names):
        prediction_file, target_file = prediction_root / name, target_root / name
        for line in prediction_file.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3 or " " in fields[0]:
                raise ValueError(f"Malformed instance prediction line in {prediction_file}")
            mask = Path(fields[0])
            resolved = (prediction_root / mask).resolve()
            if mask.is_absolute() or len(mask.parts) < 2 or not resolved.is_relative_to(prediction_root) or not resolved.is_file():
                raise ValueError(f"Prediction mask must be a file in a prediction subfolder: {fields[0]}")
            label, confidence = int(fields[1]), float(fields[2])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Prediction confidence must be finite in [0,1]")
            if label not in upstream["ID_TO_LABEL"]:
                ignored_prediction_labels[str(label)] = ignored_prediction_labels.get(str(label), 0) + 1
        gt, pred = upstream["assign_instances_for_scan"](str(prediction_file), str(target_file), str(prediction_root))
        matches[name] = {"gt": gt, "pred": pred}
    aps = upstream["evaluate_matches"](matches)
    averages = upstream["compute_averages"](aps)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = output.with_suffix(".classes.csv")
    upstream["write_result_file"](averages, str(table))
    options = upstream["opt"]
    report = dict(protocol="scannet200_protocol_adapter", official_server_result=False,
        adapter="public_scannet_matching_and_ap_with_scannet200_raw_ids_excluding_wall_floor",
        limitation="The public ScanNet source evaluates 18 classes; this 198-class binding is a local protocol adapter, not the ScanNet200 server evaluator.",
        source_files=sources, prediction_directory=str(prediction_root), gt_directory=str(target_root),
        scenes=[name[:-4] for name in sorted(target_names)], num_scenes=len(matches),
        evaluated_class_count=len(upstream["CLASS_LABELS"]), evaluated_raw_ids=upstream["VALID_CLASS_IDS"].tolist(),
        excluded_classes=[dict(raw_id=i, name=name) for i, name in excluded],
        overlaps=options.overlaps.tolist(), min_region_size=int(options.min_region_sizes[0]),
        matching_threshold="strict_greater_than_IoU_threshold_as_in_upstream",
        compatibility_fixes=[dict(issue="https://github.com/ScanNet/ScanNet/pull/26",
            change="num_true_examples=0 when the ranked true-positive array is empty; upstream matching and AP integration unchanged")],
        absent_gt_class_policy="NaN_ignored_in_upstream_nanmean", unknown_prediction_policy="unsupported_semantic_ids_ignored_by_upstream",
        ignored_prediction_labels=ignored_prediction_labels, metrics=_json_values(averages), class_table=str(table))
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ScanNet200 AP protocol adapter; not an official server evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="Download four small, commit-pinned official source files")
    fetch.add_argument("--cache-dir", type=Path, required=True)
    fetch.add_argument("--revision", default="master")
    run = sub.add_parser("run")
    run.add_argument("--predictions-dir", type=Path, required=True)
    run.add_argument("--gt-dir", type=Path, required=True)
    run.add_argument("--evaluator-path", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        print(fetch_scannet_evaluator(args.cache_dir, revision=args.revision))
    else:
        report = run_official(args.predictions_dir, args.gt_dir, args.evaluator_path, args.output)
        print(json.dumps({key: report[key] for key in ("protocol", "official_server_result", "num_scenes", "evaluated_class_count")}))


if __name__ == "__main__":
    main()
