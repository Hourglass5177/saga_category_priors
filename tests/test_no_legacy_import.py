"""Guard the light baseline: nothing outside legacy/ may import legacy code.

The archived experiments live in ``saga/legacy`` and are not importable.  This
check fails loudly if the main line starts depending on them again, or on a
``category_priors`` submodule that no longer exists.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "category_priors"
SOURCES = sorted(ROOT.glob("*.py")) + sorted(PACKAGE.glob("*.py"))


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
    return found


def test_no_legacy_import():
    offenders = []
    for path in SOURCES:
        for lineno, module in _imported_modules(path):
            if module == "legacy" or module.startswith("legacy."):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno} -> {module}")
    assert not offenders, "main line imports archived code: " + ", ".join(offenders)


def test_category_priors_submodules_exist():
    known = {path.stem for path in PACKAGE.glob("*.py")}
    known |= {path.name for path in PACKAGE.iterdir() if path.is_dir()}
    offenders = []
    for path in SOURCES:
        for lineno, module in _imported_modules(path):
            if not module.startswith("category_priors."):
                continue
            submodule = module.split(".")[1]
            if submodule not in known:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno} -> {module}")
    assert not offenders, "imports of removed category_priors modules: " + ", ".join(offenders)
