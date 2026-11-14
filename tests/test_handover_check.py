"""The handover check must agree with the evidence files, and must notice when they disagree."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import handover_check  # noqa: E402


def test_repository_evidence_matches_ledger(capsys):
    problems = handover_check.compare()
    hard = [p for p in problems if not p.startswith("[SKIP]")]
    captured = capsys.readouterr().out
    assert "FAIL" not in captured
    assert hard == []


def test_tampered_number_is_caught(tmp_path: Path):
    source = REPO / "audit-pack-8" / "evidence" / "eval_sp_class.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["overall"]["strict_hit"] = 99
    (tmp_path / "eval_sp_class.json").write_text(json.dumps(payload), encoding="utf-8")

    problems = handover_check.compare(base=tmp_path)
    assert any("holdout C 严格" in line for line in problems), problems


@pytest.mark.parametrize("name,key,expected", [
    ("eval_sp_base.json", "strict", 19),
    ("eval_sp_class.json", "strict", 21),
    ("oracle_hold_v2.json", "assembly", 58),
])
def test_extract_reads_expected_fields(name, key, expected):
    assert handover_check.extract(name, key) == expected
