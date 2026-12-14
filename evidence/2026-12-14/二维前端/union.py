"""Union of two front-ends' per-frame JSON masks (no re-run): python union.py <a> <b> <out>."""
import json
import sys
from pathlib import Path

a, b, out = map(Path, sys.argv[1:4])
for path in sorted(a.glob("*/*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    other = b / path.parent.name / path.name
    if other.is_file():
        data["masks"] += json.loads(other.read_text(encoding="utf-8"))["masks"]
    target = out / path.parent.name / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data))
