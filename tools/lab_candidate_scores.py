#!/usr/bin/env python3
"""Score lab pre-filter candidates with the category size prior.

The output is a ranked ledger; this script does not modify predictions or select
a final arm yet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from category_priors.candidate_priors import (
    load_size_prior,
    rank_candidates,
    score_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--prior-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-shape", action="store_true")
    parser.add_argument("--include-2d", action="store_true")
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    table = load_size_prior(args.prior_table)
    rows = score_candidates(
        ledger["candidates"], table,
        include_shape=args.include_shape,
        include_2d=args.include_2d,
    )
    ranked = rank_candidates(rows)
    payload = {
        "ledger": str(args.ledger),
        "prior_table": str(args.prior_table),
        "include_shape": args.include_shape,
        "include_2d": args.include_2d,
        "count": len(ranked),
        "ranked": ranked,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in ranked[:20]:
        size = row.get("size_score", {})
        print(
            row.get("candidate_id"),
            row.get("class"),
            "support", row.get("support"),
            "host", row.get("host_support"),
            "size", round(float(size.get("loglik") or 0.0), 2),
            "src", size.get("source"),
            "score", round(float(row.get("candidate_score", 0.0)), 2),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
