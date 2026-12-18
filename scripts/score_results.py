#!/usr/bin/env python3
"""Score RoboTwin 2.0-ViewRange per-episode JSONL outputs or compare two models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.scoring import (
    compare_runs,
    format_comparison_markdown,
    format_score_markdown,
    load_eval_records,
    score_run,
)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score RoboTwin 2.0-ViewRange evaluation JSONL outputs.")
    p.add_argument("input", type=Path, help="Episode JSONL file or directory of JSONL outputs.")
    p.add_argument("--compare", type=Path, default=None, help="Optional second run (Candidate B) to compare against input (Baseline A).")
    p.add_argument("--label-a", type=str, default="Baseline")
    p.add_argument("--label-b", type=str, default="Candidate")
    p.add_argument("--n-bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-subset", action="store_true")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    rec_a = load_eval_records(args.input)
    if args.compare is not None:
        rec_b = load_eval_records(args.compare)
        report = compare_runs(
            rec_a,
            rec_b,
            label_a=args.label_a,
            label_b=args.label_b,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            allow_subset=bool(args.allow_subset),
        )
        print(format_comparison_markdown(report))
    else:
        report = score_run(rec_a, n_bootstrap=args.n_bootstrap, seed=args.seed)
        print(format_score_markdown(report, title=args.label_a))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
