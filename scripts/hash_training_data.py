#!/usr/bin/env python3
"""Compute or verify in-place SHA-256 checksums for the 50-task RoboTwin 2.0-ViewRange training set.

Only hashes files inside ``<data_root>/<task>/aloha-agilex_clean_50/`` for the
50 official tasks (skipping any external or model-specific feature caches).
Outputs standard ``sha256sum -c`` compatible relative paths.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from typing import Iterable

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.camera import ALL_50_TASKS

MAX_WORKERS = 16


def _hash_one_file(args: tuple[str, str]) -> tuple[str, str, int]:
    root_str, rel_str = args
    path = Path(root_str) / rel_str
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return rel_str, h.hexdigest(), size


def collect_training_files(
    data_root: Path,
    tasks: Iterable[str] = ALL_50_TASKS,
    sub_name: str = "aloha-agilex_clean_50",
) -> list[str]:
    """Return sorted relative paths under ``data_root`` for all requested tasks."""
    root = Path(data_root)
    rel_paths: list[str] = []
    for task in sorted(tasks):
        task_dir = root / task / sub_name
        if not task_dir.is_dir():
            raise FileNotFoundError(f"Missing task directory: {task_dir}")
        for p in sorted(task_dir.rglob("*")):
            if p.is_file():
                rel_paths.append(p.relative_to(root).as_posix())
    return rel_paths


def compute_training_sha256(
    data_root: Path,
    output_path: Path,
    *,
    workers: int = 8,
    tasks: Iterable[str] = ALL_50_TASKS,
    sub_name: str = "aloha-agilex_clean_50",
) -> dict[str, object]:
    """Hash all raw rendered training files in place and write ``output_path``."""
    root = Path(data_root).resolve()
    eff_workers = max(1, min(int(workers), MAX_WORKERS))
    rel_paths = collect_training_files(root, tasks=tasks, sub_name=sub_name)
    total_bytes = 0
    lines: list[str] = []

    work_items = [(str(root), rel) for rel in rel_paths]
    if eff_workers == 1:
        results = [_hash_one_file(item) for item in work_items]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_hash_one_file, work_items, chunksize=32))

    for rel_str, digest, size in results:
        total_bytes += size
        lines.append(f"{digest}  {rel_str}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "data_root_file_count": len(lines),
        "total_bytes": total_bytes,
        "output": str(out),
        "workers": eff_workers,
    }


def verify_training_sha256(
    data_root: Path,
    sha256_path: Path,
    *,
    workers: int = 8,
) -> dict[str, object]:
    """Verify files under ``data_root`` against an existing ``.sha256`` manifest."""
    root = Path(data_root).resolve()
    eff_workers = max(1, min(int(workers), MAX_WORKERS))
    expected: dict[str, str] = {}
    for line in Path(sha256_path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        digest, rel = text.split(None, 1)
        expected[rel] = digest.lower()

    work_items = [(str(root), rel) for rel in sorted(expected)]
    missing = [rel for rel in expected if not (root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} files from {root}; first={missing[:5]}")

    if eff_workers == 1:
        results = [_hash_one_file(item) for item in work_items]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_hash_one_file, work_items, chunksize=32))

    mismatches: list[str] = []
    total_bytes = 0
    for rel_str, digest, size in results:
        total_bytes += size
        if digest.lower() != expected[rel_str]:
            mismatches.append(rel_str)
    if mismatches:
        raise ValueError(f"SHA-256 mismatch on {len(mismatches)} files; first={mismatches[:5]}")

    return {
        "verified_files": len(results),
        "total_bytes": total_bytes,
        "mismatches": 0,
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute or verify in-place SHA-256 manifest for ViewRange training data.")
    p.add_argument("--data-root", type=Path, required=True, help="Root directory containing <task>/aloha-agilex_clean_50/.")
    p.add_argument("--output", type=Path, default=None, help="Output .sha256 manifest path.")
    p.add_argument("--verify", type=Path, default=None, help="Existing .sha256 manifest to verify instead of writing.")
    p.add_argument("--workers", type=int, default=8, help=f"Worker processes (1..{MAX_WORKERS}, default: 8).")
    p.add_argument("--tasks", type=str, default=None, help="Optional comma-separated subset of tasks.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else ALL_50_TASKS
    if args.verify is not None:
        rep = verify_training_sha256(args.data_root, args.verify, workers=args.workers)
    else:
        if args.output is None:
            raise SystemExit("--output is required unless --verify is provided")
        rep = compute_training_sha256(args.data_root, args.output, workers=args.workers, tasks=tasks)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
