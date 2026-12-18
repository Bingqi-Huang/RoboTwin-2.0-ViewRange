#!/usr/bin/env python3
"""Package the RoboTwin 2.0-ViewRange raw multi-view training dataset by task.

Reads ``<data_root>/<task>/aloha-agilex_clean_50/{data,instructions,meta}``
without modifying or deleting the source files, and writes one deterministic
archive per task plus ``archives.sha256`` into ``--output-dir``.

Model-specific pre-encoded latent caches are strictly excluded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.camera import ALL_50_TASKS

MAX_WORKERS = 16
REQUIRED_SUBDIRS = ("data", "instructions", "meta")


def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.mtime = 0
    return ti


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _collect_task_files(
    data_root: Path,
    task: str,
    sub_name: str = "aloha-agilex_clean_50",
    *,
    exclude_internal_meta: bool = False,
) -> list[tuple[Path, str]]:
    task_root = Path(data_root) / task / sub_name
    if not task_root.is_dir():
        raise FileNotFoundError(f"Missing task directory: {task_root}")
    items: list[tuple[Path, str]] = []
    subdirs = ("data", "instructions") if exclude_internal_meta else REQUIRED_SUBDIRS
    for sub in subdirs:
        sub_dir = task_root / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Missing required subdirectory: {sub_dir}")
        for p in sorted(sub_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(data_root).as_posix()
                items.append((p, rel))
    return items


def _package_one_task(args: tuple[str, str, str, str, str, bool]) -> dict[str, Any]:
    data_root_s, out_dir_s, task, sub_name, fmt, exclude_internal_meta = args
    data_root = Path(data_root_s)
    out_dir = Path(out_dir_s)
    files = _collect_task_files(root=data_root, task=task, sub_name=sub_name, exclude_internal_meta=exclude_internal_meta) if False else _collect_task_files(data_root, task, sub_name=sub_name, exclude_internal_meta=exclude_internal_meta)
    ext = "tar.gz" if fmt == "tar.gz" else "tar"
    mode = "w:gz" if fmt == "tar.gz" else "w"
    archive_path = out_dir / f"{task}.{ext}"
    tmp_path = out_dir / f".{task}.{ext}.tmp"
    raw_bytes = sum(p.stat().st_size for p, _ in files)

    with tarfile.open(tmp_path, mode=mode) as tf:
        for src_path, arcname in files:
            tf.add(src_path, arcname=arcname, filter=_normalize_tarinfo)
    tmp_path.replace(archive_path)

    return {
        "task": task,
        "archive": archive_path.name,
        "file_count": len(files),
        "raw_bytes": raw_bytes,
        "archive_bytes": archive_path.stat().st_size,
        "sha256": _sha256_file(archive_path),
    }


def package_training_data(
    *,
    data_root: Path,
    output_dir: Path | None = None,
    tasks: tuple[str, ...] | list[str] = ALL_50_TASKS,
    sub_name: str = "aloha-agilex_clean_50",
    fmt: str = "tar.gz",
    workers: int = 4,
    dry_run: bool = False,
    exclude_internal_meta: bool = False,
) -> dict[str, Any]:
    """Inspect or create per-task training archives."""
    root = Path(data_root).resolve()
    eff_workers = max(1, min(int(workers), MAX_WORKERS))
    if fmt not in ("tar.gz", "tar"):
        raise ValueError(f"Unsupported archive format {fmt!r}; expected 'tar.gz' or 'tar'")

    task_list = list(tasks)
    if dry_run:
        total_files = 0
        total_bytes = 0
        per_task = []
        for task in task_list:
            files = _collect_task_files(
                root,
                task,
                sub_name=sub_name,
                exclude_internal_meta=exclude_internal_meta,
            )
            n_files = len(files)
            n_bytes = sum(p.stat().st_size for p, _ in files)
            total_files += n_files
            total_bytes += n_bytes
            per_task.append({"task": task, "file_count": n_files, "raw_bytes": n_bytes})
        return {
            "dry_run": True,
            "num_tasks": len(task_list),
            "total_files": total_files,
            "total_raw_bytes": total_bytes,
            "format": fmt,
            "tasks_preview": per_task[:5],
        }

    if output_dir is None:
        raise ValueError("--output-dir is required unless --dry-run is set")
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    work = [(str(root), str(out_root), t, sub_name, fmt, bool(exclude_internal_meta)) for t in task_list]
    if eff_workers == 1:
        records = [_package_one_task(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            records = list(pool.map(_package_one_task, work))

    sha_lines = [f"{r['sha256']}  {r['archive']}" for r in sorted(records, key=lambda x: x["archive"])]
    sha_path = out_root / "archives.sha256"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return {
        "dry_run": False,
        "num_tasks": len(records),
        "total_files": sum(r["file_count"] for r in records),
        "total_raw_bytes": sum(r["raw_bytes"] for r in records),
        "total_archive_bytes": sum(r["archive_bytes"] for r in records),
        "sha256_manifest": str(sha_path),
        "archives": records,
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Package RoboTwin 2.0-ViewRange training data by task.")
    p.add_argument("--data-root", type=Path, required=True, help="Root holding <task>/aloha-agilex_clean_50/.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for per-task archives.")
    p.add_argument("--tasks", type=str, default=None, help="Optional comma-separated subset of tasks.")
    p.add_argument("--format", dest="fmt", choices=("tar.gz", "tar"), default="tar.gz")
    p.add_argument("--workers", type=int, default=4, help=f"Worker processes (1..{MAX_WORKERS}, default: 4).")
    p.add_argument("--dry-run", action="store_true", help="Verify files and print byte totals without writing archives.")
    p.add_argument(
        "--exclude-internal-meta",
        action="store_true",
        help="Package only data/ and instructions/, omitting internal meta/*.done.json sidecars.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else list(ALL_50_TASKS)
    rep = package_training_data(
        data_root=args.data_root,
        output_dir=args.output_dir,
        tasks=tasks,
        fmt=args.fmt,
        workers=args.workers,
        dry_run=bool(args.dry_run),
        exclude_internal_meta=bool(args.exclude_internal_meta),
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
