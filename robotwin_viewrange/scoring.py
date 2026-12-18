"""Evaluation scoring and paired task-cluster bootstrap comparisons for RoboTwin 2.0-ViewRange.

Reproduces the exact task-cluster bootstrap ratio estimator used in the paper:
- Resamples tasks with replacement (default ``n_bootstrap = 10000``, ``seed = 0``).
- Computes cluster-weighted success rates (%) and 95% percentile intervals.
- Computes paired differences (percentage points, ``B - A``) on identical
  ``(group, task, episode)`` keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from robotwin_viewrange.camera import CAMERA_AXES, CAMERA_GROUPS, NEW_CAMERA_GROUPS

OFFICIAL_GROUP_NAME = "official_camera_viewpoints"
SUMMARY_GROUP_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("normal", ("normal",)),
    ("training_range", ("training_range",)),
    ("held_out", ("held_out",)),
    ("near", ("near",)),
    ("middle", ("middle",)),
    ("far", ("far",)),
    ("new_cameras", NEW_CAMERA_GROUPS),
)


def load_eval_records(path: Path) -> list[dict[str, Any]]:
    """Load episode result rows from a JSONL file or a directory of JSONL files."""
    p = Path(path)
    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(p.glob("*.jsonl"))
        if not files:
            files = sorted(p.glob("**/episode_results.jsonl"))
    else:
        raise FileNotFoundError(f"Evaluation records path not found: {p}")
    if not files:
        raise FileNotFoundError(f"No JSONL files found under {p}")

    records: list[dict[str, Any]] = []
    for fpath in files:
        for lineno, raw in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {fpath}:{lineno}: {exc}") from exc
            for req in ("task", "episode", "group", "axis", "success"):
                if req not in rec:
                    raise KeyError(f"Missing required field {req!r} in {fpath}:{lineno}")
            records.append(rec)
    return records


def _index_records(records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    indexed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for rec in records:
        key = (str(rec["group"]), str(rec["task"]), int(rec["episode"]))
        if key in indexed:
            raise ValueError(f"Duplicate episode key {key}")
        indexed[key] = rec
    return indexed


def _bootstrap_indices(n_tasks: int, n_bootstrap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n_tasks), size=(int(n_bootstrap), int(n_tasks)))


def _bootstrap_rate(
    rows: Sequence[tuple[int, float]],
    *,
    n_tasks: int,
    boot_ix: np.ndarray,
) -> dict[str, Any]:
    if not rows:
        return {"rate": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    arr = np.asarray(rows, dtype=np.float64)
    t_idx = arr[:, 0].astype(np.int64)
    vals = arr[:, 1]
    n_vec = np.bincount(t_idx, minlength=n_tasks).astype(np.float64)
    s_vec = np.bincount(t_idx, weights=vals, minlength=n_tasks).astype(np.float64)
    total_n = float(n_vec.sum())
    point = float(100.0 * s_vec.sum() / total_n)
    if n_tasks <= 1:
        return {"rate": point, "ci_lo": point, "ci_hi": point, "n": int(total_n)}
    boot = 100.0 * s_vec[boot_ix].sum(axis=1) / np.maximum(n_vec[boot_ix].sum(axis=1), 1e-9)
    return {
        "rate": point,
        "ci_lo": float(np.percentile(boot, 2.5)),
        "ci_hi": float(np.percentile(boot, 97.5)),
        "n": int(total_n),
    }


def score_run(
    records: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute ViewRange group rates, new-camera mean, axis breakdowns, and 95% CIs."""
    indexed = _index_records(records)
    if not indexed:
        raise ValueError("Cannot score empty record list")

    tasks = sorted({k[1] for k in indexed})
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_tasks = len(tasks)
    boot_ix = _bootstrap_indices(n_tasks, n_bootstrap=n_bootstrap, seed=seed)

    groups_present = {k[0] for k in indexed}
    if groups_present == {OFFICIAL_GROUP_NAME}:
        overall = _bootstrap_rate(
            [(task_to_idx[k[1]], 1.0 if bool(r["success"]) else 0.0) for k, r in indexed.items()],
            n_tasks=n_tasks,
            boot_ix=boot_ix,
        )
        return {
            "mode": OFFICIAL_GROUP_NAME,
            "n_tasks": n_tasks,
            "n_episodes": len(indexed),
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "groups": {OFFICIAL_GROUP_NAME: overall},
            "axes": {},
        }

    groups_out: dict[str, Any] = {}
    for g_name, raw_groups in SUMMARY_GROUP_SPECS:
        rows = [
            (task_to_idx[k[1]], 1.0 if bool(r["success"]) else 0.0)
            for k, r in indexed.items()
            if k[0] in raw_groups
        ]
        if rows:
            groups_out[g_name] = _bootstrap_rate(rows, n_tasks=n_tasks, boot_ix=boot_ix)

    axes_out: dict[str, dict[str, Any]] = {}
    for region_name, raw_groups in (
        ("training_range", ("training_range",)),
        ("held_out", ("held_out",)),
        ("new_cameras", NEW_CAMERA_GROUPS),
    ):
        reg_dict: dict[str, Any] = {}
        for ax in CAMERA_AXES:
            rows = [
                (task_to_idx[k[1]], 1.0 if bool(r["success"]) else 0.0)
                for k, r in indexed.items()
                if k[0] in raw_groups and str(r["axis"]) == ax
            ]
            if rows:
                reg_dict[ax] = _bootstrap_rate(rows, n_tasks=n_tasks, boot_ix=boot_ix)
        if reg_dict:
            axes_out[region_name] = reg_dict

    return {
        "mode": "viewrange",
        "n_tasks": n_tasks,
        "n_episodes": len(indexed),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "groups": groups_out,
        "axes": axes_out,
    }


def compare_runs(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    label_a: str = "Baseline",
    label_b: str = "Candidate",
    n_bootstrap: int = 10000,
    seed: int = 0,
    allow_subset: bool = False,
) -> dict[str, Any]:
    """Compute paired differences (``label_b - label_a``) with task-cluster 95% CIs."""
    idx_a = _index_records(records_a)
    idx_b = _index_records(records_b)
    keys_a = set(idx_a.keys())
    keys_b = set(idx_b.keys())
    if not allow_subset and keys_a != keys_b:
        only_a = len(keys_a - keys_b)
        only_b = len(keys_b - keys_a)
        raise ValueError(
            f"Unpaired records between {label_a} and {label_b}: "
            f"only_a={only_a}, only_b={only_b} (pass allow_subset=True to intersect)"
        )
    common_keys = sorted(keys_a & keys_b)
    if not common_keys:
        raise ValueError("No overlapping (group, task, episode) keys between runs")

    tasks = sorted({k[1] for k in common_keys})
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_tasks = len(tasks)
    boot_ix = _bootstrap_indices(n_tasks, n_bootstrap=n_bootstrap, seed=seed)

    def _paired_stat(keys: Sequence[tuple[str, str, int]]) -> dict[str, Any]:
        diff_rows = [
            (
                task_to_idx[k[1]],
                (1.0 if bool(idx_b[k]["success"]) else 0.0)
                - (1.0 if bool(idx_a[k]["success"]) else 0.0),
            )
            for k in keys
        ]
        st = _bootstrap_rate(diff_rows, n_tasks=n_tasks, boot_ix=boot_ix)
        a_rows = [(task_to_idx[k[1]], 1.0 if bool(idx_a[k]["success"]) else 0.0) for k in keys]
        b_rows = [(task_to_idx[k[1]], 1.0 if bool(idx_b[k]["success"]) else 0.0) for k in keys]
        ra = _bootstrap_rate(a_rows, n_tasks=n_tasks, boot_ix=boot_ix)["rate"]
        rb = _bootstrap_rate(b_rows, n_tasks=n_tasks, boot_ix=boot_ix)["rate"]
        return {
            "rate_a": ra,
            "rate_b": rb,
            "diff_pp": st["rate"],
            "ci_lo": st["ci_lo"],
            "ci_hi": st["ci_hi"],
            "n": st["n"],
        }

    groups_present = {k[0] for k in common_keys}
    if groups_present == {OFFICIAL_GROUP_NAME}:
        return {
            "mode": OFFICIAL_GROUP_NAME,
            "label_a": label_a,
            "label_b": label_b,
            "n_tasks": n_tasks,
            "n_episodes": len(common_keys),
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "groups": {OFFICIAL_GROUP_NAME: _paired_stat(common_keys)},
            "axes": {},
        }

    groups_out: dict[str, Any] = {}
    for g_name, raw_groups in SUMMARY_GROUP_SPECS:
        g_keys = [k for k in common_keys if k[0] in raw_groups]
        if g_keys:
            groups_out[g_name] = _paired_stat(g_keys)

    axes_out: dict[str, dict[str, Any]] = {}
    for region_name, raw_groups in (
        ("training_range", ("training_range",)),
        ("held_out", ("held_out",)),
        ("new_cameras", NEW_CAMERA_GROUPS),
    ):
        reg_dict: dict[str, Any] = {}
        for ax in CAMERA_AXES:
            ax_keys = [
                k
                for k in common_keys
                if k[0] in raw_groups and str(idx_a[k]["axis"]) == ax and str(idx_b[k]["axis"]) == ax
            ]
            if ax_keys:
                reg_dict[ax] = _paired_stat(ax_keys)
        if reg_dict:
            axes_out[region_name] = reg_dict

    return {
        "mode": "viewrange",
        "label_a": label_a,
        "label_b": label_b,
        "n_tasks": n_tasks,
        "n_episodes": len(common_keys),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "groups": groups_out,
        "axes": axes_out,
    }


def format_score_markdown(report: Mapping[str, Any], *, title: str = "ViewRange Score") -> str:
    """Format a single-run scoring report as concise Markdown tables."""
    lines = [f"### {title} ({report['n_tasks']} tasks, {report['n_episodes']} episodes)", ""]
    lines.append("| Group | Episodes | Success (%) | 95% CI |")
    lines.append("|---|---:|---:|---:|")
    for g_name, st in report["groups"].items():
        lines.append(
            f"| {g_name} | {st['n']} | {st['rate']:.1f} | [{st['ci_lo']:.1f}, {st['ci_hi']:.1f}] |"
        )
    if report["axes"]:
        lines.extend(["", "| Region | Axis | Episodes | Success (%) | 95% CI |", "|---|---|---:|---:|---:|"])
        for reg_name, ax_map in report["axes"].items():
            for ax_name, st in ax_map.items():
                lines.append(
                    f"| {reg_name} | {ax_name} | {st['n']} | {st['rate']:.1f} | [{st['ci_lo']:.1f}, {st['ci_hi']:.1f}] |"
                )
    return "\n".join(lines)


def format_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Format a paired comparison report as concise Markdown tables."""
    la, lb = report["label_a"], report["label_b"]
    lines = [f"### Paired Comparison: {lb} minus {la} ({report['n_tasks']} tasks, {report['n_episodes']} episodes)", ""]
    lines.append(f"| Group | Episodes | {la} (%) | {lb} (%) | Diff (pp) | 95% CI |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for g_name, st in report["groups"].items():
        lines.append(
            f"| {g_name} | {st['n']} | {st['rate_a']:.1f} | {st['rate_b']:.1f} | "
            f"{st['diff_pp']:+.1f} | [{st['ci_lo']:+.1f}, {st['ci_hi']:+.1f}] |"
        )
    if report["axes"]:
        lines.extend(["", f"| Region | Axis | Episodes | {la} (%) | {lb} (%) | Diff (pp) | 95% CI |", "|---|---|---:|---:|---:|---:|---:|"])
        for reg_name, ax_map in report["axes"].items():
            for ax_name, st in ax_map.items():
                lines.append(
                    f"| {reg_name} | {ax_name} | {st['n']} | {st['rate_a']:.1f} | {st['rate_b']:.1f} | "
                    f"{st['diff_pp']:+.1f} | [{st['ci_lo']:+.1f}, {st['ci_hi']:+.1f}] |"
                )
    return "\n".join(lines)


__all__ = [
    "OFFICIAL_GROUP_NAME",
    "SUMMARY_GROUP_SPECS",
    "compare_runs",
    "format_comparison_markdown",
    "format_score_markdown",
    "load_eval_records",
    "score_run",
]
