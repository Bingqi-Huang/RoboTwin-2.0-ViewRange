"""Frozen evaluation manifest generation, loading, SHA-256 verification, and independent range validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from robotwin_viewrange.camera import (
    ALL_50_TASKS,
    CAMERA_AXES,
    CAMERA_GROUPS,
    COMPACT_20_TASKS,
    DEFAULT_CAMERA_CONFIG_PATH,
    DEFAULT_CAMERA_SEED,
    CameraRangeSpec,
    get_task_table_z_bias,
    resolve_episode_axis,
    sample_eval_camera,
)

DEFAULT_MANIFESTS_DIR = Path(__file__).resolve().parents[1] / "manifests"


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def verify_source_task_manifest(path: Path) -> dict[str, Any]:
    """Load and verify a per-task ``demo_clean`` source episode manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    body = dict(data)
    supplied = body.pop("manifest_hash", None)
    actual = "sha256:" + hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    if supplied != actual:
        raise ValueError(f"Source manifest hash mismatch in {path}: expected {actual}, got {supplied}")
    return data


def _resolve_source_task_file(source_dir: Path, task_name: str) -> Path:
    candidates = [
        source_dir / f"{task_name}.json",
        source_dir / "demo_clean" / f"{task_name}.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing source episode manifest for task {task_name!r} under {source_dir}")


def compute_file_sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest for ``path``."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(target_path: Path, sha_path: Path | None = None) -> Path:
    """Write ``<hex>  <filename>\\n`` next to ``target_path``."""
    target = Path(target_path)
    out_sha = Path(f"{target}.sha256") if sha_path is None else Path(sha_path)
    digest = compute_file_sha256(target)
    out_sha.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return out_sha


def verify_file_sha256(target_path: Path, sha_path: Path | None = None) -> str:
    """Verify ``target_path`` against its ``.sha256`` sidecar and return the hex digest."""
    target = Path(target_path)
    sidecar = Path(f"{target}.sha256") if sha_path is None else Path(sha_path)
    if not sidecar.is_file():
        raise FileNotFoundError(f"Missing SHA-256 sidecar file: {sidecar}")
    first_line = sidecar.read_text(encoding="utf-8").strip().splitlines()[0]
    expected_hex = first_line.split()[0].lower()
    actual_hex = compute_file_sha256(target).lower()
    if expected_hex != actual_hex:
        raise ValueError(
            f"SHA-256 mismatch for {target}: expected {expected_hex}, got {actual_hex}"
        )
    return actual_hex


def generate_eval_manifests(
    *,
    source_manifests_dir: Path | None = None,
    camera_config_path: Path = DEFAULT_CAMERA_CONFIG_PATH,
    output_dir: Path = DEFAULT_MANIFESTS_DIR,
    camera_seed: int = DEFAULT_CAMERA_SEED,
    episodes_per_task: int = 50,
    compact_episodes_per_task: int = 5,
    instruction_type: str = "seen",
) -> dict[str, Any]:
    """Generate deterministic frozen evaluation manifests for both full and compact tiers."""
    src_root = (
        DEFAULT_MANIFESTS_DIR / "source_episodes"
        if source_manifests_dir is None
        else Path(source_manifests_dir)
    )
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    spec = CameraRangeSpec.from_yaml(camera_config_path)

    source_data: dict[str, dict[str, Any]] = {}
    for task in ALL_50_TASKS:
        mpath = _resolve_source_task_file(src_root, task)
        data = verify_source_task_manifest(mpath)
        if data.get("task") != task:
            raise ValueError(f"Manifest {mpath} has task={data.get('task')!r}, expected {task!r}")
        if data.get("mode") != "demo_clean":
            raise ValueError(f"Manifest {mpath} has mode={data.get('mode')!r}, expected 'demo_clean'")
        if len(data.get("entries", [])) < episodes_per_task:
            raise ValueError(
                f"Manifest {mpath} has only {len(data.get('entries', []))} entries (< {episodes_per_task})"
            )
        source_data[task] = data

    compact_task_set = set(COMPACT_20_TASKS)
    full_lines: list[str] = []
    compact_lines: list[str] = []

    for group in CAMERA_GROUPS:
        for task in ALL_50_TASKS:
            t_manifest = source_data[task]
            t_hash = str(t_manifest["manifest_hash"])
            tzb = get_task_table_z_bias(task)
            entries = t_manifest["entries"]
            for ep in range(int(episodes_per_task)):
                entry = entries[ep]
                if int(entry["episode"]) != ep:
                    raise ValueError(f"Task {task} entry[{ep}] has episode={entry['episode']}")
                axis = resolve_episode_axis(ep, group=group)
                pose, _cls, mat44 = sample_eval_camera(
                    group,
                    task,
                    ep,
                    axis=(None if group == "normal" else axis),
                    spec=spec,
                    camera_seed=camera_seed,
                    table_z_bias=tzb,
                )
                row = {
                    "axis": axis,
                    "camera_mat44": [[float(x) for x in r] for r in mat44.tolist()],
                    "camera_pose": pose.pose_params_dict(),
                    "camera_seed": int(camera_seed),
                    "episode": ep,
                    "group": group,
                    "hide_camera_mount": bool(spec.hide_camera_mount),
                    "instruction": str(entry["instructions"][instruction_type]),
                    "instruction_type": str(instruction_type),
                    "seed": int(entry["seed"]),
                    "source_task_manifest_hash": t_hash,
                    "table_z_bias": float(tzb),
                    "task": task,
                }
                line = json.dumps(row, sort_keys=True, ensure_ascii=True)
                full_lines.append(line)
                if task in compact_task_set and ep < int(compact_episodes_per_task):
                    compact_lines.append(line)

    full_path = out_root / "eval_full_50x50x6.jsonl"
    compact_path = out_root / "eval_compact_20x5x6.jsonl"
    full_path.write_text("\n".join(full_lines) + "\n", encoding="utf-8")
    compact_path.write_text("\n".join(compact_lines) + "\n", encoding="utf-8")

    full_sha = write_sha256_sidecar(full_path)
    compact_sha = write_sha256_sidecar(compact_path)

    return {
        "full_path": str(full_path),
        "full_sha256": compute_file_sha256(full_path),
        "full_sha256_path": str(full_sha),
        "full_count": len(full_lines),
        "compact_path": str(compact_path),
        "compact_sha256": compute_file_sha256(compact_path),
        "compact_sha256_path": str(compact_sha),
        "compact_count": len(compact_lines),
    }


def load_eval_manifest(path: Path, *, verify_sha256: bool = True) -> list[dict[str, Any]]:
    """Load a frozen ViewRange evaluation manifest JSONL file."""
    manifest_path = Path(path)
    if verify_sha256:
        sha_sidecar = Path(f"{manifest_path}.sha256")
        if sha_sidecar.is_file():
            verify_file_sha256(manifest_path, sha_sidecar)
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def independent_check_pose_range(
    group: str,
    axis: str,
    pose: Mapping[str, Any],
) -> tuple[bool, str]:
    """Standalone range check hardcoded from the benchmark specification.

    Does NOT import or call ``CameraRangeSpec`` or ``classify_camera`` so it can
    independently verify sampled evaluation and training poses.
    """
    scale = float(pose["scale"])
    az = float(pose["az_deg"])
    el = float(pose["el_deg"])
    yaw = float(pose["yaw_deg"])
    pitch = float(pose["pitch_deg"])
    roll = float(pose["roll_deg"])

    if group == "normal":
        ok = (
            axis == "normal"
            and scale == 1.0
            and az == 0.0
            and el == 0.0
            and yaw == 0.0
            and pitch == 0.0
            and roll == 0.0
        )
        return (ok, "ok" if ok else f"normal pose non-zero: {pose}")

    if axis == "distance":
        if not (az == 0.0 and el == 0.0 and yaw == 0.0 and pitch == 0.0 and roll == 0.0):
            return False, f"distance pose has non-distance components: {pose}"
        if group == "training_range":
            if not (0.85 <= scale <= 1.55):
                return False, f"distance scale {scale} outside [0.85, 1.55]"
            if 0.99 <= scale <= 1.01:
                return False, f"distance scale {scale} inside nominal deadband [0.99, 1.01]"
            if 1.23 <= scale <= 1.32:
                return False, f"distance scale {scale} leaked into held_out [1.23, 1.32]"
            return True, "ok"
        if group == "held_out":
            return (1.23 <= scale <= 1.32, f"distance scale {scale} vs [1.23, 1.32]")
        bands = {"near": (1.55, 1.70), "middle": (1.70, 1.85), "far": (1.85, 2.00)}
        if group in bands:
            lo, hi = bands[group]
            return (lo < scale <= hi, f"distance scale {scale} vs ({lo}, {hi}]")
        return False, f"unknown group {group!r}"

    if axis == "azimuth":
        if not (scale == 1.0 and el == 0.0 and yaw == 0.0 and pitch == 0.0 and roll == 0.0):
            return False, f"azimuth pose has non-azimuth components: {pose}"
        aaz = abs(az)
        if group == "training_range":
            if not (1.0 <= aaz <= 45.0):
                return False, f"|az| {aaz} outside [1, 45]"
            if 16.0 <= aaz <= 24.0:
                return False, f"|az| {aaz} leaked into held_out [16, 24]"
            return True, "ok"
        if group == "held_out":
            return (16.0 <= aaz <= 24.0, f"|az| {aaz} vs [16, 24]")
        bands = {"near": (45.0, 55.0), "middle": (55.0, 65.0), "far": (65.0, 75.0)}
        if group in bands:
            lo, hi = bands[group]
            return (lo < aaz <= hi, f"|az| {aaz} vs ({lo}, {hi}]")
        return False, f"unknown group {group!r}"

    if axis == "elevation":
        if not (scale == 1.0 and az == 0.0 and yaw == 0.0 and pitch == 0.0 and roll == 0.0):
            return False, f"elevation pose has non-elevation components: {pose}"
        if el <= 0.0:
            return False, f"elevation must be strictly positive, got {el}"
        if group == "training_range":
            if not (1.0 <= el <= 8.0):
                return False, f"el {el} outside [1, 8]"
            if 5.0 <= el <= 6.0:
                return False, f"el {el} leaked into held_out [5, 6]"
            return True, "ok"
        if group == "held_out":
            return (5.0 <= el <= 6.0, f"el {el} vs [5, 6]")
        bands = {"near": (8.0, 15.0), "middle": (15.0, 22.0), "far": (22.0, 30.0)}
        if group in bands:
            lo, hi = bands[group]
            return (lo < el <= hi, f"el {el} vs ({lo}, {hi}]")
        return False, f"unknown group {group!r}"

    if axis == "rotation":
        if not (scale == 1.0 and az == 0.0 and el == 0.0):
            return False, f"rotation pose has non-rotation components: {pose}"
        mags = (abs(yaw), abs(pitch), abs(roll))
        if group == "training_range":
            for m in mags:
                if not (1.0 <= m <= 7.0):
                    return False, f"rotation mag {m} outside [1, 7] in {mags}"
                if 4.0 <= m <= 6.0:
                    return False, f"rotation mag {m} leaked into held_out [4, 6] in {mags}"
            return True, "ok"
        if group == "held_out":
            ok = all(4.0 <= m <= 6.0 for m in mags)
            return (ok, f"rotation mags {mags} vs [4, 6]")
        bands = {"near": (7.0, 8.0), "middle": (8.0, 9.0), "far": (9.0, 10.0)}
        if group in bands:
            lo, hi = bands[group]
            ok = all(lo < m <= hi for m in mags)
            return (ok, f"rotation mags {mags} vs ({lo}, {hi}]")
        return False, f"unknown group {group!r}"

    return False, f"unknown axis {axis!r}"


def verify_frozen_manifests(
    manifests_dir: Path = DEFAULT_MANIFESTS_DIR,
) -> dict[str, Any]:
    """Run integrity, strict-subset, and independent range checks on frozen manifests."""
    mdir = Path(manifests_dir)
    full_path = mdir / "eval_full_50x50x6.jsonl"
    compact_path = mdir / "eval_compact_20x5x6.jsonl"

    full_sha = verify_file_sha256(full_path)
    compact_sha = verify_file_sha256(compact_path)

    full_raw_lines = [ln for ln in full_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    compact_raw_lines = [ln for ln in compact_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(full_raw_lines) != 15000:
        raise AssertionError(f"Expected 15000 full lines, got {len(full_raw_lines)}")
    if len(compact_raw_lines) != 600:
        raise AssertionError(f"Expected 600 compact lines, got {len(compact_raw_lines)}")

    full_set = set(full_raw_lines)
    if len(full_set) != 15000:
        raise AssertionError("Duplicate lines in full manifest")
    missing_from_full = [ln for ln in compact_raw_lines if ln not in full_set]
    if missing_from_full:
        raise AssertionError(f"{len(missing_from_full)} compact lines not found in full manifest")

    full_violations: list[str] = []
    compact_violations: list[str] = []
    for idx, ln in enumerate(full_raw_lines):
        row = json.loads(ln)
        ok, msg = independent_check_pose_range(row["group"], row["axis"], row["camera_pose"])
        if not ok:
            full_violations.append(f"full[{idx}]: {msg}")
    for idx, ln in enumerate(compact_raw_lines):
        row = json.loads(ln)
        ok, msg = independent_check_pose_range(row["group"], row["axis"], row["camera_pose"])
        if not ok:
            compact_violations.append(f"compact[{idx}]: {msg}")

    if full_violations or compact_violations:
        raise AssertionError(
            f"Independent range violations: full={len(full_violations)}, compact={len(compact_violations)}; "
            f"first={full_violations[:3] + compact_violations[:3]}"
        )

    return {
        "full_count": len(full_raw_lines),
        "compact_count": len(compact_raw_lines),
        "full_sha256": full_sha,
        "compact_sha256": compact_sha,
        "strict_subset_ok": True,
        "independent_range_violations": 0,
    }


__all__ = [
    "DEFAULT_MANIFESTS_DIR",
    "compute_file_sha256",
    "generate_eval_manifests",
    "independent_check_pose_range",
    "load_eval_manifest",
    "verify_file_sha256",
    "verify_frozen_manifests",
    "verify_source_task_manifest",
    "write_sha256_sidecar",
]
