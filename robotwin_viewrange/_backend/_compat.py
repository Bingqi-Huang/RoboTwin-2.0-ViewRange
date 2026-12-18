"""Compatibility bridge between vendored upstream runners and the public ``robotwin_viewrange`` API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from robotwin_viewrange.camera import (
    ALL_50_TASKS,
    CAMERA_AXES,
    CAMERA_GROUPS,
    COMPACT_20_TASKS,
    DEFAULT_CAMERA_CONFIG_PATH,
    NOMINAL_ALOHA_HEAD_FORWARD,
    NOMINAL_ALOHA_HEAD_LEFT,
    NOMINAL_ALOHA_HEAD_POS,
    NOMINAL_CAMERA_MOUNT_LINK_NAMES,
    NOMINAL_TABLE_SURFACE_Z,
    CameraClassification,
    CameraPose,
    CameraRangeSpec,
    build_camera_mat44,
    ensure_warp_torch_compat,
    get_task_table_z_bias,
    hide_nominal_camera_mount_visuals,
    make_isolated_cam_rng,
    mat44_to_pos_quat_wxyz,
    nominal_head_camera_mat44,
    pose_to_mat44,
)


@dataclass(frozen=True)
class RoboTwinCameraPose:
    """Adapter around ``CameraPose`` preserving legacy attribute names."""

    scale: float = 1.0
    az_deg: float = 0.0
    el_deg: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    category: str = "normal"

    @classmethod
    def nominal(cls) -> "RoboTwinCameraPose":
        return cls()

    @classmethod
    def from_public(cls, pose: CameraPose) -> "RoboTwinCameraPose":
        return cls(
            scale=float(pose.scale),
            az_deg=float(pose.az_deg),
            el_deg=float(pose.el_deg),
            yaw_deg=float(pose.yaw_deg),
            pitch_deg=float(pose.pitch_deg),
            roll_deg=float(pose.roll_deg),
            category=str(pose.axis),
        )

    def to_public(self) -> CameraPose:
        return CameraPose(
            scale=float(self.scale),
            az_deg=float(self.az_deg),
            el_deg=float(self.el_deg),
            yaw_deg=float(self.yaw_deg),
            pitch_deg=float(self.pitch_deg),
            roll_deg=float(self.roll_deg),
            axis=str(self.category),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoboTwinPoseClassification:
    """Adapter around ``CameraClassification`` preserving backend field contracts."""

    category: str
    bucket: str
    macro_role: str
    group: str | None
    is_train_allowed: bool
    is_held_out: bool
    is_new_camera: bool
    is_normal: bool

    @classmethod
    def from_public(cls, c: CameraClassification) -> "RoboTwinPoseClassification":
        bucket = "normal" if c.group == "normal" else f"{c.axis}_{c.group}"
        return cls(
            category=str(c.axis),
            bucket=bucket,
            macro_role=str(c.region),
            group=None if c.group == "training_range" else str(c.group),
            is_train_allowed=bool(c.is_training_allowed),
            is_held_out=bool(c.is_held_out),
            is_new_camera=bool(c.is_new_camera),
            is_normal=bool(c.is_normal),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RoboTwinViewRangeConfig:
    """Backend adapter wrapping ``CameraRangeSpec``."""

    def __init__(self, spec: CameraRangeSpec) -> None:
        self._spec = spec
        self.config = spec.config
        self.name = spec.name
        self.hide_camera_mount = spec.hide_camera_mount
        self.nom_pos = spec.nom_pos
        self.nom_forward = spec.nom_forward
        self.nom_left = spec.nom_left
        self.positive_elevation_only = spec.elevation_positive_only

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CAMERA_CONFIG_PATH) -> "RoboTwinViewRangeConfig":
        return cls(CameraRangeSpec.from_yaml(path))

    def classify(self, pose: RoboTwinCameraPose | CameraPose) -> RoboTwinPoseClassification:
        pub_pose = pose.to_public() if isinstance(pose, RoboTwinCameraPose) else pose
        return RoboTwinPoseClassification.from_public(self._spec.classify(pub_pose))

    def sample_training_camera(
        self,
        cam_rng: np.random.Generator,
        axis: str | None = None,
        *,
        category: str | None = None,
        table_z_bias: float = 0.0,
    ) -> tuple[RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]:
        eff_axis = category if category is not None else axis
        pose, cls, mat44 = self._spec.sample_training_camera(
            cam_rng, axis=eff_axis, table_z_bias=table_z_bias
        )
        return RoboTwinCameraPose.from_public(pose), RoboTwinPoseClassification.from_public(cls), mat44

    def sample_eval_band_camera(
        self,
        cam_rng: np.random.Generator,
        *,
        axis: str | None = None,
        category: str | None = None,
        group: str,
        table_z_bias: float = 0.0,
    ) -> tuple[RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]:
        eff_axis = category if category is not None else axis
        if eff_axis is None:
            raise ValueError("Either axis or category must be provided.")
        pose, cls, mat44 = self._spec.sample_eval_band_camera(
            cam_rng, axis=eff_axis, group=group, table_z_bias=table_z_bias
        )
        return RoboTwinCameraPose.from_public(pose), RoboTwinPoseClassification.from_public(cls), mat44

    def sample_balanced_episode_cameras(
        self,
        cam_rng: np.random.Generator,
        k: int | None = None,
        *,
        episode_global_idx: int = 0,
        table_z_bias: float = 0.0,
    ) -> list[tuple[RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]]:
        out = []
        for pose, cls, mat44 in self._spec.sample_balanced_episode_cameras(
            cam_rng, k=k, episode_global_idx=episode_global_idx, table_z_bias=table_z_bias
        ):
            out.append((RoboTwinCameraPose.from_public(pose), RoboTwinPoseClassification.from_public(cls), mat44))
        return out


def apply_viewrange_camera_perturbation(
    pose: RoboTwinCameraPose | CameraPose,
    *,
    nom_pos: np.ndarray = NOMINAL_ALOHA_HEAD_POS,
    nom_forward: np.ndarray = NOMINAL_ALOHA_HEAD_FORWARD,
    nom_left: np.ndarray = NOMINAL_ALOHA_HEAD_LEFT,
    table_surface_z: float = NOMINAL_TABLE_SURFACE_Z,
    table_z_bias: float = 0.0,
) -> np.ndarray:
    pub_pose = pose.to_public() if isinstance(pose, RoboTwinCameraPose) else pose
    from robotwin_viewrange.camera import compute_camera_mat44

    return compute_camera_mat44(
        pub_pose,
        nom_pos=nom_pos,
        nom_forward=nom_forward,
        nom_left=nom_left,
        table_surface_z=table_surface_z,
        table_z_bias=table_z_bias,
    )


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    phat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (phat + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def single_model_task_bootstrap(
    task_scores: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 2027,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Deterministic task-level bootstrap CI for one model's per-task success rates."""
    arr = np.asarray(task_scores, dtype=np.float64).reshape(-1)
    n = int(arr.shape[0])
    if n == 0:
        return {"n_tasks": 0.0, "mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "se": 0.0}
    mean_val = float(np.mean(arr))
    if n == 1:
        return {"n_tasks": 1.0, "mean": mean_val, "ci_lo": mean_val, "ci_hi": mean_val, "se": 0.0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n_tasks": float(n),
        "mean": mean_val,
        "ci_lo": lo,
        "ci_hi": hi,
        "se": float(np.std(boot, ddof=1)),
    }


def paired_task_bootstrap(
    task_scores_a: Sequence[float] | np.ndarray,
    task_scores_b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 2027,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic paired task-bootstrap for ``diff = B - A`` on aligned tasks."""
    a = np.asarray(task_scores_a, dtype=np.float64).reshape(-1)
    b = np.asarray(task_scores_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Aligned task score arrays must match in shape: {a.shape} vs {b.shape}")
    n = int(a.shape[0])
    if n == 0:
        raise ValueError("Cannot compute paired bootstrap on 0 tasks")

    diff = b - a
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    diff_mean = float(np.mean(diff))

    wins_b = int(np.sum(diff > 1e-12))
    wins_a = int(np.sum(diff < -1e-12))
    ties = int(n - wins_b - wins_a)

    if n == 1:
        ci_lo = ci_hi = diff_mean
        se = 0.0
        p_val = 1.0 if abs(diff_mean) <= 1e-12 else 0.0
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n, size=(int(n_bootstrap), n))
        boot_diffs = diff[idx].mean(axis=1)
        ci_lo = float(np.percentile(boot_diffs, 100.0 * alpha / 2.0))
        ci_hi = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))
        se = float(np.std(boot_diffs, ddof=1))

        signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_bootstrap), n))
        null_diffs = (signs * diff[None, :]).mean(axis=1)
        p_val = float((np.sum(np.abs(null_diffs) >= abs(diff_mean) - 1e-15) + 1.0) / (int(n_bootstrap) + 1.0))

    return {
        "n_tasks": n,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_a_pct": round(mean_a * 100.0, 3),
        "mean_b_pct": round(mean_b * 100.0, 3),
        "diff_mean": diff_mean,
        "diff_pp": round(diff_mean * 100.0, 3),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_lo_pp": round(ci_lo * 100.0, 3),
        "ci_hi_pp": round(ci_hi * 100.0, 3),
        "se_pp": round(se * 100.0, 3),
        "ci_strictly_positive": bool(ci_lo > 0.0),
        "ci_strictly_negative": bool(ci_hi < 0.0),
        "p_value_two_sided": p_val,
        "task_wins_b": wins_b,
        "task_wins_a": wins_a,
        "task_ties": ties,
    }


__all__ = [
    "ALL_50_TASKS",
    "CAMERA_AXES",
    "CAMERA_GROUPS",
    "COMPACT_20_TASKS",
    "DEFAULT_CAMERA_CONFIG_PATH",
    "NOMINAL_ALOHA_HEAD_FORWARD",
    "NOMINAL_ALOHA_HEAD_LEFT",
    "NOMINAL_ALOHA_HEAD_POS",
    "NOMINAL_CAMERA_MOUNT_LINK_NAMES",
    "NOMINAL_TABLE_SURFACE_Z",
    "RoboTwinCameraPose",
    "RoboTwinPoseClassification",
    "RoboTwinViewRangeConfig",
    "apply_viewrange_camera_perturbation",
    "ensure_warp_torch_compat",
    "get_task_table_z_bias",
    "hide_nominal_camera_mount_visuals",
    "make_isolated_cam_rng",
    "mat44_to_pos_quat_wxyz",
    "nominal_head_camera_mat44",
    "paired_task_bootstrap",
    "pose_to_mat44",
    "single_model_task_bootstrap",
    "wilson_ci",
]
