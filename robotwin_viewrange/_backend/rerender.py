"""Deterministic RoboTwin 2.0 ``clean_50`` multi-camera SAPIEN re-renderer + 20-episode pixel gate.

Replays recorded ``clean_50`` joint trajectories (``seed.txt`` +
``_traj_data/episode{ep}.pkl``) with ``need_plan=False`` while simultaneously
mounting nominal ``head_camera`` + ``K`` ViewRange perturbed head cameras
(``head_camera_pert_0 .. head_camera_pert_{K-1}``) using isolated ``cam_rng``
(camera mount hidden) in ONE single SAPIEN physics pass!

Hard invariants honored:
- **Invariant:** Fixed perturbed camera poses per episode; bit-identical physics,
  actions, endpose, wrist views, and instructions across nominal and perturbed views.
- **Invariant:** Exact ``cv2.imencode(".jpg", rgb_array)`` channel convention matching
  ``RoboTwin2.0-Plus/envs/utils/pkl2hdf5.py:15`` and ``OpenWAM``'s ``_decode_jpeg``
  (asserting chromatic ``|R-B| > 20`` RGB↔BGR swap MAE ``> 10/255`` and full-frame
  ratio ``bgr_all >= 2.5 * head_mae``); raw ``endpose`` untouched (PR #63 NOT merged).
- **Invariant:** Isolated ``cam_rng = np.random.default_rng(...)`` mounted AFTER
  ``load_actors()`` (zero RNG pollution of object placements).
- **Invariant:** OS multiprocessing only, 6 ``OMP/BLAS=1`` vars, ``start_new_session=True``
  + ``os.killpg()`` teardown, plus **PR #549 Blackwell SAPIEN deadlock watchdog**
  (``SIGUSR1`` ``faulthandler`` + configurable 600s silent-hang auto-respawn).
- **Mandatory 20-episode Pixel Gate (``--pixel-gate``):**
  Before scaling to all 2,500 episodes, verifies 10 tasks × 2 episodes:
  ``max|Δqpos| < 1e-5``, ``max|Δendpose| < 1e-5``, ``len_replay == len_orig``,
  20/20 ``check_success() == True``, ``mean|ΔRGB| <= 1.5/255`` (head & wrists),
  ``SSIM >= 0.980`` (Blackwell OIDN 2.3.3 parity), chromatic BGR-swap ``> 10.0/255``
  & ``bgr_all >= 2.5 * head_mae``, ``max|side_effect| == 0``, plus pole-hidden
  ``left_camera``/``right_camera`` wrist shadow MAE & official SSIM audit.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import fcntl
import gc
import glob
import json
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import h5py
import numpy as np
import yaml
from scipy.ndimage import uniform_filter

from robotwin_viewrange._backend._compat import (
    DEFAULT_CAMERA_CONFIG_PATH,
    RoboTwinCameraPose,
    RoboTwinPoseClassification,
    RoboTwinViewRangeConfig,
    apply_viewrange_camera_perturbation,
    ensure_warp_torch_compat,
    hide_nominal_camera_mount_visuals,
    make_isolated_cam_rng,
    mat44_to_pos_quat_wxyz,
)

SINGLE_THREAD_BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
}

DEFAULT_ROBOTWIN_REPO = Path("RoboTwin2.0-Plus")
DEFAULT_CLEAN50_ROOT = Path("data/robotwin_clean50/dataset")
DEFAULT_OUTPUT_ROOT = Path("data/robotwin2_viewrange_multiview")
DEFAULT_EMBODIMENT = "aloha-agilex"
DEFAULT_VARIANT = "clean_50"
DEFAULT_MAX_EPISODES_PER_WORKER = 15
OIDN_ERROR_SENTINEL = "OIDN Error:"
_ORCHESTRATOR_POLL_INTERVAL_S = 2.0


# ── Pure-CPU JPEG, SSIM, HDF5 I/O & Pixel Gate Verification Helpers ─────────


def encode_robotwin_jpeg(rgb_uint8: np.ndarray) -> bytes:
    """Encode an RGB uint8 image verbatim like ``RoboTwin2.0-Plus/envs/utils/pkl2hdf5.py:15``.

    Passes raw RGB directly into ``cv2.imencode(".jpg", ...)`` (which swaps R/B
    inside the JPEG stream), matching ``OpenWAM/openwam/dataloader/robotwin.py:639``
    ``_decode_jpeg`` (``cv2.imdecode(..., cv2.IMREAD_COLOR)``).
    """
    arr = np.ascontiguousarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got {arr.shape}")
    ok, buf = cv2.imencode(".jpg", arr)
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return buf.tobytes()


def decode_robotwin_jpeg(jpeg_bytes: bytes | np.bytes_) -> np.ndarray:
    """Decode RoboTwin HDF5 JPEG bytes identically to ``OpenWAM`` ``_decode_jpeg``."""
    raw = bytes(jpeg_bytes)
    arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError("cv2.imdecode returned None on RoboTwin JPEG bytes")
    return arr


def encode_robotwin_jpeg_sequence(frames: Sequence[np.ndarray]) -> tuple[np.ndarray, int]:
    """Encode a list/array of RGB frames to fixed-width ``|S{max_len}`` HDF5 array."""
    encoded = [encode_robotwin_jpeg(frame) for frame in frames]
    max_len = max((len(b) for b in encoded), default=1)
    arr = np.array(encoded, dtype=f"S{max_len}")
    return arr, max_len


def compute_ssim_rgb(img_a: np.ndarray, img_b: np.ndarray, *, win_size: int = 7) -> float:
    """Pure-numpy/scipy multi-channel SSIM on ``[0, 255]`` RGB images (zero skimage dep)."""
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"SSIM expects matching (H, W, C) arrays, got {a.shape} vs {b.shape}")
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_vals: list[float] = []
    for ch in range(a.shape[2]):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = uniform_filter(x, size=win_size)
        mu_y = uniform_filter(y, size=win_size)
        sigma_x2 = np.maximum(uniform_filter(x * x, size=win_size) - mu_x * mu_x, 0.0)
        sigma_y2 = np.maximum(uniform_filter(y * y, size=win_size) - mu_y * mu_y, 0.0)
        sigma_xy = uniform_filter(x * y, size=win_size) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_vals.append(float(np.mean(num / den)))
    return float(np.mean(ssim_vals))


def _write_dict_to_hdf5(group: h5py.Group, data_dict: Mapping[str, Any]) -> None:
    """Recursively serialize RoboTwin observation/action dict to HDF5."""
    for key, val in data_dict.items():
        if isinstance(val, Mapping):
            sub = group.create_group(key)
            _write_dict_to_hdf5(sub, val)
        elif key == "rgb":
            if isinstance(val, np.ndarray) and val.dtype.kind == "S":
                group.create_dataset(key, data=val)
            else:
                enc, _ = encode_robotwin_jpeg_sequence(val)
                group.create_dataset(key, data=enc)
        else:
            group.create_dataset(key, data=np.asarray(val))


def write_paired_robotwin_hdf5(output_path: Path, data_dict: Mapping[str, Any]) -> Path:
    """Atomically write a paired RoboTwin HDF5 episode file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), suffix=".hdf5.tmp")
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as handle:
            _write_dict_to_hdf5(handle, data_dict)
        os.replace(tmp_name, out)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _kill_process_group(proc: subprocess.Popen[Any], grace_s: float = 3.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


@dataclass
class EpisodePixelGateMetrics:
    """Quantitative metrics for one episode in the 20-episode RoboTwin pixel gate."""

    task_name: str
    episode_idx: int
    passed: bool
    length_orig: int
    length_replay: int
    check_success: bool
    max_qpos_err: float
    max_endpose_err: float
    head_mae_255: float
    head_ssim: float
    head_bgr_swap_mae_255: float
    left_wrist_mae_255: float
    right_wrist_mae_255: float
    max_side_effect_diff: float
    perturbed_cameras_present: list[str]
    failures: list[str]
    hide_camera_mount: bool = False
    nominal_pole_hidden_mae_255: float | None = None
    sampled_poses_leakage_free: bool = True
    head_bgr_swap_ratio: float = 0.0
    head_chromatic_mae_255: float | None = None
    head_chromatic_bgr_swap_mae_255: float | None = None
    left_wrist_pole_hidden_mae_255: float | None = None
    right_wrist_pole_hidden_mae_255: float | None = None
    left_wrist_official_mae_255: float | None = None
    right_wrist_official_mae_255: float | None = None
    left_wrist_official_ssim: float | None = None
    right_wrist_official_ssim: float | None = None
    reuse_official_wrists: bool = False
    official_wrists_bit_exact: bool | None = None
    front_camera_pruned: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_episode_pixel_parity(
    *,
    task_name: str,
    episode_idx: int,
    orig_hdf5: Path,
    replay_hdf5: Path,
    check_success: bool = True,
    baseline_no_pert_hdf5: Path | None = None,
    official_baseline_hdf5: Path | None = None,
    hide_camera_mount: bool = False,
    reuse_official_wrists: bool = False,
    sampled_poses_leakage_free: bool = True,
    expected_perturbed_cameras: Sequence[str] = (),
    max_qpos_err_tol: float = 1e-5,
    max_endpose_err_tol: float = 1e-5,
    max_rgb_mae_255: float = 1.5,
    max_wrist_rgb_mae_255: float = 1.5,
    min_ssim: float = 0.980,
    chromatic_rb_threshold: float = 20.0,
    min_chromatic_bgr_swap_mae_255: float = 10.0,
    min_bgr_swap_ratio: float = 2.5,
    min_full_bgr_swap_mae_255: float = 1.5,
    min_bgr_swap_mae_255: float | None = None,
    max_side_effect_tol: float = 0.0,
    sample_frame_stride: int = 1,
) -> EpisodePixelGateMetrics:
    """Run all mandatory pixel, kinematics, chromatic RGB/BGR, wrist-shadow, and side-effect checks.

    When ``official_baseline_hdf5`` is supplied (pole-visible, live-rendered wrists, no extra
    cameras), official nominal RGB parity (``head_mae <= 1.5/255``, ``SSIM >= 0.980``,
    ``left/right_wrist_mae <= 1.5/255``, chromatic ``|R-B| > 20`` BGR-swap ``> 10.0/255`` &
    ``bgr_all >= 2.5 * head_mae``) is verified against ``orig_hdf5``.

    When ``baseline_no_pert_hdf5`` is supplied (active ``hide_camera_mount`` mode, live-rendered
    wrists, no extra cameras), it simultaneously provides:
      1. ``max|side_effect| == 0`` check vs ``replay_hdf5`` (on ``head_camera``, plus live wrists
         when ``reuse_official_wrists=False``; when ``reuse_official_wrists=True``, ``replay_hdf5``
         wrist JPEG arrays are verified bit-exact against ``orig_hdf5``).
      2. Pole-hidden wrist shadow audit (``left/right_wrist_pole_hidden_mae_255`` vs pole-visible
         ``official_baseline_hdf5``) and active-mode wrist official parity
         (``left/right_wrist_official_mae_255`` & ``left/right_wrist_official_ssim`` vs ``orig_hdf5``).
    """
    eff_min_chrom_bgr = (
        float(min_bgr_swap_mae_255)
        if min_bgr_swap_mae_255 is not None
        else float(min_chromatic_bgr_swap_mae_255)
    )
    failures: list[str] = []
    if not check_success:
        failures.append("check_success() returned False")
    if not sampled_poses_leakage_free:
        failures.append("Sampled training camera pose violated ViewRange cam_range")

    rgb_parity_path = official_baseline_hdf5 if official_baseline_hdf5 is not None else replay_hdf5
    with h5py.File(orig_hdf5, "r") as f_orig, h5py.File(replay_hdf5, "r") as f_rep:
        front_camera_pruned = "observation/front_camera" not in f_rep
        q_orig = np.asarray(f_orig["joint_action/vector"][:], dtype=np.float64)
        q_rep = np.asarray(f_rep["joint_action/vector"][:], dtype=np.float64)
        len_orig, len_rep = int(q_orig.shape[0]), int(q_rep.shape[0])
        if len_orig != len_rep:
            failures.append(f"Length mismatch: replay={len_rep} != orig={len_orig}")
        n = min(len_orig, len_rep)

        max_qpos_err = float(np.max(np.abs(q_rep[:n] - q_orig[:n]))) if n > 0 else float("inf")
        if max_qpos_err >= max_qpos_err_tol:
            failures.append(f"max|Δqpos|={max_qpos_err:.2e} >= {max_qpos_err_tol:.2e}")

        ep_errs: list[float] = []
        for k in ("left_endpose", "right_endpose", "left_gripper", "right_gripper"):
            a = np.asarray(f_orig[f"endpose/{k}"][:n], dtype=np.float64)
            b = np.asarray(f_rep[f"endpose/{k}"][:n], dtype=np.float64)
            ep_errs.append(float(np.max(np.abs(b - a))))
        max_endpose_err = max(ep_errs) if ep_errs else float("inf")
        if max_endpose_err >= max_endpose_err_tol:
            failures.append(f"max|Δendpose|={max_endpose_err:.2e} >= {max_endpose_err_tol:.2e}")

        indices = list(range(0, n, max(1, int(sample_frame_stride))))
        head_maes: list[float] = []
        head_ssims: list[float] = []
        bgr_maes: list[float] = []
        chrom_head_maes: list[float] = []
        chrom_bgr_maes: list[float] = []
        lw_maes: list[float] = []
        rw_maes: list[float] = []
        pole_hidden_maes: list[float] = []
        lw_pole_maes: list[float] = []
        rw_pole_maes: list[float] = []
        lw_off_maes: list[float] = []
        rw_off_maes: list[float] = []
        lw_off_ssims: list[float] = []
        rw_off_ssims: list[float] = []

        def _accum_head_metrics(h_cmp: np.ndarray, h_orig: np.ndarray) -> None:
            cmp_f = h_cmp.astype(np.float32)
            orig_f = h_orig.astype(np.float32)
            swapped_f = h_cmp[..., ::-1].astype(np.float32)
            head_maes.append(float(np.mean(np.abs(cmp_f - orig_f))))
            head_ssims.append(compute_ssim_rgb(h_cmp, h_orig))
            bgr_maes.append(float(np.mean(np.abs(swapped_f - orig_f))))
            chrom_mask = np.abs(orig_f[..., 0] - orig_f[..., 2]) > float(chromatic_rb_threshold)
            if bool(np.any(chrom_mask)):
                chrom_head_maes.append(float(np.mean(np.abs(cmp_f[chrom_mask] - orig_f[chrom_mask]))))
                chrom_bgr_maes.append(float(np.mean(np.abs(swapped_f[chrom_mask] - orig_f[chrom_mask]))))

        # Active-mode live-rendered wrist source (pole-hidden when hide_camera_mount=True).
        active_live_wrist_path: Path | None = None
        if baseline_no_pert_hdf5 is not None and baseline_no_pert_hdf5.is_file():
            active_live_wrist_path = baseline_no_pert_hdf5
        elif not reuse_official_wrists:
            active_live_wrist_path = replay_hdf5
        elif official_baseline_hdf5 is not None and official_baseline_hdf5.is_file():
            active_live_wrist_path = official_baseline_hdf5

        if official_baseline_hdf5 is not None:
            with h5py.File(rgb_parity_path, "r") as f_off:
                len_off = int(f_off["joint_action/vector"].shape[0])
                if len_off != len_orig:
                    failures.append(f"Official baseline length mismatch: {len_off} != orig={len_orig}")
                off_n = min(n, len_off)
                off_indices = [t for t in indices if t < off_n]
                for t in off_indices:
                    h_orig = decode_robotwin_jpeg(f_orig["observation/head_camera/rgb"][t])
                    h_off = decode_robotwin_jpeg(f_off["observation/head_camera/rgb"][t])
                    h_rep = decode_robotwin_jpeg(f_rep["observation/head_camera/rgb"][t])
                    _accum_head_metrics(h_off, h_orig)
                    if hide_camera_mount:
                        pole_hidden_maes.append(
                            float(np.mean(np.abs(h_rep.astype(np.float32) - h_off.astype(np.float32))))
                        )

                    lw_orig = decode_robotwin_jpeg(f_orig["observation/left_camera/rgb"][t])
                    lw_off = decode_robotwin_jpeg(f_off["observation/left_camera/rgb"][t])
                    lw_maes.append(float(np.mean(np.abs(lw_off.astype(np.float32) - lw_orig.astype(np.float32)))))

                    rw_orig = decode_robotwin_jpeg(f_orig["observation/right_camera/rgb"][t])
                    rw_off = decode_robotwin_jpeg(f_off["observation/right_camera/rgb"][t])
                    rw_maes.append(float(np.mean(np.abs(rw_off.astype(np.float32) - rw_orig.astype(np.float32)))))

                # Live pole-hidden wrist shadow & official clean_50 wrist parity audit (#266).
                if active_live_wrist_path is not None:
                    with h5py.File(active_live_wrist_path, "r") as f_wlive:
                        w_n = min(off_n, int(f_wlive["observation/left_camera/rgb"].shape[0]))
                        for t in [i for i in off_indices if i < w_n]:
                            lw_orig = decode_robotwin_jpeg(f_orig["observation/left_camera/rgb"][t])
                            rw_orig = decode_robotwin_jpeg(f_orig["observation/right_camera/rgb"][t])
                            lw_live = decode_robotwin_jpeg(f_wlive["observation/left_camera/rgb"][t])
                            rw_live = decode_robotwin_jpeg(f_wlive["observation/right_camera/rgb"][t])
                            lw_off_maes.append(
                                float(np.mean(np.abs(lw_live.astype(np.float32) - lw_orig.astype(np.float32))))
                            )
                            rw_off_maes.append(
                                float(np.mean(np.abs(rw_live.astype(np.float32) - rw_orig.astype(np.float32))))
                            )
                            lw_off_ssims.append(compute_ssim_rgb(lw_live, lw_orig))
                            rw_off_ssims.append(compute_ssim_rgb(rw_live, rw_orig))
                            if hide_camera_mount:
                                lw_vis = decode_robotwin_jpeg(f_off["observation/left_camera/rgb"][t])
                                rw_vis = decode_robotwin_jpeg(f_off["observation/right_camera/rgb"][t])
                                lw_pole_maes.append(
                                    float(np.mean(np.abs(lw_live.astype(np.float32) - lw_vis.astype(np.float32))))
                                )
                                rw_pole_maes.append(
                                    float(np.mean(np.abs(rw_live.astype(np.float32) - rw_vis.astype(np.float32))))
                                )
        else:
            for t in indices:
                h_orig = decode_robotwin_jpeg(f_orig["observation/head_camera/rgb"][t])
                h_rep = decode_robotwin_jpeg(f_rep["observation/head_camera/rgb"][t])
                _accum_head_metrics(h_rep, h_orig)

                lw_orig = decode_robotwin_jpeg(f_orig["observation/left_camera/rgb"][t])
                lw_rep = decode_robotwin_jpeg(f_rep["observation/left_camera/rgb"][t])
                lw_diff = float(np.mean(np.abs(lw_rep.astype(np.float32) - lw_orig.astype(np.float32))))
                lw_maes.append(lw_diff)
                lw_off_maes.append(lw_diff)
                lw_off_ssims.append(compute_ssim_rgb(lw_rep, lw_orig))

                rw_orig = decode_robotwin_jpeg(f_orig["observation/right_camera/rgb"][t])
                rw_rep = decode_robotwin_jpeg(f_rep["observation/right_camera/rgb"][t])
                rw_diff = float(np.mean(np.abs(rw_rep.astype(np.float32) - rw_orig.astype(np.float32))))
                rw_maes.append(rw_diff)
                rw_off_maes.append(rw_diff)
                rw_off_ssims.append(compute_ssim_rgb(rw_rep, rw_orig))

        head_mae = float(np.mean(head_maes)) if head_maes else float("inf")
        head_ssim = float(np.mean(head_ssims)) if head_ssims else 0.0
        bgr_mae = float(np.mean(bgr_maes)) if bgr_maes else 0.0
        bgr_ratio = bgr_mae / max(head_mae, 1e-6)
        chrom_head_mae = float(np.mean(chrom_head_maes)) if chrom_head_maes else None
        chrom_bgr_mae = float(np.mean(chrom_bgr_maes)) if chrom_bgr_maes else None
        lw_mae = float(np.mean(lw_maes)) if lw_maes else float("inf")
        rw_mae = float(np.mean(rw_maes)) if rw_maes else float("inf")
        pole_hidden_mae = float(np.mean(pole_hidden_maes)) if pole_hidden_maes else None
        lw_pole_mae = float(np.mean(lw_pole_maes)) if lw_pole_maes else None
        rw_pole_mae = float(np.mean(rw_pole_maes)) if rw_pole_maes else None
        lw_off_mae = float(np.mean(lw_off_maes)) if lw_off_maes else None
        rw_off_mae = float(np.mean(rw_off_maes)) if rw_off_maes else None
        lw_off_ssim = float(np.mean(lw_off_ssims)) if lw_off_ssims else None
        rw_off_ssim = float(np.mean(rw_off_ssims)) if rw_off_ssims else None

        if head_mae > max_rgb_mae_255:
            failures.append(f"head mean|ΔRGB|={head_mae:.3f}/255 > {max_rgb_mae_255}/255")
        if head_ssim < min_ssim:
            failures.append(f"head SSIM={head_ssim:.4f} < {min_ssim}")
        if lw_mae > max_wrist_rgb_mae_255:
            failures.append(f"left_camera live mean|ΔRGB|={lw_mae:.3f}/255 > {max_wrist_rgb_mae_255}/255")
        if rw_mae > max_wrist_rgb_mae_255:
            failures.append(f"right_camera live mean|ΔRGB|={rw_mae:.3f}/255 > {max_wrist_rgb_mae_255}/255")

        # Chromatic-pixel (|R-B| > threshold) + full-frame ratio RGB<->BGR channel guard:
        if bgr_mae < float(min_bgr_swap_ratio) * head_mae or bgr_mae <= float(min_full_bgr_swap_mae_255):
            failures.append(
                f"head RGB<->BGR full-frame swap check failed: bgr_all={bgr_mae:.2f}/255 "
                f"(ratio={bgr_ratio:.2f}x < {min_bgr_swap_ratio}x or <= {min_full_bgr_swap_mae_255}/255)"
            )
        if chrom_bgr_mae is None or chrom_head_mae is None:
            failures.append(
                f"head RGB<->BGR chromatic check failed: zero pixels with |R-B|>{chromatic_rb_threshold}"
            )
        elif chrom_bgr_mae <= eff_min_chrom_bgr or chrom_bgr_mae < 2.0 * chrom_head_mae:
            failures.append(
                f"head RGB<->BGR chromatic swap MAE={chrom_bgr_mae:.2f}/255 "
                f"(chrom_mae={chrom_head_mae:.2f}/255, min={eff_min_chrom_bgr}/255)"
            )

        pert_present = []
        for cam in expected_perturbed_cameras:
            key = f"observation/{cam}/rgb"
            if key not in f_rep:
                failures.append(f"Missing perturbed camera stream {key!r}")
            else:
                pert_len = int(f_rep[key].shape[0])
                if pert_len != len_rep:
                    failures.append(f"{key} len={pert_len} != replay len={len_rep}")
                else:
                    pert_present.append(cam)

        official_wrists_bit_exact: bool | None = None
        if reuse_official_wrists:
            exact_ok = True
            for cam in ("left_camera", "right_camera"):
                key = f"observation/{cam}/rgb"
                if key not in f_rep or key not in f_orig:
                    exact_ok = False
                    failures.append(f"Missing wrist stream {key!r} for reuse_official_wrists verification")
                elif not np.array_equal(f_rep[key][:], f_orig[key][:]):
                    exact_ok = False
                    failures.append(f"Reused official wrist {key!r} is NOT bit-exact copy of orig_hdf5")
            official_wrists_bit_exact = exact_ok

        max_side_effect = 0.0
        if baseline_no_pert_hdf5 is not None and baseline_no_pert_hdf5.is_file():
            side_cams = ("head_camera",) if reuse_official_wrists else ("head_camera", "left_camera", "right_camera")
            with h5py.File(baseline_no_pert_hdf5, "r") as f_base:
                for cam in side_cams:
                    for t in indices:
                        im_a = decode_robotwin_jpeg(f_base[f"observation/{cam}/rgb"][t])
                        im_b = decode_robotwin_jpeg(f_rep[f"observation/{cam}/rgb"][t])
                        diff = float(np.max(np.abs(im_a.astype(np.float32) - im_b.astype(np.float32))))
                        max_side_effect = max(max_side_effect, diff)
            if max_side_effect > max_side_effect_tol:
                failures.append(
                    f"Mounting perturbed cameras altered nominal/wrist pixels: max|Δ|={max_side_effect} > {max_side_effect_tol}"
                )

    return EpisodePixelGateMetrics(
        task_name=task_name,
        episode_idx=int(episode_idx),
        passed=len(failures) == 0,
        length_orig=len_orig,
        length_replay=len_rep,
        check_success=bool(check_success),
        max_qpos_err=max_qpos_err,
        max_endpose_err=max_endpose_err,
        head_mae_255=head_mae,
        head_ssim=head_ssim,
        head_bgr_swap_mae_255=bgr_mae,
        left_wrist_mae_255=lw_mae,
        right_wrist_mae_255=rw_mae,
        max_side_effect_diff=max_side_effect,
        perturbed_cameras_present=pert_present,
        failures=failures,
        hide_camera_mount=bool(hide_camera_mount),
        nominal_pole_hidden_mae_255=round(pole_hidden_mae, 4) if pole_hidden_mae is not None else None,
        sampled_poses_leakage_free=bool(sampled_poses_leakage_free),
        head_bgr_swap_ratio=round(bgr_ratio, 3),
        head_chromatic_mae_255=round(chrom_head_mae, 4) if chrom_head_mae is not None else None,
        head_chromatic_bgr_swap_mae_255=round(chrom_bgr_mae, 4) if chrom_bgr_mae is not None else None,
        left_wrist_pole_hidden_mae_255=round(lw_pole_mae, 4) if lw_pole_mae is not None else None,
        right_wrist_pole_hidden_mae_255=round(rw_pole_mae, 4) if rw_pole_mae is not None else None,
        left_wrist_official_mae_255=round(lw_off_mae, 4) if lw_off_mae is not None else None,
        right_wrist_official_mae_255=round(rw_off_mae, 4) if rw_off_mae is not None else None,
        left_wrist_official_ssim=round(lw_off_ssim, 5) if lw_off_ssim is not None else None,
        right_wrist_official_ssim=round(rw_off_ssim, 5) if rw_off_ssim is not None else None,
        reuse_official_wrists=bool(reuse_official_wrists),
        official_wrists_bit_exact=official_wrists_bit_exact,
        front_camera_pruned=bool(front_camera_pruned),
    )


def discover_clean50_tasks(
    clean50_root: Path,
    *,
    embodiment: str = DEFAULT_EMBODIMENT,
    variant: str = DEFAULT_VARIANT,
) -> list[str]:
    """List available RoboTwin tasks under ``clean50_root`` (unpacked dirs or task zips)."""
    sub_name = f"{embodiment}_{variant}"
    tasks: list[str] = []
    if not clean50_root.is_dir():
        raise FileNotFoundError(f"clean_50 root not found: {clean50_root}")
    for entry in sorted(clean50_root.iterdir()):
        if not entry.is_dir():
            continue
        if (entry / sub_name / "seed.txt").is_file() or (entry / f"{sub_name}.zip").is_file():
            tasks.append(entry.name)
    return tasks


def ensure_clean50_task_extracted(
    clean50_root: Path,
    task_name: str,
    *,
    embodiment: str = DEFAULT_EMBODIMENT,
    variant: str = DEFAULT_VARIANT,
    extract_root: Path | None = None,
) -> Path:
    """Race-safe task extraction using exclusive ``fcntl.flock`` + atomic staging dir."""
    sub_name = f"{embodiment}_{variant}"
    direct = clean50_root / task_name / sub_name
    if (direct / "seed.txt").is_file() and (direct / "_traj_data").is_dir():
        return direct
    zip_path = clean50_root / task_name / f"{sub_name}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Neither extracted dir {direct} nor zip {zip_path} found")

    target_parent = (extract_root / task_name) if extract_root is not None else (clean50_root / task_name)
    target_dir = target_parent / sub_name
    if (target_dir / "seed.txt").is_file() and (target_dir / "_traj_data").is_dir():
        return target_dir

    target_parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_parent / f".{sub_name}.extract.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            # Double-check after acquiring lock in case another concurrent worker just finished.
            if (target_dir / "seed.txt").is_file() and (target_dir / "_traj_data").is_dir():
                return target_dir
            stage_parent = Path(tempfile.mkdtemp(prefix=f".extract_{sub_name}_", dir=str(target_parent)))
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(stage_parent)
                staged_sub = stage_parent / sub_name
                if not (staged_sub / "seed.txt").is_file():
                    raise RuntimeError(
                        f"Extracted {zip_path} into {stage_parent} but {staged_sub / 'seed.txt'} is missing"
                    )
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                os.replace(staged_sub, target_dir)
            finally:
                if stage_parent.exists():
                    shutil.rmtree(stage_parent, ignore_errors=True)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    return target_dir


# ── SAPIEN Runtime Replay (Lazy-Imported Only When Executed Inside .venvs/robotwin2) ─


def mount_perturbed_head_cameras_on_env(
    task_env: Any,
    perturbed_cameras: Sequence[tuple[str, np.ndarray]],
    *,
    width: int = 320,
    height: int = 240,
    fovy_deg: float = 37.0,
    near: float = 0.1,
    far: float = 100.0,
) -> None:
    """Mount extra perturbed head cameras AFTER ``setup_demo``/``load_actors()`` (zero RNG pollution)."""
    import sapien.core as sapien  # noqa: PLC0415

    cam_cfg = {"w": int(width), "h": int(height), "fovy": float(fovy_deg)}
    for cam_name, mat44 in perturbed_cameras:
        # Validate pose orthogonality & set pose verbatim like camera.py:193 (`sapien.Pose(mat44)`).
        mat44_f64 = np.asarray(mat44, dtype=np.float64)
        _pos, _quat_wxyz = mat44_to_pos_quat_wxyz(mat44_f64)
        cam = task_env.scene.add_camera(
            name=cam_name,
            width=int(width),
            height=int(height),
            fovy=np.deg2rad(float(fovy_deg)),
            near=float(near),
            far=float(far),
        )
        cam.entity.set_pose(sapien.Pose(mat44_f64))
        task_env.cameras.static_camera_list.append(cam)
        task_env.cameras.static_camera_name.append(cam_name)
        task_env.cameras.static_camera_config.append(cam_cfg)
    task_env.scene.update_render()


class _ReplayGripperOnlyPlanner:
    """Zero-GPU gripper-only stand-in for offline ``need_plan=False`` trajectory replay.

    Matches ``RoboTwin2.0-Plus/envs/robot/planner.py:247-256`` ``CuroboPlanner.plan_grippers``
    bit-for-bit without constructing heavy CUDA cuRobo ``MotionGen`` instances during
    pre-recorded ``set_path_lst()`` trajectory replay, and provides lightweight no-op
    ``plan_batch()`` / ``plan_path()`` stubs for tasks like ``click_alarmclock.py:55``
    that invoke ``get_grasp_pose()`` -> ``choose_best_pose()`` before popping recorded paths.
    """

    def plan_grippers(self, now_val: float, target_val: float) -> dict[str, Any]:
        num_step = 200
        dis_val = target_val - now_val
        step = dis_val / num_step
        return {
            "num_step": num_step,
            "per_step": step,
            "result": np.linspace(now_val, target_val, num_step),
        }

    def plan_batch(
        self,
        curr_joint_pos: Any,
        target_gripper_pose_list: Sequence[Any],
        constraint_pose: Any = None,
        arms_tag: Any = None,
    ) -> dict[str, Any]:
        n = len(target_gripper_pose_list)
        q = np.asarray(curr_joint_pos, dtype=np.float64).reshape(-1)
        dof = max(1, int(q.size))
        return {
            "status": np.array(["Success"] * n, dtype=object),
            "position": np.zeros((n, 1, dof), dtype=np.float64),
            "velocity": np.zeros((n, 1, dof), dtype=np.float64),
        }

    def plan_path(
        self,
        curr_joint_pos: Any,
        target_gripper_pose: Any,
        constraint_pose: Any = None,
        arms_tag: Any = None,
    ) -> dict[str, Any]:
        q = np.asarray(curr_joint_pos, dtype=np.float64).reshape(-1)
        dof = max(1, int(q.size))
        pos = np.zeros((1, dof), dtype=np.float64)
        return {
            "status": "Success",
            "position": pos,
            "velocity": np.zeros_like(pos),
        }

    def update_point_cloud(self, *args: Any, **kwargs: Any) -> None:
        return None


def prune_replay_cameras(
    task_env: Any,
    *,
    keep_static_names: Sequence[str] = ("head_camera",),
    drop_wrists: bool = False,
) -> list[str]:
    """Prune unused cameras after ``setup_demo()`` so SAPIEN skips RT+OIDN work for them.

    - Always removes unread static cameras (e.g., ``front_camera`` — never read by the dataloader or
      sequential video-action policies) from ``task_env.cameras.static_camera_{list,name,config}`` and updates
      ``head_camera_id``.
    - When ``drop_wrists=True``, sets ``task_env.cameras.collect_wrist_camera = False`` so
      ``update_picture()``, ``update_wrist_camera()``, ``get_config()``, and ``get_rgb()``
      skip ``left_camera`` and ``right_camera`` completely (their bit-exact official JPEG
      arrays & camera matrices are copied verbatim from ``source_task_dir/data/episode{ep}.hdf5``).
    """
    cameras = getattr(task_env, "cameras", None)
    if cameras is None:
        return []
    pruned: list[str] = []
    keep = set(keep_static_names)
    orig_list = list(getattr(cameras, "static_camera_list", ()))
    orig_names = list(getattr(cameras, "static_camera_name", ()))
    orig_cfgs = list(getattr(cameras, "static_camera_config", ()))
    if len(orig_list) == len(orig_names) and orig_names:
        new_list, new_names, new_cfgs = [], [], []
        for idx, (cam, name) in enumerate(zip(orig_list, orig_names)):
            if name in keep:
                new_list.append(cam)
                new_names.append(name)
                if idx < len(orig_cfgs):
                    new_cfgs.append(orig_cfgs[idx])
            else:
                pruned.append(name)
        cameras.static_camera_list = new_list
        cameras.static_camera_name = new_names
        if orig_cfgs:
            cameras.static_camera_config = new_cfgs
        if "head_camera" in new_names:
            cameras.head_camera_id = new_names.index("head_camera")

    if drop_wrists and getattr(cameras, "collect_wrist_camera", False):
        cameras.collect_wrist_camera = False
        pruned.extend(["left_camera", "right_camera"])
    return pruned


def _inject_official_wrist_cameras(
    packed: dict[str, Any],
    official_hdf5: Path,
    *,
    expected_len: int,
    wrist_cameras: Sequence[str] = ("left_camera", "right_camera"),
) -> None:
    """Copy bit-exact official wrist camera groups (raw JPEG ``rgb`` + matrices) from clean_50 HDF5."""
    if not official_hdf5.is_file():
        raise FileNotFoundError(
            f"reuse_official_wrists=True requires official source HDF5 at {official_hdf5}"
        )
    obs_dict = packed.setdefault("observation", {})
    with h5py.File(official_hdf5, "r") as f_orig:
        for cam in wrist_cameras:
            grp_key = f"observation/{cam}"
            if grp_key not in f_orig:
                raise KeyError(f"Official HDF5 {official_hdf5} missing required group {grp_key!r}")
            src_grp = f_orig[grp_key]
            if "rgb" not in src_grp:
                raise KeyError(f"Official HDF5 {official_hdf5} missing required dataset '{grp_key}/rgb'")
            rgb_len = int(src_grp["rgb"].shape[0])
            if rgb_len != expected_len:
                raise ValueError(
                    f"Frame count mismatch for {grp_key}/rgb in {official_hdf5}: "
                    f"official={rgb_len} != replayed={expected_len}"
                )
            cam_copy: dict[str, Any] = {}
            for ds_name, ds_obj in src_grp.items():
                if not isinstance(ds_obj, h5py.Dataset):
                    continue
                arr = ds_obj[()]
                if arr.ndim >= 1 and int(arr.shape[0]) != expected_len:
                    raise ValueError(
                        f"Frame count mismatch for {grp_key}/{ds_name} in {official_hdf5}: "
                        f"official={arr.shape[0]} != replayed={expected_len}"
                    )
                if ds_name == "rgb" and arr.dtype.kind == "O":
                    raw_list = [bytes(x) for x in arr]
                    max_len = max((len(b) for b in raw_list), default=1)
                    arr = np.array(raw_list, dtype=f"S{max_len}")
                cam_copy[ds_name] = arr
            obs_dict[cam] = cam_copy


def _install_offline_replay_planner_bypass(task_env: Any) -> None:
    """Avoid constructing GPU ``CuroboPlanner`` in ``Base_Task.load_robot`` when ``need_plan=False``.

    Upstream ``RoboTwin2.0-Plus/envs/_base_task.py:705`` unconditionally invokes
    ``self.robot.set_planner(self.scene)`` even when ``need_plan=False``. Wrapping
    ``task_env.load_robot`` on the replay instance keeps ``RoboTwin2.0-Plus/`` 100%
    untouched while substituting :class:`_ReplayGripperOnlyPlanner` for gripper ramps.
    """
    orig_load_robot = getattr(task_env, "load_robot", None)
    if not callable(orig_load_robot):
        return

    def _load_robot_no_curobo(**kwags: Any) -> Any:
        if kwags.get("need_plan", getattr(task_env, "need_plan", True)):
            return orig_load_robot(**kwags)
        try:
            import envs.robot.robot as _robot_mod  # noqa: PLC0415
        except ImportError:
            return orig_load_robot(**kwags)

        orig_set_planner = _robot_mod.Robot.set_planner

        def _lightweight_set_planner(robot_self: Any, scene: Any = None) -> None:
            robot_self.communication_flag = False
            robot_self.left_planner = _ReplayGripperOnlyPlanner()
            robot_self.right_planner = _ReplayGripperOnlyPlanner()

        _robot_mod.Robot.set_planner = _lightweight_set_planner
        try:
            return orig_load_robot(**kwags)
        finally:
            _robot_mod.Robot.set_planner = orig_set_planner

    task_env.load_robot = _load_robot_no_curobo


def _load_robotwin_task_env(robotwin_repo: Path, task_name: str, embodiment: str = DEFAULT_EMBODIMENT):
    """Instantiate a RoboTwin task env + base demo_clean args inside ``RoboTwin2.0-Plus``."""
    ensure_warp_torch_compat()
    repo = robotwin_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    prev_cwd = os.getcwd()
    os.chdir(repo)
    try:
        import importlib  # noqa: PLC0415

        envs_module = importlib.import_module(f"envs.{task_name}")
        env_cls = getattr(envs_module, task_name)
        task_env = env_cls()

        cfg_path = repo / "task_config" / "demo_clean.yml"
        args = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        args["task_name"] = task_name
        args["embodiment"] = [embodiment]
        args["embodiment_name"] = embodiment
        args["render_freq"] = 0
        args["need_plan"] = False
        args["save_data"] = False
        args["eval_video_log"] = False
        args["collect_data"] = False

        emb_map = yaml.safe_load((repo / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8"))
        robot_file = emb_map[embodiment]["file_path"]
        args["left_robot_file"] = robot_file
        args["right_robot_file"] = robot_file
        args["dual_arm_embodied"] = True
        emb_cfg = yaml.safe_load((repo / robot_file / "config.yml").read_text(encoding="utf-8"))
        args["left_embodiment_config"] = emb_cfg
        args["right_embodiment_config"] = emb_cfg
        return task_env, args, prev_cwd
    except BaseException:
        os.chdir(prev_cwd)
        raise


_SCENE_INFO_MODEL_RE = re.compile(r"^([^/]+)/base(\d+)$")
_MODEL_DATA_NUM_RE = re.compile(r"^model_data(\d+)\.json$")


def load_scene_info_model_ids(source_task_dir: Path, episode_idx: int) -> dict[str, int]:
    """Extract ground-truth ``{modelname: model_id}`` from ``source_task_dir/scene_info.json``.

    Official ``clean_50`` task directories store exact ground-truth object instances under
    ``episode_{ep}.info`` (e.g. ``{"{A}": "112_tea-box/base1", "{B}": "075_bread/base6"}``).
    """
    scene_info_path = Path(source_task_dir) / "scene_info.json"
    if not scene_info_path.is_file():
        return {}
    data = json.loads(scene_info_path.read_text(encoding="utf-8"))
    ep_entry = data.get(f"episode_{int(episode_idx)}")
    if not isinstance(ep_entry, Mapping):
        return {}
    info = ep_entry.get("info")
    if not isinstance(info, Mapping):
        return {}
    pinned: dict[str, int] = {}
    for val in info.values():
        if not isinstance(val, str):
            continue
        match = _SCENE_INFO_MODEL_RE.match(val.strip())
        if match:
            pinned[match.group(1)] = int(match.group(2))
    return pinned


@contextlib.contextmanager
def _pin_model_data_glob(pinned_model_ids: Mapping[str, int]):
    """Pin unsorted ``glob.glob('.../model_data*.json')`` during ``setup_demo()`` to exact ``clean_50`` model IDs.

    Works around upstream RoboTwin tasks (``place_a2b_left``, ``place_a2b_right``,
    ``place_object_scale``, ``place_object_stand``, ``put_object_cabinet``) calling unsorted
    ``glob.glob(os.path.join(asset_path, "model_data*.json"))`` where filesystem inode order
    causes ``np.random.choice(available_model_ids)`` to draw a different ``model_id``.
    Returning ``[pinned_path] * len(orig)`` (preserving non-numeric files if any) keeps
    ``len(available_model_ids)`` identical so NumPy MT19937 consumes the exact same RNG state
    while deterministically returning ``pinned_id``.
    """
    if not pinned_model_ids:
        yield
        return
    orig_glob = glob.glob

    def _wrapped_glob(pathname: Any, *args: Any, **kwargs: Any) -> list[Any]:
        res = orig_glob(pathname, *args, **kwargs)
        if not res:
            return res
        try:
            pat_str = os.fspath(pathname)
        except TypeError:
            return res
        if not isinstance(pat_str, str) or os.path.basename(pat_str) != "model_data*.json":
            return res
        modelname = os.path.basename(os.path.dirname(pat_str))
        if modelname not in pinned_model_ids:
            return res
        pinned_id = int(pinned_model_ids[modelname])
        target_name = f"model_data{pinned_id}.json"
        matched = [p for p in res if os.path.basename(str(p)) == target_name]
        if matched:
            pinned_path = matched[0]
        else:
            candidate = os.path.join(os.path.dirname(str(res[0])), target_name)
            if not os.path.isfile(candidate):
                return res
            pinned_path = candidate
        return [
            pinned_path if _MODEL_DATA_NUM_RE.match(os.path.basename(str(p))) else p
            for p in res
        ]

    glob.glob = _wrapped_glob
    try:
        yield
    finally:
        glob.glob = orig_glob


def verify_official_kinematics_parity(
    packed: Mapping[str, Any],
    official_hdf5: Path,
    *,
    task_name: str = "",
    episode_idx: int = -1,
    max_qpos_tol: float = 1e-4,
    max_endpose_tol: float = 1e-3,
) -> dict[str, float] | None:
    """Fast (<5 ms) kinematics parity guard comparing replayed episode against official ``clean_50`` HDF5.

    Asserts exact frame count (``len == official_len``), ``max|Δqpos| <= 1e-4``, and
    ``max|Δendpose| <= 1e-3`` on both ``left_endpose`` and ``right_endpose`` whenever
    ``official_hdf5`` exists, raising ``RuntimeError`` immediately before writing HDF5.
    """
    if not official_hdf5.is_file():
        return None
    q_rep = np.asarray(packed["joint_action"]["vector"], dtype=np.float64)
    len_rep = int(q_rep.shape[0])
    with h5py.File(official_hdf5, "r") as f_orig:
        q_orig = np.asarray(f_orig["joint_action/vector"][:], dtype=np.float64)
        len_orig = int(q_orig.shape[0])
        if len_rep != len_orig:
            raise RuntimeError(
                f"Official kinematics parity FAILED for {task_name} ep={episode_idx}: "
                f"frame count mismatch replayed={len_rep} != official={len_orig} ({official_hdf5})"
            )
        max_qpos_err = float(np.max(np.abs(q_rep - q_orig))) if len_rep > 0 else 0.0
        if max_qpos_err > float(max_qpos_tol):
            raise RuntimeError(
                f"Official kinematics parity FAILED for {task_name} ep={episode_idx}: "
                f"max|Δqpos|={max_qpos_err:.3e} > {max_qpos_tol:.1e} ({official_hdf5})"
            )
        endpose_rep = packed.get("endpose", {})
        max_left_ep_err = 0.0
        max_right_ep_err = 0.0
        if "endpose" in f_orig:
            for key in ("left_endpose", "right_endpose"):
                if key not in f_orig["endpose"]:
                    continue
                if not isinstance(endpose_rep, Mapping) or key not in endpose_rep:
                    raise RuntimeError(
                        f"Official kinematics parity FAILED for {task_name} ep={episode_idx}: "
                        f"missing endpose/{key} in replayed episode ({official_hdf5})"
                    )
                ep_rep = np.asarray(endpose_rep[key], dtype=np.float64)
                ep_orig = np.asarray(f_orig[f"endpose/{key}"][:], dtype=np.float64)
                if ep_rep.shape != ep_orig.shape:
                    raise RuntimeError(
                        f"Official kinematics parity FAILED for {task_name} ep={episode_idx}: "
                        f"{key} shape mismatch replayed={ep_rep.shape} != official={ep_orig.shape}"
                    )
                err = float(np.max(np.abs(ep_rep - ep_orig))) if ep_rep.size > 0 else 0.0
                if key == "left_endpose":
                    max_left_ep_err = err
                else:
                    max_right_ep_err = err
                if err > float(max_endpose_tol):
                    raise RuntimeError(
                        f"Official kinematics parity FAILED for {task_name} ep={episode_idx}: "
                        f"max|Δ{key}|={err:.4e} > {max_endpose_tol:.1e} ({official_hdf5})"
                    )
    return {
        "length": float(len_rep),
        "max_qpos_err": max_qpos_err,
        "max_left_endpose_err": max_left_ep_err,
        "max_right_endpose_err": max_right_ep_err,
    }


def replay_single_episode(
    *,
    robotwin_repo: Path,
    source_task_dir: Path,
    task_name: str,
    episode_idx: int,
    seed: int,
    output_hdf5: Path,
    perturbed_cameras: Sequence[tuple[str, RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]],
    embodiment: str = DEFAULT_EMBODIMENT,
    clear_cache: bool = False,
    hide_camera_mount: bool = True,
    reuse_official_wrists: bool = False,
) -> tuple[bool, int]:
    """Deterministically replay one ``clean_50`` episode with optional extra perturbed cameras.

    Pins unsorted upstream ``glob.glob('.../model_data*.json')`` draws during ``setup_demo()``
    using ``source_task_dir/scene_info.json`` so object ``model_id`` matches official ``clean_50``
    regardless of filesystem inode order, verifies exact kinematics parity (length, qpos,
    left/right endpose) against official ``episode{ep}.hdf5``, and always prunes unread
    ``front_camera``. When ``reuse_official_wrists=True``, also disables SAPIEN RT+OIDN
    rendering for ``left_camera`` and ``right_camera`` and copies bit-exact official wrist
    datasets verbatim from ``source_task_dir/data/episode{episode_idx}.hdf5``.
    """
    src_dir_abs = Path(source_task_dir).resolve()
    traj_pkl = src_dir_abs / "_traj_data" / f"episode{episode_idx}.pkl"
    with traj_pkl.open("rb") as fh:
        traj_data = pickle.load(fh)
    pinned_model_ids = load_scene_info_model_ids(src_dir_abs, episode_idx)

    task_env, args, prev_cwd = _load_robotwin_task_env(robotwin_repo, task_name, embodiment=embodiment)
    recorded_frames: list[dict[str, Any]] = []
    try:
        args["save_path"] = str(src_dir_abs)
        args["save_data"] = True
        args["need_plan"] = False
        _install_offline_replay_planner_bypass(task_env)
        # Match RoboTwin2.0-Plus/script/collect_data.py:205 verbatim (with need_plan=False for offline replay)
        # while pinning unsorted glob.glob("model_data*.json") to ground-truth scene_info.json model IDs.
        with _pin_model_data_glob(pinned_model_ids):
            task_env.setup_demo(now_ep_num=episode_idx, seed=int(seed), **args)
        # Always prune unused front_camera (+ wrists if reusing bit-exact official clean_50 wrists)
        # BEFORE mounting K perturbed head cameras so head_camera_pert_* stay intact.
        prune_replay_cameras(
            task_env,
            keep_static_names=("head_camera",),
            drop_wrists=bool(reuse_official_wrists),
        )
        if hide_camera_mount:
            hide_nominal_camera_mount_visuals(task_env)

        # Mount K perturbed head cameras AFTER setup_demo/load_actors (zero RNG pollution!),
        # honoring task-specific table_z_bias (e.g., place_dual_shoes has table_height_bias=-0.1).
        if perturbed_cameras:
            table_z_bias = float(getattr(task_env, "table_z_bias", 0.0))
            resolved_cams = [
                (
                    name,
                    apply_viewrange_camera_perturbation(pose, table_z_bias=table_z_bias)
                    if abs(table_z_bias) > 1e-12
                    else mat44,
                )
                for name, pose, _cls, mat44 in perturbed_cameras
            ]
            mount_perturbed_head_cameras_on_env(task_env, resolved_cams)

        args["left_joint_path"] = traj_data["left_joint_path"]
        args["right_joint_path"] = traj_data["right_joint_path"]
        task_env.set_path_lst(args)

        # Capture observations in memory instead of writing per-frame temp .pkl files.
        def _capture_frame() -> None:
            if not task_env.save_data:
                return
            recorded_frames.append(task_env.get_obs())
            task_env.FRAME_IDX += 1

        task_env._take_picture = _capture_frame
        task_env.play_once()
        success = bool(task_env.check_success())
        task_env.close_env(clear_cache=clear_cache)
    finally:
        os.chdir(prev_cwd)

    if not recorded_frames:
        raise RuntimeError(f"{task_name} ep={episode_idx}: replay captured 0 frames")

    # Pack list of per-frame dicts into RoboTwin HDF5 dict structure.
    packed = _stack_frame_dicts(recorded_frames)
    official_h5 = src_dir_abs / "data" / f"episode{episode_idx}.hdf5"
    if reuse_official_wrists:
        _inject_official_wrist_cameras(packed, official_h5, expected_len=len(recorded_frames))
    # Critical <5 ms kinematics parity guard against official clean_50 HDF5 (runs BEFORE writing HDF5!).
    verify_official_kinematics_parity(
        packed,
        official_h5,
        task_name=task_name,
        episode_idx=episode_idx,
    )
    write_paired_robotwin_hdf5(output_hdf5, packed)
    return success, len(recorded_frames)


def _stack_frame_dicts(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack list of per-step nested obs/action dicts into column-major dict for HDF5."""
    first = frames[0]
    out: dict[str, Any] = {}
    for key, val in first.items():
        if isinstance(val, Mapping):
            out[key] = _stack_frame_dicts([f[key] for f in frames])
        elif key == "rgb":
            out[key] = [f[key] for f in frames]
        else:
            out[key] = np.stack([np.asarray(f[key]) for f in frames], axis=0)
    return out


def _resolve_rerender_hide_camera_mount(args: argparse.Namespace, cam_range: RoboTwinViewRangeConfig) -> bool:
    raw = getattr(args, "hide_camera_mount", None)
    return cam_range.hide_camera_mount if raw is None else bool(raw)


def count_unfinished_shard_items(
    shard_items: Sequence[Mapping[str, Any]],
    output_dir: Path,
    sub_name: str,
) -> int:
    """Count shard items still lacking both ``data/episode{ep}.hdf5`` and ``meta/episode{ep}.done.json``."""
    unfinished = 0
    for item in shard_items:
        task_name = str(item["task_name"])
        ep_idx = int(item["episode_idx"])
        out_task_dir = output_dir / task_name / sub_name
        out_h5 = out_task_dir / "data" / f"episode{ep_idx}.hdf5"
        done_marker = out_task_dir / "meta" / f"episode{ep_idx}.done.json"
        if not (out_h5.is_file() and done_marker.is_file()):
            unfinished += 1
    return unfinished


def scan_worker_log_for_oidn_error(
    log_file: Path,
    offset: int,
    *,
    sentinel: str = OIDN_ERROR_SENTINEL,
) -> tuple[int, str | None]:
    """Scan newly appended bytes of a worker log for ``OIDN Error:`` (overlap-safe across flushes).

    Returns ``(new_offset, matched_line_or_None)``. Reading with ``len(sentinel) - 1`` overlap
    before ``offset`` ensures a sentinel split across two stdout flushes is never missed.
    """
    if not log_file.is_file():
        return offset, None
    file_size = log_file.stat().st_size
    if file_size < offset:
        offset = 0
    if file_size == offset:
        return offset, None
    overlap = max(0, len(sentinel.encode("utf-8")) - 1)
    read_start = max(0, offset - overlap)
    with log_file.open("rb") as fh:
        fh.seek(read_start)
        raw = fh.read(file_size - read_start)
    text = raw.decode("utf-8", errors="replace")
    idx = text.find(sentinel)
    if idx != -1:
        line_start = text.rfind("\n", 0, idx) + 1
        line_end = text.find("\n", idx)
        matched = text[line_start : (line_end if line_end != -1 else len(text))].strip()
        return file_size, matched or sentinel
    return file_size, None


def _run_worker_shard(args: argparse.Namespace) -> int:
    """Execute one isolated OS worker shard with PR #549 faulthandler, heartbeat & VRAM recycle."""
    for k, v in SINGLE_THREAD_BLAS_ENV.items():
        os.environ[k] = v
    faulthandler.enable(all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    cam_range = RoboTwinViewRangeConfig.from_yaml(args.camera_range_config)
    eff_hide = _resolve_rerender_hide_camera_mount(args, cam_range)
    eff_reuse_wrists = bool(getattr(args, "reuse_official_wrists", True))
    max_eps_per_worker = int(getattr(args, "max_episodes_per_worker", DEFAULT_MAX_EPISODES_PER_WORKER))
    if max_eps_per_worker < 0:
        raise ValueError(f"--max-episodes-per-worker must be >= 0, got {max_eps_per_worker}")
    shard_items = json.loads(Path(args.worker_shard_file).read_text(encoding="utf-8"))
    heartbeat_path = Path(args.worker_heartbeat_file)
    sub_name = f"{args.embodiment}_{args.variant}"

    newly_rendered = 0
    for item in shard_items:
        task_name = str(item["task_name"])
        ep_idx = int(item["episode_idx"])
        ep_global = int(item["episode_global_idx"])
        out_task_dir = args.output_dir / task_name / sub_name
        out_h5 = out_task_dir / "data" / f"episode{ep_idx}.hdf5"
        done_marker = out_task_dir / "meta" / f"episode{ep_idx}.done.json"
        if args.resume and out_h5.is_file() and done_marker.is_file():
            heartbeat_path.write_text(f"{time.time():.3f} {task_name}:{ep_idx} skipped\n", encoding="utf-8")
            continue

        src_dir = ensure_clean50_task_extracted(
            args.clean50_root,
            task_name,
            embodiment=args.embodiment,
            variant=args.variant,
            extract_root=args.extract_cache_dir,
        )
        seeds = [int(s) for s in (src_dir / "seed.txt").read_text(encoding="utf-8").split()]
        seed = seeds[ep_idx]

        cam_rng = make_isolated_cam_rng(args.seed, task_name, ep_idx, view_slot=0)
        sampled = cam_range.sample_balanced_episode_cameras(
            cam_rng, k=args.k_views, episode_global_idx=ep_global
        )
        pert_cams = [
            (f"head_camera_pert_{k}", pose, cls, mat44)
            for k, (pose, cls, mat44) in enumerate(sampled)
        ]

        try:
            success, n_frames = replay_single_episode(
                robotwin_repo=args.robotwin_repo,
                source_task_dir=src_dir,
                task_name=task_name,
                episode_idx=ep_idx,
                seed=seed,
                output_hdf5=out_h5,
                perturbed_cameras=pert_cams,
                embodiment=args.embodiment,
                clear_cache=True,
                hide_camera_mount=eff_hide,
                reuse_official_wrists=eff_reuse_wrists,
            )
        finally:
            gc.collect()
        if not success:
            raise RuntimeError(f"Replay check_success() failed for {task_name} ep={ep_idx} (seed={seed})")

        # Copy instructions JSON verbatim so the dataloader RoboTwinDataset finds it directly.
        src_instr = src_dir / "instructions" / f"episode{ep_idx}.json"
        if src_instr.is_file():
            dst_instr = out_task_dir / "instructions" / f"episode{ep_idx}.json"
            dst_instr.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_instr, dst_instr)

        _atomic_write_json(
            done_marker,
            {
                "task_name": task_name,
                "episode_idx": ep_idx,
                "episode_global_idx": ep_global,
                "seed": seed,
                "length": n_frames,
                "check_success": success,
                "hide_camera_mount": eff_hide,
                "reuse_official_wrists": eff_reuse_wrists,
                "front_camera_pruned": True,
                "range_name": cam_range.name,
                "perturbed_cameras": [
                    {
                        "camera_name": name,
                        "pose": pose.to_dict(),
                        "classification": cls.to_dict(),
                    }
                    for name, pose, cls, _mat44 in pert_cams
                ],
            },
        )
        newly_rendered += 1
        if max_eps_per_worker > 0 and newly_rendered >= max_eps_per_worker:
            heartbeat_path.write_text(
                f"{time.time():.3f} {task_name}:{ep_idx} recycle ({newly_rendered}/{max_eps_per_worker})\n",
                encoding="utf-8",
            )
            print(
                f"[worker] Clean VRAM recycle after {newly_rendered}/{max_eps_per_worker} newly rendered episodes "
                f"(last={task_name}:{ep_idx}); exiting rc=0 for fresh respawn.",
                flush=True,
            )
            return 0
        heartbeat_path.write_text(f"{time.time():.3f} {task_name}:{ep_idx} ok\n", encoding="utf-8")

    return 0


def run_pixel_gate(args: argparse.Namespace) -> int:
    """Run mandatory 20-episode pixel gate (10 tasks x 2 episodes) covering all 5 ViewRange assertions."""
    t_start = time.monotonic()
    cam_range = RoboTwinViewRangeConfig.from_yaml(args.camera_range_config)
    eff_hide = _resolve_rerender_hide_camera_mount(args, cam_range)
    eff_reuse_wrists = bool(getattr(args, "reuse_official_wrists", True))
    pg_cfg = cam_range.config.get("pixel_gate", {})
    all_tasks = discover_clean50_tasks(args.clean50_root, embodiment=args.embodiment, variant=args.variant)
    default_tasks = [t for t in pg_cfg.get("default_tasks", []) if t in all_tasks]
    num_tasks = int(args.pixel_gate_tasks or pg_cfg.get("num_tasks", 10))
    eps_per_task = int(args.pixel_gate_eps or pg_cfg.get("episodes_per_task", 2))
    selected_tasks = (default_tasks + [t for t in all_tasks if t not in default_tasks])[:num_tasks]

    gate_dir = args.output_dir / "_pixel_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    results: list[EpisodePixelGateMetrics] = []
    total_sampled_poses = 0
    range_leakage_count = 0
    negative_elevation_count = 0
    pert_hdf5_sizes_bytes: list[int] = []

    ep_global = 0
    for task_name in selected_tasks:
        src_dir = ensure_clean50_task_extracted(
            args.clean50_root,
            task_name,
            embodiment=args.embodiment,
            variant=args.variant,
            extract_root=args.extract_cache_dir,
        )
        seeds = [int(s) for s in (src_dir / "seed.txt").read_text(encoding="utf-8").split()]
        for ep_idx in range(min(eps_per_task, len(seeds))):
            orig_h5 = src_dir / "data" / f"episode{ep_idx}.hdf5"
            official_h5 = gate_dir / task_name / f"episode{ep_idx}_official_nom.hdf5"
            base_h5 = gate_dir / task_name / f"episode{ep_idx}_nom_only.hdf5"
            pert_h5 = gate_dir / task_name / f"episode{ep_idx}_paired.hdf5"

            # 1) Unmodified official baseline pass (hide_camera_mount=False, live wrists, no extra cameras):
            #    verifies exact official nominal head & wrist RGB parity vs clean_50 orig HDF5.
            ok_official, _ = replay_single_episode(
                robotwin_repo=args.robotwin_repo,
                source_task_dir=src_dir,
                task_name=task_name,
                episode_idx=ep_idx,
                seed=seeds[ep_idx],
                output_hdf5=official_h5,
                perturbed_cameras=[],
                embodiment=args.embodiment,
                hide_camera_mount=False,
                reuse_official_wrists=False,
            )

            # 2) Active-mode nominal baseline (live wrists, no extra cameras):
            #    provides exact 0-diff head/wrist side-effect reference AND live pole-hidden wrist
            #    shadow MAE & official SSIM audit (#266) without needing a 4th pass!
            if eff_hide:
                ok_base, _ = replay_single_episode(
                    robotwin_repo=args.robotwin_repo,
                    source_task_dir=src_dir,
                    task_name=task_name,
                    episode_idx=ep_idx,
                    seed=seeds[ep_idx],
                    output_hdf5=base_h5,
                    perturbed_cameras=[],
                    embodiment=args.embodiment,
                    hide_camera_mount=True,
                    reuse_official_wrists=False,
                )
            else:
                ok_base = ok_official
                base_h5 = official_h5

            # 3) Paired replay WITH K locked Option A perturbed head cameras + active wrist mode.
            cam_rng = make_isolated_cam_rng(args.seed, task_name, ep_idx, view_slot=0)
            sampled = cam_range.sample_balanced_episode_cameras(
                cam_rng, k=args.k_views, episode_global_idx=ep_global
            )
            ep_leak_free = True
            for pose, cls, _mat44 in sampled:
                total_sampled_poses += 1
                if cls.category == "elevation" and float(pose.el_deg) < 0.0:
                    negative_elevation_count += 1
                    ep_leak_free = False
                if not cls.is_train_allowed or cls.is_held_out or cls.is_new_camera or cls.is_normal:
                    range_leakage_count += 1
                    ep_leak_free = False

            pert_cams = [
                (f"head_camera_pert_{k}", pose, cls, mat44)
                for k, (pose, cls, mat44) in enumerate(sampled)
            ]
            ok_pert, _ = replay_single_episode(
                robotwin_repo=args.robotwin_repo,
                source_task_dir=src_dir,
                task_name=task_name,
                episode_idx=ep_idx,
                seed=seeds[ep_idx],
                output_hdf5=pert_h5,
                perturbed_cameras=pert_cams,
                embodiment=args.embodiment,
                clear_cache=True,
                hide_camera_mount=eff_hide,
                reuse_official_wrists=eff_reuse_wrists,
            )
            if pert_h5.is_file():
                pert_hdf5_sizes_bytes.append(pert_h5.stat().st_size)

            metrics = evaluate_episode_pixel_parity(
                task_name=task_name,
                episode_idx=ep_idx,
                orig_hdf5=orig_h5,
                replay_hdf5=pert_h5,
                check_success=(ok_official and ok_base and ok_pert),
                baseline_no_pert_hdf5=base_h5,
                official_baseline_hdf5=official_h5 if (eff_hide or eff_reuse_wrists) else None,
                hide_camera_mount=eff_hide,
                reuse_official_wrists=eff_reuse_wrists,
                sampled_poses_leakage_free=ep_leak_free,
                expected_perturbed_cameras=[name for name, *_ in pert_cams],
                max_qpos_err_tol=float(pg_cfg.get("max_qpos_err", 1e-5)),
                max_endpose_err_tol=float(pg_cfg.get("max_endpose_err", 1e-5)),
                max_rgb_mae_255=float(pg_cfg.get("max_rgb_mae_255", 1.5)),
                max_wrist_rgb_mae_255=float(pg_cfg.get("max_wrist_rgb_mae_255", 1.5)),
                min_ssim=float(pg_cfg.get("min_ssim", 0.980)),
                chromatic_rb_threshold=float(pg_cfg.get("chromatic_rb_threshold", 20.0)),
                min_chromatic_bgr_swap_mae_255=float(pg_cfg.get("min_chromatic_bgr_swap_mae_255", 10.0)),
                min_bgr_swap_ratio=float(pg_cfg.get("min_bgr_swap_ratio", 2.5)),
                max_side_effect_tol=float(pg_cfg.get("max_side_effect_diff", 0.0)),
            )
            results.append(metrics)
            status = "PASS" if metrics.passed else "FAIL"
            pole_str = (
                f", pole_head={metrics.nominal_pole_hidden_mae_255:.3f}"
                if metrics.nominal_pole_hidden_mae_255 is not None
                else ""
            )
            wrist_pole_str = (
                f", pole_lw/rw={metrics.left_wrist_pole_hidden_mae_255:.3f}/{metrics.right_wrist_pole_hidden_mae_255:.3f}"
                if (
                    metrics.left_wrist_pole_hidden_mae_255 is not None
                    and metrics.right_wrist_pole_hidden_mae_255 is not None
                )
                else ""
            )
            wrist_ssim_str = (
                f", w_ssim={metrics.left_wrist_official_ssim:.4f}/{metrics.right_wrist_official_ssim:.4f}"
                if (
                    metrics.left_wrist_official_ssim is not None
                    and metrics.right_wrist_official_ssim is not None
                )
                else ""
            )
            chrom_str = (
                f"{metrics.head_chromatic_bgr_swap_mae_255:.1f}"
                if metrics.head_chromatic_bgr_swap_mae_255 is not None
                else "n/a"
            )
            print(
                f"[{status}] {task_name} ep={ep_idx}: "
                f"qpos={metrics.max_qpos_err:.2e}, endpose={metrics.max_endpose_err:.2e}, "
                f"head={metrics.head_mae_255:.3f}/255, ssim={metrics.head_ssim:.4f}, "
                f"chrom_bgr={chrom_str}/255 (ratio={metrics.head_bgr_swap_ratio:.1f}x), "
                f"side_eff={metrics.max_side_effect_diff:.1f}"
                f"{pole_str}{wrist_pole_str}{wrist_ssim_str}",
                flush=True,
            )
            ep_global += 1

    elapsed_s = max(time.monotonic() - t_start, 1e-6)
    pole_maes = [r.nominal_pole_hidden_mae_255 for r in results if r.nominal_pole_hidden_mae_255 is not None]
    lw_pole_maes = [r.left_wrist_pole_hidden_mae_255 for r in results if r.left_wrist_pole_hidden_mae_255 is not None]
    rw_pole_maes = [r.right_wrist_pole_hidden_mae_255 for r in results if r.right_wrist_pole_hidden_mae_255 is not None]
    lw_off_maes = [r.left_wrist_official_mae_255 for r in results if r.left_wrist_official_mae_255 is not None]
    rw_off_maes = [r.right_wrist_official_mae_255 for r in results if r.right_wrist_official_mae_255 is not None]
    lw_off_ssims = [r.left_wrist_official_ssim for r in results if r.left_wrist_official_ssim is not None]
    rw_off_ssims = [r.right_wrist_official_ssim for r in results if r.right_wrist_official_ssim is not None]
    chrom_bgrs = [r.head_chromatic_bgr_swap_mae_255 for r in results if r.head_chromatic_bgr_swap_mae_255 is not None]
    chrom_maes = [r.head_chromatic_mae_255 for r in results if r.head_chromatic_mae_255 is not None]

    avg_mb = (float(np.mean(pert_hdf5_sizes_bytes)) / (1024.0 * 1024.0)) if pert_hdf5_sizes_bytes else 0.0
    all_passed = bool(results) and all(r.passed for r in results) and range_leakage_count == 0 and negative_elevation_count == 0
    max_lw_pole = round(max(lw_pole_maes), 4) if lw_pole_maes else None
    max_rw_pole = round(max(rw_pole_maes), 4) if rw_pole_maes else None
    max_lw_off = round(max(lw_off_maes), 4) if lw_off_maes else None
    max_rw_off = round(max(rw_off_maes), 4) if rw_off_maes else None
    min_lw_ssim = round(min(lw_off_ssims), 5) if lw_off_ssims else None
    min_rw_ssim = round(min(rw_off_ssims), 5) if rw_off_ssims else None
    wrist_mae_lim = float(pg_cfg.get("max_wrist_rgb_mae_255", 1.5))
    min_ssim_lim = float(pg_cfg.get("min_ssim", 0.980))
    recommend_reuse_wrists = bool(
        all_passed
        and (max_lw_pole is None or max_lw_pole <= wrist_mae_lim)
        and (max_rw_pole is None or max_rw_pole <= wrist_mae_lim)
        and (min_lw_ssim is not None and min_lw_ssim >= min_ssim_lim)
        and (min_rw_ssim is not None and min_rw_ssim >= min_ssim_lim)
    )

    report = {
        "all_passed": all_passed,
        "range_name": cam_range.name,
        "hide_camera_mount": eff_hide,
        "reuse_official_wrists": eff_reuse_wrists,
        "front_camera_pruned": True,
        "num_episodes": len(results),
        "num_passed": sum(1 for r in results if r.passed),
        "summary": {
            "max_qpos_err": max((r.max_qpos_err for r in results), default=0.0),
            "max_endpose_err": max((r.max_endpose_err for r in results), default=0.0),
            "max_official_head_mae_255": max((r.head_mae_255 for r in results), default=0.0),
            "min_official_head_ssim": min((r.head_ssim for r in results), default=0.0),
            "max_official_left_wrist_mae_255": max((r.left_wrist_mae_255 for r in results), default=0.0),
            "max_official_right_wrist_mae_255": max((r.right_wrist_mae_255 for r in results), default=0.0),
            "min_bgr_swap_mae_255": min((r.head_bgr_swap_mae_255 for r in results), default=0.0),
            "min_bgr_swap_ratio": min((r.head_bgr_swap_ratio for r in results), default=0.0),
            "min_chromatic_bgr_swap_mae_255": round(min(chrom_bgrs), 4) if chrom_bgrs else None,
            "max_chromatic_head_mae_255": round(max(chrom_maes), 4) if chrom_maes else None,
            "max_side_effect_diff": max((r.max_side_effect_diff for r in results), default=0.0),
            "mean_nominal_pole_hidden_mae_255": round(float(np.mean(pole_maes)), 4) if pole_maes else None,
            "left_wrist_pole_hidden_mae_255": max_lw_pole,
            "right_wrist_pole_hidden_mae_255": max_rw_pole,
            "mean_left_wrist_pole_hidden_mae_255": round(float(np.mean(lw_pole_maes)), 4) if lw_pole_maes else None,
            "mean_right_wrist_pole_hidden_mae_255": round(float(np.mean(rw_pole_maes)), 4) if rw_pole_maes else None,
            "left_wrist_official_mae_255": max_lw_off,
            "right_wrist_official_mae_255": max_rw_off,
            "mean_left_wrist_official_mae_255": round(float(np.mean(lw_off_maes)), 4) if lw_off_maes else None,
            "mean_right_wrist_official_mae_255": round(float(np.mean(rw_off_maes)), 4) if rw_off_maes else None,
            "left_wrist_official_ssim": min_lw_ssim,
            "right_wrist_official_ssim": min_rw_ssim,
            "mean_left_wrist_official_ssim": round(float(np.mean(lw_off_ssims)), 5) if lw_off_ssims else None,
            "mean_right_wrist_official_ssim": round(float(np.mean(rw_off_ssims)), 5) if rw_off_ssims else None,
            "recommend_reuse_official_wrists": recommend_reuse_wrists,
            "all_check_success": all(r.check_success for r in results),
            "all_lengths_match": all(r.length_orig == r.length_replay for r in results),
            "all_front_camera_pruned": all(r.front_camera_pruned for r in results),
            "total_sampled_train_poses": total_sampled_poses,
            "range_leakage_count": range_leakage_count,
            "negative_elevation_count": negative_elevation_count,
            "elapsed_s": round(elapsed_s, 2),
            "avg_paired_hdf5_mb": round(avg_mb, 3),
            "projected_2500ep_gb": round(avg_mb * 2500.0 / 1024.0, 2),
        },
        "episodes": [r.to_dict() for r in results],
    }
    report_path = args.output_dir / "pixel_gate_20ep_report.json"
    _atomic_write_json(report_path, report)
    print(
        f"[PIXEL GATE] {'PASS' if all_passed else 'FAIL'} ({report['num_passed']}/{report['num_episodes']}) "
        f"| recommend_reuse_official_wrists={recommend_reuse_wrists} -> {report_path}"
    )
    return 0 if all_passed else 1


def assign_worker_gpus(num_workers: int, gpu_ids: Sequence[int]) -> list[int]:
    gpus = list(gpu_ids) if gpu_ids else [0]
    return [gpus[i % len(gpus)] for i in range(max(1, int(num_workers)))]


def build_disjoint_worker_shards(
    jobs: Sequence[Mapping[str, Any]],
    num_workers: int,
) -> list[list[dict[str, Any]]]:
    """Partition replay jobs into 100% disjoint, cache-warm worker shards (0 cross-worker races).

    - When ``num_tasks >= num_workers``: assigns whole tasks greedily to the lightest worker
      (LPT balance), keeping each task's SAPIEN assets/zip strictly isolated to one worker.
    - When ``num_tasks < num_workers``: splits episodes into balanced contiguous chunks across
      all ``num_workers`` so every GPU/core stays saturated while ``(task_name, episode_idx)``
      keys remain 100% disjoint.
    """
    n_w = max(1, int(num_workers))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_w)]
    if not jobs:
        return shards

    by_task: dict[str, list[dict[str, Any]]] = {}
    for j in jobs:
        by_task.setdefault(str(j["task_name"]), []).append(dict(j))

    if len(by_task) >= n_w:
        # Whole-task greedy LPT assignment keeps each task strictly on 1 worker.
        ordered_tasks = sorted(by_task.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        for _task_name, t_jobs in ordered_tasks:
            target = min(range(n_w), key=lambda idx: (len(shards[idx]), idx))
            shards[target].extend(t_jobs)
    else:
        # Contiguous balanced slices across all workers (maximizes utilization on small subsets).
        ordered_all = [dict(j) for t in sorted(by_task.keys()) for j in by_task[t]]
        base, rem = divmod(len(ordered_all), n_w)
        cursor = 0
        for w_idx in range(n_w):
            take = base + (1 if w_idx < rem else 0)
            shards[w_idx] = ordered_all[cursor : cursor + take]
            cursor += take

    seen_keys: set[tuple[str, int]] = set()
    total_assigned = 0
    for sh in shards:
        for item in sh:
            key = (str(item["task_name"]), int(item["episode_idx"]))
            if key in seen_keys:
                raise AssertionError(f"Duplicate job in worker shards: {key}")
            seen_keys.add(key)
            total_assigned += 1
    if total_assigned != len(jobs):
        raise AssertionError(f"Shard assignment lost jobs: {total_assigned} != {len(jobs)}")
    return shards


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic RoboTwin 2.0 clean_50 multi-camera SAPIEN re-renderer + 20-ep pixel gate."
    )
    parser.add_argument("--robotwin-repo", type=Path, default=DEFAULT_ROBOTWIN_REPO)
    parser.add_argument("--clean50-root", type=Path, default=DEFAULT_CLEAN50_ROOT)
    parser.add_argument("--extract-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--camera-range-config", type=Path, default=DEFAULT_CAMERA_CONFIG_PATH)
    parser.add_argument("--embodiment", type=str, default=DEFAULT_EMBODIMENT)
    parser.add_argument("--variant", type=str, default=DEFAULT_VARIANT)
    parser.add_argument("--k-views", type=int, default=2, help="Perturbed ViewRange head cameras per episode.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5")
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--tasks", type=str, default=None, help="Optional comma-separated subset of tasks.")
    parser.add_argument("--max-episodes-per-task", type=int, default=50)
    parser.add_argument(
        "--max-episodes-per-worker",
        type=int,
        default=DEFAULT_MAX_EPISODES_PER_WORKER,
        help=(
            "Recycle each OS worker process after N newly rendered episodes to reclaim "
            "SAPIEN/Vulkan/OIDN VRAM (default: 15; 0 = unlimited)."
        ),
    )
    parser.add_argument("--watchdog-timeout-s", type=float, default=600.0, help="PR #549 silent hang timeout (s).")
    parser.add_argument("--pixel-gate", action="store_true", help="Run mandatory 20-ep (10 tasks x 2 eps) pixel gate.")
    parser.add_argument("--pixel-gate-tasks", type=int, default=10)
    parser.add_argument("--pixel-gate-eps", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--hide-camera-mount",
        dest="hide_camera_mount",
        action="store_true",
        default=None,
        help="Hide visual-only static nominal camera mount links (default: True via ViewRange cam_range config).",
    )
    parser.add_argument(
        "--no-hide-camera-mount",
        dest="hide_camera_mount",
        action="store_false",
        help="Disable camera-mount visual hiding (keep upstream static pole visible).",
    )
    parser.add_argument(
        "--reuse-official-wrists",
        dest="reuse_official_wrists",
        action="store_true",
        default=True,
        help=(
            "Skip SAPIEN RT+OIDN rendering for left/right wrist cameras and copy bit-exact "
            "official wrist datasets from source clean_50 HDF5 (default: True; cuts RT cams 6->3)."
        ),
    )
    parser.add_argument(
        "--no-reuse-official-wrists",
        dest="reuse_official_wrists",
        action="store_false",
        help="Render left/right wrist cameras live in SAPIEN (still prunes unused front_camera).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan shards & verify tasks/config without GPU/SAPIEN.")
    parser.add_argument("--worker-shard-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-heartbeat-file", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.worker_shard_file is not None:
        return _run_worker_shard(args)

    max_eps_per_worker = int(args.max_episodes_per_worker)
    if max_eps_per_worker < 0:
        raise ValueError(f"--max-episodes-per-worker must be >= 0, got {max_eps_per_worker}")

    cam_range = RoboTwinViewRangeConfig.from_yaml(args.camera_range_config)
    eff_hide = _resolve_rerender_hide_camera_mount(args, cam_range)
    eff_reuse_wrists = bool(args.reuse_official_wrists)
    all_tasks = discover_clean50_tasks(args.clean50_root, embodiment=args.embodiment, variant=args.variant)
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        missing = [t for t in wanted if t not in all_tasks]
        if missing:
            raise FileNotFoundError(f"Requested tasks not found in {args.clean50_root}: {missing}")
        selected_tasks = wanted
    else:
        selected_tasks = all_tasks

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] or [0]
    n_workers = int(args.num_workers) if args.num_workers is not None else len(gpu_ids) * int(args.workers_per_gpu)
    worker_gpus = assign_worker_gpus(n_workers, gpu_ids)

    jobs: list[dict[str, Any]] = []
    ep_global = 0
    for task_name in selected_tasks:
        for ep_idx in range(int(args.max_episodes_per_task)):
            jobs.append({"task_name": task_name, "episode_idx": ep_idx, "episode_global_idx": ep_global})
            ep_global += 1

    shards = build_disjoint_worker_shards(jobs, n_workers)

    if args.dry_run:
        plan = {
            "mode": "pixel_gate" if args.pixel_gate else "full_replay",
            "cam_range": cam_range.name,
            "num_tasks": len(selected_tasks),
            "total_jobs": len(jobs),
            "k_views": int(args.k_views),
            "gpus": gpu_ids,
            "workers_per_gpu": int(args.workers_per_gpu),
            "num_workers": n_workers,
            "worker_gpu_map": worker_gpus,
            "shard_sizes": [len(s) for s in shards],
            "max_episodes_per_worker": max_eps_per_worker,
            "watchdog_timeout_s": float(args.watchdog_timeout_s),
            "hide_camera_mount": eff_hide,
            "reuse_official_wrists": eff_reuse_wrists,
            "front_camera_pruned": True,
            "rendered_cameras_per_frame": (1 + int(args.k_views)) if eff_reuse_wrists else (3 + int(args.k_views)),
            "positive_elevation_only": cam_range.positive_elevation_only,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.pixel_gate:
        return run_pixel_gate(args)

    # Full multi-process replay with disjoint task-grouped shards, VRAM worker recycling,
    # OIDN Error data-quality guard, and PR #549 silent-hang watchdog.
    t_render_start = time.monotonic()
    staging_dir = args.output_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    sub_name = f"{args.embodiment}_{args.variant}"

    procs: dict[int, tuple[subprocess.Popen[Any], Path, Path, Path, int, int]] = {}
    log_offsets: dict[int, int] = {}

    def _spawn(w_idx: int, *, restarts: int = 0) -> None:
        shard_file = staging_dir / f"shard_{w_idx:03d}.json"
        hb_file = staging_dir / f"worker_{w_idx:03d}.heartbeat"
        log_file = staging_dir / f"worker_{w_idx:03d}.log"
        _atomic_write_json(shard_file, shards[w_idx])
        hb_file.write_text(f"{time.time():.3f} started\n", encoding="utf-8")
        prev_remaining = count_unfinished_shard_items(shards[w_idx], args.output_dir, sub_name)

        gpu_id = worker_gpus[w_idx]
        env = os.environ.copy()
        env.update(SINGLE_THREAD_BLAS_ENV)
        env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        env.pop("CUDA_MPS_LOG_DIRECTORY", None)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable,
            "-m",
            "robotwin_viewrange._backend.rerender",
            "--robotwin-repo",
            str(args.robotwin_repo),
            "--clean50-root",
            str(args.clean50_root),
            "--output-dir",
            str(args.output_dir),
            "--camera-range-config",
            str(args.camera_range_config),
            "--embodiment",
            args.embodiment,
            "--variant",
            args.variant,
            "--k-views",
            str(args.k_views),
            "--seed",
            str(args.seed),
            "--max-episodes-per-worker",
            str(max_eps_per_worker),
            "--resume",
            "--worker-shard-file",
            str(shard_file),
            "--worker-heartbeat-file",
            str(hb_file),
        ]
        if args.extract_cache_dir is not None:
            cmd.extend(["--extract-cache-dir", str(args.extract_cache_dir)])
        cmd.append("--hide-camera-mount" if eff_hide else "--no-hide-camera-mount")
        cmd.append("--reuse-official-wrists" if eff_reuse_wrists else "--no-reuse-official-wrists")
        log_fh = log_file.open("a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True
        )
        log_fh.close()
        procs[w_idx] = (proc, hb_file, log_file, shard_file, restarts, prev_remaining)

    try:
        for w_idx in range(n_workers):
            if not shards[w_idx]:
                continue
            if args.resume and count_unfinished_shard_items(shards[w_idx], args.output_dir, sub_name) == 0:
                continue
            log_file = staging_dir / f"worker_{w_idx:03d}.log"
            # Track byte offset before first spawn so we scan ONLY newly appended bytes from this run.
            log_offsets[w_idx] = log_file.stat().st_size if log_file.is_file() else 0
            _spawn(w_idx, restarts=0)

        while procs:
            finished: list[int] = []
            for w_idx, (proc, hb_file, log_file, _sf, restarts, prev_remaining) in list(procs.items()):
                rc = proc.poll()

                # CRITICAL DATA-QUALITY GUARD: scan newly appended bytes on EVERY poll cycle & on exit!
                new_off, oidn_hit = scan_worker_log_for_oidn_error(log_file, log_offsets.get(w_idx, 0))
                log_offsets[w_idx] = new_off
                if oidn_hit is not None:
                    last_hb = hb_file.read_text(encoding="utf-8", errors="replace").strip() if hb_file.is_file() else "unknown"
                    raise RuntimeError(
                        f"CRITICAL DATA-QUALITY GUARD: detected '{OIDN_ERROR_SENTINEL}' in worker {w_idx} "
                        f"(log={log_file}, last_episode={last_hb!r}): {oidn_hit}"
                    )

                if rc is not None:
                    if rc != 0:
                        tail = log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
                        raise RuntimeError(f"RoboTwin worker {w_idx} failed (rc={rc}):\n{tail}")
                    remaining_now = count_unfinished_shard_items(shards[w_idx], args.output_dir, sub_name)
                    if remaining_now > 0:
                        if remaining_now >= prev_remaining:
                            raise RuntimeError(
                                f"RoboTwin worker {w_idx} exited rc=0 without completing any episode "
                                f"({remaining_now} remaining; log: {log_file})"
                            )
                        print(
                            f"[orchestrator] Worker {w_idx} clean VRAM recycle "
                            f"({prev_remaining - remaining_now} eps done, {remaining_now} remaining); "
                            f"respawning fresh OS process with --resume.",
                            flush=True,
                        )
                        _spawn(w_idx, restarts=0)
                    else:
                        finished.append(w_idx)
                    continue

                # PR #549 silent hang check
                age_s = time.time() - hb_file.stat().st_mtime
                if age_s > float(args.watchdog_timeout_s):
                    try:
                        os.kill(proc.pid, signal.SIGUSR1)
                        time.sleep(2.0)
                    except OSError:
                        pass
                    _kill_process_group(proc)
                    if restarts >= 3:
                        raise TimeoutError(
                            f"RoboTwin worker {w_idx} hung > {args.watchdog_timeout_s}s after 3 restarts (log: {log_file})"
                        )
                    _spawn(w_idx, restarts=restarts + 1)
            for w_idx in finished:
                procs.pop(w_idx, None)
            if procs:
                time.sleep(_ORCHESTRATOR_POLL_INTERVAL_S)
    except BaseException:
        for proc, *_ in procs.values():
            _kill_process_group(proc)
        raise

    # Consolidate camera_manifest.jsonl & throughput stats across all completed episodes.
    elapsed_s = max(time.monotonic() - t_render_start, 1e-6)
    manifest_lines: list[str] = []
    hdf5_bytes: list[int] = []
    for job in jobs:
        task_sub = args.output_dir / job["task_name"] / sub_name
        dm = task_sub / "meta" / f"episode{job['episode_idx']}.done.json"
        h5p = task_sub / "data" / f"episode{job['episode_idx']}.hdf5"
        if dm.is_file():
            manifest_lines.append(dm.read_text(encoding="utf-8").strip())
        if h5p.is_file():
            hdf5_bytes.append(h5p.stat().st_size)
    meta_dir = args.output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "camera_manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    n_done = len(manifest_lines)
    eps_per_min = (n_done / elapsed_s) * 60.0 if n_done > 0 else 0.0
    avg_mb = (float(np.mean(hdf5_bytes)) / (1024.0 * 1024.0)) if hdf5_bytes else 0.0
    proj_2500_min = (2500.0 / eps_per_min) if eps_per_min > 0 else 0.0
    proj_2500_gb = avg_mb * 2500.0 / 1024.0
    _atomic_write_json(
        meta_dir / "render_throughput.json",
        {
            "range_name": cam_range.name,
            "hide_camera_mount": eff_hide,
            "reuse_official_wrists": eff_reuse_wrists,
            "front_camera_pruned": True,
            "max_episodes_per_worker": max_eps_per_worker,
            "gpus": gpu_ids,
            "workers_per_gpu": int(args.workers_per_gpu),
            "num_workers": n_workers,
            "completed_episodes": n_done,
            "requested_episodes": len(jobs),
            "elapsed_s": round(elapsed_s, 2),
            "eps_per_min": round(eps_per_min, 2),
            "avg_hdf5_mb": round(avg_mb, 3),
            "projected_2500ep_min": round(proj_2500_min, 1),
            "projected_2500ep_gb": round(proj_2500_gb, 2),
        },
    )
    print(
        f"[DONE] Consolidated {n_done}/{len(jobs)} RoboTwin paired episodes -> {args.output_dir} "
        f"| {eps_per_min:.2f} eps/min, {avg_mb:.2f} MB/ep "
        f"(proj 2,500 eps: {proj_2500_min:.1f} min, {proj_2500_gb:.1f} GB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
