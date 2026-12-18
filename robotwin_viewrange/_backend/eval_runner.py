#!/usr/bin/env python3
"""RoboTwin 2.0-Plus Two-Track Evaluator & Diag 1 Runner (Thin-Patch, Zero Upstream Edits).

Implements the complete Phase-2 RoboTwin 2.0-Plus closed-loop evaluation stack
without modifying any tracked files in ``RoboTwin2.0-Plus/`` or ``OpenWAM/``:

- **Track 1 (``official_camera_viewpoints`` — Official Benchmark Parity):**
  50 tasks × 50 episodes, ``st_seed=100000``, ``instruction_type="seen"``
  (matching the official RoboTwin 2.0-Plus ``demo_camera.yml`` configuration),
  strictly requiring its own dedicated ``demo_camera`` sealed manifest
  (never mixing with ``demo_clean`` manifest due to upstream ``camera.py``
  global ``np.random`` draws before ``load_actors()``, per ``invariant``).
- **Track 2 (``viewrange_eval`` — Paired Clean Z-up Extrapolation):**
  Monkeypatches our bug-fixed ``robotwin_viewrange/camera.py``
  (tabletop pivot ``[0,0,0.74+table_z_bias]``, Z-up ``[0,0,1]`` azimuth,
  level-horizon elevation, non-overwriting C1/C2, camera-local C3, isolated
  ``cam_rng``) onto the exact sealed ``demo_clean`` manifest across
  ``normal / training_range / held_out / near / middle / far`` (default pre-registered stratified
  20 tasks × 25 eps = 500 eps/group; configurable to 50×20 = 1,000 eps/group)
  for exact paired episode & task-cluster bootstrap 95% CIs.
- **Diag 1 Seamless Multi-Checkpoint Support (``invariant``):**
  Inspects every checkpoint's embedded ``config.yaml`` (OpenWAM Alpha 80-D
  unified + all Study 20-D native checkpoints, including ``from_scratch=true``
  Q3 encoders and ``_vjepa21`` with ``shift_video=12.0``), preserving exact
  ``shift_video`` / ``from_scratch`` / ``action_mode`` and enforcing ``invariant``
  controlled baseline references.
- **Protocol-Preserving Acceleration & Blackwell Safety (``§2.5.4`` + ``invariant``):**
  - OpenWAM ``inference_horizon=32`` full-chunk execution via zero-edit runtime
    ``PolicyServer`` hook (with seamless 1-step fallback for stock servers).
  - ``PR #563`` intra-chunk ``get_obs()`` & ``_update_render()`` skip (bit-exact
    ``max_diff=0.0`` when headless, no video logging, and ``crazy_random_light=False``).
  - Optional ``lean_camera`` pruning of unread ``front_camera`` after ``setup_demo()``.
  - ``PR #549`` Blackwell SAPIEN deadlock watchdog (``SIGUSR1`` ``faulthandler`` +
    configurable ``600s`` silent-hang ``os.killpg()`` auto-respawn with ``--resume``).
  - ``ulimit -n 65536``, all 6 single-thread BLAS/OMP=1 vars, NUMA-aligned 4+2
    GPU topology, staged server loading, RAM watchdog, and zero-GPU output validator.
"""

from __future__ import annotations

import argparse
import base64
import builtins
import collections
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import csv
import faulthandler
import fcntl
import functools
import gc
import hashlib
import inspect
import io
import json
import math
import os
import re
import resource
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np
import yaml

from robotwin_viewrange._backend._compat import (
    DEFAULT_CAMERA_CONFIG_PATH,
    RoboTwinCameraPose,
    RoboTwinPoseClassification,
    RoboTwinViewRangeConfig,
    apply_viewrange_camera_perturbation,
    ensure_warp_torch_compat,
    hide_nominal_camera_mount_visuals,
    make_isolated_cam_rng,
    nominal_head_camera_mat44,
    paired_task_bootstrap,
    single_model_task_bootstrap,
    wilson_ci,
)

# ---------------------------------------------------------------------------
# Protocol Constants, Task Lists & Diag 1 Checkpoint Catalog
# ---------------------------------------------------------------------------

TRACK1_NAME = "official_camera_viewpoints"
TRACK2_NAME = "viewrange_eval"
VALID_TRACKS = (TRACK1_NAME, TRACK2_NAME)

TRACK2_ALL_GROUPS = ("normal", "training_range", "held_out", "near", "middle", "far")
TRACK2_NEW_GROUPS = ("near", "middle", "far")
TRACK2_AXES = ("distance", "azimuth", "elevation", "rotation")

# Official RoboTwin 2.0-Plus protocol
OFFICIAL_ST_SEED = 100000
TRACK1_OFFICIAL_EPISODES_PER_TASK = 50
TRACK1_OFFICIAL_INSTRUCTION_TYPE = "seen"
TRACK2_DEFAULT_EPISODES_PER_TASK = 25
TRACK2_DEFAULT_INSTRUCTION_TYPE = "seen"
DEFAULT_INFERENCE_HORIZON = 32
DEFAULT_WATCHDOG_TIMEOUT_S = 600.0
DEFAULT_MAX_WATCHDOG_RESTARTS = 3
DEFAULT_WORKER_MAX_EPISODES = 0
DEFAULT_MAX_VULKAN_RESTARTS = 3
EXIT_CODE_WORKER_RECYCLE = 75
EXIT_CODE_VULKAN_ERROR = 76
DEFAULT_LOAD_PARALLEL = 4
DEFAULT_RAM_FLOOR_GIB = 64.0
DEFAULT_LOAD_HEADROOM_GIB = 32.0
DEFAULT_SERVER_READY_TIMEOUT_S = 600.0
RECOMMENDED_MIN_NOFILE = 65536

# Exact 50 RoboTwin 2.0 tasks (alphabetical, matching OpenWAM/benchmarks/robotwin/multi_eval.sh)
ROBOTWIN_ALL_50_TASKS: tuple[str, ...] = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)

# Pre-registered stratified 20 tasks for Track 2 default (20 x 25 = 500 eps/group):
# covers all 10 pixel-gate tasks + 10 diverse bimanual, articulated, precision,
# stacking, tool-use, and table-bias tasks (including place_dual_shoes & put_object_cabinet).
ROBOTWIN_STRATIFIED_20_TASKS: tuple[str, ...] = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "click_alarmclock",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "lift_pot",
    "open_laptop",
    "open_microwave",
    "pick_dual_bottles",
    "place_can_basket",
    "place_dual_shoes",
    "place_empty_cup",
    "put_object_cabinet",
    "scan_object",
    "shake_bottle",
    "stack_blocks_three",
    "turn_switch",
)

# Pre-registered 15 stratified tasks for Diag 1 Stage-1 rapid screening (execution_plan.md §2.5.3).
ROBOTWIN_DIAG1_SCREEN_15_TASKS: tuple[str, ...] = ROBOTWIN_STRATIFIED_20_TASKS[:15]

# RoboTwin deploy prompt prefix (byte-identical to OpenWAM/benchmarks/robotwin/prompt_template.py)
ROBOTWIN_DEPLOY_PROMPT_PREFIX = (
    "A video recorded from a robot's point of view executing the following instruction: "
)

# invariant: All 6 BLAS/OMP=1 + Torch single-thread env vars
REQUIRED_WORKER_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
}

DEFAULT_POLICY_GPUS = ("0",)
DEFAULT_SIM_GPUS = ("0",)
BATCHED_DEFAULT_POLICY_GPUS = ("0",)
BATCHED_DEFAULT_SIM_GPUS = ("0",)
BATCHED_DEFAULT_REPLICAS_PER_GPU = 1
BATCHED_DEFAULT_CLIENTS_PER_SERVER = 8
BATCHED_DEFAULT_MAX_BATCH_SIZE = 8
BATCHED_DEFAULT_BATCH_WAIT_MS = 8.0
BATCHED_DEFAULT_LOAD_PARALLEL = 1
BATCHED_DEFAULT_PROMPT_CACHE_MAXSIZE = 2048
DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE = 5
NUMA_PIN_MODES: tuple[str, ...] = ("auto", "socket", "strict", "off")

# Reference Diag 1 checkpoint catalog (invariant).
DIAG1_REFERENCE_PRETRAINED = "robotwin_dual_system_joint_self_attention"
DIAG1_REFERENCE_FROM_SCRATCH = "robotwin_dual_system_joint_self_attention_wan22_vae"

DIAG1_CHECKPOINT_CATALOG: dict[str, dict[str, Any]] = {
    "OpenWAM-Alpha-Sim-RoboTwin-Full": {
        "group": "alpha",
        "from_scratch": False,
        "action_dim": 80,
        "unify_action": True,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": "OpenWAM-Alpha-Sim-RoboTwin-Full",
    },
    "OpenWAM-Alpha-Sim-RoboTwin-Clean2Random": {
        "group": "alpha",
        "from_scratch": False,
        "action_dim": 80,
        "unify_action": True,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": "OpenWAM-Alpha-Sim-RoboTwin-Full",
    },
    "robotwin_single_system_vanilla": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_single_system_moe": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_idm": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_cross_attention": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_cross_attention_detach": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_self_attention": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_tri_system_joint_self_attention": {
        "group": "q1_arch",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_self_attention_isolated": {
        "group": "q4_mask",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_self_attention_mutual": {
        "group": "q4_mask",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_self_attention_video_sees_action": {
        "group": "q4_mask",
        "from_scratch": False,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_PRETRAINED,
    },
    "robotwin_dual_system_joint_self_attention_wan22_vae": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "wan22_vae",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
    "robotwin_dual_system_joint_self_attention_dinov3": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "dinov3",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
    "robotwin_dual_system_joint_self_attention_dinov3_svae": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "dinov3",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
    "robotwin_dual_system_joint_self_attention_vjepa21": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 12.0,
        "encoder": "vjepa21",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
    "robotwin_dual_system_joint_self_attention_vjepa21_svae": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "vjepa21",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
    "robotwin_dual_system_joint_self_attention_flux2": {
        "group": "q3_encoder_from_scratch",
        "from_scratch": True,
        "action_dim": 20,
        "unify_action": False,
        "shift_video": 5.0,
        "encoder": "flux2",
        "reference": DIAG1_REFERENCE_FROM_SCRATCH,
    },
}


# ---------------------------------------------------------------------------
# Checkpoint Config Inspector (Alpha 80-D + Study 20-D + invariant Locks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointSpec:
    """Resolved deployment & Diag 1 metadata parsed from a checkpoint's embedded ``config.yaml``."""

    ckpt_dir: str
    ckpt_name: str
    framework: str
    variant: str
    attention_mask_mode: str
    action_dim: int
    state_dim: int
    unify_action: bool
    action_mode: str
    client_action_type: str  # "ee" or "qpos"
    client_raw_state_dim: int  # 20 for eef, 14 for joint
    send_state: bool
    multiview: bool
    from_scratch: bool
    encoder_name: str
    shift_video: float
    shift_action: float
    num_frames: int
    action_horizon: int
    diag1_group: str
    hi10_reference_ckpt: str
    has_safetensors: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_external_checkpoint_spec(
    ckpt_path: str | Path,
    *,
    policy_name: str,
    action_type: str = "qpos",
    state_dim: Optional[int] = None,
    action_horizon: int = 10,
    send_state: bool = True,
) -> CheckpointSpec:
    """Build a ``CheckpointSpec`` for a non-OpenWAM external WS policy server (e.g. PICA-WAM / InternW0-Delta)."""
    act_type = str(action_type).strip().lower()
    if act_type not in ("qpos", "ee"):
        raise ValueError(f"Unsupported external action_type={action_type!r}; expected 'qpos' or 'ee'")
    default_dim = 14 if act_type == "qpos" else 20
    eff_dim = default_dim if state_dim is None else int(state_dim)
    if eff_dim <= 0:
        raise ValueError(f"external state_dim must be positive, got {eff_dim}")
    resolved = Path(ckpt_path).expanduser().resolve()
    return CheckpointSpec(
        ckpt_dir=str(resolved),
        ckpt_name=str(policy_name).strip() or resolved.name,
        framework="external_sota_ws",
        variant=str(policy_name).strip() or "external",
        attention_mask_mode="external",
        action_dim=eff_dim,
        state_dim=eff_dim,
        unify_action=False,
        action_mode="joint" if act_type == "qpos" else "eef",
        client_action_type=act_type,
        client_raw_state_dim=eff_dim,
        send_state=bool(send_state),
        multiview=True,
        from_scratch=False,
        encoder_name="external",
        shift_video=0.0,
        shift_action=0.0,
        num_frames=int(action_horizon) + 1,
        action_horizon=int(action_horizon),
        diag1_group="external_sota",
        hi10_reference_ckpt="external_sota",
        has_safetensors=resolved.is_file(),
    )


def inspect_policy_checkpoint(ckpt_dir: str | Path) -> CheckpointSpec:
    """Inspect any OpenWAM Alpha (80-D) or Study (20-D) checkpoint's embedded ``config.yaml``.

    Strictly preserves ``model.video_backbone.shift_video`` (e.g., ``12.0`` on
    ``_vjepa21`` vs ``5.0`` on others) and ``from_scratch`` (enforcing ``invariant``
    controlled baseline pairing against ``_wan22_vae`` rather than pretrained
    ``joint_self_attn``). Zero GPU/torch imports.
    """
    path = Path(ckpt_dir).expanduser().resolve()
    cfg_path = path / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"OpenWAM checkpoint config.yaml not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Malformed config.yaml in {path}")

    model_cfg = cfg.get("model") or {}
    vb_cfg = model_cfg.get("video_backbone") or {}
    ab_cfg = model_cfg.get("action_backbone") or {}
    arch_cfg = model_cfg.get("architecture") or {}
    dl_cfg = cfg.get("dataloader") or {}
    enc_cfg = vb_cfg.get("encoder") or {}

    framework = str(arch_cfg.get("framework", "dual_system"))
    variant = str(arch_cfg.get("variant", "joint_self_attn"))
    attn_mask = str(arch_cfg.get("attention_mask_mode", "action_sees_video"))
    action_dim = int(arch_cfg.get("action_dim", 20))
    state_dim = int(arch_cfg.get("state_dim", action_dim))
    use_proprio = bool(arch_cfg.get("use_proprioception", True))

    action_mode = str(dl_cfg.get("action_mode", "eef")).strip().lower()
    if action_mode == "eef":
        client_action_type = "ee"
        client_raw_state_dim = 20
    elif action_mode == "joint":
        client_action_type = "qpos"
        client_raw_state_dim = 14
    else:
        raise ValueError(f"Unsupported RoboTwin dataloader.action_mode={action_mode!r} in {cfg_path}")

    unify_action = bool(dl_cfg.get("unify_action", action_dim == 80))
    multiview = bool(dl_cfg.get("multiview", True))
    num_frames = int(dl_cfg.get("num_frames", 33))
    action_horizon = max(1, num_frames - 1)

    from_scratch = bool(vb_cfg.get("from_scratch", False))
    encoder_name = str(enc_cfg.get("name", "wan22_vae")) if isinstance(enc_cfg, Mapping) else "wan22_vae"
    shift_video = float(vb_cfg.get("shift_video", 5.0))
    shift_action = float(ab_cfg.get("shift_action", 5.0))

    # Determine Diag 1 group & invariant controlled reference
    ckpt_name = path.name
    if ckpt_name in DIAG1_CHECKPOINT_CATALOG:
        diag1_group = str(DIAG1_CHECKPOINT_CATALOG[ckpt_name]["group"])
        hi10_ref = str(DIAG1_CHECKPOINT_CATALOG[ckpt_name]["reference"])
    elif from_scratch:
        diag1_group = "q3_encoder_from_scratch"
        hi10_ref = DIAG1_REFERENCE_FROM_SCRATCH
    elif unify_action or action_dim == 80:
        diag1_group = "alpha"
        hi10_ref = "OpenWAM-Alpha-Sim-RoboTwin-Full"
    elif attn_mask in ("isolated", "mutual", "video_sees_action") and variant == "joint_self_attn":
        diag1_group = "q4_mask"
        hi10_ref = DIAG1_REFERENCE_PRETRAINED
    else:
        diag1_group = "q1_arch"
        hi10_ref = DIAG1_REFERENCE_PRETRAINED

    # invariant hard invariant: from_scratch=true models MUST reference from_scratch _wan22_vae!
    if from_scratch:
        hi10_ref = DIAG1_REFERENCE_FROM_SCRATCH

    has_safetensors = any(path.glob("checkpoint_step_*.safetensors"))
    return CheckpointSpec(
        ckpt_dir=str(path),
        ckpt_name=ckpt_name,
        framework=framework,
        variant=variant,
        attention_mask_mode=attn_mask,
        action_dim=action_dim,
        state_dim=state_dim,
        unify_action=unify_action,
        action_mode=action_mode,
        client_action_type=client_action_type,
        client_raw_state_dim=client_raw_state_dim,
        send_state=use_proprio,
        multiview=multiview,
        from_scratch=from_scratch,
        encoder_name=encoder_name,
        shift_video=shift_video,
        shift_action=shift_action,
        num_frames=num_frames,
        action_horizon=action_horizon,
        diag1_group=diag1_group,
        hi10_reference_ckpt=hi10_ref,
        has_safetensors=has_safetensors,
    )


def build_diag1_matrix_plan(
    ckpt_dirs: Sequence[Path],
    *,
    track: str = TRACK2_NAME,
    tasks: Sequence[str] = ROBOTWIN_DIAG1_SCREEN_15_TASKS,
    episodes_per_task: int = 25,
    groups: Sequence[str] = TRACK2_ALL_GROUPS,
    policy_gpus: Sequence[str] = DEFAULT_POLICY_GPUS,
    sim_gpus: Sequence[str] = DEFAULT_SIM_GPUS,
    replicas_per_gpu: int = 3,
    clients_per_server: int = 1,
    workers_per_sim_gpu: Optional[int] = None,
    shared_gpu_workers: Optional[int] = None,
    max_batch_size: int = 1,
    batch_wait_ms: float = BATCHED_DEFAULT_BATCH_WAIT_MS,
    batch_buckets: Optional[str] = None,
    allow_shared_render_gpu: bool = False,
    enable_single_gpu_mps: bool = False,
    mps_pipe_dir: Optional[str | Path] = None,
    enable_sim_gpu_mps: bool = False,
    sim_mps_pipe_dir: Optional[str | Path] = None,
    enable_colocated_mps: bool = False,
    allow_colocated_multi_replica: bool = False,
    fast_curobo_planner: bool = False,
    lpt_shards: bool = False,
    load_parallel: int = DEFAULT_LOAD_PARALLEL,
) -> dict[str, Any]:
    """Inspect a batch of Alpha/Study checkpoints and emit a invariant-validated Diag 1 eval matrix."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
    if not policy_gpus or not sim_gpus:
        raise ValueError("policy_gpus and sim_gpus must both be non-empty")
    if int(replicas_per_gpu) <= 0 or int(clients_per_server) <= 0:
        raise ValueError("replicas_per_gpu and clients_per_server must be positive")
    if int(max_batch_size) <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size!r}")
    resolved_mps_pipe = validate_single_gpu_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_single_gpu_mps=enable_single_gpu_mps,
        mps_pipe_dir=mps_pipe_dir,
        enable_colocated_mps=enable_colocated_mps,
    )
    resolved_sim_mps_pipe = validate_sim_gpu_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_sim_gpu_mps=enable_sim_gpu_mps,
        sim_mps_pipe_dir=sim_mps_pipe_dir,
        enable_single_gpu_mps=enable_single_gpu_mps,
        enable_colocated_mps=enable_colocated_mps,
    )
    resolved_colocated_pipe = validate_colocated_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_colocated_mps=enable_colocated_mps,
        mps_pipe_dir=mps_pipe_dir,
        enable_single_gpu_mps=enable_single_gpu_mps,
        enable_sim_gpu_mps=enable_sim_gpu_mps,
        replicas_per_gpu=replicas_per_gpu,
        allow_colocated_multi_replica=allow_colocated_multi_replica,
    )
    eff_pipe_dir = resolved_colocated_pipe if enable_colocated_mps else resolved_mps_pipe
    eff_allow_shared = bool(allow_shared_render_gpu or enable_single_gpu_mps or enable_colocated_mps)
    if (allow_shared_render_gpu or enable_single_gpu_mps) and not enable_colocated_mps and int(replicas_per_gpu) > 1:
        raise ValueError(
            f"--allow-shared-render-gpu / --enable-single-gpu-mps requires replicas_per_gpu == 1 "
            f"(got {replicas_per_gpu}) to prevent multi-replica VRAM and SAPIEN Vulkan collision"
        )
    overlap = {str(g) for g in policy_gpus} & {str(g) for g in sim_gpus}
    if overlap and not eff_allow_shared:
        raise ValueError(f"invariant isolation violation: policy_gpus and sim_gpus overlap on {sorted(overlap)}")

    specs = [inspect_policy_checkpoint(p) for p in ckpt_dirs]
    groups: dict[str, list[str]] = {}
    for sp in specs:
        groups.setdefault(sp.diag1_group, []).append(sp.ckpt_name)
    eps_per_ckpt = (
        len(tasks) * int(episodes_per_task)
        if track == TRACK1_NAME
        else len(tasks) * int(episodes_per_task) * len(groups)
    )
    zero_mps = (
        False
        if (enable_single_gpu_mps or enable_sim_gpu_mps or enable_colocated_mps)
        else bool(int(max_batch_size) > 1 or allow_shared_render_gpu)
    )
    sim_mps_contig = compute_contiguous_mps_gpus(sim_gpus, sim_gpus) if enable_sim_gpu_mps else None
    mps_contig = (
        sim_mps_contig
        if enable_sim_gpu_mps
        else (None if zero_mps else compute_contiguous_mps_gpus(policy_gpus, sim_gpus))
    )
    num_servers = len(policy_gpus) * int(replicas_per_gpu)
    if workers_per_sim_gpu is not None or shared_gpu_workers is not None:
        pg_set = {str(g).strip() for g in policy_gpus if str(g).strip()}
        num_clients = sum(
            int(shared_gpu_workers)
            if (shared_gpu_workers is not None and str(sg).strip() in pg_set)
            else int(workers_per_sim_gpu if workers_per_sim_gpu is not None else clients_per_server)
            for sg in sim_gpus
        )
    else:
        num_clients = num_servers * int(clients_per_server)
    return {
        "protocol": "viewrange_suite",
        "track": track,
        "num_checkpoints": len(specs),
        "num_tasks": len(tasks),
        "episodes_per_task": int(episodes_per_task),
        "groups": ["demo_camera"] if track == TRACK1_NAME else list(groups),
        "episodes_per_checkpoint": eps_per_ckpt,
        "total_episodes": eps_per_ckpt * len(specs),
        "policy_gpus": [str(g) for g in policy_gpus],
        "sim_gpus": [str(g) for g in sim_gpus],
        "replicas_per_gpu": int(replicas_per_gpu),
        "clients_per_server": int(clients_per_server),
        "workers_per_sim_gpu": None if workers_per_sim_gpu is None else int(workers_per_sim_gpu),
        "shared_gpu_workers": None if shared_gpu_workers is None else int(shared_gpu_workers),
        "num_servers": num_servers,
        "num_clients": num_clients,
        "load_parallel": int(load_parallel),
        "max_batch_size": int(max_batch_size),
        "batch_wait_ms": float(batch_wait_ms),
        "batch_buckets": str(batch_buckets) if batch_buckets else None,
        "allow_shared_render_gpu": eff_allow_shared,
        "enable_single_gpu_mps": bool(enable_single_gpu_mps),
        "enable_colocated_mps": bool(enable_colocated_mps),
        "mps_pipe_dir": eff_pipe_dir,
        "enable_sim_gpu_mps": bool(enable_sim_gpu_mps),
        "sim_mps_pipe_dir": resolved_sim_mps_pipe,
        "sim_mps_contiguous_gpus": sim_mps_contig,
        "policy_strips_mps": True if enable_sim_gpu_mps else ((not overlap) if enable_colocated_mps else bool(zero_mps)),
        "fast_curobo_planner": bool(fast_curobo_planner),
        "lpt_shards": bool(lpt_shards),
        "zero_mps": zero_mps,
        "mps_contiguous_gpus": mps_contig,
        "groups": groups,
        "hi10_controls": {
            "pretrained_reference": DIAG1_REFERENCE_PRETRAINED,
            "from_scratch_reference": DIAG1_REFERENCE_FROM_SCRATCH,
        },
        "checkpoints": [sp.to_dict() for sp in specs],
    }


# ---------------------------------------------------------------------------
# Canonical Sealed Episode Manifests (Compatible with OpenWAM eval_manifest.py)
# ---------------------------------------------------------------------------


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def manifest_content_hash(body: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(dict(body))).hexdigest()


def seal_robotwin_manifest(body: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a RoboTwin episode manifest with canonical SHA-256 content hash."""
    value = dict(body)
    if "manifest_hash" in value:
        raise ValueError("manifest body must not contain manifest_hash")
    entries = value.get("entries")
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("manifest entries must be a list of dicts")
    out = dict(value)
    out["manifest_hash"] = manifest_content_hash(value)
    return out


def verify_robotwin_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_manifest_hash: Optional[str] = None,
) -> dict[str, Any]:
    value = dict(manifest)
    supplied = value.pop("manifest_hash", None)
    actual = manifest_content_hash(value)
    if supplied != actual:
        raise ValueError(f"Manifest hash mismatch: expected {actual}, got {supplied}")
    if expected_manifest_hash is not None and supplied != expected_manifest_hash:
        raise ValueError(f"Unexpected manifest hash: expected {expected_manifest_hash}, got {supplied}")
    out = dict(value)
    out["manifest_hash"] = supplied
    return out


def write_robotwin_manifest(path: Path, manifest: Mapping[str, Any]) -> Path:
    checked = verify_robotwin_manifest(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(checked) + b"\n"
    if target.exists():
        if target.read_bytes() != raw:
            raise FileExistsError(f"Refusing to overwrite sealed manifest with different content: {target}")
        return target
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def load_robotwin_manifest(
    path: Path,
    *,
    expected_manifest_hash: Optional[str] = None,
) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest {path} must be a JSON object")
    return verify_robotwin_manifest(data, expected_manifest_hash=expected_manifest_hash)


def expected_manifest_mode_for_track(track: str) -> str:
    if track == TRACK1_NAME:
        return "demo_camera"
    if track == TRACK2_NAME:
        return "demo_clean"
    raise ValueError(f"Unknown track {track!r}; expected one of {VALID_TRACKS}")


def resolve_hide_camera_mount(
    track: str,
    requested: Optional[bool],
    *,
    camera_range_default: bool = True,
) -> bool:
    """Resolve locked locked Track 2 vs Track 1 camera-mount hiding policy (invariant).

    - Track 1 (``official_camera_viewpoints``): STRICTLY ``False`` (100% verbatim official benchmark);
      explicitly requesting ``True`` raises ``ValueError``.
    - Track 2 (``viewrange_eval``): defaults to ``camera_range_default`` (``True`` under
      locked locked Option A) unless explicitly overridden via ``--no-hide-camera-mount``.
    """
    if track not in VALID_TRACKS:
        raise ValueError(f"Unknown track {track!r}; expected one of {VALID_TRACKS}")
    if track == TRACK1_NAME:
        if requested is True:
            raise ValueError(
                "invariant violation: Track 1 (official_camera_viewpoints) MUST keep hide_camera_mount=False "
                "for 100% verbatim official benchmark parity!"
            )
        return False
    return bool(camera_range_default) if requested is None else bool(requested)


def assert_manifest_track_compatible(
    manifest: Mapping[str, Any],
    *,
    track: str,
    task_name: str,
    min_episodes: int,
) -> dict[str, Any]:
    """Enforce invariant strict separation between Track 1 (demo_camera) and Track 2 (demo_clean) manifests."""
    checked = verify_robotwin_manifest(manifest)
    req_mode = expected_manifest_mode_for_track(track)
    if checked.get("benchmark") != "robotwin":
        raise ValueError(f"Manifest benchmark={checked.get('benchmark')!r}, expected 'robotwin'")
    if checked.get("task") != task_name:
        raise ValueError(f"Manifest task={checked.get('task')!r} != requested task={task_name!r}")
    if checked.get("mode") != req_mode:
        raise ValueError(
            f"invariant manifest mode violation! Track {track!r} REQUIRES manifest mode={req_mode!r}, "
            f"got {checked.get('mode')!r}. NEVER mix demo_clean and demo_camera manifests!"
        )
    entries = checked.get("entries", [])
    if len(entries) < int(min_episodes):
        raise ValueError(
            f"Manifest for {task_name}/{req_mode} has only {len(entries)} episodes < required {min_episodes}"
        )
    return checked


def manifest_file_path(manifest_dir: Path, mode: str, task_name: str) -> Path:
    return Path(manifest_dir) / mode / f"{task_name}.json"


# ---------------------------------------------------------------------------
# Pure-NumPy RoboTwin Action / Proprio Conversions (Matches OpenWAM Bit-for-Bit)
# ---------------------------------------------------------------------------


def format_robotwin_prompt(instruction: str) -> str:
    """Exact RoboTwin training/deploy prompt wrapper (OpenWAM prompt_template.py)."""
    return ROBOTWIN_DEPLOY_PROMPT_PREFIX + str(instruction)


def _quat_xyzw_to_rot6d(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"Expected 4-D xyzw quaternion, got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm > 1e-8:
        q = q / norm
    x, y, z, w = q[0], q[1], q[2], q[3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    c0 = np.array([1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)], dtype=np.float32)
    c1 = np.array([2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)], dtype=np.float32)
    return np.concatenate([c0, c1], axis=0)


def _rot6d_to_quat_xyzw(r6d: np.ndarray) -> np.ndarray:
    a1 = np.asarray(r6d[:3], dtype=np.float64)
    a2 = np.asarray(r6d[3:6], dtype=np.float64)
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-8)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=1)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)


def robotwin_endpose_to_eef20d(
    left_endpose: Sequence[float] | np.ndarray,
    right_endpose: Sequence[float] | np.ndarray,
    left_gripper: float | np.ndarray,
    right_gripper: float | np.ndarray,
) -> np.ndarray:
    """Assemble 20-D OpenWAM EEF proprio matching ``OpenWAM/benchmarks/utils/action_conversion.py:271``."""
    lep = np.asarray(left_endpose, dtype=np.float32).reshape(-1)
    rep = np.asarray(right_endpose, dtype=np.float32).reshape(-1)
    if lep.shape[0] != 7 or rep.shape[0] != 7:
        raise ValueError(f"Expected 7-D endpose, got left={lep.shape}, right={rep.shape}")
    lg = np.asarray(left_gripper, dtype=np.float32).reshape(-1)[:1]
    rg = np.asarray(right_gripper, dtype=np.float32).reshape(-1)[:1]
    left = np.concatenate([lep[:3], _quat_xyzw_to_rot6d(lep[3:]), lg], axis=0)
    right = np.concatenate([rep[:3], _quat_xyzw_to_rot6d(rep[3:]), rg], axis=0)
    return np.concatenate([left, right], axis=0).astype(np.float32)


def eef20d_to_ee16d(action_20d: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert 20-D OpenWAM EEF action to 16-D RoboTwin ``ee`` action (bit-identical to OpenWAM)."""
    act = np.asarray(action_20d, dtype=np.float32).reshape(-1)
    if act.shape[0] != 20:
        raise ValueError(f"Expected 20-D EEF action, got {act.shape}")
    l_quat = _rot6d_to_quat_xyzw(act[3:9])
    r_quat = _rot6d_to_quat_xyzw(act[13:19])
    return np.concatenate([act[0:3], l_quat, act[9:10], act[10:13], r_quat, act[19:20]]).astype(np.float32)


def _encode_png_b64(rgb_uint8: np.ndarray) -> str:
    from PIL import Image

    pil = Image.fromarray(np.ascontiguousarray(rgb_uint8, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Thin-Patch Runtime Hooks (Track 2 Pose, Lean Camera, PR #563 Skip, Chunk Server)
# ---------------------------------------------------------------------------


def resolve_track2_episode_axis(episode_idx: int, axes: Sequence[str] = TRACK2_AXES) -> str:
    """Deterministic balanced assignment of a Track 2 camera axis for each episode."""
    if not axes:
        raise ValueError("axes must be non-empty")
    return str(axes[int(episode_idx) % len(axes)])


def sample_track2_eval_camera(
    *,
    camera_range: RoboTwinViewRangeConfig,
    group: str,
    axis: str,
    task_name: str,
    episode_idx: int,
    base_seed: int = 2027,
    table_z_bias: float = 0.0,
) -> tuple[RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]:
    """Deterministically sample a Track 2 camera pose using strictly isolated ``cam_rng`` (invariant)."""
    if group not in TRACK2_ALL_GROUPS:
        raise ValueError(f"Unsupported Track 2 group {group!r}; expected one of {TRACK2_ALL_GROUPS}")
    if group == "normal":
        pose = RoboTwinCameraPose.nominal()
        cls = camera_range.classify(pose)
        mat44 = nominal_head_camera_mat44(camera_range.nom_pos, camera_range.nom_forward, camera_range.nom_left)
        return pose, cls, mat44

    group_slot = TRACK2_ALL_GROUPS.index(group) * 16 + TRACK2_AXES.index(axis)
    cam_rng = make_isolated_cam_rng(int(base_seed), task_name, int(episode_idx), view_slot=group_slot)
    if group == "training_range":
        return camera_range.sample_training_camera(cam_rng, category=axis, table_z_bias=table_z_bias)
    return camera_range.sample_eval_band_camera(cam_rng, category=axis, group=group, table_z_bias=table_z_bias)


def apply_viewrange_group_pose_to_env(
    task_env: Any,
    *,
    camera_range: RoboTwinViewRangeConfig,
    group: str,
    axis: str,
    task_name: str,
    episode_idx: int,
    base_seed: int = 2027,
    pose_factory: Any = None,
) -> tuple[RoboTwinCameraPose, RoboTwinPoseClassification, np.ndarray]:
    """Apply a Track 2 ViewRange head-camera pose AFTER ``setup_demo()`` with zero global RNG draws."""
    table_z_bias = float(getattr(task_env, "table_z_bias", 0.0))
    pose, cls, mat44 = sample_track2_eval_camera(
        camera_range=camera_range,
        group=group,
        axis=axis,
        task_name=task_name,
        episode_idx=episode_idx,
        base_seed=base_seed,
        table_z_bias=table_z_bias,
    )
    if group == "normal":
        return pose, cls, mat44

    cameras = task_env.cameras
    names = list(getattr(cameras, "static_camera_name", ()))
    if "head_camera" not in names:
        raise KeyError(f"head_camera not found in task_env.cameras.static_camera_name={names!r}")
    head_idx = names.index("head_camera")
    head_cam = cameras.static_camera_list[head_idx]

    if pose_factory is None:
        import sapien.core as sapien  # noqa: PLC0415

        sapien_pose = sapien.Pose(np.asarray(mat44, dtype=np.float64))
    else:
        sapien_pose = pose_factory(np.asarray(mat44, dtype=np.float64))

    head_cam.entity.set_pose(sapien_pose)
    task_env.scene.update_render()
    return pose, cls, mat44


def prune_unread_static_cameras(
    task_env: Any,
    *,
    keep_names: Sequence[str] = ("head_camera",),
) -> list[str]:
    """``§2.5.4 Step B`` lean_camera hook: remove unread static cameras (e.g. ``front_camera``)."""
    cameras = getattr(task_env, "cameras", None)
    if cameras is None:
        return []
    keep = set(keep_names)
    orig_list = list(getattr(cameras, "static_camera_list", ()))
    orig_names = list(getattr(cameras, "static_camera_name", ()))
    orig_cfgs = list(getattr(cameras, "static_camera_config", ()))
    if len(orig_list) != len(orig_names):
        return []

    new_list, new_names, new_cfgs, pruned = [], [], [], []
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
    return pruned


def can_skip_intra_chunk_render(task_env: Any, *, requested: bool = True) -> bool:
    """Bit-exact safety predicate for ``PR #563`` intra-chunk ``_update_render()`` skip."""
    if not requested:
        return False
    if getattr(task_env, "eval_video_path", None) is not None:
        return False
    if getattr(task_env, "render_freq", 0):
        return False
    if getattr(task_env, "crazy_random_light", False):
        return False
    if getattr(task_env, "random_light", False):
        return False
    return True


@contextlib.contextmanager
def intra_chunk_render_skip(task_env: Any, *, enabled: bool) -> Iterator[bool]:
    """Reversibly disable ``task_env._update_render`` during intra-chunk ``take_action`` steps.

    Zero edits to ``RoboTwin2.0-Plus/envs/_base_task.py``. Strictly guarded by
    :func:`can_skip_intra_chunk_render` so video logging, GUI rendering, and
    random-light RNG consumption remain 100% untouched.
    """
    active = can_skip_intra_chunk_render(task_env, requested=enabled)
    if not active or not hasattr(task_env, "_update_render"):
        yield False
        return
    orig = task_env._update_render
    task_env._update_render = lambda: None
    try:
        yield True
    finally:
        task_env._update_render = orig


def can_skip_exit_get_obs(task_env: Any, *, requested: bool = True) -> bool:
    """Bit-exact predicate for skipping the dead exit ``get_obs()`` call on ``eval_success``."""
    if not can_skip_intra_chunk_render(task_env, requested=requested):
        return False
    if getattr(task_env, "APPLY_SENSOR_NOISE", False):
        return False
    return True


_PARALLEL_PLAN_RUNTIME: dict[str, Any] = {"executor": None, "streams": None}


def _get_parallel_dual_arm_runtime() -> tuple[ThreadPoolExecutor, Any, Any]:
    """Lazily create a persistent 2-thread executor & CUDA stream pair for dual-arm cuRobo planning."""
    ex = _PARALLEL_PLAN_RUNTIME["executor"]
    if ex is None:
        ex = ThreadPoolExecutor(max_workers=2, thread_name_prefix="curobo_arm")
        _PARALLEL_PLAN_RUNTIME["executor"] = ex
    streams = _PARALLEL_PLAN_RUNTIME["streams"]
    if streams is None:
        try:
            import torch  # noqa: PLC0415

            streams = (torch.cuda.Stream(), torch.cuda.Stream()) if torch.cuda.is_available() else (None, None)
        except ImportError:
            streams = (None, None)
        _PARALLEL_PLAN_RUNTIME["streams"] = streams
    return ex, streams[0], streams[1]


def _install_fast_curobo_plan_path(
    planner: Any,
    state: dict[str, Any],
    *,
    planner_module: Optional[Any] = None,
) -> bool:
    """Install bit-exact cached pre/post transforms on a ``CuroboPlanner`` instance (ZERO upstream edits)."""
    if planner is None:
        return False
    if getattr(planner, "_vr_fast_plan_path_wrapped", False):
        return True
    required_attrs = (
        "plan_path",
        "motion_gen",
        "robot_origion_pose",
        "active_joints_name",
        "all_joints",
        "frame_bias",
        "yml_path",
    )
    if not all(hasattr(planner, attr) for attr in required_attrs):
        return False

    p_mod = planner_module or sys.modules.get("envs.robot.planner")
    if p_mod is None:
        try:
            import importlib  # noqa: PLC0415

            p_mod = importlib.import_module("envs.robot.planner")
        except ImportError:
            return False

    t3d_mod = getattr(p_mod, "t3d", None)
    torch_mod = getattr(p_mod, "torch", None)
    curobo_pose_cls = getattr(p_mod, "CuroboPose", None)
    joint_state_cls = getattr(p_mod, "JointState", None)
    plan_cfg_cls = getattr(p_mod, "MotionGenPlanConfig", None)
    pose_cost_cls = getattr(p_mod, "PoseCostMetric", None)
    if any(x is None for x in (t3d_mod, torch_mod, curobo_pose_cls, joint_state_cls, plan_cfg_cls, pose_cost_cls)):
        return False

    world_base_pose = np.concatenate(
        [np.array(planner.robot_origion_pose.p), np.array(planner.robot_origion_pose.q)]
    )
    base_p = world_base_pose[0:3].copy()
    wRb_T = t3d_mod.quaternions.quat2mat(world_base_pose[3:]).T
    joint_indices = tuple(
        planner.all_joints.index(name) for name in planner.active_joints_name if name in planner.all_joints
    )
    active_names = planner.active_joints_name
    is_aloha = "aloha-agilex" in str(planner.yml_path)
    frame_bias = planner.frame_bias
    if is_aloha:
        T_bias = t3d_mod.affines.compose(frame_bias, np.eye(3), [1, 1, 1])
        T_rot_bias_by_arm = {
            "left": t3d_mod.affines.compose(
                [0, 0, 0], t3d_mod.axangles.axangle2mat([0, 0, 1], -0.02), [1, 1, 1]
            ) @ T_bias,
            "right": t3d_mod.affines.compose(
                [0, 0, 0], t3d_mod.axangles.axangle2mat([0, 0, 1], -0.01), [1, 1, 1]
            ) @ T_bias,
        }
    else:
        T_rot_bias_by_arm = None

    tensor_args = getattr(planner.motion_gen, "tensor_args", None)
    target_device = getattr(tensor_args, "device", "cuda")
    orig_plan_path = planner.plan_path

    @functools.wraps(orig_plan_path)
    def _fast_plan_path(
        curr_joint_pos: Any,
        target_gripper_pose: Any,
        constraint_pose: Any = None,
        arms_tag: Any = None,
    ) -> dict[str, Any]:
        state["curobo_plan_path_fast_calls"] += 1
        rel_p = np.asarray(target_gripper_pose.p) - base_p
        wRt = t3d_mod.quaternions.quat2mat(np.asarray(target_gripper_pose.q))
        target_pose_p = wRb_T @ rel_p
        target_pose_q = t3d_mod.quaternions.mat2quat(wRb_T @ wRt)
        if not is_aloha:
            target_pose_p[0] += frame_bias[0]
            target_pose_p[1] += frame_bias[1]
            target_pose_p[2] += frame_bias[2]
        else:
            assert T_rot_bias_by_arm is not None
            T_rot_bias = T_rot_bias_by_arm.get(arms_tag)
            if T_rot_bias is None:
                raise ValueError(f"Invalid arms_tag: {arms_tag}")
            T_target = t3d_mod.affines.compose(
                target_pose_p, t3d_mod.quaternions.quat2mat(target_pose_q), [1, 1, 1]
            )
            T_new = T_rot_bias @ T_target
            target_pose_p = T_new[:3, 3]
            target_pose_q = t3d_mod.quaternions.mat2quat(T_new[:3, :3])

        goal_pose_of_ee = curobo_pose_cls.from_list(list(target_pose_p) + list(target_pose_q))
        joint_angles = [round(curr_joint_pos[idx], 5) for idx in joint_indices]
        start_joint_states = joint_state_cls.from_position(
            torch_mod.tensor(joint_angles, device=target_device).reshape(1, -1),
            joint_names=active_names,
        )
        plan_config = plan_cfg_cls(max_attempts=10)
        if constraint_pose is not None:
            plan_config.pose_cost_metric = pose_cost_cls(
                hold_partial_pose=True,
                hold_vec_weight=planner.motion_gen.tensor_args.to_device(constraint_pose),
            )
        result = planner.motion_gen.plan_single(start_joint_states, goal_pose_of_ee, plan_config)
        if not result.success.item():
            return {"status": "Fail"}
        interp = result.interpolated_plan
        return {
            "status": "Success",
            "position": interp.position.cpu().numpy(),
            "velocity": interp.velocity.cpu().numpy(),
        }

    planner.plan_path = _fast_plan_path
    try:
        planner._vr_fast_plan_path_wrapped = True
    except Exception:
        pass
    return True


def install_fast_sim_hooks(
    task_env: Any,
    *,
    enabled: bool = True,
    quiet_step_logs: bool = True,
    parallel_dual_arm_plan: bool = False,
) -> dict[str, Any]:
    """Install lossless, bit-exact runtime sim optimizations on ``task_env`` (ZERO upstream edits).

    1. Epoch-coalesced ``robot._entity_qf``: caches ``id(entity)`` per PhysX ``scene.step()``
       epoch inside ``take_action()`` so dual-arm shared-entity ``compute_passive_force`` +
       ``set_qf`` runs **1x per substep** instead of **8x** (100% bit-exact!). Dynamically
       re-wraps ``task_env.scene`` and ``task_env.robot`` when ``setup_demo()`` recreates them.
    2. Pure-Python single-arm ``robot.set_gripper`` & tight ``zip(...)`` ``robot.set_arm_joints``:
       eliminates redundant opposite-arm ``get_drive_target()`` PhysX queries & numpy scalar overhead.
    3. Cached ``CuroboPlanner.plan_path`` base/frame transforms & direct ``.cpu().numpy()`` output
       (leaving ``max_attempts=10``, ``enable_finetune_trajopt``, and ``interpolation_dt`` untouched).
    4. Optional dual-CUDA-stream ``parallel_dual_arm_plan`` overlapping ``left_plan_path`` and
       ``right_plan_path`` on ``action_type='ee'`` (default False, opt-in via CLI).
    5. Dead exit ``get_obs()`` skip on ``eval_success`` inside ``take_action()`` when
       ``eval_video_path is None``, ``render_freq == 0``, and ``APPLY_SENSOR_NOISE`` is False.
    6. Quiet ``step: ...\\r`` stdout suppression inside ``take_action()`` (errors/logs preserved).
    """
    state: dict[str, Any] = {
        "installed": False,
        "qf_executed": 0,
        "qf_skipped": 0,
        "set_gripper_fast_calls": 0,
        "set_arm_joints_fast_calls": 0,
        "curobo_plan_path_fast_calls": 0,
        "parallel_dual_arm_plan": bool(parallel_dual_arm_plan),
        "parallel_plan_calls": 0,
        "exit_get_obs_skipped": 0,
        "step_prints_skipped": 0,
    }
    if not enabled or task_env is None:
        return state
    prev_state = getattr(task_env, "_vr_fast_sim_hooks_state", None)
    if prev_state is not None:
        hook_ctx_prev = getattr(task_env, "_vr_fast_hook_ctx", None)
        if isinstance(hook_ctx_prev, dict):
            hook_ctx_prev["parallel_dual_arm_plan"] = bool(parallel_dual_arm_plan)
        prev_state["parallel_dual_arm_plan"] = bool(parallel_dual_arm_plan)
        return prev_state

    hook_ctx: dict[str, Any] = {
        "ta_depth": 0,
        "active_gripper_arm": None,
        "parallel_dual_arm_plan": bool(parallel_dual_arm_plan),
        "pending_right_ee_target": None,
        "prefetched_right_result": None,
    }
    seen_qf_entities: set[int] = set()

    def _ensure_scene_wrapped() -> None:
        scene = getattr(task_env, "scene", None)
        if scene is None or not hasattr(scene, "step") or getattr(scene, "_vr_fast_step_wrapped", False):
            return
        orig_step = scene.step

        @functools.wraps(orig_step)
        def _fast_scene_step(*a: Any, **kw: Any) -> Any:
            try:
                return orig_step(*a, **kw)
            finally:
                seen_qf_entities.clear()

        try:
            scene.step = _fast_scene_step
            scene._vr_fast_step_wrapped = True
        except Exception:
            pass

    def _ensure_robot_wrapped() -> None:
        robot = getattr(task_env, "robot", None)
        if robot is None:
            return
        for planner_attr in ("left_planner", "right_planner"):
            _install_fast_curobo_plan_path(getattr(robot, planner_attr, None), state)
        if getattr(robot, "_vr_fast_robot_wrapped", False):
            return

        orig_qf = getattr(robot, "_entity_qf", None)

        def _qf_coalesced(entity: Any) -> Any:
            if orig_qf is None:
                return None
            if hook_ctx["ta_depth"] > 0 and getattr(
                getattr(task_env, "scene", None), "_vr_fast_step_wrapped", False
            ):
                eid = id(entity)
                if eid in seen_qf_entities:
                    state["qf_skipped"] += 1
                    return None
                seen_qf_entities.add(eid)
            state["qf_executed"] += 1
            return orig_qf(entity)

        if orig_qf is not None:

            @functools.wraps(orig_qf)
            def _fast_entity_qf(entity: Any, *a: Any, **kw: Any) -> Any:
                return _qf_coalesced(entity)

            robot._entity_qf = _fast_entity_qf

        if (
            hasattr(robot, "set_arm_joints")
            and hasattr(robot, "left_arm_joints")
            and hasattr(robot, "right_arm_joints")
        ):
            orig_set_arm_joints = robot.set_arm_joints

            @functools.wraps(orig_set_arm_joints)
            def _fast_set_arm_joints(target_position: Any, target_velocity: Any, arm_tag: Any) -> None:
                state["set_arm_joints_fast_calls"] += 1
                _qf_coalesced(getattr(robot, "left_entity", None))
                _qf_coalesced(getattr(robot, "right_entity", None))
                joint_lst = robot.left_arm_joints if arm_tag == "left" else robot.right_arm_joints
                for joint, pos, vel in zip(joint_lst, target_position, target_velocity):
                    joint.set_drive_target(pos)
                    joint.set_drive_velocity_target(vel)

            robot.set_arm_joints = _fast_set_arm_joints

        if hasattr(robot, "set_gripper") and hasattr(robot, "get_normal_real_gripper_val"):
            orig_set_gripper = robot.set_gripper
            orig_get_norm_grip = robot.get_normal_real_gripper_val

            @functools.wraps(orig_get_norm_grip)
            def _fast_get_norm_grip() -> list[float]:
                arm = hook_ctx["active_gripper_arm"]
                if arm in ("left", "right"):
                    try:
                        if arm == "left":
                            s0 = float(robot.left_gripper_scale[0])
                            s1 = float(robot.left_gripper_scale[1])
                            val = (float(robot.left_gripper[0][0].get_drive_target()[0]) - s0) / (s1 - s0)
                            if val < 0.0:
                                val = 0.0
                            elif val > 1.0:
                                val = 1.0
                            return [val, 0.0]
                        s0 = float(robot.right_gripper_scale[0])
                        s1 = float(robot.right_gripper_scale[1])
                        val = (float(robot.right_gripper[0][0].get_drive_target()[0]) - s0) / (s1 - s0)
                        if val < 0.0:
                            val = 0.0
                        elif val > 1.0:
                            val = 1.0
                        return [0.0, val]
                    except Exception:
                        pass
                return orig_get_norm_grip()

            @functools.wraps(orig_set_gripper)
            def _fast_set_gripper(gripper_val: Any, arm_tag: Any, gripper_eps: float = 0.1) -> Any:
                is_left = arm_tag == "left"
                joints = getattr(robot, "left_gripper" if is_left else "right_gripper", None)
                can_fast = (
                    joints
                    and hasattr(robot, "left_gripper_scale")
                    and hasattr(robot, "right_gripper_scale")
                    and hasattr(joints[0][0], "set_drive_target")
                    and hasattr(joints[0][0], "drive_target")
                )
                if not can_fast:
                    prev_arm = hook_ctx["active_gripper_arm"]
                    hook_ctx["active_gripper_arm"] = arm_tag
                    try:
                        return orig_set_gripper(gripper_val, arm_tag, gripper_eps) if gripper_eps != 0.1 else orig_set_gripper(gripper_val, arm_tag)
                    finally:
                        hook_ctx["active_gripper_arm"] = prev_arm

                state["set_gripper_fast_calls"] += 1
                _qf_coalesced(getattr(robot, "left_entity", None))
                _qf_coalesced(getattr(robot, "right_entity", None))

                gv = gripper_val.item() if hasattr(gripper_val, "item") else float(gripper_val)
                if gv < 0.0:
                    gv = 0.0
                elif gv > 1.0:
                    gv = 1.0

                gripper_scale = robot.left_gripper_scale if is_left else robot.right_gripper_scale
                if is_left:
                    robot.left_gripper_val = gv
                else:
                    robot.right_gripper_val = gv

                s0 = float(gripper_scale[0])
                s1 = float(gripper_scale[1])
                span = s1 - s0
                dt0 = joints[0][0].get_drive_target()[0]
                real_gv = ((dt0.item() if hasattr(dt0, "item") else float(dt0)) - s0) / span
                if real_gv < 0.0:
                    real_gv = 0.0
                elif real_gv > 1.0:
                    real_gv = 1.0

                geps = float(gripper_eps)
                if (gv - real_gv > geps and geps > 0.0) or (gv - real_gv < geps and geps < 0.0):
                    gv = real_gv + geps

                real_gv = s0 + gv * span
                for joint in joints:
                    real_joint = joint[0]
                    drive_target = real_gv * float(joint[1]) + float(joint[2])
                    cur_dt = real_joint.drive_target
                    dv = drive_target - (cur_dt.item() if hasattr(cur_dt, "item") else float(cur_dt))
                    if dv < -1.0:
                        dv = -1.0
                    elif dv > 1.0:
                        dv = 1.0
                    real_joint.set_drive_target(drive_target)
                    real_joint.set_drive_velocity_target(dv * 0.05)

            robot.get_normal_real_gripper_val = _fast_get_norm_grip
            robot.set_gripper = _fast_set_gripper

        if hasattr(robot, "left_plan_path") and hasattr(robot, "right_plan_path"):
            orig_left_plan = robot.left_plan_path
            orig_right_plan = robot.right_plan_path

            @functools.wraps(orig_left_plan)
            def _fast_left_plan_path(
                target_pose: Any,
                constraint_pose: Any = None,
                use_point_cloud: bool = False,
                use_attach: bool = False,
                last_qpos: Any = None,
            ) -> Any:
                right_target = hook_ctx.get("pending_right_ee_target")
                hook_ctx["pending_right_ee_target"] = None
                can_parallel = (
                    hook_ctx["parallel_dual_arm_plan"]
                    and hook_ctx["ta_depth"] > 0
                    and right_target is not None
                    and constraint_pose is None
                    and not use_point_cloud
                    and not use_attach
                    and last_qpos is None
                    and not getattr(robot, "communication_flag", False)
                    and getattr(robot, "left_planner", None) is not None
                    and getattr(robot, "right_planner", None) is not None
                    and robot.left_planner is not robot.right_planner
                    and hasattr(robot, "left_entity")
                    and hasattr(robot, "right_entity")
                    and hasattr(robot, "_trans_from_gripper_to_endlink")
                )
                if not can_parallel:
                    return orig_left_plan(
                        target_pose,
                        constraint_pose=constraint_pose,
                        use_point_cloud=use_point_cloud,
                        use_attach=use_attach,
                        last_qpos=last_qpos,
                    )

                l_qpos = robot.left_entity.get_qpos()
                l_pose = robot._trans_from_gripper_to_endlink(target_pose, arm_tag="left")
                r_qpos = robot.right_entity.get_qpos()
                r_pose = robot._trans_from_gripper_to_endlink(right_target, arm_tag="right")

                executor, s_left, s_right = _get_parallel_dual_arm_runtime()

                def _run_planner(pl_obj: Any, qpos: Any, pose: Any, arm: str, stream: Any) -> Any:
                    if stream is not None:
                        import torch  # noqa: PLC0415

                        with torch.cuda.stream(stream):
                            res = pl_obj.plan_path(qpos, pose, constraint_pose=None, arms_tag=arm)
                            stream.synchronize()
                            return res
                    return pl_obj.plan_path(qpos, pose, constraint_pose=None, arms_tag=arm)

                fut_l = executor.submit(_run_planner, robot.left_planner, l_qpos, l_pose, "left", s_left)
                fut_r = executor.submit(_run_planner, robot.right_planner, r_qpos, r_pose, "right", s_right)
                try:
                    left_res = fut_l.result()
                    right_res = fut_r.result()
                except Exception:
                    try:
                        fut_r.result()
                    except Exception:
                        pass
                    raise
                hook_ctx["prefetched_right_result"] = right_res
                state["parallel_plan_calls"] += 1
                return left_res

            @functools.wraps(orig_right_plan)
            def _fast_right_plan_path(
                target_pose: Any,
                constraint_pose: Any = None,
                use_point_cloud: bool = False,
                use_attach: bool = False,
                last_qpos: Any = None,
            ) -> Any:
                prefetched = hook_ctx.pop("prefetched_right_result", None)
                if (
                    prefetched is not None
                    and constraint_pose is None
                    and not use_point_cloud
                    and not use_attach
                    and last_qpos is None
                ):
                    return prefetched
                return orig_right_plan(
                    target_pose,
                    constraint_pose=constraint_pose,
                    use_point_cloud=use_point_cloud,
                    use_attach=use_attach,
                    last_qpos=last_qpos,
                )

            robot.left_plan_path = _fast_left_plan_path
            robot.right_plan_path = _fast_right_plan_path

        try:
            robot._vr_fast_robot_wrapped = True
        except Exception:
            pass

    _ensure_scene_wrapped()
    _ensure_robot_wrapped()

    orig_take_action = getattr(task_env, "take_action", None)
    if orig_take_action is not None:
        orig_print = builtins.print

        def _quiet_print(*p_args: Any, **p_kwargs: Any) -> Any:
            if (
                quiet_step_logs
                and hook_ctx["ta_depth"] > 0
                and p_kwargs.get("end") == "\r"
                and p_args
                and isinstance(p_args[0], str)
                and p_args[0].startswith("step:")
            ):
                state["step_prints_skipped"] += 1
                return None
            return orig_print(*p_args, **p_kwargs)

        @functools.wraps(orig_take_action)
        def _fast_take_action(*a: Any, **kw: Any) -> Any:
            _ensure_scene_wrapped()
            _ensure_robot_wrapped()
            hook_ctx["ta_depth"] += 1
            seen_qf_entities.clear()
            hook_ctx["pending_right_ee_target"] = None
            hook_ctx["prefetched_right_result"] = None
            if hook_ctx["parallel_dual_arm_plan"]:
                action_arg = a[0] if len(a) >= 1 else kw.get("action")
                action_type_arg = a[1] if len(a) >= 2 else kw.get("action_type", "qpos")
                if action_type_arg == "ee" and action_arg is not None:
                    try:
                        arr = np.asarray(action_arg)
                        if arr.ndim == 1 and arr.shape[0] >= 16:
                            hook_ctx["pending_right_ee_target"] = arr[8:15]
                    except Exception:
                        pass
            installed_print = False
            if quiet_step_logs and builtins.print is orig_print:
                builtins.print = _quiet_print
                installed_print = True
            try:
                return orig_take_action(*a, **kw)
            finally:
                hook_ctx["ta_depth"] -= 1
                seen_qf_entities.clear()
                hook_ctx["pending_right_ee_target"] = None
                hook_ctx["prefetched_right_result"] = None
                if installed_print:
                    builtins.print = orig_print

        task_env.take_action = _fast_take_action

    orig_get_obs = getattr(task_env, "get_obs", None)
    if orig_get_obs is not None:

        @functools.wraps(orig_get_obs)
        def _fast_get_obs(*a: Any, **kw: Any) -> Any:
            if (
                hook_ctx["ta_depth"] > 0
                and bool(getattr(task_env, "eval_success", False))
                and can_skip_exit_get_obs(task_env, requested=True)
            ):
                state["exit_get_obs_skipped"] += 1
                return getattr(task_env, "now_obs", {})
            return orig_get_obs(*a, **kw)

        task_env.get_obs = _fast_get_obs

    state["installed"] = True
    task_env._vr_fast_sim_hooks_state = state
    task_env._vr_fast_hook_ctx = hook_ctx
    return state


def install_chunked_predict_on_server(server: Any) -> Any:
    """Attach backward-compatible ``return_chunk: true`` support onto a live OpenWAM ``PolicyServer``.

    When the client passes ``{"return_chunk": true, "chunk_horizon": H}`` on a
    synchronous executor, pops all buffered actions produced by a single
    ``engine.generate`` call through ``WAMPolicy.predict_action`` (preserving
    ``binary_command_dims`` bit-identically!), returning BOTH ``"action"`` (first
    step) and ``"actions"`` (full ``H``-step list). Single-step clients remain
    100% unchanged. Accepts optional ``session_id`` forwarded by OpenWAM's
    WebSocket handler. Zero edits to ``OpenWAM/``.
    """
    orig_predict = server.predict
    orig_params = inspect.signature(orig_predict).parameters
    orig_accepts_session = "session_id" in orig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in orig_params.values()
    )

    def _call_orig(obs: dict[str, Any], session_id: Optional[str]) -> dict[str, Any]:
        if orig_accepts_session and session_id is not None:
            return orig_predict(obs, session_id=session_id)
        return orig_predict(obs)

    def chunked_predict(obs: dict[str, Any], session_id: Optional[str] = None) -> dict[str, Any]:
        want_chunk = bool(obs.get("return_chunk", False))
        if not want_chunk:
            return _call_orig(obs, session_id)
        if session_id is not None and orig_accepts_session:
            return orig_predict(obs, session_id=session_id)

        server._init_policy()
        policy = server._policy
        if getattr(policy, "_async", False):
            return _call_orig(obs, session_id)

        req_horizon = obs.get("chunk_horizon")
        max_steps = int(req_horizon) if req_horizon is not None else None
        if max_steps is not None and max_steps <= 0:
            raise ValueError(f"chunk_horizon must be positive, got {max_steps}")

        t0 = time.monotonic()
        pre = server._obs_preprocessor.preprocess(obs)
        first_action = policy.predict_action(pre)
        chunk = [first_action.tolist()]

        executor = getattr(policy, "_executor", None)
        buf = getattr(executor, "_action_buffer", None)
        while buf is not None and len(buf) > 0:
            if max_steps is not None and len(chunk) >= max_steps:
                break
            nxt = policy.predict_action(pre)
            chunk.append(nxt.tolist())

        latency_ms = (time.monotonic() - t0) * 1000.0
        server._request_count += 1
        server._total_latency += latency_ms
        return {
            "action": chunk[0],
            "actions": chunk,
            "chunk_len": len(chunk),
            "step": server._request_count,
            "latency_ms": round(latency_ms, 2),
        }

    server.predict = chunked_predict
    return server


# ---------------------------------------------------------------------------
# Chunk-Aware RoboTwin WebSocket Client (H=32 + PR #563 Skip + Stock Fallback)
# ---------------------------------------------------------------------------


class ChunkAwareOpenWAMRoboTwinClient:
    """OpenWAM RoboTwin WebSocket client with ``H=32`` chunk execution & ``PR #563`` obs skip.

    Requests ``{"return_chunk": True, "chunk_horizon": 32}`` on chunk boundary
    steps and buffers all returned actions locally so intra-chunk steps skip
    ``task_env.get_obs()``, ``_update_render()``, PNG encoding, and WebSocket
    round-trips! Falls back seamlessly to 1-step stock OpenWAM servers.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8848,
        request_timeout: float = 300.0,
        chunk_horizon: int = DEFAULT_INFERENCE_HORIZON,
        action_type: str = "ee",
        send_state: bool = True,
        state_dim: Optional[int] = 20,
        mask_scene: bool = False,
        mask_wrist: bool = False,
        session_id: Optional[str] = None,
        _ws_client: Any = None,
    ) -> None:
        if action_type not in ("ee", "qpos"):
            raise ValueError(f"Unsupported action_type={action_type!r}; expected 'ee' or 'qpos'")
        self.chunk_horizon = max(1, int(chunk_horizon))
        self.action_type = str(action_type)
        self.send_state = bool(send_state)
        self.state_dim = int(state_dim) if state_dim is not None else None
        self.mask_scene = bool(mask_scene)
        self.mask_wrist = bool(mask_wrist)
        cleaned_sid = str(session_id).strip() if session_id is not None else ""
        self.session_id = cleaned_sid or f"robotwin-pid{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._buffer: collections.deque[np.ndarray] = collections.deque()

        self.ws_roundtrips: int = 0
        self.chunk_hits: int = 0
        self.single_step_fallbacks: int = 0
        self.obs_calls_made: int = 0
        self.obs_calls_skipped: int = 0

        if _ws_client is not None:
            self._client = _ws_client
            pong = self._client.ping()
            if pong.get("type") != "pong":
                raise RuntimeError(f"OpenWAM server ping failed: {pong}")
        else:
            self._client = self._build_ws_client(host, port, request_timeout)
            self._wait_until_healthy(timeout_s=max(30.0, float(request_timeout)), poll_interval=2.0)

    def _wait_until_healthy(self, timeout_s: float = 300.0, poll_interval: float = 2.0) -> None:
        """Poll server ``ping()`` until ready (handles 30–60s OpenWAM model/compile startup)."""
        deadline = time.monotonic() + float(timeout_s)
        last_exc: Optional[Exception] = None
        while time.monotonic() < deadline:
            try:
                if self._client.ping().get("type") == "pong":
                    return
            except Exception as exc:
                last_exc = exc
                if hasattr(self._client, "close"):
                    self._client.close()
            time.sleep(float(poll_interval))
        raise RuntimeError(f"OpenWAM server did not become healthy within {timeout_s}s: {last_exc}")

    @staticmethod
    def _build_ws_client(host: str, port: int, timeout: float) -> Any:
        policy_root = _resolve_policy_root()
        if policy_root.is_dir() and str(policy_root) not in sys.path:
            sys.path.insert(0, str(policy_root))
        from benchmarks.utils.transport import WSPolicyClient

        return WSPolicyClient(f"ws://{host}:{port}", timeout=timeout)

    def has_buffered_action(self) -> bool:
        return len(self._buffer) > 0

    def reset(self) -> None:
        self._buffer.clear()
        if hasattr(self._client, "_roundtrip"):
            ack = self._client._roundtrip({"type": "reset", "session_id": self.session_id})
        else:
            reset_fn = self._client.reset
            params = inspect.signature(reset_fn).parameters
            accepts_session = "session_id" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            ack = reset_fn(session_id=self.session_id) if accepts_session else reset_fn()
        if ack.get("type") != "reset_ack":
            raise RuntimeError(f"OpenWAM server reset failed: {ack}")

    def close(self) -> None:
        self._buffer.clear()
        self._client.close()

    def _extract_proprio(self, observation: Mapping[str, Any]) -> list[float]:
        if self.action_type == "ee":
            endpose = observation["endpose"]
            vec = robotwin_endpose_to_eef20d(
                endpose["left_endpose"],
                endpose["right_endpose"],
                endpose["left_gripper"],
                endpose["right_gripper"],
            )
        else:
            vec = np.asarray(observation["joint_action"]["vector"], dtype=np.float32).reshape(-1)
        if self.state_dim is not None and vec.size != self.state_dim:
            raise ValueError(f"Extracted state_dim={vec.size} != expected {self.state_dim}")
        return [float(v) for v in vec]

    def build_obs_payload(self, observation: Mapping[str, Any], instruction: str) -> dict[str, Any]:
        obs = observation["observation"]
        head_rgb = np.asarray(obs["head_camera"]["rgb"], dtype=np.uint8)
        if self.mask_scene:
            # invariant / obs_preprocess.py:164: MUST send zero-filled RGB array, NEVER None!
            head_rgb = np.zeros_like(head_rgb, dtype=np.uint8)

        left_rgb = obs.get("left_camera", {}).get("rgb")
        right_rgb = obs.get("right_camera", {}).get("rgb")
        if self.mask_wrist:
            left_b64 = None
            right_b64 = None
        else:
            left_b64 = _encode_png_b64(left_rgb) if left_rgb is not None else None
            right_b64 = _encode_png_b64(right_rgb) if right_rgb is not None else None

        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "images": {
                "head_camera": _encode_png_b64(head_rgb),
                "left_wrist_camera": left_b64,
                "right_wrist_camera": right_b64,
            },
            "prompt": format_robotwin_prompt(instruction),
        }
        if self.send_state:
            payload["state"] = self._extract_proprio(observation)
        if self.chunk_horizon > 1:
            payload["return_chunk"] = True
            payload["chunk_horizon"] = self.chunk_horizon
        return payload

    def _convert_server_action(self, raw_vec: Sequence[float]) -> np.ndarray:
        arr = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
        if self.action_type == "ee" and arr.shape[0] == 20:
            return eef20d_to_ee16d(arr)
        return arr

    def pop_buffered_action(self) -> np.ndarray:
        if not self._buffer:
            raise IndexError("No buffered action available")
        self.obs_calls_skipped += 1
        return self._buffer.popleft()

    def predict_from_obs(self, observation: Mapping[str, Any], instruction: str) -> np.ndarray:
        self.obs_calls_made += 1
        payload = self.build_obs_payload(observation, instruction)
        response = self._client.predict(payload)
        self.ws_roundtrips += 1

        if "actions" in response and isinstance(response["actions"], list) and len(response["actions"]) > 0:
            chunk = [self._convert_server_action(step_vec) for step_vec in response["actions"][: self.chunk_horizon]]
            self.chunk_hits += 1
            self._buffer.extend(chunk[1:])
            return chunk[0]

        if "action" in response:
            self.single_step_fallbacks += 1
            return self._convert_server_action(response["action"])

        raise RuntimeError(f"Unexpected OpenWAM predict response keys: {sorted(response.keys())}")


QPOS_CONTROL_MODES: tuple[str, ...] = ("official_topp", "fixed_period")


def compute_fixed_period_sim_steps(target_fps: float, timestep: float) -> int:
    """Exact mirror of ``InternW0-release/experiments/robotwin/w0_policy/fixed_clock.py``."""
    fps = float(target_fps)
    dt = float(timestep)
    if not math.isfinite(fps) or fps <= 0.0 or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"target_fps ({fps}) and simulation timestep ({dt}) must be finite and positive")
    count = 1.0 / (fps * dt)
    steps = round(count)
    if steps < 1 or not math.isclose(count, steps, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(
            f"Fixed-period control period 1/({fps}*{dt})={count:.6f} must be an integer number of simulation steps"
        )
    return int(steps)


def scale_step_limit_for_fixed_period(
    original_step_lim: int,
    *,
    target_fps: float,
    reference_fps: Optional[float],
) -> int:
    """Scale RoboTwin ``step_lim`` by ``target_fps / reference_fps`` (e.g. ``25.0 / 12.5 = 2x``)."""
    orig = int(original_step_lim)
    if reference_fps is None:
        return orig
    fps = float(target_fps)
    ref = float(reference_fps)
    if not math.isfinite(fps) or fps <= 0.0 or not math.isfinite(ref) or ref <= 0.0:
        raise ValueError(f"target_fps ({fps}) and reference_fps ({ref}) must be finite and positive")
    return max(1, round(orig * (fps / ref)))


def take_fixed_period_qpos_action(
    task_env: Any,
    action: Any,
    *,
    target_fps: float,
) -> None:
    """Execute one 14-D interval-end joint target on the fixed training clock (bypassing TOPP).

    Mirrors ``InternW0-release/experiments/robotwin/w0_policy/fixed_clock.py:take_fixed_action``
    verbatim: 10 linear-interpolated ``scene.step()`` substeps at ``25 Hz`` (``dt=1/250``),
    gripper clip to ``[0, 1]``, and immediate early-exit on ``check_success()``.
    """
    cmd = np.asarray(action, dtype=np.float64)
    if cmd.shape != (14,) or not np.isfinite(cmd).all():
        raise ValueError(f"Fixed-period qpos controller expects 14 finite joint/gripper values, got shape {cmd.shape}")
    if int(task_env.take_action_cnt) >= int(task_env.step_lim) or bool(getattr(task_env, "eval_success", False)):
        return
    dt = float(task_env.scene.get_timestep())
    steps = compute_fixed_period_sim_steps(float(target_fps), dt)
    start = np.asarray(
        list(task_env.robot.get_left_arm_jointState()) + list(task_env.robot.get_right_arm_jointState()),
        dtype=np.float64,
    )
    if start.shape != (14,) or not np.isfinite(start).all():
        raise ValueError(f"RoboTwin robot must expose 14 finite joint/gripper states, got shape {start.shape}")
    cmd = cmd.copy()
    cmd[[6, 13]] = np.clip(cmd[[6, 13]], 0.0, 1.0)
    if getattr(task_env, "eval_video_path", None) is not None and getattr(task_env, "eval_video_ffmpeg", None) is not None:
        task_env.eval_video_ffmpeg.stdin.write(task_env._get_eval_video_frame().tobytes())
    task_env.take_action_cnt = int(task_env.take_action_cnt) + 1
    velocity = (cmd - start) / (steps * dt)
    for i in range(1, steps + 1):
        point = start + (cmd - start) * (i / steps)
        task_env.robot.set_arm_joints(point[:6], velocity[:6], "left")
        task_env.robot.set_arm_joints(point[7:13], velocity[7:13], "right")
        task_env.robot.set_gripper(float(point[6]), "left")
        task_env.robot.set_gripper(float(point[13]), "right")
        task_env.scene.step()
        task_env._update_render()
        if task_env.check_success():
            task_env.eval_success = True
            task_env.get_obs()
            if (
                getattr(task_env, "eval_video_path", None) is not None
                and getattr(task_env, "eval_video_ffmpeg", None) is not None
            ):
                task_env.eval_video_ffmpeg.stdin.write(task_env._get_eval_video_frame().tobytes())
            break
    if getattr(task_env, "render_freq", 0):
        task_env.viewer.render()


def run_episode_rollout_loop(
    task_env: Any,
    client: ChunkAwareOpenWAMRoboTwinClient,
    *,
    instruction: str,
    skip_intra_chunk_obs: bool = True,
    fast_sim_hooks: bool = False,
    rng_context_factory: Any = None,
    qpos_control_mode: str = "official_topp",
    target_fps: Optional[float] = None,
    step_limit_reference_fps: Optional[float] = None,
    on_chunk_progress: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Any]:
    """Execute one RoboTwin closed-loop episode with ``H=32`` chunking & ``PR #563`` render skip.

    When ``on_chunk_progress`` is provided, calls ``on_chunk_progress(steps, obs_calls_made)``
    once per newly predicted policy chunk (after both policy inference and the chunk's initial
    simulator step complete), refreshing the PR #549 worker heartbeat so healthy long episodes
    never trip false watchdog kills while genuine SAPIEN/cuRobo deadlocks still time out.
    """
    if qpos_control_mode not in QPOS_CONTROL_MODES:
        raise ValueError(f"Unsupported qpos_control_mode {qpos_control_mode!r}; expected one of {QPOS_CONTROL_MODES}")
    use_fixed_period = qpos_control_mode == "fixed_period"
    if use_fixed_period:
        if client.action_type != "qpos":
            raise ValueError(f"fixed_period controller requires action_type='qpos', got {client.action_type!r}")
        if target_fps is None or not math.isfinite(float(target_fps)) or float(target_fps) <= 0.0:
            raise ValueError(f"fixed_period controller requires positive finite target_fps, got {target_fps!r}")

    client.reset()
    success = False
    steps_before = int(getattr(task_env, "take_action_cnt", 0))
    obs_made_0 = client.obs_calls_made
    obs_skipped_0 = client.obs_calls_skipped
    ws_0 = client.ws_roundtrips
    last_reported_ws = ws_0

    def _ctx():
        return contextlib.nullcontext() if rng_context_factory is None else rng_context_factory()

    orig_step_lim = int(task_env.step_lim)
    if use_fixed_period:
        task_env.step_lim = scale_step_limit_for_fixed_period(
            orig_step_lim,
            target_fps=float(target_fps),
            reference_fps=step_limit_reference_fps,
        )

    try:
        while int(task_env.take_action_cnt) < int(task_env.step_lim):
            if skip_intra_chunk_obs and client.has_buffered_action():
                action = client.pop_buffered_action()
                with _ctx(), intra_chunk_render_skip(task_env, enabled=True):
                    if use_fixed_period:
                        take_fixed_period_qpos_action(task_env, action, target_fps=float(target_fps))
                    else:
                        task_env.take_action(action, action_type=client.action_type)
            else:
                with _ctx():
                    observation = task_env.get_obs()
                action = client.predict_from_obs(observation, instruction)
                with _ctx(), intra_chunk_render_skip(task_env, enabled=bool(fast_sim_hooks)):
                    if use_fixed_period:
                        take_fixed_period_qpos_action(task_env, action, target_fps=float(target_fps))
                    else:
                        task_env.take_action(action, action_type=client.action_type)
            if on_chunk_progress is not None and client.ws_roundtrips > last_reported_ws:
                last_reported_ws = client.ws_roundtrips
                on_chunk_progress(
                    int(getattr(task_env, "take_action_cnt", 0)) - steps_before,
                    client.obs_calls_made - obs_made_0,
                )
            if getattr(task_env, "eval_success", False):
                success = True
                break
    finally:
        if use_fixed_period:
            task_env.step_lim = orig_step_lim

    return {
        "success": bool(success),
        "steps": int(getattr(task_env, "take_action_cnt", 0)) - steps_before,
        "obs_calls_made": client.obs_calls_made - obs_made_0,
        "obs_calls_skipped": client.obs_calls_skipped - obs_skipped_0,
        "ws_roundtrips": client.ws_roundtrips - ws_0,
    }


# ---------------------------------------------------------------------------
# NUMA Launch Plan, Process Groups, Watchdog & Crash-Safe Resume
# ---------------------------------------------------------------------------


def compute_contiguous_mps_gpus(
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str] = (),
) -> str:
    """Return contiguous ``0..max_gpu`` list so NVIDIA MPS keeps 1-to-1 physical GPU ordinals.

    Starting ``nvidia-cuda-mps-control`` with non-contiguous ``CUDA_VISIBLE_DEVICES``
    remaps physical GPUs to dense virtual ordinals starting at ``0`` and can misroute
    worker GPU indices. Exposing ``0..max(policy_gpus U sim_gpus)`` preserves physical
    ordinal identity while SAPIEN workers strip ``CUDA_MPS_PIPE_DIRECTORY`` cleanly.
    """
    all_ids: list[int] = []
    for raw in (*policy_gpus, *sim_gpus):
        all_ids.append(int(str(raw).strip()))
    if not all_ids:
        raise ValueError("At least one GPU ID is required to compute contiguous MPS GPUs")
    if min(all_ids) < 0:
        raise ValueError(f"GPU IDs must be non-negative, got {all_ids}")
    return ",".join(str(i) for i in range(max(all_ids) + 1))


MPS_ENV_KEYS: tuple[str, ...] = (
    "CUDA_MPS_PIPE_DIRECTORY",
    "CUDA_MPS_LOG_DIRECTORY",
    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
)
DEFAULT_EVAL_STEP_LIMIT = 400
CUROBO_RESET_MODES: tuple[str, ...] = ("task_switch", "episode", "none")


def validate_single_gpu_mps_topology(
    *,
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str],
    enable_single_gpu_mps: bool,
    mps_pipe_dir: Optional[str | Path] = None,
    enable_colocated_mps: bool = False,
) -> Optional[str]:
    """Enforce invariant guard: single-GPU inference MPS is ONLY permitted on 1 shared GPU."""
    pg = [str(g).strip() for g in policy_gpus if str(g).strip()]
    sg = [str(g).strip() for g in sim_gpus if str(g).strip()]
    resolved_pipe = (
        str(Path(mps_pipe_dir).expanduser())
        if mps_pipe_dir is not None and str(mps_pipe_dir).strip()
        else None
    )
    if not enable_single_gpu_mps:
        if resolved_pipe is not None and not enable_colocated_mps:
            raise ValueError("--mps-pipe-dir requires --enable-single-gpu-mps")
        return None
    if len(pg) != 1 or len(sg) != 1 or pg != sg:
        raise ValueError(
            "invariant single-GPU MPS guard: --enable-single-gpu-mps requires exactly ONE shared GPU "
            f"(len(policy_gpus) == 1 and policy_gpus == sim_gpus), got policy_gpus={pg!r}, sim_gpus={sg!r}"
        )
    return resolved_pipe


def validate_sim_gpu_mps_topology(
    *,
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str],
    enable_sim_gpu_mps: bool,
    sim_mps_pipe_dir: Optional[str | Path] = None,
    enable_single_gpu_mps: bool = False,
    enable_colocated_mps: bool = False,
) -> Optional[str]:
    """Enforce invariant guard: sim-GPU MPS supports 1 or more sim GPUs strictly disjoint from ``policy_gpus``.

    Designed for arbitrary disjoint policy and simulation GPU counts (e.g. 1+1, 2+2, or M+K)
    (e.g. ``policy=0,1, sim=2,3``), where multiple cuRobo/SAPIEN workers share dedicated
    sim GPUs while policy GPUs remain strictly zero-MPS (all ``CUDA_MPS_*`` stripped in
    ``build_policy_server_env``).
    """
    pg = [str(g).strip() for g in policy_gpus if str(g).strip()]
    sg = [str(g).strip() for g in sim_gpus if str(g).strip()]
    resolved_pipe = (
        str(Path(sim_mps_pipe_dir).expanduser())
        if sim_mps_pipe_dir is not None and str(sim_mps_pipe_dir).strip()
        else None
    )
    if not enable_sim_gpu_mps:
        if resolved_pipe is not None:
            raise ValueError("--sim-mps-pipe-dir requires --enable-sim-gpu-mps")
        return None
    if enable_single_gpu_mps or enable_colocated_mps:
        raise ValueError(
            "invariant MPS guard: --enable-sim-gpu-mps and --enable-single-gpu-mps / --enable-colocated-mps "
            "are mutually exclusive"
        )
    if not sg:
        raise ValueError("invariant sim-GPU MPS guard: sim_gpus must be non-empty")
    seen_ids: set[int] = set()
    for tok in sg:
        try:
            sg_id = int(tok)
        except ValueError as exc:
            raise ValueError(f"invariant sim-GPU MPS guard: sim GPU ID must be a non-negative integer, got {tok!r}") from exc
        if sg_id < 0:
            raise ValueError(f"invariant sim-GPU MPS guard: sim GPU ID must be non-negative, got {sg_id}")
        if sg_id in seen_ids:
            raise ValueError(f"invariant sim-GPU MPS guard: duplicate sim GPU ID {tok!r} in {sg!r}")
        seen_ids.add(sg_id)
    overlap = set(pg) & set(sg)
    if not pg or overlap:
        raise ValueError(
            "invariant sim-GPU MPS guard: --enable-sim-gpu-mps requires sim GPUs "
            f"{sg!r} to be strictly disjoint from policy_gpus={pg!r} "
            "(for shared single-GPU or colocated MPS, use --enable-single-gpu-mps or --enable-colocated-mps)"
        )
    return resolved_pipe


def validate_colocated_mps_topology(
    *,
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str],
    enable_colocated_mps: bool,
    mps_pipe_dir: Optional[str | Path] = None,
    enable_single_gpu_mps: bool = False,
    enable_sim_gpu_mps: bool = False,
    replicas_per_gpu: int = 1,
    allow_colocated_multi_replica: bool = False,
) -> Optional[str]:
    """Enforce invariant guard for co-located MPS across shared policy and simulation GPUs."""
    pg = [str(g).strip() for g in policy_gpus if str(g).strip()]
    sg = [str(g).strip() for g in sim_gpus if str(g).strip()]
    resolved_pipe = (
        str(Path(mps_pipe_dir).expanduser())
        if mps_pipe_dir is not None and str(mps_pipe_dir).strip()
        else None
    )
    if not enable_colocated_mps:
        return None
    if enable_single_gpu_mps or enable_sim_gpu_mps:
        raise ValueError(
            "invariant MPS guard: --enable-colocated-mps is mutually exclusive with "
            "--enable-single-gpu-mps and --enable-sim-gpu-mps"
        )
    if not pg or not sg:
        raise ValueError("invariant colocated MPS guard: policy_gpus and sim_gpus must both be non-empty")
    for tok in (*pg, *sg):
        try:
            gid = int(tok)
        except ValueError as exc:
            raise ValueError(f"invariant colocated MPS guard: GPU ID must be a non-negative integer, got {tok!r}") from exc
        if gid < 0:
            raise ValueError(f"invariant colocated MPS guard: GPU ID must be non-negative, got {gid}")
    overlap = set(pg) & set(sg)
    if overlap and int(replicas_per_gpu) > 1 and not allow_colocated_multi_replica:
        raise ValueError(
            f"invariant colocated MPS guard: requires replicas_per_gpu == 1 on overlapping GPUs {sorted(overlap)} "
            f"(got {replicas_per_gpu})"
        )
    return resolved_pipe


def make_isolated_mps_pipe_dir(
    run_tag: str,
    *,
    base_dir: Path = Path("/tmp"),
) -> tuple[Path, Path]:
    """Return deterministic isolated ``(pipe_dir, log_dir)`` paths for a single-GPU eval MPS daemon."""
    safe_tag = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(run_tag)).strip("_")
    if not safe_tag:
        safe_tag = "robotwin_eval"
    root = Path(base_dir).expanduser()
    return root / f"mps-{safe_tag}-pipe", root / f"mps-{safe_tag}-log"


def build_single_gpu_mps_control_commands(
    *,
    gpu_id: str,
    pipe_dir: str | Path,
    log_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Build start/stop group snippets and env dict for an isolated single-GPU inference MPS daemon."""
    gid = str(gpu_id).strip()
    if not gid or "," in gid:
        raise ValueError(f"Expected a single GPU ID for single-GPU MPS control, got {gpu_id!r}")
    pdir = Path(pipe_dir).expanduser()
    ldir = Path(log_dir).expanduser() if log_dir is not None else Path(f"{pdir}-log")
    contig = compute_contiguous_mps_gpus([gid], [gid])
    env = {
        "CUDA_VISIBLE_DEVICES": contig,
        "CUDA_MPS_PIPE_DIRECTORY": str(pdir),
        "CUDA_MPS_LOG_DIRECTORY": str(ldir),
    }
    return {
        "gpu_id": gid,
        "contiguous_gpus": contig,
        "pipe_dir": str(pdir),
        "log_dir": str(ldir),
        "env": env,
        "start_cmd": ["nvidia-cuda-mps-control", "-d"],
        "stop_cmd": ["nvidia-cuda-mps-control"],
        "stop_stdin": "quit\n",
    }


def build_sim_gpu_mps_control_commands(
    *,
    sim_gpu: Optional[str] = None,
    sim_gpus: Optional[Sequence[str]] = None,
    pipe_dir: str | Path,
    log_dir: Optional[str | Path] = None,
    policy_gpus: Sequence[str] = (),
) -> dict[str, Any]:
    """Build start/stop commands & env for an isolated disjoint sim-GPU CUDA MPS daemon.

    Supports either a single ``sim_gpu="1"`` (legacy) or a sequence ``sim_gpus=["1","2","3","4","5"]``.
    Daemon exposes contiguous ``0..max(sim_gpus)`` so every sim worker keeps 1-to-1 physical GPU
    ordinal identity for BOTH cuRobo (CUDA MPS) and SAPIEN (Vulkan), while all policy servers strip
    ``CUDA_MPS_*`` cleanly.
    """
    if sim_gpus is not None:
        sg = [str(g).strip() for g in sim_gpus if str(g).strip()]
        if not sg:
            raise ValueError(f"Expected non-empty sim_gpus for sim-GPU MPS control, got {sim_gpus!r}")
    elif sim_gpu is not None:
        gid = str(sim_gpu).strip()
        if not gid or "," in gid:
            raise ValueError(f"Expected a single sim GPU ID for sim-GPU MPS control, got {sim_gpu!r}")
        sg = [gid]
    else:
        raise ValueError("Either sim_gpu or sim_gpus must be provided")

    for tok in sg:
        try:
            gid_int = int(tok)
        except ValueError as exc:
            raise ValueError(f"Expected a non-negative integer sim GPU ID, got {tok!r}") from exc
        if gid_int < 0:
            raise ValueError(f"Expected a non-negative sim GPU ID, got {gid_int}")
    pg = [str(g).strip() for g in policy_gpus if str(g).strip()]
    overlap = set(sg) & set(pg)
    if overlap:
        raise ValueError(
            f"invariant sim-GPU MPS guard: sim_gpus={sg!r} overlaps policy_gpus={pg!r}; "
            "use build_single_gpu_mps_control_commands() or build_colocated_mps_control_commands() instead"
        )
    pdir = Path(pipe_dir).expanduser()
    ldir = Path(log_dir).expanduser() if log_dir is not None else Path(f"{pdir}-log")
    contig = compute_contiguous_mps_gpus(sg, sg)
    env = {
        "CUDA_VISIBLE_DEVICES": contig,
        "CUDA_MPS_PIPE_DIRECTORY": str(pdir),
        "CUDA_MPS_LOG_DIRECTORY": str(ldir),
    }
    return {
        "sim_gpu": sg[0] if len(sg) == 1 else ",".join(sg),
        "sim_gpus": sg,
        "contiguous_gpus": contig,
        "pipe_dir": str(pdir),
        "log_dir": str(ldir),
        "policy_strips_mps": True,
        "sim_worker_cuda_visible_devices": sg[0] if len(sg) == 1 else ",".join(sg),
        "env": env,
        "start_cmd": ["nvidia-cuda-mps-control", "-d"],
        "stop_cmd": ["nvidia-cuda-mps-control"],
        "stop_stdin": "quit\n",
    }


def build_colocated_mps_control_commands(
    *,
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str],
    pipe_dir: str | Path,
    log_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Build start/stop commands & env for an isolated full-eval co-located CUDA MPS daemon."""
    pg = [str(g).strip() for g in policy_gpus if str(g).strip()]
    sg = [str(g).strip() for g in sim_gpus if str(g).strip()]
    if not pg or not sg:
        raise ValueError("policy_gpus and sim_gpus must both be non-empty")
    pdir = Path(pipe_dir).expanduser()
    ldir = Path(log_dir).expanduser() if log_dir is not None else Path(f"{pdir}-log")
    contig = compute_contiguous_mps_gpus(pg, sg)
    env = {
        "CUDA_VISIBLE_DEVICES": contig,
        "CUDA_MPS_PIPE_DIRECTORY": str(pdir),
        "CUDA_MPS_LOG_DIRECTORY": str(ldir),
    }
    return {
        "policy_gpus": pg,
        "sim_gpus": sg,
        "contiguous_gpus": contig,
        "pipe_dir": str(pdir),
        "log_dir": str(ldir),
        "env": env,
        "start_cmd": ["nvidia-cuda-mps-control", "-d"],
        "stop_cmd": ["nvidia-cuda-mps-control"],
        "stop_stdin": "quit\n",
    }


def _validate_mps_thread_pct(pct: Optional[int]) -> Optional[str]:
    if pct is None:
        return None
    val = int(pct)
    if val < 1 or val > 100:
        raise ValueError(f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE must be in [1, 100], got {pct!r}")
    return str(val)


def build_policy_server_env(
    base_env: Mapping[str, str],
    *,
    policy_gpu: str,
    strip_mps: bool = False,
    mps_pipe_dir: Optional[str | Path] = None,
    mps_active_thread_pct: Optional[int] = None,
    clear_mps_thread_pct: bool = False,
) -> dict[str, str]:
    """Build policy server env pinned to ``policy_gpu`` (stripping MPS vars in zero-MPS mode)."""
    env = dict(base_env)
    if strip_mps:
        for key in MPS_ENV_KEYS:
            env.pop(key, None)
    else:
        if mps_pipe_dir is not None and bool(str(mps_pipe_dir).strip()):
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(Path(mps_pipe_dir).expanduser())
        pct_str = _validate_mps_thread_pct(mps_active_thread_pct)
        if pct_str is not None:
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = pct_str
        elif clear_mps_thread_pct:
            env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    env.update(REQUIRED_WORKER_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(policy_gpu)
    return env


def build_sim_worker_env(
    base_env: Mapping[str, str],
    *,
    sim_gpu: str,
    preserve_mps: bool = False,
    mps_pipe_dir: Optional[str | Path] = None,
    mps_active_thread_pct: Optional[int] = None,
    clear_mps_thread_pct: bool = False,
) -> dict[str, str]:
    """Build SAPIEN/cuRobo worker env pinned to ``sim_gpu``."""
    env = dict(base_env)
    env.update(REQUIRED_WORKER_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(sim_gpu)
    if preserve_mps:
        if mps_pipe_dir is not None and bool(str(mps_pipe_dir).strip()):
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(Path(mps_pipe_dir).expanduser())
        pct_str = _validate_mps_thread_pct(mps_active_thread_pct)
        if pct_str is not None:
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = pct_str
        elif clear_mps_thread_pct:
            env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    else:
        for key in MPS_ENV_KEYS:
            env.pop(key, None)
    return env


# ---------------------------------------------------------------------------
# Socket-Aligned NUMA CPU Affinity & Crash-Safe Dynamic Work-Stealing Queue
# ---------------------------------------------------------------------------


def parse_cpulist(cpulist: str) -> set[int]:
    """Parse Linux cpulist string (e.g. ``0-31,64-95``) into sorted CPU indices."""
    cpus: set[int] = set()
    for raw_tok in str(cpulist).split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid CPU range {tok!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(tok))
    return cpus


def format_cpulist(cpus: Iterable[int]) -> str:
    """Format sorted CPU indices into compact Linux cpulist ranges (e.g. ``0-31,64-95``)."""
    vals = sorted({int(c) for c in cpus})
    if not vals:
        return ""
    ranges: list[str] = []
    start = prev = vals[0]
    for c in vals[1:]:
        if c == prev + 1:
            prev = c
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def _gpu_bdf_for_ordinal(
    gpu_idx: int,
    *,
    proc_driver_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> Optional[str]:
    if not proc_driver_root.is_dir():
        return None
    dirs = sorted(p for p in proc_driver_root.iterdir() if p.is_dir())
    if not dirs:
        return None
    for d in dirs:
        info_path = d / "information"
        try:
            text = info_path.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Device Minor:\s*(\d+)", text)
            if m and int(m.group(1)) == int(gpu_idx):
                return d.name.lower()
        except OSError:
            pass
    if 0 <= int(gpu_idx) < len(dirs):
        return dirs[int(gpu_idx)].name.lower()
    return None


def resolve_gpu_socket_cpus(
    gpu_id: str | int,
    *,
    mode: str = "auto",
    sysfs_root: Path = Path("/sys"),
    proc_driver_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> Optional[str]:
    """Resolve socket-aligned (or strict NUMA-node) Linux cpulist for a physical GPU ordinal.

    On multi-socket / multi-NUMA hosts, ``mode='auto'`` or
    ``'socket'`` expands from the GPU's PCIe ``numa_node`` to ALL sibling CPUs sharing the same
    ``physical_package_id`` across all detected GPUs and CPU sockets,
    preventing half of the socket's CPU cores from idling!
    """
    eff_mode = str(mode).strip().lower()
    if eff_mode not in NUMA_PIN_MODES:
        raise ValueError(f"Unsupported numa_pin mode {mode!r}; expected one of {NUMA_PIN_MODES}")
    if eff_mode == "off":
        return None
    try:
        gid = int(str(gpu_id).strip())
    except ValueError:
        return None

    bdf = _gpu_bdf_for_ordinal(gid, proc_driver_root=proc_driver_root)
    if bdf is not None:
        numa_file = sysfs_root / "bus" / "pci" / "devices" / bdf / "numa_node"
        try:
            numa_node = int(numa_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            numa_node = -1
        if numa_node >= 0:
            node_cpulist_file = sysfs_root / "devices" / "system" / "node" / f"node{numa_node}" / "cpulist"
            try:
                node_cpus = parse_cpulist(node_cpulist_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                node_cpus = set()
            if node_cpus:
                if eff_mode == "strict":
                    return format_cpulist(node_cpus)
                first_cpu = min(node_cpus)
                pkg_file = sysfs_root / "devices" / "system" / "cpu" / f"cpu{first_cpu}" / "topology" / "physical_package_id"
                try:
                    pkg_id = pkg_file.read_text(encoding="utf-8").strip()
                except OSError:
                    pkg_id = None
                if pkg_id is not None:
                    socket_cpus: set[int] = set()
                    cpu_root = sysfs_root / "devices" / "system" / "cpu"
                    if cpu_root.is_dir():
                        for cdir in cpu_root.iterdir():
                            if not cdir.name.startswith("cpu") or not cdir.name[3:].isdigit():
                                continue
                            c_pkg = cdir / "topology" / "physical_package_id"
                            try:
                                if c_pkg.read_text(encoding="utf-8").strip() == pkg_id:
                                    socket_cpus.add(int(cdir.name[3:]))
                            except OSError:
                                pass
                    if socket_cpus:
                        return format_cpulist(socket_cpus)
                return format_cpulist(node_cpus)

    # When sysfs/proc cannot expose PCIe NUMA topology, skip pinning instead of assuming a fixed host layout.
    return None


def _gpu_socket_index(
    gpu_id: str | int,
    *,
    sysfs_root: Path = Path("/sys"),
    proc_driver_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> int:
    cpulist = resolve_gpu_socket_cpus(gpu_id, mode="socket", sysfs_root=sysfs_root, proc_driver_root=proc_driver_root)
    if cpulist:
        cpus = parse_cpulist(cpulist)
        if cpus:
            return 0 if min(cpus) == 0 else 1
    return 0


def apply_cpu_affinity(cpulist: Optional[str]) -> Optional[set[int]]:
    """Bind current process CPU affinity to ``cpulist`` (intersected with allowed cpuset)."""
    if not cpulist or not hasattr(os, "sched_setaffinity"):
        return None
    desired = parse_cpulist(cpulist)
    if not desired:
        return None
    try:
        allowed = os.sched_getaffinity(0)
        target = desired & allowed if allowed else desired
        if target:
            os.sched_setaffinity(0, target)
            return target
    except OSError:
        pass
    return None


def _assign_sim_workers_to_slots(
    *,
    all_slots: Sequence[Mapping[str, Any]],
    policy_gpus: Sequence[str],
    sim_gpus: Sequence[str],
    clients_per_server: int,
    workers_per_sim_gpu: Optional[int],
    shared_gpu_workers: Optional[int],
) -> list[dict[str, Any]]:
    """Assign sim worker shards across ``sim_gpus`` and route each to a socket-local policy slot."""
    pg_set = {str(g).strip() for g in policy_gpus if str(g).strip()}
    sg_list = [str(g).strip() for g in sim_gpus if str(g).strip()]
    workers: list[dict[str, Any]] = []

    if workers_per_sim_gpu is None and shared_gpu_workers is None:
        if len(sg_list) <= len(policy_gpus):
            for _c in range(int(clients_per_server)):
                for slot in all_slots:
                    workers.append({"slot": slot, "sim_gpu": str(slot["sim_gpu"])})
            return workers
        # Spread len(all_slots) * clients_per_server workers across all sim_gpus
        total_w = len(all_slots) * int(clients_per_server)
        per_sg_counts: dict[str, int] = {sg: total_w // len(sg_list) for sg in sg_list}
        for i in range(total_w % len(sg_list)):
            per_sg_counts[sg_list[i]] += 1
        sim_seq = [sg for sg in sg_list for _ in range(per_sg_counts[sg])]
    else:
        default_w = int(workers_per_sim_gpu) if workers_per_sim_gpu is not None else int(clients_per_server)
        sim_seq = []
        for sg in sg_list:
            cnt = int(shared_gpu_workers) if (shared_gpu_workers is not None and sg in pg_set) else default_w
            if cnt < 0:
                raise ValueError(f"Worker count per sim GPU must be >= 0, got {cnt} for GPU {sg!r}")
            sim_seq.extend([sg] * cnt)
        if not sim_seq:
            raise ValueError("Resolved total worker count is 0; increase --workers-per-sim-gpu or --shared-gpu-workers")

    slot_loads = [0] * len(all_slots)
    slot_sockets = [_gpu_socket_index(str(slot["policy_gpu"])) for slot in all_slots]
    for sg in sim_seq:
        sg_sock = _gpu_socket_index(sg)
        local_idxs = [i for i, sock in enumerate(slot_sockets) if sock == sg_sock]
        cand_idxs = local_idxs if local_idxs else list(range(len(all_slots)))
        best_idx = min(cand_idxs, key=lambda idx: (slot_loads[idx], idx))
        slot_loads[best_idx] += 1
        workers.append({"slot": all_slots[best_idx], "sim_gpu": sg})
    return workers


@contextlib.contextmanager
def _queue_flock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def build_dynamic_queue_blocks(
    jobs: Sequence[Mapping[str, Any]],
    *,
    completed_keys: set[tuple[str, str, int]],
    step_limits: Mapping[str, int],
    block_size: int = DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE,
    default_step_lim: int = DEFAULT_EVAL_STEP_LIMIT,
) -> list[dict[str, Any]]:
    """Filter completed episodes, slice each ``(task, group)`` into contiguous blocks, and sort LPT."""
    bsize = max(1, int(block_size))
    by_unit: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for j in jobs:
        key = (str(j["group"]), str(j["task"]), int(j["episode"]))
        if key in completed_keys:
            continue
        by_unit.setdefault((str(j["task"]), str(j["group"])), []).append(dict(j))

    raw_blocks: list[tuple[int, str, str, int, list[dict[str, Any]]]] = []
    for (task_name, group_name), unit_jobs in sorted(by_unit.items()):
        unit_jobs.sort(key=lambda item: int(item["episode"]))
        lim = int(step_limits.get(task_name, default_step_lim))
        if lim <= 0:
            lim = default_step_lim
        for start in range(0, len(unit_jobs), bsize):
            chunk = unit_jobs[start : start + bsize]
            raw_blocks.append((lim, task_name, group_name, int(chunk[0]["episode"]), chunk))

    # LPT order: longest step_lim tasks first so tail stragglers finish cleanly
    raw_blocks.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    blocks: list[dict[str, Any]] = []
    for idx, (lim, task_name, group_name, _first_ep, chunk) in enumerate(raw_blocks):
        blocks.append(
            {
                "block_id": idx,
                "task": task_name,
                "group": group_name,
                "step_lim": lim,
                "status": "pending",
                "owner": None,
                "jobs": chunk,
            }
        )
    return blocks


def initialize_dynamic_queue(
    queue_path: Path,
    lock_path: Path,
    blocks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Initialize crash-safe dynamic work queue JSON under ``fcntl.flock``."""
    payload = {
        "version": 1,
        "total_blocks": len(blocks),
        "total_jobs": sum(len(b.get("jobs", ())) for b in blocks),
        "blocks": [dict(b) for b in blocks],
    }
    with _queue_flock(lock_path):
        _atomic_write_json(queue_path, payload)
    return payload


def claim_next_queue_block(
    queue_path: Path,
    lock_path: Path,
    *,
    worker_id: str,
    preferred_task: Optional[str] = None,
    completed_keys: Iterable[tuple[str, str, int]] = (),
) -> Optional[dict[str, Any]]:
    """Claim next task-affinity or LPT block under ``fcntl.flock`` (crash & recycle safe).

    1. Re-yields any unfinished jobs in an ``in_progress`` block already owned by ``worker_id``
       (so ``worker_max_episodes`` recycles or crash respawns never lose mid-block episodes).
    2. Otherwise picks the highest-priority ``pending`` block matching ``preferred_task``
       (keeping ``SingleActiveTaskEnvManager`` hot).
    3. Otherwise steals the highest-priority ``pending`` block globally (LPT order).
    """
    done_set = set(completed_keys)

    def _remaining_jobs(blk: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [
            dict(j)
            for j in blk.get("jobs", ())
            if (str(j["group"]), str(j["task"]), int(j["episode"])) not in done_set
        ]

    with _queue_flock(lock_path):
        state = json.loads(queue_path.read_text(encoding="utf-8"))
        blocks: list[dict[str, Any]] = list(state.get("blocks", ()))
        dirty = False
        chosen: Optional[dict[str, Any]] = None

        # 1. Reclaim own in_progress block after recycle / crash respawn
        for blk in blocks:
            if blk.get("status") == "in_progress" and blk.get("owner") == worker_id:
                rem = _remaining_jobs(blk)
                if rem:
                    blk["jobs"] = rem
                    chosen = copy.deepcopy(blk)
                    dirty = True
                    break
                blk["status"] = "done"
                dirty = True

        # 2. Task-affinity pending block
        if chosen is None and preferred_task:
            for blk in blocks:
                if blk.get("status") == "pending" and blk.get("task") == preferred_task:
                    rem = _remaining_jobs(blk)
                    if not rem:
                        blk["status"] = "done"
                        dirty = True
                        continue
                    blk["jobs"] = rem
                    blk["status"] = "in_progress"
                    blk["owner"] = worker_id
                    chosen = copy.deepcopy(blk)
                    dirty = True
                    break

        # 3. Global LPT pending block
        if chosen is None:
            for blk in blocks:
                if blk.get("status") == "pending":
                    rem = _remaining_jobs(blk)
                    if not rem:
                        blk["status"] = "done"
                        dirty = True
                        continue
                    blk["jobs"] = rem
                    blk["status"] = "in_progress"
                    blk["owner"] = worker_id
                    chosen = copy.deepcopy(blk)
                    dirty = True
                    break

        if dirty:
            state["blocks"] = blocks
            _atomic_write_json(queue_path, state)
        return chosen


def complete_queue_block(
    queue_path: Path,
    lock_path: Path,
    *,
    block_id: int,
    worker_id: str,
) -> None:
    """Mark ``block_id`` owned by ``worker_id`` as ``done`` under ``fcntl.flock``."""
    with _queue_flock(lock_path):
        state = json.loads(queue_path.read_text(encoding="utf-8"))
        blocks: list[dict[str, Any]] = list(state.get("blocks", ()))
        changed = False
        for blk in blocks:
            if int(blk.get("block_id", -1)) == int(block_id) and blk.get("owner") == worker_id:
                if blk.get("status") != "done":
                    blk["status"] = "done"
                    changed = True
                break
        if changed:
            state["blocks"] = blocks
            _atomic_write_json(queue_path, state)


def has_pending_queue_blocks(queue_path: Path, lock_path: Path) -> bool:
    """Return True if any ``pending`` block remains in the dynamic queue."""
    with _queue_flock(lock_path):
        state = json.loads(queue_path.read_text(encoding="utf-8"))
        return any(blk.get("status") == "pending" for blk in state.get("blocks", ()))


def load_robotwin_eval_step_limits(
    robotwin_repo: Optional[Path] = None,
    *,
    default_step_lim: int = DEFAULT_EVAL_STEP_LIMIT,
) -> dict[str, int]:
    """Load per-task ``step_lim`` weights from ``RoboTwin2.0-Plus/task_config/_eval_step_limit.yml``."""
    _ = int(default_step_lim)
    if robotwin_repo is None:
        return {}
    cfg_path = Path(robotwin_repo).expanduser() / "task_config" / "_eval_step_limit.yml"
    if not cfg_path.is_file():
        return {}
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for task_name, raw_lim in raw.items():
        try:
            lim = int(raw_lim)
        except (TypeError, ValueError):
            continue
        if lim > 0:
            out[str(task_name)] = lim
    return out


def assign_units_to_shards_lpt(
    grouped_units: Sequence[Sequence[dict[str, Any]]],
    *,
    num_shards: int,
    step_limits: Mapping[str, int],
    default_step_lim: int = DEFAULT_EVAL_STEP_LIMIT,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Deterministic greedy LPT shard assignment weighted by task ``step_lim``.

    Assigns ``(task, group)`` units in descending ``len(unit) * step_lim`` order to the
    least-loaded shard, then orders units inside each shard by ``(task, group)`` so
    task assets stay hot across groups and ``--resume`` job lists remain 100% deterministic.
    """
    n_shards = int(num_shards)
    if n_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards!r}")
    fallback_lim = max(1, int(default_step_lim))
    weighted: list[tuple[int, str, str, list[dict[str, Any]]]] = []
    for unit in grouped_units:
        if not unit:
            continue
        task_name = str(unit[0]["task"])
        group_name = str(unit[0]["group"])
        lim = int(step_limits.get(task_name, fallback_lim))
        if lim <= 0:
            lim = fallback_lim
        weight = len(unit) * lim
        weighted.append((weight, task_name, group_name, list(unit)))

    # Strict deterministic descending-weight sort (tie-break by task, group)
    weighted.sort(key=lambda item: (-item[0], item[1], item[2]))

    shard_loads = [0] * n_shards
    shard_unit_counts = [0] * n_shards
    shard_buckets: list[list[tuple[str, str, list[dict[str, Any]]]]] = [[] for _ in range(n_shards)]

    for weight, task_name, group_name, unit in weighted:
        target_sid = min(range(n_shards), key=lambda sid: (shard_loads[sid], shard_unit_counts[sid], sid))
        shard_buckets[target_sid].append((task_name, group_name, unit))
        shard_loads[target_sid] += weight
        shard_unit_counts[target_sid] += 1

    shard_jobs: list[list[dict[str, Any]]] = []
    for bucket in shard_buckets:
        bucket.sort(key=lambda item: (item[0], item[1]))
        flat: list[dict[str, Any]] = []
        for _task_name, _group_name, unit in bucket:
            flat.extend(unit)
        shard_jobs.append(flat)

    mean_load = (sum(shard_loads) / n_shards) if n_shards else 0.0
    max_load = max(shard_loads) if shard_loads else 0
    min_load = min(shard_loads) if shard_loads else 0
    skew_pct = ((max_load - mean_load) / mean_load * 100.0) if mean_load > 0.0 else 0.0
    max_to_min_ratio = (max_load / min_load) if min_load > 0 else (1.0 if max_load == 0 else float("inf"))
    stats = {
        "shard_step_limit_loads": shard_loads,
        "mean_load": mean_load,
        "max_load": max_load,
        "min_load": min_load,
        "skew_pct": round(skew_pct, 4),
        "max_to_min_ratio": round(max_to_min_ratio, 6) if math.isfinite(max_to_min_ratio) else None,
    }
    return shard_jobs, stats


def make_curobo_planner_cache_key(
    *,
    yml_path: str | Path,
    robot_origion_pose: Any,
    active_joints_name: Sequence[str],
    all_joints: Sequence[str],
    pose_decimals: int = 6,
) -> tuple[str, tuple[float, ...], tuple[str, ...], tuple[str, ...]]:
    """Strict isolation key for process-wide ``CuroboPlanner`` singleton sharing."""
    resolved_yml = str(Path(yml_path).expanduser().resolve())
    p_vals = tuple(
        round(float(x), int(pose_decimals))
        for x in np.asarray(robot_origion_pose.p, dtype=np.float64).reshape(-1)
    )
    q_vals = tuple(
        round(float(x), int(pose_decimals))
        for x in np.asarray(robot_origion_pose.q, dtype=np.float64).reshape(-1)
    )
    return (
        resolved_yml,
        p_vals + q_vals,
        tuple(str(j) for j in active_joints_name),
        tuple(str(j) for j in all_joints),
    )


def install_fast_curobo_planner_patch(
    planner_module: Optional[Any] = None,
    *,
    lazy_batch: bool = True,
    shared_planner: bool = True,
) -> dict[str, Any]:
    """Runtime monkeypatch on ``envs.robot.planner.CuroboPlanner`` (ZERO edits to ``RoboTwin2.0-Plus/``).

    - ``lazy_batch=True``: Defers building/warming ``self.motion_gen_batch`` (``batch=ROTATE_NUM=10``,
      never used in closed-loop eval) until the first ``motion_gen_batch`` / ``plan_batch()`` access.
      100% bit-exact for ``plan_path()``; cuts >60% planner VRAM & >50% warmup time.
    - ``shared_planner=True``: Reuses one warmed ``CuroboPlanner`` per worker keyed strictly by
      ``(yml_path, rounded_origin_pose_tuple, tuple(active_joints_name), tuple(all_joints))``
      so multi-task shards share ``(left_planner, right_planner)`` instead of instantiating
      hundreds of duplicate ``MotionGen`` engines.
    """
    if not lazy_batch and not shared_planner:
        return {
            "installed": False,
            "lazy_batch": False,
            "shared_planner": False,
            "registry": {},
            "cache_hits": 0,
            "cache_misses": 0,
            "lazy_batch_inits": 0,
            "resets": 0,
        }

    if planner_module is None:
        import importlib  # noqa: PLC0415

        planner_module = importlib.import_module("envs.robot.planner")

    planner_cls = getattr(planner_module, "CuroboPlanner", None)
    if planner_cls is None:
        return {
            "installed": False,
            "reason": "CuroboPlanner unavailable in planner module",
            "lazy_batch": bool(lazy_batch),
            "shared_planner": bool(shared_planner),
            "registry": {},
            "cache_hits": 0,
            "cache_misses": 0,
            "lazy_batch_inits": 0,
            "resets": 0,
        }

    orig = getattr(planner_cls, "_vr_fast_orig", None)
    if orig is None:
        orig = {
            "new": planner_cls.__new__,
            "init": planner_cls.__init__,
            "has_batch_prop": "motion_gen_batch" in planner_cls.__dict__,
            "batch_prop": planner_cls.__dict__.get("motion_gen_batch"),
        }
        planner_cls._vr_fast_orig = orig

    orig_new = orig["new"]
    orig_init = orig["init"]

    state: dict[str, Any] = {
        "installed": True,
        "lazy_batch": bool(lazy_batch),
        "shared_planner": bool(shared_planner),
        "registry": {},
        "cache_hits": 0,
        "cache_misses": 0,
        "lazy_batch_inits": 0,
        "resets": 0,
    }
    planner_cls._vr_fast_state = state

    def _build_world_config(origin_pose: Any) -> dict[str, Any]:
        return {
            "cuboid": {
                "table": {
                    "dims": [0.7, 2, 0.04],
                    "pose": [
                        origin_pose.p[1],
                        0.0,
                        0.74 - origin_pose.p[2],
                        1,
                        0,
                        0,
                        0.0,
                    ],
                },
            }
        }

    def _init_single_only(
        self: Any,
        robot_origion_pose: Any,
        active_joints_name: Any,
        all_joints: Any,
        yml_path: Any = None,
    ) -> None:
        ta_mod = getattr(planner_module, "ta", None)
        if ta_mod is not None and hasattr(ta_mod, "setup_logging"):
            ta_mod.setup_logging("CRITICAL")
        log_mod = getattr(planner_module, "logger", None)
        if log_mod is not None and hasattr(log_mod, "setup_logger"):
            log_mod.setup_logger(level="error", logger_name="curobo")

        if yml_path is None:
            raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
        self.yml_path = yml_path
        self.robot_origion_pose = robot_origion_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints

        yaml_mod = getattr(planner_module, "yaml", yaml)
        with open(self.yml_path, "r", encoding="utf-8") as fh:
            yml_data = yaml_mod.safe_load(fh)
        self.frame_bias = yml_data["planner"]["frame_bias"]

        world_config = _build_world_config(self.robot_origion_pose)
        mg_cfg = planner_module.MotionGenConfig.load_from_robot_config(
            self.yml_path,
            world_config,
            interpolation_dt=1 / 250,
            num_trajopt_seeds=1,
        )
        self.motion_gen = planner_module.MotionGen(mg_cfg)
        self.motion_gen.warmup()
        self._vr_batch_world_config = world_config
        self._vr_motion_gen_batch = None

    def _patched_new(
        cls: type,
        robot_origion_pose: Any,
        active_joints_name: Any,
        all_joints: Any,
        yml_path: Any = None,
    ) -> Any:
        if shared_planner and yml_path is not None:
            cache_key = make_curobo_planner_cache_key(
                yml_path=yml_path,
                robot_origion_pose=robot_origion_pose,
                active_joints_name=active_joints_name,
                all_joints=all_joints,
            )
            cached = state["registry"].get(cache_key)
            if cached is not None:
                return cached
            inst = orig_new(cls)
            inst._vr_cache_key = cache_key
            inst._vr_initialized = False
            return inst
        inst = orig_new(cls)
        inst._vr_cache_key = None
        inst._vr_initialized = False
        return inst

    def _patched_init(
        self: Any,
        robot_origion_pose: Any,
        active_joints_name: Any,
        all_joints: Any,
        yml_path: Any = None,
    ) -> None:
        if shared_planner and getattr(self, "_vr_initialized", False):
            state["cache_hits"] += 1
            return
        if lazy_batch:
            _init_single_only(self, robot_origion_pose, active_joints_name, all_joints, yml_path=yml_path)
        else:
            orig_init(self, robot_origion_pose, active_joints_name, all_joints, yml_path=yml_path)
        self._vr_initialized = True
        self._vr_last_task_name = None
        if shared_planner:
            cache_key = getattr(self, "_vr_cache_key", None)
            if cache_key is None and yml_path is not None:
                cache_key = make_curobo_planner_cache_key(
                    yml_path=yml_path,
                    robot_origion_pose=robot_origion_pose,
                    active_joints_name=active_joints_name,
                    all_joints=all_joints,
                )
            if cache_key is not None:
                state["registry"][cache_key] = self
            state["cache_misses"] += 1

    if lazy_batch:

        def _get_motion_gen_batch(self: Any) -> Any:
            mg_batch = getattr(self, "_vr_motion_gen_batch", None)
            if mg_batch is None:
                world_cfg = getattr(self, "_vr_batch_world_config", None)
                if world_cfg is None:
                    world_cfg = _build_world_config(self.robot_origion_pose)
                batch_cfg = planner_module.MotionGenConfig.load_from_robot_config(
                    self.yml_path,
                    world_cfg,
                    interpolation_dt=1 / 250,
                    num_trajopt_seeds=1,
                    num_graph_seeds=1,
                )
                mg_batch = planner_module.MotionGen(batch_cfg)
                rotate_num = getattr(getattr(planner_module, "CONFIGS", None), "ROTATE_NUM", 10)
                mg_batch.warmup(batch=rotate_num)
                self._vr_motion_gen_batch = mg_batch
                state["lazy_batch_inits"] += 1
            return mg_batch

        def _set_motion_gen_batch(self: Any, value: Any) -> None:
            self._vr_motion_gen_batch = value

        planner_cls.motion_gen_batch = property(_get_motion_gen_batch, _set_motion_gen_batch)
    else:
        if orig["has_batch_prop"]:
            planner_cls.motion_gen_batch = orig["batch_prop"]
        elif "motion_gen_batch" in planner_cls.__dict__:
            delattr(planner_cls, "motion_gen_batch")

    planner_cls.__new__ = staticmethod(_patched_new)
    planner_cls.__init__ = _patched_init
    return state


def reset_curobo_planners_for_episode(
    task_env: Any,
    *,
    task_name: str,
    mode: str = "task_switch",
    patch_state: Optional[dict[str, Any]] = None,
) -> int:
    """Reset cuRobo ``MotionGen`` buffers & RNG seeds at task/episode boundaries.

    Calls ``motion_gen.reset(reset_seed=True)`` (which is CUDA-Graph safe via in-place
    ``copy_tensor`` / ``_sample_iter[:] = 0`` in ``ParallelMPPI`` and ``graph_planner.reset_buffer``):
    - ``mode='task_switch'`` (default): resets whenever a shared planner switches from a
      different previous ``task_name``, preventing cross-task state leakage while matching
      stock RoboTwin's intra-task episode reuse.
    - ``mode='episode'``: resets before every episode.
    - ``mode='none'``: no-op.
    """
    if mode not in CUROBO_RESET_MODES:
        raise ValueError(f"Unsupported curobo reset mode {mode!r}; expected one of {CUROBO_RESET_MODES}")
    if mode == "none":
        return 0
    robot = getattr(task_env, "robot", None)
    if robot is None:
        return 0
    reset_count = 0
    seen_ids: set[int] = set()
    for attr in ("left_planner", "right_planner"):
        planner = getattr(robot, attr, None)
        if planner is None or id(planner) in seen_ids:
            continue
        seen_ids.add(id(planner))
        prev_task = getattr(planner, "_vr_last_task_name", None)
        should_reset = (mode == "episode") or (
            mode == "task_switch" and prev_task is not None and prev_task != str(task_name)
        )
        if should_reset:
            mg = getattr(planner, "motion_gen", None)
            if mg is not None and hasattr(mg, "reset"):
                mg.reset(reset_seed=True)
                reset_count += 1
            # Reset batch planner ONLY if it was already materialized (never trigger lazy init!)
            mg_batch = getattr(planner, "_vr_motion_gen_batch", None)
            if mg_batch is not None and hasattr(mg_batch, "reset"):
                mg_batch.reset(reset_seed=True)
        planner._vr_last_task_name = str(task_name)
    if patch_state is not None and reset_count:
        patch_state["resets"] = int(patch_state.get("resets", 0)) + reset_count
    return reset_count


def available_ram_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Read host ``MemAvailable`` in GiB from ``/proc/meminfo``."""
    try:
        with Path(meminfo_path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return float("inf")


def partition_server_load_waves(
    staged_slots: Sequence[Mapping[str, Any]],
    load_parallel: int = DEFAULT_LOAD_PARALLEL,
) -> list[list[dict[str, Any]]]:
    """Partition round-robin server slots into load waves (<= ``load_parallel``, max 1/GPU/wave)."""
    cap = max(1, int(load_parallel))
    waves: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    seen_gpus: set[str] = set()
    for slot in staged_slots:
        gpu = str(slot["policy_gpu"])
        if len(current) >= cap or gpu in seen_gpus:
            if current:
                waves.append(current)
            current = []
            seen_gpus = set()
        current.append(dict(slot))
        seen_gpus.add(gpu)
    if current:
        waves.append(current)
    return waves


def _default_ws_ping(host: str, port: int, timeout_s: float = 2.0) -> bool:
    policy_root = _resolve_policy_root()
    if policy_root.is_dir() and str(policy_root) not in sys.path:
        sys.path.insert(0, str(policy_root))
    from benchmarks.utils.transport import WSPolicyClient  # noqa: PLC0415

    cli = WSPolicyClient(f"ws://{host}:{port}", timeout=timeout_s)
    try:
        return cli.ping().get("type") == "pong"
    except Exception:
        return False
    finally:
        cli.close()


def wait_for_server_wave_ready(
    wave_items: Sequence[tuple[Mapping[str, Any], Any, Path]],
    *,
    host: str,
    timeout_s: float = DEFAULT_SERVER_READY_TIMEOUT_S,
    poll_interval: float = 1.0,
    ping_fn: Any = None,
) -> None:
    """Wait until every server in a load wave answers WS ``ping()``, failing fast on crash."""
    probe = _default_ws_ping if ping_fn is None else ping_fn
    pending = {int(slot["slot_id"]): (slot, proc, log_path) for slot, proc, log_path in wave_items}
    deadline = time.monotonic() + float(timeout_s)
    while pending:
        for sid, (slot, proc, log_path) in list(pending.items()):
            rc = proc.poll()
            if rc is not None:
                tail = ""
                if log_path.is_file():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(
                    f"OpenWAM policy server slot {sid} (port={slot['port']}) crashed during startup "
                    f"(rc={rc}, log={log_path}):\n{tail}"
                )
            if probe(host, int(slot["port"])):
                pending.pop(sid, None)
        if not pending:
            return
        if time.monotonic() >= deadline:
            still = [f"slot_{sid}(port={slot['port']})" for sid, (slot, _, _) in pending.items()]
            raise TimeoutError(
                f"Timed out after {timeout_s}s waiting for OpenWAM server wave readiness: {still}"
            )
        time.sleep(float(poll_interval))


def _resolve_policy_root() -> Path:
    env_root = os.environ.get("POLICY_ROOT")
    if env_root:
        cand = Path(env_root).expanduser().resolve()
        if (cand / "openwam").is_dir() or (cand / "benchmarks").is_dir():
            return cand
    for base in (Path.cwd(), *Path(__file__).resolve().parents):
        cand = base / "OpenWAM"
        if (cand / "openwam").is_dir() or (cand / "benchmarks").is_dir():
            return cand
    try:
        common = subprocess.run(
            ["git", "-C", str(Path.cwd()), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        if common:
            base = Path(common)
            if not base.is_absolute():
                base = (Path.cwd() / base).resolve()
            cand = base.parent / "OpenWAM"
            if (cand / "openwam").is_dir() or (cand / "benchmarks").is_dir():
                return cand
    except OSError:
        pass
    return Path.cwd() / "OpenWAM"


def _resolve_runtime_paths(args: argparse.Namespace) -> dict[str, Optional[Path]]:
    """Resolve all CLI paths to absolute ``Path`` objects BEFORE any ``os.chdir(runtime_root)``."""
    def _res(val: Any) -> Optional[Path]:
        if val is None:
            return None
        return Path(val).expanduser().resolve()

    return {
        "robotwin_repo": _res(getattr(args, "robotwin_repo", None)),
        "manifest_dir": _res(getattr(args, "manifest_dir", None)),
        "seed_prefix_dir": _res(getattr(args, "seed_prefix_dir", None)),
        "camera_range_config": _res(getattr(args, "camera_range_config", None)),
        "ckpt_dir": _res(getattr(args, "ckpt_dir", None)),
        "shard_dir": _res(getattr(args, "shard_dir", None)),
        "jobs_json": _res(getattr(args, "jobs_json", None)),
        "dynamic_queue_path": _res(getattr(args, "dynamic_queue_path", None)),
        "dynamic_queue_lock": _res(getattr(args, "dynamic_queue_lock", None)),
    }


def _make_cpu_affinity_preexec(cpulist: Optional[str]) -> Optional[Callable[[], None]]:
    """Build a fork-safe ``preexec_fn`` pinning subprocess affinity to ``cpulist``."""
    if not cpulist or not hasattr(os, "sched_setaffinity"):
        return None
    desired = parse_cpulist(cpulist)
    if not desired:
        return None

    def _apply() -> None:
        try:
            allowed = os.sched_getaffinity(0)
            target = desired & allowed if allowed else desired
            if target:
                os.sched_setaffinity(0, target)
        except OSError:
            pass

    return _apply


def _canonicalize_torch_cuda(seed: int) -> None:
    """Mirror ``OpenWAM/benchmarks/robotwin/eval_policy_wrapper.py:43-58``."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def assign_sim_gpu(
    policy_gpu: str,
    sim_gpus: Sequence[str],
    *,
    policy_index: Optional[int] = None,
) -> str:
    """NUMA-aligned mapping of policy GPU -> SAPIEN/cuRobo GPU (1:1 when co-located, balanced across arbitrary GPUs)."""
    if not sim_gpus:
        raise ValueError("sim_gpus must be non-empty")
    pg_str = str(policy_gpu)
    sim_strs = [str(g) for g in sim_gpus]
    if pg_str in sim_strs:
        return pg_str
    try:
        idx = int(policy_index) if policy_index is not None else int(pg_str)
    except ValueError:
        idx = abs(hash(pg_str))
    sim_socks = [_gpu_socket_index(s) for s in sim_strs]
    if len(set(sim_socks)) > 1:
        pg_sock = _gpu_socket_index(pg_str)
        same_socket = [s for s, sock in zip(sim_strs, sim_socks) if sock == pg_sock]
        if same_socket:
            return same_socket[idx % len(same_socket)]
    return sim_strs[idx % len(sim_strs)]


def resolve_task_list(tasks_arg: str, *, track: str) -> list[str]:
    text = str(tasks_arg).strip()
    if not text or text == "default":
        return list(ROBOTWIN_ALL_50_TASKS if track == TRACK1_NAME else ROBOTWIN_STRATIFIED_20_TASKS)
    if text == "all":
        return list(ROBOTWIN_ALL_50_TASKS)
    if text == "stratified20":
        return list(ROBOTWIN_STRATIFIED_20_TASKS)
    if text == "diag1_screen15":
        return list(ROBOTWIN_DIAG1_SCREEN_15_TASKS)
    p = Path(text)
    if p.is_file():
        items = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            clean = raw.split("#", 1)[0].strip()
            if clean:
                items.append(clean)
        tasks = items
    else:
        tasks = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in ROBOTWIN_ALL_50_TASKS]
    if unknown:
        raise ValueError(f"Unknown RoboTwin task(s): {unknown}")
    return tasks


def resolve_groups(groups_arg: str, *, track: str) -> list[str]:
    if track == TRACK1_NAME:
        return ["demo_camera"]
    text = str(groups_arg).strip()
    if not text or text == "all":
        return list(TRACK2_ALL_GROUPS)
    groups = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in groups if s not in TRACK2_ALL_GROUPS]
    if bad:
        raise ValueError(f"Unknown Track 2 group(s): {bad}; expected subset of {TRACK2_ALL_GROUPS}")
    return groups


def resolve_axes(axes_arg: str) -> list[str]:
    text = str(axes_arg).strip()
    if not text or text == "all":
        return list(TRACK2_AXES)
    axes = [a.strip() for a in text.split(",") if a.strip()]
    bad = [a for a in axes if a not in TRACK2_AXES]
    if bad:
        raise ValueError(f"Unknown Track 2 axis/axes: {bad}; expected subset of {TRACK2_AXES}")
    return axes


def check_ulimit_nofile(min_recommended: int = RECOMMENDED_MIN_NOFILE) -> dict[str, Any]:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {
        "soft": int(soft),
        "hard": int(hard),
        "meets_recommended": bool(soft >= min_recommended or soft == resource.RLIM_INFINITY),
        "recommended": int(min_recommended),
    }


def build_server_command(
    *,
    server_python: str | Path,
    ckpt_spec: CheckpointSpec,
    host: str,
    port: int,
    inference_horizon: int = DEFAULT_INFERENCE_HORIZON,
    compile_enabled: str = "true",
    dit_cache_enabled: str = "true",
    denoise_steps: Optional[int] = None,
    deploy_overrides: Sequence[str] = (),
    max_batch_size: int = 1,
    batch_wait_ms: float = BATCHED_DEFAULT_BATCH_WAIT_MS,
    batch_buckets: Optional[str] = None,
    policy_root: Optional[Path] = None,
    external_server_cmd: Optional[str] = None,
    policy_gpu: str = "0",
    prompt_cache_maxsize: Optional[int] = None,
) -> list[str]:
    """Build OpenWAM policy server command (or expanded external WS bridge server command).

    - ``external_server_cmd`` set: expands ``shlex.split(external_server_cmd)`` per token
      substituting ``{host}``, ``{port}``, ``{gpu}``, ``{ckpt_dir}``, ``{server_python}``,
      and ``{inference_horizon}`` so non-OpenWAM external SOTA WS bridges (e.g.
      ``ext_sota_internw0_bridge.py``) plug directly into staged loading, WS readiness
      gating, and ``os.killpg()`` teardown.
    - ``max_batch_size > 1``: launches OpenWAM's native ``BatchedPolicyServer`` directly via
      ``OpenWAM/scripts/deploy.py`` with ``--max-batch-size``, ``--batch-wait-ms``, optional
      ``--batch-buckets``, and ``optimization.prompt_embed_cache.maxsize`` (defaulting to
      ``BATCHED_DEFAULT_PROMPT_CACHE_MAXSIZE`` when not explicitly overridden).
    - ``max_batch_size == 1``: preserves the legacy ``--server-mode`` wrapper with runtime
      ``install_chunked_predict_on_server`` hook.
    """
    if external_server_cmd:
        fmt_vars = {
            "host": str(host),
            "port": str(int(port)),
            "gpu": str(policy_gpu),
            "ckpt_dir": ckpt_spec.ckpt_dir,
            "server_python": str(server_python),
            "inference_horizon": str(int(inference_horizon)),
        }
        return [tok.format(**fmt_vars) for tok in shlex.split(str(external_server_cmd))]
    for ov in deploy_overrides:
        if "shift_video" in ov or "from_scratch" in ov:
            raise ValueError(
                f"invariant violation: refusing deploy override {ov!r} that would mutate "
                "checkpoint-embedded shift_video or from_scratch!"
            )

    resolved_max_batch = int(max_batch_size)
    if resolved_max_batch <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size!r}")

    if resolved_max_batch > 1:
        ow_root = (
            Path(policy_root).expanduser().resolve()
            if policy_root is not None
            else _resolve_policy_root()
        )
        cmd = [
            str(server_python),
            str(ow_root / "scripts" / "deploy.py"),
            "--ckpt-dir",
            ckpt_spec.ckpt_dir,
            "--device",
            "cuda:0",
            "--host",
            str(host),
            "--port",
            str(int(port)),
            "--inference-mode",
            "sync",
            "--inference-horizon",
            str(int(inference_horizon)),
            "--compile-enabled",
            str(compile_enabled).strip().lower(),
            "--max-batch-size",
            str(resolved_max_batch),
            "--batch-wait-ms",
            str(float(batch_wait_ms)),
        ]
        if batch_buckets:
            cmd.extend(["--batch-buckets", str(batch_buckets)])
        if denoise_steps is not None:
            cmd.extend(["--denoise-steps", str(int(denoise_steps))])
        eff_cache_maxsize = (
            int(prompt_cache_maxsize)
            if prompt_cache_maxsize is not None
            else BATCHED_DEFAULT_PROMPT_CACHE_MAXSIZE
        )
        if eff_cache_maxsize <= 0:
            raise ValueError(f"prompt_cache_maxsize must be positive, got {prompt_cache_maxsize!r}")
        overrides = [str(ov) for ov in deploy_overrides]
        if not any(ov.startswith("optimization.dit_cache.enabled=") for ov in overrides):
            overrides.append(f"optimization.dit_cache.enabled={str(dit_cache_enabled).strip().lower()}")
        if not any(ov.startswith("optimization.prompt_embed_cache.maxsize=") for ov in overrides):
            overrides.append(f"optimization.prompt_embed_cache.maxsize={eff_cache_maxsize}")
        cmd.extend(overrides)
        return cmd

    cmd = [
        str(server_python),
        str(Path(__file__).resolve()),
        "--server-mode",
        "--ckpt-dir",
        ckpt_spec.ckpt_dir,
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--inference-horizon",
        str(int(inference_horizon)),
        "--compile-enabled",
        str(compile_enabled).strip().lower(),
        "--dit-cache-enabled",
        str(dit_cache_enabled).strip().lower(),
    ]
    if denoise_steps is not None:
        cmd.extend(["--denoise-steps", str(int(denoise_steps))])
    legacy_overrides = [str(ov) for ov in deploy_overrides]
    if prompt_cache_maxsize is not None:
        eff_cache_maxsize = int(prompt_cache_maxsize)
        if eff_cache_maxsize <= 0:
            raise ValueError(f"prompt_cache_maxsize must be positive, got {prompt_cache_maxsize!r}")
        if not any(ov.startswith("optimization.prompt_embed_cache.maxsize=") for ov in legacy_overrides):
            legacy_overrides.append(f"optimization.prompt_embed_cache.maxsize={eff_cache_maxsize}")
    for ov in legacy_overrides:
        cmd.extend(["--deploy-override", str(ov)])
    return cmd


def build_robotwin_launch_plan(
    *,
    ckpt_spec: CheckpointSpec,
    track: str,
    tasks: Sequence[str],
    episodes_per_task: int,
    groups: Sequence[str],
    axes: Sequence[str],
    instruction_type: str,
    policy_gpus: Sequence[str] = DEFAULT_POLICY_GPUS,
    replicas_per_gpu: int = 3,
    sim_gpus: Sequence[str] = DEFAULT_SIM_GPUS,
    clients_per_server: int = 1,
    base_port: int = 9100,
    inference_horizon: int = DEFAULT_INFERENCE_HORIZON,
    skip_intra_chunk_obs: bool = True,
    lean_camera: bool = True,
    watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
    load_parallel: int = DEFAULT_LOAD_PARALLEL,
    ram_floor_gib: float = DEFAULT_RAM_FLOOR_GIB,
    load_headroom_gib: float = DEFAULT_LOAD_HEADROOM_GIB,
    compile_enabled: str = "true",
    dit_cache_enabled: str = "true",
    mask_scene: bool = False,
    mask_wrist: bool = False,
    hide_camera_mount: Optional[bool] = None,
    max_batch_size: int = 1,
    batch_wait_ms: float = BATCHED_DEFAULT_BATCH_WAIT_MS,
    batch_buckets: Optional[str] = None,
    allow_shared_render_gpu: bool = False,
    enable_single_gpu_mps: bool = False,
    mps_pipe_dir: Optional[str | Path] = None,
    enable_sim_gpu_mps: bool = False,
    sim_mps_pipe_dir: Optional[str | Path] = None,
    enable_colocated_mps: bool = False,
    allow_colocated_multi_replica: bool = False,
    policy_mps_thread_pct: Optional[int] = None,
    sim_shared_mps_thread_pct: Optional[int] = None,
    workers_per_sim_gpu: Optional[int] = None,
    shared_gpu_workers: Optional[int] = None,
    numa_pin: str = "auto",
    dynamic_queue: bool = False,
    queue_block_size: int = DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE,
    prompt_cache_maxsize: Optional[int] = None,
    fast_sim_hooks: bool = True,
    parallel_dual_arm_plan: bool = False,
    fast_curobo_planner: bool = False,
    lazy_curobo_batch: bool = False,
    shared_curobo_planner: bool = False,
    curobo_reset_mode: str = "task_switch",
    lpt_shards: bool = False,
    robotwin_repo: Optional[Path] = None,
    qpos_control_mode: str = "official_topp",
    target_fps: Optional[float] = None,
    step_limit_reference_fps: Optional[float] = None,
    worker_max_episodes: int = DEFAULT_WORKER_MAX_EPISODES,
    max_vulkan_restarts: int = DEFAULT_MAX_VULKAN_RESTARTS,
) -> dict[str, Any]:
    """Build deterministic NUMA-aligned launch plan & shard assignments for Track 1 or Track 2."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}")
    if int(worker_max_episodes) < 0:
        raise ValueError(f"worker_max_episodes must be >= 0, got {worker_max_episodes!r}")
    if int(max_vulkan_restarts) < 0:
        raise ValueError(f"max_vulkan_restarts must be >= 0, got {max_vulkan_restarts!r}")
    if curobo_reset_mode not in CUROBO_RESET_MODES:
        raise ValueError(f"Unsupported curobo_reset_mode {curobo_reset_mode!r}; expected {CUROBO_RESET_MODES}")
    if qpos_control_mode not in QPOS_CONTROL_MODES:
        raise ValueError(f"Unsupported qpos_control_mode {qpos_control_mode!r}; expected {QPOS_CONTROL_MODES}")
    if qpos_control_mode == "fixed_period":
        if ckpt_spec.client_action_type != "qpos":
            raise ValueError(
                f"--external-qpos-control-mode=fixed_period requires action_type='qpos', "
                f"got {ckpt_spec.client_action_type!r}"
            )
        if target_fps is None or not math.isfinite(float(target_fps)) or float(target_fps) <= 0.0:
            raise ValueError(
                f"--external-qpos-control-mode=fixed_period requires positive finite --external-target-fps, "
                f"got {target_fps!r}"
            )
        if step_limit_reference_fps is not None and (
            not math.isfinite(float(step_limit_reference_fps)) or float(step_limit_reference_fps) <= 0.0
        ):
            raise ValueError(
                f"--external-step-limit-reference-fps must be positive and finite, got {step_limit_reference_fps!r}"
            )
    eff_hide_camera_mount = resolve_hide_camera_mount(track, hide_camera_mount)
    if not policy_gpus or not sim_gpus:
        raise ValueError("policy_gpus and sim_gpus must both be non-empty")
    if int(replicas_per_gpu) <= 0 or int(clients_per_server) <= 0:
        raise ValueError("replicas_per_gpu and clients_per_server must be positive")
    if int(max_batch_size) <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size!r}")
    eff_numa_pin = str(numa_pin).strip().lower()
    if eff_numa_pin not in NUMA_PIN_MODES:
        raise ValueError(f"Unsupported numa_pin mode {numa_pin!r}; expected one of {NUMA_PIN_MODES}")
    if int(queue_block_size) <= 0:
        raise ValueError(f"queue_block_size must be positive, got {queue_block_size!r}")
    _validate_mps_thread_pct(policy_mps_thread_pct)
    _validate_mps_thread_pct(sim_shared_mps_thread_pct)
    if prompt_cache_maxsize is not None and int(prompt_cache_maxsize) <= 0:
        raise ValueError(f"prompt_cache_maxsize must be positive, got {prompt_cache_maxsize!r}")
    resolved_mps_pipe = validate_single_gpu_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_single_gpu_mps=enable_single_gpu_mps,
        mps_pipe_dir=mps_pipe_dir,
        enable_colocated_mps=enable_colocated_mps,
    )
    resolved_sim_mps_pipe = validate_sim_gpu_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_sim_gpu_mps=enable_sim_gpu_mps,
        sim_mps_pipe_dir=sim_mps_pipe_dir,
        enable_single_gpu_mps=enable_single_gpu_mps,
        enable_colocated_mps=enable_colocated_mps,
    )
    resolved_coloc_mps_pipe = validate_colocated_mps_topology(
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        enable_colocated_mps=enable_colocated_mps,
        mps_pipe_dir=mps_pipe_dir,
        enable_single_gpu_mps=enable_single_gpu_mps,
        enable_sim_gpu_mps=enable_sim_gpu_mps,
        replicas_per_gpu=replicas_per_gpu,
        allow_colocated_multi_replica=allow_colocated_multi_replica,
    )
    if enable_colocated_mps:
        resolved_mps_pipe = resolved_coloc_mps_pipe
    eff_allow_shared = bool(allow_shared_render_gpu or enable_single_gpu_mps or enable_colocated_mps)
    overlap = {str(g) for g in policy_gpus} & {str(g) for g in sim_gpus}
    if (
        enable_single_gpu_mps
        or (allow_shared_render_gpu and not enable_colocated_mps)
        or (enable_colocated_mps and overlap and not allow_colocated_multi_replica)
    ) and int(replicas_per_gpu) > 1:
        raise ValueError(
            f"--allow-shared-render-gpu / --enable-single-gpu-mps / overlapping --enable-colocated-mps "
            f"requires replicas_per_gpu == 1 (got {replicas_per_gpu}) to prevent multi-replica VRAM and SAPIEN Vulkan collision"
        )
    if overlap and not eff_allow_shared:
        raise ValueError(f"invariant isolation violation: policy_gpus and sim_gpus overlap on {sorted(overlap)}")
    if int(episodes_per_task) <= 0:
        raise ValueError(f"episodes_per_task must be > 0, got {episodes_per_task}")
    if int(watchdog_timeout_s) <= 0:
        raise ValueError(f"watchdog_timeout_s must be > 0, got {watchdog_timeout_s}")

    eff_lazy_batch = bool(fast_curobo_planner or lazy_curobo_batch)
    eff_shared_planner = bool(fast_curobo_planner or shared_curobo_planner)

    # Build server slots round-robin per GPU for staged loading
    slots_by_gpu: dict[str, list[dict[str, Any]]] = {}
    all_slots: list[dict[str, Any]] = []
    slot_id = 0
    for pg_idx, gpu in enumerate(policy_gpus):
        sgpu = assign_sim_gpu(gpu, sim_gpus, policy_index=pg_idx)
        for rep in range(int(replicas_per_gpu)):
            slot = {
                "slot_id": slot_id,
                "policy_gpu": str(gpu),
                "replica_idx": rep,
                "port": int(base_port) + slot_id,
                "sim_gpu": sgpu,
                "cpu_affinity": resolve_gpu_socket_cpus(gpu, mode=eff_numa_pin),
            }
            slots_by_gpu.setdefault(str(gpu), []).append(slot)
            all_slots.append(slot)
            slot_id += 1

    staged_order: list[dict[str, Any]] = []
    depth = max(len(v) for v in slots_by_gpu.values())
    for level in range(depth):
        for gpu in policy_gpus:
            items = slots_by_gpu[str(gpu)]
            if level < len(items):
                staged_order.append(items[level])

    # Expand jobs: one job = (group, task, episode_idx, axis)
    jobs: list[dict[str, Any]] = []
    eff_groups = ["demo_camera"] if track == TRACK1_NAME else list(groups)
    for group in eff_groups:
        for task in tasks:
            for ep in range(int(episodes_per_task)):
                axis = (
                    "demo_camera"
                    if track == TRACK1_NAME
                    else ("normal" if group == "normal" else resolve_track2_episode_axis(ep, axes))
                )
                jobs.append({"group": group, "task": task, "episode": ep, "axis": axis})

    worker_assignments = _assign_sim_workers_to_slots(
        all_slots=all_slots,
        policy_gpus=policy_gpus,
        sim_gpus=sim_gpus,
        clients_per_server=clients_per_server,
        workers_per_sim_gpu=workers_per_sim_gpu,
        shared_gpu_workers=shared_gpu_workers,
    )
    num_shards = len(worker_assignments)
    grouped_units: list[list[dict[str, Any]]] = []
    by_unit: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for j in jobs:
        by_unit.setdefault((j["task"], j["group"]), []).append(j)
    for k in sorted(by_unit.keys()):
        grouped_units.append(by_unit[k])

    step_limits = load_robotwin_eval_step_limits(robotwin_repo)
    queue_blocks: list[dict[str, Any]] = []
    if dynamic_queue:
        queue_blocks = build_dynamic_queue_blocks(
            jobs,
            completed_keys=set(),
            step_limits=step_limits,
            block_size=int(queue_block_size),
            default_step_lim=DEFAULT_EVAL_STEP_LIMIT,
        )
        shard_jobs = [[] for _ in range(num_shards)]
        shard_step_loads = [0] * num_shards
        shard_load_skew_pct = 0.0
    elif lpt_shards:
        shard_jobs, lpt_stats = assign_units_to_shards_lpt(
            grouped_units,
            num_shards=num_shards,
            step_limits=step_limits,
            default_step_lim=DEFAULT_EVAL_STEP_LIMIT,
        )
        shard_step_loads = lpt_stats["shard_step_limit_loads"]
        shard_load_skew_pct = float(lpt_stats["skew_pct"])
    else:
        shard_jobs = [[] for _ in range(num_shards)]
        # Group by (task, group) round-robin so workers keep task assets warm across episodes.
        for u_idx, unit in enumerate(grouped_units):
            shard_jobs[u_idx % num_shards].extend(unit)
        shard_step_loads = [
            sum(int(step_limits.get(str(j["task"]), DEFAULT_EVAL_STEP_LIMIT)) for j in sjobs)
            for sjobs in shard_jobs
        ]
        mean_ld = (sum(shard_step_loads) / num_shards) if num_shards else 0.0
        max_ld = max(shard_step_loads) if shard_step_loads else 0
        shard_load_skew_pct = round(((max_ld - mean_ld) / mean_ld * 100.0), 4) if mean_ld > 0.0 else 0.0

    client_shards: list[dict[str, Any]] = []
    for sid, w_assign in enumerate(worker_assignments):
        slot = w_assign["slot"]
        sgpu = str(w_assign["sim_gpu"])
        client_shards.append(
            {
                "shard_id": sid,
                "server_slot_id": slot["slot_id"],
                "policy_gpu": slot["policy_gpu"],
                "port": slot["port"],
                "sim_gpu": sgpu,
                "cpu_affinity": resolve_gpu_socket_cpus(sgpu, mode=eff_numa_pin),
                "num_episodes": len(shard_jobs[sid]),
                "step_limit_load": int(shard_step_loads[sid]),
            }
        )

    any_mps = bool(enable_single_gpu_mps or enable_sim_gpu_mps or enable_colocated_mps)
    zero_mps = False if any_mps else bool(int(max_batch_size) > 1 or allow_shared_render_gpu)
    sim_mps_contig = compute_contiguous_mps_gpus(sim_gpus, sim_gpus) if enable_sim_gpu_mps else None
    coloc_mps_contig = compute_contiguous_mps_gpus(policy_gpus, sim_gpus) if enable_colocated_mps else None
    if enable_sim_gpu_mps:
        mps_contig = sim_mps_contig
    elif enable_colocated_mps:
        mps_contig = coloc_mps_contig
    elif zero_mps:
        mps_contig = None
    else:
        mps_contig = compute_contiguous_mps_gpus(policy_gpus, sim_gpus)
    policy_strips_mps = (
        True
        if enable_sim_gpu_mps
        else ((not overlap) if enable_colocated_mps else bool(zero_mps))
    )
    return {
        "track": track,
        "manifest_mode": expected_manifest_mode_for_track(track),
        "checkpoint": ckpt_spec.to_dict(),
        "tasks": list(tasks),
        "num_tasks": len(tasks),
        "episodes_per_task": int(episodes_per_task),
        "groups": eff_groups,
        "axes": list(axes) if track == TRACK2_NAME else ["demo_camera"],
        "instruction_type": str(instruction_type),
        "st_seed": OFFICIAL_ST_SEED,
        "total_episodes": len(jobs),
        "inference_horizon": int(inference_horizon),
        "skip_intra_chunk_obs": bool(skip_intra_chunk_obs),
        "lean_camera": bool(lean_camera),
        "watchdog_timeout_s": float(watchdog_timeout_s),
        "load_parallel": int(load_parallel),
        "ram_floor_gib": float(ram_floor_gib),
        "load_headroom_gib": float(load_headroom_gib),
        "compile_enabled": str(compile_enabled).strip().lower(),
        "dit_cache_enabled": str(dit_cache_enabled).strip().lower() == "true",
        "mask_scene": bool(mask_scene),
        "mask_wrist": bool(mask_wrist),
        "hide_camera_mount": eff_hide_camera_mount,
        "replicas_per_gpu": int(replicas_per_gpu),
        "clients_per_server": int(clients_per_server),
        "workers_per_sim_gpu": None if workers_per_sim_gpu is None else int(workers_per_sim_gpu),
        "shared_gpu_workers": None if shared_gpu_workers is None else int(shared_gpu_workers),
        "max_batch_size": int(max_batch_size),
        "batch_wait_ms": float(batch_wait_ms),
        "batch_buckets": str(batch_buckets) if batch_buckets else None,
        "allow_shared_render_gpu": eff_allow_shared,
        "enable_single_gpu_mps": bool(enable_single_gpu_mps),
        "mps_pipe_dir": resolved_mps_pipe,
        "enable_sim_gpu_mps": bool(enable_sim_gpu_mps),
        "sim_mps_pipe_dir": resolved_sim_mps_pipe,
        "sim_mps_contiguous_gpus": sim_mps_contig,
        "enable_colocated_mps": bool(enable_colocated_mps),
        "colocated_mps_contiguous_gpus": coloc_mps_contig,
        "policy_mps_thread_pct": None if policy_mps_thread_pct is None else int(policy_mps_thread_pct),
        "sim_shared_mps_thread_pct": None if sim_shared_mps_thread_pct is None else int(sim_shared_mps_thread_pct),
        "policy_strips_mps": policy_strips_mps,
        "numa_pin": eff_numa_pin,
        "dynamic_queue": bool(dynamic_queue),
        "queue_block_size": int(queue_block_size),
        "num_queue_blocks": len(queue_blocks),
        "prompt_cache_maxsize": None if prompt_cache_maxsize is None else int(prompt_cache_maxsize),
        "fast_sim_hooks": bool(fast_sim_hooks),
        "parallel_dual_arm_plan": bool(parallel_dual_arm_plan),
        "fast_curobo_planner": bool(eff_lazy_batch and eff_shared_planner),
        "lazy_curobo_batch": eff_lazy_batch,
        "shared_curobo_planner": eff_shared_planner,
        "curobo_reset_mode": str(curobo_reset_mode),
        "lpt_shards": bool(lpt_shards),
        "qpos_control_mode": str(qpos_control_mode),
        "target_fps": None if target_fps is None else float(target_fps),
        "step_limit_reference_fps": None if step_limit_reference_fps is None else float(step_limit_reference_fps),
        "worker_max_episodes": int(worker_max_episodes),
        "max_vulkan_restarts": int(max_vulkan_restarts),
        "shard_step_limit_loads": shard_step_loads,
        "shard_load_skew_pct": shard_load_skew_pct,
        "zero_mps": zero_mps,
        "ulimit_nofile": check_ulimit_nofile(),
        "mps_contiguous_gpus": mps_contig,
        "num_servers": len(all_slots),
        "num_clients": num_shards,
        "policy_gpus": list(policy_gpus),
        "sim_gpus": list(sim_gpus),
        "server_slots": all_slots,
        "server_staged_launch_order": staged_order,
        "server_load_waves": partition_server_load_waves(staged_order, load_parallel=load_parallel),
        "client_shards": client_shards,
        "shard_jobs": shard_jobs,
        "all_jobs": jobs,
    }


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
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.05)
    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def check_worker_heartbeat_hung(
    heartbeat_path: Path,
    *,
    now_ts: Optional[float] = None,
    timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
) -> tuple[bool, float]:
    """PR #549 watchdog predicate: returns ``(is_hung, age_seconds)``."""
    now = time.time() if now_ts is None else float(now_ts)
    try:
        st = heartbeat_path.stat()
    except FileNotFoundError:
        return False, 0.0
    if not stat.S_ISREG(st.st_mode):
        return False, 0.0
    age = max(0.0, now - float(st.st_mtime))
    return age > float(timeout_s), age


def make_chunk_heartbeat_callback(
    heartbeat_path: Path,
    *,
    group: str,
    task_name: str,
    episode_idx: int,
) -> Callable[[int, int], None]:
    """Return an atomic per-chunk progress callback refreshing ``heartbeat_path`` mtime."""
    hb = Path(heartbeat_path)
    ep = int(episode_idx)

    def _touch(steps: int, obs_calls_made: int) -> None:
        hb.parent.mkdir(parents=True, exist_ok=True)
        tmp = hb.with_name(hb.name + ".tmp")
        tmp.write_text(
            f"{time.time():.3f} chunk {group}:{task_name}:{ep} "
            f"steps={int(steps)} obs_calls={int(obs_calls_made)}\n",
            encoding="utf-8",
        )
        tmp.replace(hb)

    return _touch


# ---------------------------------------------------------------------------
# SAPIEN Vulkan Leak Defense: Single-Active-Scene Teardown, OS-Process Recycle & Recovery
# ---------------------------------------------------------------------------

SAPIEN_EPISODE_SCENE_ATTRS: tuple[str, ...] = (
    "cameras",
    "viewer",
    "scene",
    "renderer",
    "engine",
    "direction_light_lst",
    "point_light_lst",
    "table",
    "wall",
    "cluttered_obj",
    "cluttered_objs",
    "eval_video_ffmpeg",
)

VULKAN_BUFFER_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cannot_create_buffer", re.compile(r"cannot create buffer", re.IGNORECASE)),
    ("cannot_create_image", re.compile(r"cannot create image", re.IGNORECASE)),
    ("vk_out_of_memory", re.compile(r"vk_error_out_of_(?:device|host)_memory", re.IGNORECASE)),
    ("vk_allocate_failed", re.compile(r"vkallocate(?:memory|descriptor)", re.IGNORECASE)),
    ("vk_create_failed", re.compile(r"vkcreate(?:buffer|image)", re.IGNORECASE)),
    ("vulkan_alloc_failed", re.compile(r"failed to allocate.*vulkan", re.IGNORECASE)),
    ("vulkan_oom", re.compile(r"vulkan.*out of (?:device |host )?memory", re.IGNORECASE)),
    ("sapien_vulkan_error", re.compile(r"sapien.*vulkan.*(?:error|oom|alloc|buffer)", re.IGNORECASE)),
)


def detect_vulkan_buffer_error(text: str) -> Optional[str]:
    """Return matched Vulkan/SAPIEN buffer-exhaustion label if present, else ``None``."""
    if not text:
        return None
    for label, pattern in VULKAN_BUFFER_ERROR_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _default_sapien_clear_cache() -> None:
    try:
        from sapien.render import clear_cache as sapien_clear_cache  # noqa: PLC0415
    except Exception:
        return
    try:
        sapien_clear_cache()
    except Exception:
        pass


def teardown_task_env(
    task_env: Any,
    *,
    clear_cache: bool = True,
    call_close_env: bool = True,
    release_scene_attrs: bool = True,
    release_robot: bool = False,
    run_gc: bool = True,
    clear_cache_fn: Any = None,
) -> None:
    """Release SAPIEN scene/camera/renderer Vulkan references cleanly without breaking cuRobo singletons.

    - Within a single task (``release_robot=False``), clears per-episode SAPIEN scene/camera/renderer/engine
      attributes (which ``_init_task_env_()`` unconditionally recreates on the next ``setup_demo()``) while
      preserving ``task_env.robot`` so ``Base_Task.load_robot()`` can reuse ``robot.reset(...)``.
    - On task switch or worker exit (``release_robot=True``), also drops ``task_env.robot`` and runs
      ``gc.collect()`` BEFORE invoking ``sapien.render.clear_cache()`` so zero-refcount Vulkan meshes,
      textures, and framebuffers are actually evicted while ``CuroboPlanner._vr_fast_state['registry']``
      retains any shared warmed cuRobo planners.
    """
    if task_env is None:
        return
    if call_close_env and hasattr(task_env, "close_env"):
        try:
            task_env.close_env(clear_cache=bool(clear_cache))
        except Exception:
            pass
    if release_scene_attrs:
        for attr in SAPIEN_EPISODE_SCENE_ATTRS:
            if hasattr(task_env, attr):
                try:
                    setattr(task_env, attr, None)
                except Exception:
                    pass
    if release_robot and hasattr(task_env, "robot"):
        try:
            delattr(task_env, "robot")
        except Exception:
            try:
                setattr(task_env, "robot", None)
            except Exception:
                pass
    if run_gc:
        gc.collect()
    if clear_cache:
        fn = _default_sapien_clear_cache if clear_cache_fn is None else clear_cache_fn
        try:
            fn()
        except Exception:
            pass


class SingleActiveTaskEnvManager:
    """Guarantees at most ONE SAPIEN ``task_env`` is ever resident in a worker process."""

    def __init__(self, *, clear_cache_fn: Any = None) -> None:
        self._clear_cache_fn = clear_cache_fn
        self.active_task_name: Optional[str] = None
        self.active_env: Any = None
        self.active_args: Optional[dict[str, Any]] = None
        self._episode_active: bool = False
        self.env_creations: int = 0
        self.task_switches: int = 0
        self.teardowns: int = 0

    def get_or_create(
        self,
        task_name: str,
        factory: Any,
    ) -> tuple[Any, dict[str, Any]]:
        name = str(task_name)
        if self.active_env is not None and self.active_task_name == name and self.active_args is not None:
            return self.active_env, self.active_args
        if self.active_env is not None:
            self.task_switches += 1
            self.release_active(clear_cache=True)
        env, task_args = factory(name)
        self.active_task_name = name
        self.active_env = env
        self.active_args = task_args
        self._episode_active = False
        self.env_creations += 1
        return env, task_args

    def mark_episode_active(self) -> None:
        self._episode_active = True

    def finish_episode(self, *, clear_cache: bool) -> None:
        """Close the just-finished episode on the active task_env and drop stale Vulkan scene refs."""
        env = self.active_env
        if env is None:
            self._episode_active = False
            return
        self._episode_active = False
        teardown_task_env(
            env,
            clear_cache=bool(clear_cache),
            call_close_env=True,
            release_scene_attrs=True,
            release_robot=False,
            run_gc=bool(clear_cache),
            clear_cache_fn=self._clear_cache_fn,
        )

    def release_active(self, *, clear_cache: bool = True) -> None:
        """Fully tear down and discard the active task_env (task switch, crash, or worker exit)."""
        env = self.active_env
        needs_close = bool(self._episode_active)
        self.active_task_name = None
        self.active_env = None
        self.active_args = None
        self._episode_active = False
        if env is None:
            return
        teardown_task_env(
            env,
            clear_cache=False,
            call_close_env=needs_close,
            release_scene_attrs=True,
            release_robot=True,
            run_gc=False,
            clear_cache_fn=self._clear_cache_fn,
        )
        del env
        gc.collect()
        if clear_cache:
            fn = _default_sapien_clear_cache if self._clear_cache_fn is None else self._clear_cache_fn
            try:
                fn()
            except Exception:
                pass
        self.teardowns += 1


def build_respawn_worker_cmd(w_cmd: Sequence[str]) -> list[str]:
    """Return worker argv guaranteed to resume cleanly without overwriting completed episodes."""
    respawn_cmd = [tok for tok in w_cmd if tok != "--overwrite-results"]
    if "--resume" not in respawn_cmd:
        respawn_cmd.append("--resume")
    return respawn_cmd


def count_jsonl_records(jsonl_path: Path) -> int:
    """Count non-empty episode rows written to ``jsonl_path`` (returns 0 if absent)."""
    if not jsonl_path.is_file():
        return 0
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def read_log_tail_since(log_path: Path, offset: int) -> str:
    """Read only the bytes appended to ``log_path`` since ``offset`` (isolates current attempt)."""
    if not log_path.is_file():
        return ""
    try:
        with log_path.open("rb") as fh:
            fh.seek(max(0, int(offset)))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def should_recycle_worker(
    episodes_executed_this_proc: int,
    worker_max_episodes: int,
    has_remaining_jobs: bool,
) -> bool:
    """Return True when the worker should cleanly recycle its OS process to reclaim Vulkan memory."""
    cap = int(worker_max_episodes)
    return bool(cap > 0 and int(episodes_executed_this_proc) >= cap and bool(has_remaining_jobs))


def _default_spawn_worker(
    cmd: Sequence[str],
    env: Mapping[str, str],
    log_path: Path,
) -> tuple[subprocess.Popen[Any], int]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        log_st = log_path.stat()
        log_offset = log_st.st_size if stat.S_ISREG(log_st.st_mode) else 0
    except FileNotFoundError:
        log_offset = 0
    lf = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            list(cmd),
            env=dict(env),
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        lf.close()
    return proc, log_offset


def supervise_worker_processes(
    worker_specs: Sequence[Mapping[str, Any]],
    *,
    watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
    max_watchdog_restarts: int = DEFAULT_MAX_WATCHDOG_RESTARTS,
    max_vulkan_restarts: int = DEFAULT_MAX_VULKAN_RESTARTS,
    poll_interval_s: float = 2.0,
    sigusr1_grace_s: float = 2.0,
    spawn_fn: Any = None,
    kill_fn: Any = None,
) -> dict[str, Any]:
    """Supervise sharded worker processes with clean OS-process recycling, Vulkan recovery & watchdog."""
    spawner = _default_spawn_worker if spawn_fn is None else spawn_fn
    killer = _kill_process_group if kill_fn is None else kill_fn

    active: dict[int, dict[str, Any]] = {}
    worker_rcs: dict[str, int] = {}
    watchdog_events: list[dict[str, Any]] = []
    recycle_events: list[dict[str, Any]] = []
    vulkan_recovery_events: list[dict[str, Any]] = []
    stop_reason = ""
    halted = False

    try:
        for spec in worker_specs:
            sid = int(spec["shard_id"])
            hb_path = Path(spec["heartbeat_path"])
            log_path = Path(spec["log_path"])
            jsonl_path = Path(spec["jsonl_path"])
            cmd = list(spec["cmd"])
            env = dict(spec["env"])
            hb_path.parent.mkdir(parents=True, exist_ok=True)
            hb_path.write_text(f"{time.time():.3f} spawned\n", encoding="utf-8")
            completed_before = 0 if "--overwrite-results" in cmd else count_jsonl_records(jsonl_path)
            proc, log_offset = spawner(cmd, env, log_path)
            active[sid] = {
                "proc": proc,
                "hb_path": hb_path,
                "log_path": log_path,
                "jsonl_path": jsonl_path,
                "cmd": cmd,
                "env": env,
                "log_offset": int(log_offset),
                "completed_before": completed_before,
                "watchdog_restarts": 0,
                "vulkan_restarts": 0,
                "recycle_count": 0,
            }

        while active:
            done_ids: list[int] = []
            for sid, st in list(active.items()):
                wp = st["proc"]
                hb_path = st["hb_path"]
                log_path = st["log_path"]
                jsonl_path = st["jsonl_path"]
                rc = wp.poll()

                if rc is not None:
                    rc_int = int(rc)
                    if rc_int == 0:
                        worker_rcs[f"shard_{sid:02d}"] = 0
                        done_ids.append(sid)
                        continue

                    if rc_int == EXIT_CODE_WORKER_RECYCLE:
                        completed_after = count_jsonl_records(jsonl_path)
                        if completed_after <= int(st["completed_before"]):
                            worker_rcs[f"shard_{sid:02d}"] = rc_int
                            done_ids.append(sid)
                            halted = True
                            stop_reason = (
                                f"shard_{sid:02d} exited recycle code {rc_int} without advancing "
                                f"episode_results.jsonl (completed={completed_after})"
                            )
                            continue
                        st["recycle_count"] += 1
                        recycle_events.append(
                            {
                                "shard_id": sid,
                                "recycle_count": int(st["recycle_count"]),
                                "completed_episodes": completed_after,
                            }
                        )
                        respawn_cmd = build_respawn_worker_cmd(st["cmd"])
                        hb_path.write_text(f"{time.time():.3f} recycled\n", encoding="utf-8")
                        wp_new, new_offset = spawner(respawn_cmd, st["env"], log_path)
                        st["proc"] = wp_new
                        st["cmd"] = respawn_cmd
                        st["log_offset"] = int(new_offset)
                        st["completed_before"] = completed_after
                        continue

                    new_log = read_log_tail_since(log_path, st["log_offset"])
                    matched_vulkan = detect_vulkan_buffer_error(new_log)
                    if matched_vulkan is None and rc_int == EXIT_CODE_VULKAN_ERROR:
                        matched_vulkan = "exit_code_vulkan_error"

                    if matched_vulkan is not None:
                        completed_now = count_jsonl_records(jsonl_path)
                        next_attempt = int(st["vulkan_restarts"]) + 1
                        vulkan_recovery_events.append(
                            {
                                "shard_id": sid,
                                "rc": rc_int,
                                "matched": matched_vulkan,
                                "restart": next_attempt,
                                "completed_episodes": completed_now,
                            }
                        )
                        if int(st["vulkan_restarts"]) < int(max_vulkan_restarts):
                            st["vulkan_restarts"] = next_attempt
                            respawn_cmd = build_respawn_worker_cmd(st["cmd"])
                            hb_path.write_text(
                                f"{time.time():.3f} vulkan_respawned restart={next_attempt}\n",
                                encoding="utf-8",
                            )
                            wp_new, new_offset = spawner(respawn_cmd, st["env"], log_path)
                            st["proc"] = wp_new
                            st["cmd"] = respawn_cmd
                            st["log_offset"] = int(new_offset)
                            st["completed_before"] = completed_now
                            continue
                        worker_rcs[f"shard_{sid:02d}"] = rc_int
                        done_ids.append(sid)
                        halted = True
                        stop_reason = (
                            f"SAPIEN Vulkan buffer recovery exhausted after {st['vulkan_restarts']} restarts "
                            f"on shard_{sid:02d} (rc={rc_int}, matched={matched_vulkan}, log: {log_path})"
                        )
                        continue

                    worker_rcs[f"shard_{sid:02d}"] = rc_int
                    done_ids.append(sid)
                    halted = True
                    stop_reason = f"shard_{sid:02d} exited rc={rc_int} (log: {log_path})"
                    continue

                is_hung, age_s = check_worker_heartbeat_hung(hb_path, timeout_s=watchdog_timeout_s)
                if is_hung:
                    try:
                        os.kill(wp.pid, signal.SIGUSR1)
                        if float(sigusr1_grace_s) > 0.0:
                            time.sleep(float(sigusr1_grace_s))
                    except OSError:
                        pass
                    killer(wp)
                    restarts = int(st["watchdog_restarts"])
                    watchdog_events.append({"shard_id": sid, "age_s": round(age_s, 1), "restart": restarts + 1})
                    if restarts >= int(max_watchdog_restarts):
                        halted = True
                        stop_reason = f"PR #549 watchdog exhausted after {restarts} restarts on shard_{sid:02d}"
                        worker_rcs[f"shard_{sid:02d}"] = 124
                        done_ids.append(sid)
                        continue
                    respawn_cmd = build_respawn_worker_cmd(st["cmd"])
                    hb_path.write_text(f"{time.time():.3f} respawned\n", encoding="utf-8")
                    wp_new, new_offset = spawner(respawn_cmd, st["env"], log_path)
                    st["proc"] = wp_new
                    st["cmd"] = respawn_cmd
                    st["log_offset"] = int(new_offset)
                    st["completed_before"] = count_jsonl_records(jsonl_path)
                    st["watchdog_restarts"] = restarts + 1

            for sid in done_ids:
                active.pop(sid, None)
            if halted:
                break
            if active and float(poll_interval_s) > 0.0:
                time.sleep(float(poll_interval_s))
    finally:
        for st in active.values():
            killer(st["proc"])

    return {
        "halted": halted,
        "stop_reason": stop_reason,
        "worker_returncodes": worker_rcs,
        "watchdog_events": watchdog_events,
        "recycle_events": recycle_events,
        "vulkan_recovery_events": vulkan_recovery_events,
    }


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


_RESUME_METADATA_LOCK_KEYS: tuple[str, ...] = (
    "checkpoint_dir",
    "track",
    "manifest_mode",
    "instruction_type",
    "inference_horizon",
    "mask_scene",
    "mask_wrist",
)


def _verify_shard_resume_metadata(shard_dir: Path, expected_metadata: Mapping[str, Any]) -> None:
    meta_path = shard_dir / "metadata.json"
    if not meta_path.is_file():
        raise RuntimeError(f"--resume requested but metadata.json missing in {shard_dir}")
    prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in _RESUME_METADATA_LOCK_KEYS:
        if prev_meta.get(k) != expected_metadata.get(k):
            raise RuntimeError(
                f"--resume metadata mismatch in {meta_path} for {k!r}: "
                f"existing={prev_meta.get(k)!r} != requested={expected_metadata.get(k)!r}"
            )


def _iter_valid_episode_rows(jsonl_path: Path) -> list[tuple[tuple[str, str, int], dict[str, Any]]]:
    rows: list[tuple[tuple[str, str, int], dict[str, Any]]] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not all(k in row for k in ("group", "task", "episode", "seed", "success")):
            continue
        key = (str(row["group"]), str(row["task"]), int(row["episode"]))
        rows.append((key, row))
    return rows


def prepare_shards_for_resume_or_overwrite(
    shards_root: Path,
    expected_metadata: Mapping[str, Any],
    *,
    active_shard_ids: Sequence[int],
    resume: bool,
    overwrite: bool,
) -> set[tuple[str, str, int]]:
    """Pre-launch cross-shard `--resume` sanitizer & `--overwrite-results` cleaner.

    Guarantees seamless hot-upgrade resumption even when ``--clients-per-server`` changes
    (e.g. ``4 -> 8`` or ``8 -> 4``) or ``--lpt-shards`` reassigns tasks across shards:
      - In ``overwrite`` mode: clears all prior ``shard_*/{episode_results.jsonl,metadata.json}``
        and removes stale non-active ``shard_*`` dirs.
      - In non-resume mode: fails fast before loading GPU servers if any prior JSONL exists.
      - In ``resume`` mode: validates ``metadata.json`` on every non-empty existing shard,
        globally deduplicates ``(group, task, episode)`` rows across all existing shards
        atomically, ensures any preserved non-active shard dir has a valid ``episode_results.jsonl``
        for ``validate_robotwin_run()``, and returns the full union of completed episode keys.
    """
    shards_root = Path(shards_root)
    if not shards_root.is_dir():
        return set()

    active_names = {f"shard_{int(sid):02d}" for sid in active_shard_ids}
    existing_dirs = sorted(d for d in shards_root.glob("shard_*") if d.is_dir())

    if overwrite:
        for sd in existing_dirs:
            (sd / "episode_results.jsonl").unlink(missing_ok=True)
            (sd / "metadata.json").unlink(missing_ok=True)
            if sd.name not in active_names:
                shutil.rmtree(sd, ignore_errors=True)
        return set()

    if not resume:
        for sd in existing_dirs:
            jp = sd / "episode_results.jsonl"
            if jp.exists():
                raise RuntimeError(f"Refusing silent append to {jp}; pass --resume or --overwrite-results.")
        return set()

    global_completed: set[tuple[str, str, int]] = set()
    for sd in existing_dirs:
        jp = sd / "episode_results.jsonl"
        if not jp.is_file():
            # Preserve logs of a prior higher-index shard that crashed before writing any row,
            # while ensuring validate_robotwin_run() never trips on missing episode_results.jsonl.
            if sd.name not in active_names:
                jp.touch(exist_ok=True)
            continue
        if jp.stat().st_size == 0:
            continue
        _verify_shard_resume_metadata(sd, expected_metadata)
        valid_lines: list[str] = []
        for key, row in _iter_valid_episode_rows(jp):
            if key in global_completed:
                continue
            global_completed.add(key)
            valid_lines.append(json.dumps(row, sort_keys=True))
        tmp = jp.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        tmp.replace(jp)
    return global_completed


def load_completed_episode_keys(
    shard_dir: Path,
    expected_metadata: Mapping[str, Any],
    *,
    resume: bool,
    overwrite: bool,
    scan_sibling_shards: bool = True,
) -> set[tuple[str, str, int]]:
    """Crash-safe append-only ``episode_results.jsonl`` loader with cross-shard ``--resume`` support.

    When ``resume=True`` and ``scan_sibling_shards=True`` (default), scans both ``shard_dir``
    (sanitizing/deduplicating its own JSONL atomically) AND all sibling ``shard_*/episode_results.jsonl``
    files under ``shard_dir.parent`` (read-only, with strict metadata verification), so changing
    ``--clients-per-server`` or toggling ``--lpt-shards`` on ``--resume`` never re-executes or
    duplicates previously completed ``(group, task, episode)`` rows!
    """
    shard_dir = Path(shard_dir)
    jsonl_path = shard_dir / "episode_results.jsonl"
    meta_path = shard_dir / "metadata.json"

    if jsonl_path.exists() and not resume and not overwrite:
        raise RuntimeError(f"Refusing silent append to {jsonl_path}; pass --resume or --overwrite-results.")
    if overwrite:
        jsonl_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return set()

    completed: set[tuple[str, str, int]] = set()
    if jsonl_path.exists():
        if jsonl_path.stat().st_size > 0 or meta_path.is_file():
            _verify_shard_resume_metadata(shard_dir, expected_metadata)
        valid_lines: list[str] = []
        for key, row in _iter_valid_episode_rows(jsonl_path):
            if key in completed:
                continue
            completed.add(key)
            valid_lines.append(json.dumps(row, sort_keys=True))
        tmp = jsonl_path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        tmp.replace(jsonl_path)

    if resume and scan_sibling_shards and shard_dir.name.startswith("shard_") and shard_dir.parent.is_dir():
        own_resolved = shard_dir.resolve()
        for sib in sorted(shard_dir.parent.glob("shard_*")):
            if not sib.is_dir() or sib.resolve() == own_resolved:
                continue
            sib_jsonl = sib / "episode_results.jsonl"
            if not sib_jsonl.is_file() or sib_jsonl.stat().st_size == 0:
                continue
            _verify_shard_resume_metadata(sib, expected_metadata)
            for key, _row in _iter_valid_episode_rows(sib_jsonl):
                completed.add(key)

    return completed


# ---------------------------------------------------------------------------
# Zero-GPU Output Integrity Validator & Paired Bootstrap Summarizer/Comparator
# ---------------------------------------------------------------------------


def load_robotwin_eval_records(paths: Sequence[Path] | Path) -> list[dict[str, Any]]:
    """Load all JSONL episode records from one or more run roots or JSONL files."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]

    jsonl_files: list[Path] = []
    for p in path_list:
        if p.is_file():
            jsonl_files.append(p)
        elif p.is_dir():
            shards = sorted((p / "shards").glob("shard_*/episode_results.jsonl"))
            if shards:
                jsonl_files.extend(shards)
            elif (p / "episode_results.jsonl").is_file():
                jsonl_files.append(p / "episode_results.jsonl")
            else:
                raise FileNotFoundError(f"No episode_results.jsonl found under {p}")
        else:
            raise FileNotFoundError(f"Eval path not found: {p}")

    records: list[dict[str, Any]] = []
    for jf in jsonl_files:
        for raw in jf.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line:
                records.append(json.loads(line))
    return records


def validate_robotwin_run(
    run_root: Path,
    *,
    expected_track: Optional[str] = None,
    expected_checkpoint: Optional[Path] = None,
    expected_tasks: Optional[int] = None,
    expected_episodes_per_task: Optional[int] = None,
    expected_groups: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Zero-GPU strict integrity gate for a completed RoboTwin Two-Track run."""
    root = Path(run_root)
    meta_path = root / "launcher_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing launcher_metadata.json in {root}")
    launcher = json.loads(meta_path.read_text(encoding="utf-8"))

    if launcher.get("halted") is not False:
        raise AssertionError(f"Run halted prematurely: halted={launcher.get('halted')!r}")
    if launcher.get("stop_reason"):
        raise AssertionError(f"Run has non-empty stop_reason: {launcher.get('stop_reason')!r}")

    track = str(launcher.get("track", ""))
    if track not in VALID_TRACKS:
        raise AssertionError(f"Invalid track in launcher_metadata.json: {track!r}")
    if expected_track is not None and track != expected_track:
        raise AssertionError(f"Track mismatch: {track!r} != expected {expected_track!r}")

    req_mode = expected_manifest_mode_for_track(track)
    if launcher.get("manifest_mode") != req_mode:
        raise AssertionError(
            f"invariant manifest_mode violation: track={track!r} recorded manifest_mode={launcher.get('manifest_mode')!r} != {req_mode!r}"
        )

    if expected_checkpoint is not None:
        actual_ckpt = Path(str(launcher.get("checkpoint", {}).get("ckpt_dir", ""))).expanduser().resolve()
        if actual_ckpt != Path(expected_checkpoint).expanduser().resolve():
            raise AssertionError(f"Checkpoint mismatch: {actual_ckpt} != {expected_checkpoint}")

    worker_rcs = launcher.get("worker_returncodes", {})
    if not isinstance(worker_rcs, dict) or not worker_rcs:
        raise AssertionError("launcher_metadata.json missing non-empty worker_returncodes")
    bad_rcs = {k: v for k, v in worker_rcs.items() if int(v) != 0}
    if bad_rcs:
        raise AssertionError(f"Nonzero worker returncodes detected: {bad_rcs}")

    shard_dirs = sorted((root / "shards").glob("shard_*")) if (root / "shards").is_dir() else []
    jsonl_files = (
        [sd / "episode_results.jsonl" for sd in shard_dirs]
        if shard_dirs
        else [root / "episode_results.jsonl"]
    )
    for jf in jsonl_files:
        if not jf.is_file():
            raise FileNotFoundError(f"Missing episode JSONL file: {jf}")

    required_keys = ("group", "task", "episode", "seed", "success", "axis", "bucket", "manifest_hash")
    seen: dict[tuple[str, str, int], dict[str, Any]] = {}
    malformed = 0
    duplicates: list[tuple[str, str, int]] = []
    tasks_seen: set[str] = set()
    groups_seen: set[str] = set()
    for jf in jsonl_files:
        for raw in jf.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(row, dict) or any(k not in row for k in required_keys):
                malformed += 1
                continue
            key = (str(row["group"]), str(row["task"]), int(row["episode"]))
            if key in seen:
                duplicates.append(key)
                continue
            seen[key] = row
            tasks_seen.add(str(row["task"]))
            groups_seen.add(str(row["group"]))

    if malformed > 0:
        raise AssertionError(f"Found {malformed} malformed JSONL line(s) in {root}")
    if duplicates:
        raise AssertionError(f"Found {len(duplicates)} duplicate (group, task, episode) row(s): {duplicates[:5]}")

    exp_tasks = int(expected_tasks) if expected_tasks is not None else int(launcher.get("num_tasks", 0))
    exp_eps = (
        int(expected_episodes_per_task)
        if expected_episodes_per_task is not None
        else int(launcher.get("episodes_per_task", 0))
    )
    exp_groups = list(expected_groups) if expected_groups is not None else list(launcher.get("groups", []))
    exp_total = exp_tasks * exp_eps * len(exp_groups)

    if len(tasks_seen) != exp_tasks:
        raise AssertionError(f"Task count mismatch: observed={len(tasks_seen)}, expected={exp_tasks}")
    if set(exp_groups) != groups_seen:
        raise AssertionError(f"Group coverage mismatch: observed={sorted(groups_seen)}, expected={sorted(exp_groups)}")
    if len(seen) != exp_total:
        raise AssertionError(f"Episode count mismatch: observed={len(seen)}, expected={exp_total}")

    # Verify Track 2 group seed pairing: every group for a given (task, episode) MUST share the exact same seed!
    if track == TRACK2_NAME and len(exp_groups) > 1:
        seeds_by_ep: dict[tuple[str, int], set[int]] = {}
        for (sh, t, ep), row in seen.items():
            seeds_by_ep.setdefault((t, ep), set()).add(int(row["seed"]))
        mismatched = [(k, sorted(v)) for k, v in seeds_by_ep.items() if len(v) > 1]
        if mismatched:
            raise AssertionError(
                f"invariant Track 2 seed-pairing violation across groups: {mismatched[:5]}"
            )

    return {
        "status": "passed",
        "run_root": str(root),
        "track": track,
        "manifest_mode": req_mode,
        "mask_scene": bool(launcher.get("mask_scene", False)),
        "mask_wrist": bool(launcher.get("mask_wrist", False)),
        "observed_tasks": len(tasks_seen),
        "observed_groups": sorted(groups_seen),
        "observed_episodes": len(seen),
        "expected_episodes": exp_total,
        "malformed_lines": 0,
        "duplicate_rows": 0,
    }


def _paired_episode_bootstrap(
    vals_a: Sequence[float] | np.ndarray,
    vals_b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 2027,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact paired episode-level bootstrap 95% CI & two-sided sign-flip p-value."""
    a = np.asarray(vals_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Paired arrays must be non-empty and identical shape: {a.shape} vs {b.shape}")
    n = int(a.size)
    diff = b - a
    mean_a, mean_b, diff_mean = float(np.mean(a)), float(np.mean(b)), float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(boot, ddof=1)) if n > 1 else 0.0
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_bootstrap), n))
    null_diffs = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(null_diffs) >= abs(diff_mean) - 1e-15) + 1.0) / (int(n_bootstrap) + 1.0))
    return {
        "n_episodes": n,
        "mean_a_pct": round(mean_a * 100.0, 3),
        "mean_b_pct": round(mean_b * 100.0, 3),
        "diff_pp": round(diff_mean * 100.0, 3),
        "ci_lo_pp": round(lo * 100.0, 3),
        "ci_hi_pp": round(hi * 100.0, 3),
        "se_pp": round(se * 100.0, 3),
        "ci_strictly_positive": bool(lo > 0.0),
        "ci_strictly_negative": bool(hi < 0.0),
        "p_value_two_sided": p_val,
    }


def summarize_robotwin_run(
    records: Sequence[Mapping[str, Any]],
    *,
    label: str = "",
    n_bootstrap: int = 5000,
    seed: int = 2027,
    mask_scene: bool = False,
    mask_wrist: bool = False,
) -> dict[str, Any]:
    """Summarize per-group, per-axis, and within-model paired (Group - Clean) metrics."""
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    by_axis: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        sh = str(r["group"])
        by_group.setdefault(sh, []).append(r)
        if sh in ("training_range", "held_out", "near", "middle", "far"):
            by_axis.setdefault(f"{sh}::{r.get('axis', 'unknown')}", []).append(r)

    def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        succ = sum(int(bool(r["success"])) for r in rows)
        sr = succ / n if n > 0 else 0.0
        lo, hi = wilson_ci(succ, n)
        per_task: dict[str, list[float]] = {}
        for r in rows:
            per_task.setdefault(str(r["task"]), []).append(float(bool(r["success"])))
        t_scores = [float(np.mean(v)) for _, v in sorted(per_task.items())]
        t_boot = single_model_task_bootstrap(t_scores, n_bootstrap=n_bootstrap, seed=seed)
        return {
            "n_tasks": len(per_task),
            "n_episodes": n,
            "successes": succ,
            "sr": sr,
            "sr_pct": round(sr * 100.0, 2),
            "wilson_ci_95_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
            "task_bootstrap_ci_95_pct": [
                round(t_boot["ci_lo"] * 100.0, 2),
                round(t_boot["ci_hi"] * 100.0, 2),
            ],
        }

    ordered_groups = [s for s in ("demo_camera", *TRACK2_ALL_GROUPS) if s in by_group]
    groups_out = {s: _agg(by_group[s]) for s in ordered_groups}
    extrap_rows = [r for s in TRACK2_NEW_GROUPS for r in by_group.get(s, ())]
    if extrap_rows:
        groups_out["new_cameras"] = _agg(extrap_rows)

    axes_out = {k: _agg(by_axis[k]) for k in sorted(by_axis.keys())}

    # Within-model paired degradation vs Clean on exact matching (task, episode, seed)
    vs_clean: dict[str, Any] = {}
    if "normal" in by_group:
        clean_idx = {(str(r["task"]), int(r["episode"])): r for r in by_group["normal"]}
        for sh in ("training_range", "held_out", "near", "middle", "far"):
            if sh not in by_group:
                continue
            a_vals, b_vals = [], []
            by_t: dict[str, list[tuple[float, float]]] = {}
            for r in by_group[sh]:
                key = (str(r["task"]), int(r["episode"]))
                c_row = clean_idx.get(key)
                if c_row is None:
                    continue
                if int(c_row["seed"]) != int(r["seed"]):
                    raise ValueError(f"Seed mismatch between Clean and {sh} on {key}")
                va, vb = float(bool(c_row["success"])), float(bool(r["success"]))
                a_vals.append(va)
                b_vals.append(vb)
                by_t.setdefault(str(r["task"]), []).append((va, vb))
            if a_vals:
                t_a = [float(np.mean([p[0] for p in v])) for _, v in sorted(by_t.items())]
                t_b = [float(np.mean([p[1] for p in v])) for _, v in sorted(by_t.items())]
                vs_clean[sh] = {
                    "episode_paired": _paired_episode_bootstrap(a_vals, b_vals, n_bootstrap=n_bootstrap, seed=seed),
                    "task_paired": paired_task_bootstrap(t_a, t_b, n_bootstrap=n_bootstrap, seed=seed),
                }

    return {
        "label": label,
        "mask_scene": bool(mask_scene),
        "mask_wrist": bool(mask_wrist),
        "total_episodes": len(records),
        "groups": groups_out,
        "group_axes": axes_out,
        "vs_clean_paired": vs_clean,
    }


def compare_robotwin_runs(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    label_a: str = "Baseline",
    label_b: str = "ViewRange",
    n_bootstrap: int = 5000,
    seed: int = 2027,
    allow_subset: bool = False,
) -> dict[str, Any]:
    """Strict paired episode + task-cluster bootstrap comparison between two RoboTwin runs."""
    idx_a = {(str(r["group"]), str(r["task"]), int(r["episode"])): r for r in records_a}
    idx_b = {(str(r["group"]), str(r["task"]), int(r["episode"])): r for r in records_b}

    keys_a, keys_b = set(idx_a.keys()), set(idx_b.keys())
    a_only, b_only = keys_a - keys_b, keys_b - keys_a
    if not allow_subset and (a_only or b_only):
        raise ValueError(
            f"Unpaired RoboTwin episodes: a_only={len(a_only)}, b_only={len(b_only)} "
            "(pass allow_subset=True to compare intersection only)"
        )
    common = sorted(keys_a & keys_b)
    if not common:
        raise ValueError("No overlapping (group, task, episode) keys between run A and run B")

    group_pairs: dict[str, list[tuple[str, float, float]]] = {}
    axis_pairs: dict[str, list[tuple[str, float, float]]] = {}
    for key in common:
        ra, rb = idx_a[key], idx_b[key]
        if int(ra["seed"]) != int(rb["seed"]):
            raise ValueError(
                f"invariant paired seed mismatch on {key}: run_a seed={ra['seed']} != run_b seed={rb['seed']}"
            )
        sh, task, _ep = key
        va, vb = float(bool(ra["success"])), float(bool(rb["success"]))
        group_pairs.setdefault(sh, []).append((task, va, vb))
        if sh in TRACK2_NEW_GROUPS:
            group_pairs.setdefault("new_cameras", []).append((task, va, vb))
        ax = str(ra.get("axis", "unknown"))
        if ax in TRACK2_AXES:
            axis_pairs.setdefault(ax, []).append((task, va, vb))

    def _compute_group(items: Sequence[tuple[str, float, float]]) -> dict[str, Any]:
        ep_a = [x[1] for x in items]
        ep_b = [x[2] for x in items]
        by_t: dict[str, list[tuple[float, float]]] = {}
        for t, va, vb in items:
            by_t.setdefault(t, []).append((va, vb))
        ta = [float(np.mean([p[0] for p in v])) for _, v in sorted(by_t.items())]
        tb = [float(np.mean([p[1] for p in v])) for _, v in sorted(by_t.items())]
        return {
            "episode_paired": _paired_episode_bootstrap(ep_a, ep_b, n_bootstrap=n_bootstrap, seed=seed),
            "task_paired": paired_task_bootstrap(ta, tb, n_bootstrap=n_bootstrap, seed=seed),
        }

    ordered_groups = [s for s in ("demo_camera", *TRACK2_ALL_GROUPS, "new_cameras") if s in group_pairs]
    groups_cmp = {s: _compute_group(group_pairs[s]) for s in ordered_groups}
    axes_cmp = {a: _compute_group(axis_pairs[a]) for a in TRACK2_AXES if a in axis_pairs}

    return {
        "metadata": {
            "label_a": label_a,
            "label_b": label_b,
            "a_episodes": len(keys_a),
            "b_episodes": len(keys_b),
            "paired_episodes": len(common),
            "a_only_episodes": len(a_only),
            "b_only_episodes": len(b_only),
            "bootstrap_samples": int(n_bootstrap),
            "seed": int(seed),
        },
        "groups": groups_cmp,
        "axes": axes_cmp,
    }


def write_robotwin_comparison(report: Mapping[str, Any], output_dir: Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = report["metadata"]
    _atomic_write_json(out / "comparison_metadata.json", meta)
    _atomic_write_json(out / "paired_summary.json", report)

    fields = (
        "group_type",
        "group_name",
        "n_episodes",
        "n_tasks",
        "mean_a_pct",
        "mean_b_pct",
        "diff_pp",
        "ep_ci_lo_pp",
        "ep_ci_hi_pp",
        "ep_p_value",
        "task_ci_lo_pp",
        "task_ci_hi_pp",
        "task_p_value",
        "ep_ci_positive",
        "task_ci_positive",
    )
    with (out / "paired_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for gtype, section in (("group", report["groups"]), ("axis", report["axes"])):
            for gname, stats in section.items():
                ep = stats["episode_paired"]
                tk = stats["task_paired"]
                w.writerow(
                    {
                        "group_type": gtype,
                        "group_name": gname,
                        "n_episodes": ep["n_episodes"],
                        "n_tasks": tk["n_tasks"],
                        "mean_a_pct": ep["mean_a_pct"],
                        "mean_b_pct": ep["mean_b_pct"],
                        "diff_pp": ep["diff_pp"],
                        "ep_ci_lo_pp": ep["ci_lo_pp"],
                        "ep_ci_hi_pp": ep["ci_hi_pp"],
                        "ep_p_value": ep["p_value_two_sided"],
                        "task_ci_lo_pp": tk["ci_lo_pp"],
                        "task_ci_hi_pp": tk["ci_hi_pp"],
                        "task_p_value": tk["p_value_two_sided"],
                        "ep_ci_positive": ep["ci_strictly_positive"],
                        "task_ci_positive": tk["ci_strictly_positive"],
                    }
                )

    lines = [
        f"# RoboTwin Paired Comparison: `{meta['label_b']}` vs `{meta['label_a']}`",
        "",
        f"- Paired episodes: **{meta['paired_episodes']}** | Bootstrap draws: **{meta['bootstrap_samples']}** (seed `{meta['seed']}`)",
        "",
        f"| Group | Eps | {meta['label_a']} (%) | {meta['label_b']} (%) | Diff (pp) | Episode 95% CI | Task 95% CI |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for sname, st in report["groups"].items():
        ep, tk = st["episode_paired"], st["task_paired"]
        lines.append(
            f"| `{sname}` | {ep['n_episodes']} | {ep['mean_a_pct']:.2f} | {ep['mean_b_pct']:.2f} | "
            f"{ep['diff_pp']:+.2f} | [{ep['ci_lo_pp']:+.2f}, {ep['ci_hi_pp']:+.2f}] | "
            f"[{tk['ci_lo_pp']:+.2f}, {tk['ci_hi_pp']:+.2f}] |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Live Server Mode & Live SAPIEN Worker Mode (Lazy GPU/SAPIEN Imports Only!)
# ---------------------------------------------------------------------------


def _run_chunk_server_mode(args: argparse.Namespace) -> int:
    """Launch OpenWAM ``PolicyServer`` with zero-edit ``return_chunk: true`` runtime hook."""
    apply_cpu_affinity(getattr(args, "cpu_affinity", None))
    policy_root = _resolve_policy_root()
    for p in (policy_root, policy_root / "third_party"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from openwam.deploy.server import build_server_from_config, resolve_deploy_args  # noqa: PLC0415

    ckpt_spec = inspect_policy_checkpoint(args.ckpt_dir)
    cli_tokens = [
        "--ckpt-dir",
        ckpt_spec.ckpt_dir,
        "--host",
        args.host,
        "--port",
        str(int(args.port)),
        "--inference-horizon",
        str(int(args.inference_horizon)),
        "--compile-enabled",
        str(args.compile_enabled),
    ]
    if args.denoise_steps is not None:
        cli_tokens.extend(["--denoise-steps", str(int(args.denoise_steps))])
    overrides = list(args.deploy_overrides or ())
    if not any(ov.startswith("optimization.dit_cache.enabled=") for ov in overrides):
        overrides.append(f"optimization.dit_cache.enabled={str(args.dit_cache_enabled).strip().lower()}")
    if (
        getattr(args, "prompt_cache_maxsize", None) is not None
        and not any(ov.startswith("optimization.prompt_embed_cache.maxsize=") for ov in overrides)
    ):
        overrides.append(f"optimization.prompt_embed_cache.maxsize={int(args.prompt_cache_maxsize)}")
    cli_tokens.extend(overrides)

    from openwam.deploy.server import _build_argparser  # noqa: PLC0415

    srv_args = _build_argparser().parse_args(cli_tokens)
    cfg, ckpt_dir = resolve_deploy_args(srv_args)
    max_b = int(getattr(args, "max_batch_size", 1) or 1)
    if max_b > 1:
        server = build_server_from_config(
            cfg=cfg,
            ckpt_dir=ckpt_dir,
            device="cuda",
            max_batch_size=max_b,
            batch_wait_ms=float(getattr(args, "batch_wait_ms", BATCHED_DEFAULT_BATCH_WAIT_MS)),
            batch_buckets=getattr(args, "batch_buckets", None),
        )
    else:
        server = build_server_from_config(cfg=cfg, ckpt_dir=ckpt_dir, device="cuda")
        install_chunked_predict_on_server(server)
    print(
        f"[robotwin-server] {ckpt_spec.ckpt_name} ({ckpt_spec.framework}/{ckpt_spec.variant}, "
        f"action_dim={ckpt_spec.action_dim}, from_scratch={ckpt_spec.from_scratch}, "
        f"shift_video={ckpt_spec.shift_video}, H={args.inference_horizon}) on ws://{args.host}:{args.port}",
        flush=True,
    )
    server.run(host=args.host, port=int(args.port))
    return 0


def _initialize_eval_task_state_compat(task_name: str, task_env: Any) -> None:
    """Mirror ``OpenWAM/benchmarks/robotwin/eval_policy_wrapper.py:428-450`` for cached manifests."""
    if task_name not in ("open_laptop", "place_object_scale", "put_object_cabinet"):
        return
    task_module = sys.modules[type(task_env).__module__]
    arm_tag_type = task_module.ArmTag
    if task_name == "open_laptop":
        face_prod = task_module.get_face_prod(task_env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        task_env.arm_tag = arm_tag_type("left" if face_prod > 0 else "right")
        return
    object_pose = task_env.object.get_pose().p
    task_env.arm_tag = arm_tag_type("right" if object_pose[0] > 0 else "left")
    if task_name == "put_object_cabinet":
        task_env.origin_z = object_pose[2]


def _run_client_worker_mode(args: argparse.Namespace) -> int:
    """Single-process SAPIEN/cuRobo worker with PR #549 faulthandler + heartbeat."""
    for k, v in REQUIRED_WORKER_ENV.items():
        os.environ[k] = v
    apply_cpu_affinity(getattr(args, "cpu_affinity", None))
    faulthandler.enable(all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    # Resolve ALL paths BEFORE bootstrap_robotwin_module() calls os.chdir(runtime_root)!
    resolved = _resolve_runtime_paths(args)
    robotwin_repo = resolved["robotwin_repo"]
    manifest_dir = resolved["manifest_dir"]
    camera_range_cfg_path = resolved["camera_range_config"]
    ckpt_dir = resolved["ckpt_dir"]
    shard_dir = resolved["shard_dir"]
    jobs_json = resolved["jobs_json"]
    dynamic_queue_path = resolved["dynamic_queue_path"]
    dynamic_queue_lock = resolved["dynamic_queue_lock"]
    assert robotwin_repo is not None and manifest_dir is not None and camera_range_cfg_path is not None
    assert ckpt_dir is not None and shard_dir is not None
    if dynamic_queue_path is None:
        assert jobs_json is not None

    shard_dir.mkdir(parents=True, exist_ok=True)
    hb_path = shard_dir / "heartbeat"
    hb_path.write_text(f"{time.time():.3f} init\n", encoding="utf-8")

    policy_root = _resolve_policy_root()
    if policy_root.is_dir() and str(policy_root) not in sys.path:
        sys.path.insert(0, str(policy_root))
    from benchmarks.robotwin.eval_policy_wrapper import bootstrap_robotwin_module  # noqa: PLC0415
    from benchmarks.utils.rng_domain import GlobalRngDomain  # noqa: PLC0415

    ensure_warp_torch_compat()
    os.environ["ROBOTWIN_PATH"] = str(robotwin_repo)
    os.environ["ROBOTWIN_SKIP_VERSION_CHECK"] = "1"
    module = bootstrap_robotwin_module(install_trace_hooks=True)

    eff_lazy_batch = bool(getattr(args, "fast_curobo_planner", False) or getattr(args, "lazy_curobo_batch", False))
    eff_shared_planner = bool(
        getattr(args, "fast_curobo_planner", False) or getattr(args, "shared_curobo_planner", False)
    )
    curobo_reset_mode = str(getattr(args, "curobo_reset_mode", "task_switch"))
    curobo_patch_state: Optional[dict[str, Any]] = None
    if eff_lazy_batch or eff_shared_planner:
        curobo_patch_state = install_fast_curobo_planner_patch(
            lazy_batch=eff_lazy_batch,
            shared_planner=eff_shared_planner,
        )
        print(
            f"[robotwin-worker] fast_curobo_planner installed={curobo_patch_state.get('installed')} "
            f"(lazy_batch={eff_lazy_batch}, shared_planner={eff_shared_planner}, reset_mode={curobo_reset_mode})",
            flush=True,
        )

    jobs = json.loads(jobs_json.read_text(encoding="utf-8")) if dynamic_queue_path is None else []
    fast_sim_hooks_enabled = bool(getattr(args, "fast_sim_hooks", True))
    parallel_dual_arm_plan_enabled = bool(getattr(args, "parallel_dual_arm_plan", False))
    if getattr(args, "external_policy_name", None):
        ckpt_spec = make_external_checkpoint_spec(
            ckpt_dir,
            policy_name=str(args.external_policy_name),
            action_type=str(getattr(args, "external_action_type", "qpos")),
            state_dim=getattr(args, "external_state_dim", None),
            action_horizon=int(args.inference_horizon),
        )
    else:
        ckpt_spec = inspect_policy_checkpoint(ckpt_dir)
    camera_range = RoboTwinViewRangeConfig.from_yaml(camera_range_cfg_path)
    manifest_mode = expected_manifest_mode_for_track(args.track)

    eff_hide = resolve_hide_camera_mount(
        args.track,
        getattr(args, "hide_camera_mount", None),
        camera_range_default=camera_range.hide_camera_mount,
    )
    expected_meta = {
        "checkpoint_dir": ckpt_spec.ckpt_dir,
        "track": args.track,
        "manifest_mode": manifest_mode,
        "instruction_type": args.instruction_type,
        "inference_horizon": int(args.inference_horizon),
        "mask_scene": bool(args.mask_scene),
        "mask_wrist": bool(args.mask_wrist),
        "hide_camera_mount": eff_hide,
    }
    completed = load_completed_episode_keys(
        shard_dir,
        expected_meta,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite_results),
    )
    _atomic_write_json(shard_dir / "metadata.json", expected_meta)
    jsonl_path = shard_dir / "episode_results.jsonl"
    jsonl_path.touch(exist_ok=True)

    worker_session_id = getattr(args, "session_id", None) or f"robotwin_{shard_dir.name}"
    client = ChunkAwareOpenWAMRoboTwinClient(
        host=args.host,
        port=int(args.port),
        request_timeout=float(args.request_timeout),
        chunk_horizon=int(args.inference_horizon),
        action_type=ckpt_spec.client_action_type,
        send_state=ckpt_spec.send_state,
        state_dim=ckpt_spec.client_raw_state_dim,
        mask_scene=bool(args.mask_scene),
        mask_wrist=bool(args.mask_wrist),
        session_id=worker_session_id,
    )

    manifest_cache: dict[str, dict[str, Any]] = {}
    env_mgr = SingleActiveTaskEnvManager()
    jsonl_path = shard_dir / "episode_results.jsonl"
    worker_max_episodes = max(0, int(getattr(args, "worker_max_episodes", DEFAULT_WORKER_MAX_EPISODES) or 0))
    episodes_executed_this_proc = 0

    def _create_task_env(task_name: str):
        cfg_file = robotwin_repo / "task_config" / f"{manifest_mode}.yml"
        task_args = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        task_args["task_name"] = task_name
        task_args["task_config"] = manifest_mode
        task_args["eval_mode"] = True
        task_args["eval_video_log"] = False
        task_args["eval_video_save_dir"] = None
        task_args["render_freq"] = 0
        emb = task_args.get("embodiment", ["aloha-agilex"])[0]
        emb_map = yaml.safe_load(
            (robotwin_repo / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8")
        )
        rfile = emb_map[emb]["file_path"]
        task_args["left_robot_file"] = rfile
        task_args["right_robot_file"] = rfile
        task_args["dual_arm_embodied"] = True
        emb_cfg = yaml.safe_load((robotwin_repo / rfile / "config.yml").read_text(encoding="utf-8"))
        task_args["left_embodiment_config"] = emb_cfg
        task_args["right_embodiment_config"] = emb_cfg
        env = module.class_decorator(task_name)
        return env, task_args

    def _execute_one_job(
        job: Mapping[str, Any],
        *,
        task_switch_after: bool,
        will_recycle: bool,
    ) -> Optional[int]:
        nonlocal episodes_executed_this_proc
        group, task_name, ep_idx, axis = (
            str(job["group"]),
            str(job["task"]),
            int(job["episode"]),
            str(job["axis"]),
        )
        key = (group, task_name, ep_idx)
        hb_path.write_text(f"{time.time():.3f} start {group}:{task_name}:{ep_idx}\n", encoding="utf-8")
        if task_name not in manifest_cache:
            mpath = manifest_file_path(manifest_dir, manifest_mode, task_name)
            manifest_cache[task_name] = assert_manifest_track_compatible(
                load_robotwin_manifest(mpath),
                track=args.track,
                task_name=task_name,
                min_episodes=ep_idx + 1,
            )
        manifest = manifest_cache[task_name]
        entry = manifest["entries"][ep_idx]
        seed = int(entry["seed"])
        instruction = str(entry["instructions"][args.instruction_type])

        try:
            task_env, task_args = env_mgr.get_or_create(task_name, _create_task_env)
            clear_cache_freq = max(1, int(task_args.get("clear_cache_freq", 5)))
            domain = GlobalRngDomain.from_seed(seed)
            env_mgr.mark_episode_active()
            with domain.activate():
                task_env.setup_demo(now_ep_num=ep_idx, seed=seed, is_test=True, **task_args)
                _initialize_eval_task_state_compat(task_name, task_env)
                task_env.set_instruction(instruction=instruction)
                if eff_shared_planner:
                    reset_curobo_planners_for_episode(
                        task_env,
                        task_name=task_name,
                        mode=curobo_reset_mode,
                        patch_state=curobo_patch_state,
                    )
                _canonicalize_torch_cuda(seed)

            if args.lean_camera:
                prune_unread_static_cameras(task_env, keep_names=("head_camera",))

            if eff_hide:
                hide_nominal_camera_mount_visuals(task_env)

            if args.track == TRACK2_NAME:
                pose, cls, _mat44 = apply_viewrange_group_pose_to_env(
                    task_env,
                    camera_range=camera_range,
                    group=group,
                    axis=axis,
                    task_name=task_name,
                    episode_idx=ep_idx,
                    base_seed=int(args.camera_seed),
                )
                pose_dict = pose.to_dict()
                bucket = cls.bucket
            else:
                pose_dict = {"track": "track1_official_demo_camera"}
                bucket = "Track1_DemoCamera"

            install_fast_sim_hooks(
                task_env,
                enabled=fast_sim_hooks_enabled,
                parallel_dual_arm_plan=parallel_dual_arm_plan_enabled,
            )
            roll = run_episode_rollout_loop(
                task_env,
                client,
                instruction=instruction,
                skip_intra_chunk_obs=bool(args.skip_intra_chunk_obs),
                fast_sim_hooks=fast_sim_hooks_enabled,
                rng_context_factory=domain.activate,
                qpos_control_mode=str(getattr(args, "external_qpos_control_mode", "official_topp")),
                target_fps=getattr(args, "external_target_fps", None),
                step_limit_reference_fps=getattr(args, "external_step_limit_reference_fps", None),
                on_chunk_progress=make_chunk_heartbeat_callback(
                    hb_path,
                    group=group,
                    task_name=task_name,
                    episode_idx=ep_idx,
                ),
            )
            should_clear = ((ep_idx + 2) % clear_cache_freq == 0) or task_switch_after or will_recycle
            with domain.activate():
                env_mgr.finish_episode(clear_cache=should_clear)
        except Exception as exc:
            matched_vulkan = detect_vulkan_buffer_error(f"{type(exc).__name__}: {exc}")
            if matched_vulkan is not None:
                traceback.print_exc()
                hb_path.write_text(
                    f"{time.time():.3f} vulkan_error {matched_vulkan} {group}:{task_name}:{ep_idx}\n",
                    encoding="utf-8",
                )
                print(
                    f"[robotwin-worker] Caught SAPIEN Vulkan buffer error ({matched_vulkan}) on "
                    f"{group}:{task_name}:{ep_idx}; exiting rc={EXIT_CODE_VULKAN_ERROR} for --resume recovery.",
                    file=sys.stderr,
                    flush=True,
                )
                return EXIT_CODE_VULKAN_ERROR
            raise

        row = {
            "track": args.track,
            "group": group,
            "axis": axis,
            "bucket": bucket,
            "task": task_name,
            "episode": ep_idx,
            "seed": seed,
            "instruction": instruction,
            "instruction_type": args.instruction_type,
            "manifest_hash": manifest["manifest_hash"],
            "camera_pose": pose_dict,
            **roll,
        }
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
        completed.add(key)
        episodes_executed_this_proc += 1
        hb_path.write_text(f"{time.time():.3f} done {group}:{task_name}:{ep_idx}\n", encoding="utf-8")
        return None

    try:
        if dynamic_queue_path is not None:
            q_path = dynamic_queue_path
            l_path = dynamic_queue_lock if dynamic_queue_lock is not None else q_path.with_suffix(".lock")
            worker_id = shard_dir.name
            while True:
                blk = claim_next_queue_block(
                    q_path,
                    l_path,
                    worker_id=worker_id,
                    preferred_task=env_mgr.active_task_name,
                    completed_keys=completed,
                )
                if blk is None:
                    break
                blk_id = int(blk["block_id"])
                blk_jobs = list(blk.get("jobs", ()))
                for idx, job in enumerate(blk_jobs):
                    key = (str(job["group"]), str(job["task"]), int(job["episode"]))
                    if key in completed:
                        hb_path.write_text(
                            f"{time.time():.3f} skip {key[0]}:{key[1]}:{key[2]}\n", encoding="utf-8"
                        )
                        continue
                    has_more_in_block = any(
                        (str(nxt["group"]), str(nxt["task"]), int(nxt["episode"])) not in completed
                        for nxt in blk_jobs[idx + 1 :]
                    )
                    has_remaining_jobs = has_more_in_block or has_pending_queue_blocks(q_path, l_path)
                    will_recycle = should_recycle_worker(
                        episodes_executed_this_proc + 1,
                        worker_max_episodes,
                        has_remaining_jobs,
                    )
                    err_rc = _execute_one_job(
                        job,
                        task_switch_after=bool(will_recycle),
                        will_recycle=will_recycle,
                    )
                    if err_rc is not None:
                        return err_rc
                    if not has_more_in_block:
                        complete_queue_block(q_path, l_path, block_id=blk_id, worker_id=worker_id)
                    if will_recycle:
                        hb_path.write_text(
                            f"{time.time():.3f} recycle after={episodes_executed_this_proc}\n",
                            encoding="utf-8",
                        )
                        print(
                            f"[robotwin-worker] Recycling OS process cleanly after {episodes_executed_this_proc} "
                            f"newly executed episodes (rc={EXIT_CODE_WORKER_RECYCLE}) to reclaim SAPIEN Vulkan memory.",
                            flush=True,
                        )
                        return EXIT_CODE_WORKER_RECYCLE
                complete_queue_block(q_path, l_path, block_id=blk_id, worker_id=worker_id)
        else:
            for step_idx, job in enumerate(jobs):
                group, task_name, ep_idx = str(job["group"]), str(job["task"]), int(job["episode"])
                key = (group, task_name, ep_idx)
                if key in completed:
                    hb_path.write_text(f"{time.time():.3f} skip {group}:{task_name}:{ep_idx}\n", encoding="utf-8")
                    continue

                next_uncompleted_task: Optional[str] = None
                has_remaining_jobs = False
                for nxt in jobs[step_idx + 1 :]:
                    nxt_key = (str(nxt["group"]), str(nxt["task"]), int(nxt["episode"]))
                    if nxt_key not in completed:
                        has_remaining_jobs = True
                        next_uncompleted_task = str(nxt["task"])
                        break

                will_recycle = should_recycle_worker(
                    episodes_executed_this_proc + 1,
                    worker_max_episodes,
                    has_remaining_jobs,
                )
                task_switch_after = (not has_remaining_jobs) or (next_uncompleted_task != task_name)
                err_rc = _execute_one_job(
                    job,
                    task_switch_after=task_switch_after,
                    will_recycle=will_recycle,
                )
                if err_rc is not None:
                    return err_rc

                if will_recycle:
                    hb_path.write_text(
                        f"{time.time():.3f} recycle after={episodes_executed_this_proc}\n",
                        encoding="utf-8",
                    )
                    print(
                        f"[robotwin-worker] Recycling OS process cleanly after {episodes_executed_this_proc} "
                        f"newly executed episodes (rc={EXIT_CODE_WORKER_RECYCLE}) to reclaim SAPIEN Vulkan memory.",
                        flush=True,
                    )
                    return EXIT_CODE_WORKER_RECYCLE
    finally:
        env_mgr.release_active(clear_cache=True)
        client.close()
    return 0


def _load_seed_prefix_entries(
    seed_prefix_dir: Optional[Path],
    *,
    track: str,
    mode: str,
    task_name: str,
    max_episodes: int,
) -> tuple[list[dict[str, Any]], int]:
    """Load & verify an optional existing manifest prefix for lossless episode extension."""
    req_mode = expected_manifest_mode_for_track(track)
    if mode != req_mode:
        raise ValueError(
            f"invariant manifest mode violation! Track {track!r} requires mode={req_mode!r}, got {mode!r}"
        )
    limit = int(max_episodes)
    if limit < 0:
        raise ValueError(f"max_episodes must be >= 0, got {max_episodes}")
    if seed_prefix_dir is None:
        return [], OFFICIAL_ST_SEED

    prefix_path = manifest_file_path(seed_prefix_dir, mode, task_name)
    if not prefix_path.is_file():
        return [], OFFICIAL_ST_SEED

    checked = assert_manifest_track_compatible(
        load_robotwin_manifest(prefix_path),
        track=track,
        task_name=task_name,
        min_episodes=1,
    )
    prefix_entries = list(checked["entries"][:limit])
    prev_seed: Optional[int] = None
    accepted: list[dict[str, Any]] = []
    for idx, entry in enumerate(prefix_entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Seed prefix {prefix_path} entry[{idx}] must be a dict, got {type(entry).__name__}"
            )
        ep = entry.get("episode")
        if isinstance(ep, bool) or not isinstance(ep, int) or int(ep) != idx:
            raise ValueError(f"Seed prefix {prefix_path} entry[{idx}] has episode={ep!r}, expected {idx}")
        seed = entry.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Seed prefix {prefix_path} entry[{idx}] has non-integer seed={seed!r}")
        if seed < OFFICIAL_ST_SEED:
            raise ValueError(
                f"Seed prefix {prefix_path} entry[{idx}] has seed={seed} < OFFICIAL_ST_SEED ({OFFICIAL_ST_SEED})"
            )
        if prev_seed is not None and seed <= prev_seed:
            raise ValueError(
                f"Seed prefix {prefix_path} entry[{idx}] has non-increasing seed={seed} <= {prev_seed}"
            )
        instructions = entry.get("instructions")
        if not isinstance(instructions, dict):
            raise ValueError(
                f"Seed prefix {prefix_path} entry[{idx}] has invalid instructions={type(instructions).__name__}"
            )
        prev_seed = seed
        accepted.append(copy.deepcopy(entry))

    now_seed = int(accepted[-1]["seed"]) + 1 if accepted else OFFICIAL_ST_SEED
    return accepted, now_seed


def _run_build_manifests(args: argparse.Namespace) -> int:
    """Build & seal per-task manifests for ``demo_camera`` (Track 1) or ``demo_clean`` (Track 2)."""
    mode = expected_manifest_mode_for_track(args.track)
    tasks = resolve_task_list(args.tasks, track=args.track)
    raw_eps = getattr(args, "episodes_per_task", None)
    eps = int(
        raw_eps
        if raw_eps is not None
        else (TRACK1_OFFICIAL_EPISODES_PER_TASK if args.track == TRACK1_NAME else TRACK2_DEFAULT_EPISODES_PER_TASK)
    )
    if eps <= 0:
        raise ValueError(f"episodes_per_task must be > 0, got {eps}")
    # Resolve paths BEFORE bootstrap_robotwin_module() calls os.chdir(runtime_root)!
    resolved = _resolve_runtime_paths(args)
    robotwin_repo = resolved["robotwin_repo"]
    manifest_dir = resolved["manifest_dir"]
    seed_prefix_dir = resolved["seed_prefix_dir"]
    assert robotwin_repo is not None and manifest_dir is not None

    if args.dry_run:
        plan = {
            "operation": "build_manifests",
            "track": args.track,
            "manifest_mode": mode,
            "manifest_dir": str(manifest_dir),
            "seed_prefix_dir": str(seed_prefix_dir) if seed_prefix_dir else None,
            "num_tasks": len(tasks),
            "episodes_per_task": eps,
            "st_seed": OFFICIAL_ST_SEED,
            "tasks": tasks,
        }
        print(json.dumps(plan, indent=2))
        return 0

    module = None
    choose_instructions = None
    GlobalRngDomain = None

    for task_name in tasks:
        target = manifest_file_path(manifest_dir, mode, task_name)
        if target.is_file() and not args.overwrite_results:
            existing = assert_manifest_track_compatible(
                load_robotwin_manifest(target), track=args.track, task_name=task_name, min_episodes=eps
            )
            print(f"[manifest] cached {task_name}/{mode} ({len(existing['entries'])} eps) {existing['manifest_hash'][:19]}")
            continue

        accepted, now_seed = _load_seed_prefix_entries(
            seed_prefix_dir,
            track=args.track,
            mode=mode,
            task_name=task_name,
            max_episodes=eps,
        )
        if accepted:
            print(
                f"[manifest] prefix {task_name}/{mode}: loaded {len(accepted)}/{eps} eps, "
                f"continuing from seed={now_seed}"
            )

        if len(accepted) < eps:
            if module is None:
                policy_root = _resolve_policy_root()
                if policy_root.is_dir() and str(policy_root) not in sys.path:
                    sys.path.insert(0, str(policy_root))
                from benchmarks.robotwin.eval_manifest import (  # noqa: PLC0415
                    choose_instructions as _choose_instructions,
                )
                from benchmarks.robotwin.eval_policy_wrapper import bootstrap_robotwin_module  # noqa: PLC0415
                from benchmarks.utils.rng_domain import GlobalRngDomain as _GlobalRngDomain  # noqa: PLC0415

                choose_instructions = _choose_instructions
                GlobalRngDomain = _GlobalRngDomain
                ensure_warp_torch_compat()
                os.environ["ROBOTWIN_PATH"] = str(robotwin_repo)
                os.environ["ROBOTWIN_SKIP_VERSION_CHECK"] = "1"
                module = bootstrap_robotwin_module(install_trace_hooks=True)

            cfg_file = robotwin_repo / "task_config" / f"{mode}.yml"
            task_args = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            task_args["task_name"] = task_name
            task_args["task_config"] = mode
            task_args["eval_mode"] = True
            task_args["render_freq"] = 0
            task_args["eval_video_log"] = False
            emb = task_args.get("embodiment", ["aloha-agilex"])[0]
            emb_map = yaml.safe_load(
                (robotwin_repo / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8")
            )
            rfile = emb_map[emb]["file_path"]
            task_args["left_robot_file"] = rfile
            task_args["right_robot_file"] = rfile
            task_args["dual_arm_embodied"] = True
            emb_cfg = yaml.safe_load((robotwin_repo / rfile / "config.yml").read_text(encoding="utf-8"))
            task_args["left_embodiment_config"] = emb_cfg
            task_args["right_embodiment_config"] = emb_cfg

            task_env = module.class_decorator(task_name)
            while len(accepted) < eps:
                domain = GlobalRngDomain.from_seed(now_seed)
                eligible = False
                ep_info = None
                try:
                    with domain.activate():
                        task_env.setup_demo(now_ep_num=len(accepted), seed=now_seed, is_test=True, **task_args)
                        ep_info = task_env.play_once()
                        eligible = bool(task_env.plan_success and task_env.check_success())
                except Exception:
                    eligible = False
                finally:
                    with domain.activate():
                        teardown_task_env(
                            task_env,
                            clear_cache=False,
                            call_close_env=True,
                            release_scene_attrs=True,
                            release_robot=False,
                            run_gc=False,
                        )
                if eligible and ep_info is not None:
                    instr = choose_instructions(
                        module.generate_episode_descriptions,
                        task=task_name,
                        candidate_seed=now_seed,
                        episode_info=ep_info["info"],
                    )
                    accepted.append({"episode": len(accepted), "seed": now_seed, "instructions": instr})
                now_seed += 1
            teardown_task_env(
                task_env, clear_cache=True, call_close_env=False, release_scene_attrs=True, release_robot=True
            )
            del task_env
            gc.collect()

        sealed = seal_robotwin_manifest(
            {"benchmark": "robotwin", "task": task_name, "mode": mode, "entries": accepted}
        )
        write_robotwin_manifest(target, sealed)
        print(f"[manifest] sealed {task_name}/{mode} ({len(accepted)} eps) -> {target}")
    return 0


# ---------------------------------------------------------------------------
# Coordinator Main (Dry-Run, Live Multi-GPU Execution w/ PR #549 Watchdog, Validate, Compare)
# ---------------------------------------------------------------------------


class _RoboTwinRunnerArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that applies ``--batched-mode`` defaults only to flags not explicitly passed."""

    _BATCHED_DEFAULTS: dict[str, tuple[tuple[str, ...], Any]] = {
        "policy_gpus": (("--policy-gpus",), ",".join(BATCHED_DEFAULT_POLICY_GPUS)),
        "sim_gpus": (("--sim-gpus", "--render-gpus"), ",".join(BATCHED_DEFAULT_SIM_GPUS)),
        "replicas_per_gpu": (("--replicas-per-gpu",), BATCHED_DEFAULT_REPLICAS_PER_GPU),
        "clients_per_server": (("--clients-per-server",), BATCHED_DEFAULT_CLIENTS_PER_SERVER),
        "max_batch_size": (("--max-batch-size",), BATCHED_DEFAULT_MAX_BATCH_SIZE),
        "batch_wait_ms": (("--batch-wait-ms",), BATCHED_DEFAULT_BATCH_WAIT_MS),
        "load_parallel": (("--load-parallel",), BATCHED_DEFAULT_LOAD_PARALLEL),
    }

    def parse_args(self, args=None, namespace=None):
        raw_argv = list(sys.argv[1:] if args is None else args)
        parsed = super().parse_args(raw_argv, namespace)
        if getattr(parsed, "batched_mode", False):
            for dest, (flags, batched_val) in self._BATCHED_DEFAULTS.items():
                explicitly_passed = any(
                    tok == flag or tok.startswith(f"{flag}=") for tok in raw_argv for flag in flags
                )
                if not explicitly_passed:
                    if dest == "load_parallel":
                        pg_count = len([g for g in str(parsed.policy_gpus).split(",") if g.strip()])
                        setattr(parsed, dest, max(1, pg_count))
                    else:
                        setattr(parsed, dest, batched_val)
        return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    p = _RoboTwinRunnerArgumentParser(
        description="RoboTwin 2.0-Plus Two-Track Evaluator & Diag 1 Runner (Thin-Patch, PR #563 + PR #549)."
    )
    p.add_argument("--track", choices=VALID_TRACKS, default=TRACK2_NAME)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--robotwin-repo", type=Path, default=Path("RoboTwin2.0-Plus"))
    p.add_argument("--manifest-dir", type=Path, default=Path("outputs/robotwin_manifests"))
    p.add_argument(
        "--seed-prefix-dir",
        type=Path,
        default=None,
        help="Optional existing manifest root whose verified entries are preserved verbatim as prefix when extending a task manifest to a larger --episodes-per-task.",
    )
    p.add_argument("--camera-range-config", type=Path, default=DEFAULT_CAMERA_CONFIG_PATH)
    p.add_argument("--tasks", type=str, default="default", help="default | all | stratified20 | diag1_screen15 | comma list | file")
    p.add_argument("--episodes-per-task", type=int, default=None)
    p.add_argument("--groups", type=str, default="all", help="Track 2 groups: all or comma-separated subset of normal,training_range,held_out,near,middle,far")
    p.add_argument("--axes", type=str, default="all", help="Track 2 axes: all or comma-separated subset of distance,azimuth,elevation,rotation")
    p.add_argument("--instruction-type", choices=("seen", "unseen"), default=None)
    p.add_argument("--camera-seed", type=int, default=2027)
    p.add_argument("--server-python", type=Path, default=Path(".venvs/openwam/bin/python"))
    p.add_argument("--client-python", type=Path, default=Path(".venvs/robotwin2/bin/python"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--policy-gpus", type=str, default="0")
    p.add_argument("--sim-gpus", "--render-gpus", dest="sim_gpus", type=str, default="0")
    p.add_argument("--replicas-per-gpu", type=int, default=1)
    p.add_argument("--clients-per-server", type=int, default=1)
    p.add_argument(
        "--batched-mode",
        action="store_true",
        help="Zero-MPS dynamic micro-batching preset across your selected --policy-gpus and --sim-gpus (1 server/GPU, 8 clients/server, max_batch_size=8, batch_wait_ms=8).",
    )
    p.add_argument(
        "--allow-shared-render-gpu",
        action="store_true",
        help="Allow policy_gpus and sim/render_gpus to overlap (1:1 NUMA-local mapping) ONLY when replicas_per_gpu == 1 with zero CUDA MPS (or guarded single-GPU inference MPS via --enable-single-gpu-mps).",
    )
    p.add_argument(
        "--enable-single-gpu-mps",
        action="store_true",
        help="Opt-in single-GPU inference CUDA MPS (invariant guarded: strictly requires len(policy_gpus)==1 and policy_gpus==sim_gpus and replicas_per_gpu==1). Preserves CUDA_MPS_* for both server and SAPIEN/cuRobo workers.",
    )
    p.add_argument(
        "--mps-pipe-dir",
        type=Path,
        default=None,
        help="Optional isolated CUDA_MPS_PIPE_DIRECTORY forwarded to single-GPU MPS server & workers (requires --enable-single-gpu-mps).",
    )
    p.add_argument(
        "--workers-per-sim-gpu",
        "--clients-per-sim-gpu",
        dest="workers_per_sim_gpu",
        type=int,
        default=None,
        help="Decoupled sim worker processes per dedicated sim GPU (overrides --clients-per-server scaling; routes workers round-robin to socket-local policy servers).",
    )
    p.add_argument(
        "--shared-gpu-workers",
        type=int,
        default=None,
        help="Optional sim worker count specifically for GPUs shared between policy servers and sim in co-located execution.",
    )
    p.add_argument(
        "--enable-sim-gpu-mps",
        action="store_true",
        help="Opt-in disjoint sim-GPU CUDA MPS across 1 or more sim GPUs (invariant guarded: strictly requires all sim GPUs disjoint from policy_gpus, arbitrary disjoint policy and simulation GPU counts (e.g. 1+1, 2+2, or any M+K split)). Policy servers ALWAYS strip CUDA_MPS_*.",
    )
    p.add_argument(
        "--sim-mps-pipe-dir",
        type=Path,
        default=None,
        help="Optional isolated CUDA_MPS_PIPE_DIRECTORY forwarded ONLY to sim workers (requires --enable-sim-gpu-mps; policy servers always strip CUDA_MPS_*).",
    )
    p.add_argument(
        "--enable-colocated-mps",
        action="store_true",
        help="Opt-in co-located CUDA MPS across overlapping policy+sim GPUs (1 to N GPUs); requires replicas_per_gpu==1 on overlapping GPUs unless --allow-colocated-multi-replica is passed.",
    )
    p.add_argument(
        "--allow-colocated-multi-replica",
        action="store_true",
        help="Explicitly allow replicas_per_gpu > 1 on colocated MPS GPUs (e.g. multi-replica external WS bridges under CUDA MPS).",
    )
    p.add_argument(
        "--policy-mps-thread-pct",
        type=int,
        default=None,
        help="Optional CUDA_MPS_ACTIVE_THREAD_PERCENTAGE (1..100) for policy servers on MPS-shared GPUs.",
    )
    p.add_argument(
        "--sim-shared-mps-thread-pct",
        type=int,
        default=None,
        help="Optional CUDA_MPS_ACTIVE_THREAD_PERCENTAGE (1..100) for sim workers co-located on a shared policy GPU under --enable-colocated-mps.",
    )
    p.add_argument(
        "--numa-pin",
        choices=NUMA_PIN_MODES,
        default="auto",
        help="CPU socket/NUMA pinning mode for policy servers & sim workers (default: auto = full PCIe-socket CPU affinity on SNC-2 hosts).",
    )
    p.add_argument(
        "--dynamic-queue",
        action="store_true",
        help="Crash-safe fcntl.flock dynamic work-stealing queue across all sim workers with task affinity & LPT ordering (eliminates tail straggler skew).",
    )
    p.add_argument(
        "--queue-block-size",
        type=int,
        default=DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE,
        help=f"Episodes per contiguous (task, group) block in --dynamic-queue (default: {DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE}).",
    )
    p.add_argument(
        "--prompt-cache-maxsize",
        type=int,
        default=None,
        help=f"Override OpenWAM UMT5 prompt embedding LRU cache size (batched default: {BATCHED_DEFAULT_PROMPT_CACHE_MAXSIZE}; pass 256 on memory-constrained 32 GiB hosts).",
    )
    p.add_argument(
        "--fast-sim-hooks",
        dest="fast_sim_hooks",
        action="store_true",
        default=True,
        help="Install lossless bit-exact runtime sim optimizations inside workers (epoch-coalesced _entity_qf, single-arm gripper query, step-0 render skip, exit get_obs skip, quiet step log). Default: enabled.",
    )
    p.add_argument(
        "--no-fast-sim-hooks",
        dest="fast_sim_hooks",
        action="store_false",
        help="Disable runtime fast_sim_hooks (diagnostic parity rollback).",
    )
    p.add_argument(
        "--parallel-dual-arm-plan",
        action="store_true",
        default=False,
        help="Opt-in 2-thread dual-CUDA-stream overlap of robot.left_plan_path + right_plan_path in action_type='ee' (requires fast_sim_hooks; Phase C A/B).",
    )
    p.add_argument(
        "--fast-curobo-planner",
        action="store_true",
        help="Protocol-preserving worker bootstrap hook: lazy-init unused CuroboPlanner.motion_gen_batch + process-wide shared (left,right) planner singleton with clean task-switch reset(reset_seed=True).",
    )
    p.add_argument(
        "--lazy-curobo-batch",
        action="store_true",
        help="Granular opt-in: defer CuroboPlanner.motion_gen_batch construction/warmup until first plan_batch() call (100%% bit-exact).",
    )
    p.add_argument(
        "--shared-curobo-planner",
        action="store_true",
        help="Granular opt-in: share warmed CuroboPlanner singletons across tasks within a worker keyed strictly by (yml_path, origin_pose, active_joints, all_joints).",
    )
    p.add_argument(
        "--curobo-reset-mode",
        choices=CUROBO_RESET_MODES,
        default="task_switch",
        help="When --shared-curobo-planner / --fast-curobo-planner is active, when to call motion_gen.reset(reset_seed=True) (default: task_switch).",
    )
    p.add_argument(
        "--lpt-shards",
        action="store_true",
        help="Deterministic greedy LPT shard assignment weighted by task step_lim from RoboTwin2.0-Plus/task_config/_eval_step_limit.yml (cuts tail straggler skew < 1%%).",
    )
    p.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help="Dynamic micro-batch size passed to native BatchedPolicyServer (default 1 = legacy path; 8 in --batched-mode)",
    )
    p.add_argument(
        "--batch-wait-ms",
        type=float,
        default=BATCHED_DEFAULT_BATCH_WAIT_MS,
        help="Micro-batch coalesce window in ms passed to BatchedPolicyServer (default 8.0)",
    )
    p.add_argument(
        "--batch-buckets",
        type=str,
        default=None,
        help="Optional comma-separated compile-friendly batch buckets passed to BatchedPolicyServer (e.g. 1,2,4,8)",
    )
    p.add_argument("--inference-horizon", type=int, default=DEFAULT_INFERENCE_HORIZON)
    p.add_argument("--denoise-steps", type=int, default=None)
    p.add_argument("--compile-enabled", type=str, default="true")
    p.add_argument("--dit-cache-enabled", type=str, default="true")
    p.add_argument("--deploy-override", dest="deploy_overrides", action="append", default=[])
    p.add_argument("--no-skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_false")
    p.set_defaults(skip_intra_chunk_obs=True)
    p.add_argument("--no-lean-camera", dest="lean_camera", action="store_false")
    p.set_defaults(lean_camera=True)
    p.add_argument("--mask-scene", action="store_true")
    p.add_argument("--mask-wrist", action="store_true")
    p.add_argument(
        "--hide-camera-mount",
        dest="hide_camera_mount",
        action="store_true",
        default=None,
        help="Hide visual-only static nominal camera mount links (Track 2 default True; Track 1 strictly False).",
    )
    p.add_argument(
        "--no-hide-camera-mount",
        dest="hide_camera_mount",
        action="store_false",
        help="Disable camera-mount visual hiding on Track 2.",
    )
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--load-parallel", type=int, default=DEFAULT_LOAD_PARALLEL)
    p.add_argument("--ram-floor-gib", type=float, default=DEFAULT_RAM_FLOOR_GIB)
    p.add_argument("--load-headroom-gib", type=float, default=DEFAULT_LOAD_HEADROOM_GIB)
    p.add_argument("--server-ready-timeout-s", type=float, default=DEFAULT_SERVER_READY_TIMEOUT_S)
    p.add_argument("--watchdog-timeout-s", type=float, default=DEFAULT_WATCHDOG_TIMEOUT_S)
    p.add_argument("--max-watchdog-restarts", type=int, default=DEFAULT_MAX_WATCHDOG_RESTARTS)
    p.add_argument(
        "--worker-max-episodes",
        type=int,
        default=DEFAULT_WORKER_MAX_EPISODES,
        help="Opt-in clean OS-process worker recycling after N newly executed episodes (0=disabled; exits rc=75 and auto-respawns with --resume to reclaim SAPIEN Vulkan memory without consuming crash retries).",
    )
    p.add_argument(
        "--max-vulkan-restarts",
        type=int,
        default=DEFAULT_MAX_VULKAN_RESTARTS,
        help="Max automatic --resume respawns per shard on SAPIEN Vulkan buffer/OOM errors such as 'RuntimeError: cannot create buffer' (default: 3).",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite-results", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Validate checkpoint/plan without touching any GPU.")

    # External SOTA WebSocket policy bridge options (zero OpenWAM config.yaml requirement)
    p.add_argument(
        "--external-policy-name",
        type=str,
        default=None,
        help="Optional non-OpenWAM external SOTA policy label (bypasses OpenWAM config.yaml inspection).",
    )
    p.add_argument(
        "--external-action-type",
        choices=("qpos", "ee"),
        default="qpos",
        help="Action space for external WS policy bridge (default: qpos for 14-D joint policies like InternW0-Delta).",
    )
    p.add_argument(
        "--external-state-dim",
        type=int,
        default=None,
        help="Proprio state dim sent to external WS policy bridge (default: 14 for qpos, 20 for ee).",
    )
    p.add_argument(
        "--external-server-cmd",
        type=str,
        default=None,
        help="Command template for external WS server supporting {host}, {port}, {gpu}, {ckpt_dir}, {server_python}, {inference_horizon}.",
    )
    p.add_argument(
        "--external-servers-running",
        action="store_true",
        help="Connect directly to already-running external WS servers on host:base_port..base_port+N-1 without spawning servers.",
    )
    p.add_argument(
        "--external-qpos-control-mode",
        choices=QPOS_CONTROL_MODES,
        default="official_topp",
        help="qpos controller mode for external policies: official_topp (default) or fixed_period (e.g. InternW0 v1 25 Hz fixed-clock linear interpolation).",
    )
    p.add_argument(
        "--external-target-fps",
        type=float,
        default=None,
        help="Fixed-period control frequency in Hz when --external-qpos-control-mode=fixed_period (e.g. 25.0 for InternW0-RoboTwin-clean).",
    )
    p.add_argument(
        "--external-step-limit-reference-fps",
        type=float,
        default=None,
        help="Reference FPS used to scale task_env.step_lim under fixed_period (e.g. 12.5 -> 2x step_lim at 25 Hz).",
    )

    # Auxiliary operational modes
    p.add_argument("--build-manifests", action="store_true")
    p.add_argument("--diag1-plan", nargs="+", type=Path, default=None, help="Inspect checkpoint dirs & emit invariant Diag 1 plan.")
    p.add_argument("--validate-run", type=Path, default=None, help="Zero-GPU integrity check of a finished run root.")
    p.add_argument("--compare-a", type=Path, default=None)
    p.add_argument("--compare-b", type=Path, default=None)
    p.add_argument("--label-a", type=str, default="Baseline")
    p.add_argument("--label-b", type=str, default="ViewRange")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--allow-subset", action="store_true")

    # Internal subprocess modes
    p.add_argument("--server-mode", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--shard-dir", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--jobs-json", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--session-id", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--cpu-affinity", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--dynamic-queue-path", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--dynamic-queue-lock", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.server_mode:
        return _run_chunk_server_mode(args)
    if args.worker_mode:
        return _run_client_worker_mode(args)

    if args.validate_run is not None:
        rep = validate_robotwin_run(args.validate_run)
        print(json.dumps(rep, indent=2))
        return 0

    if args.compare_a is not None and args.compare_b is not None:
        rec_a = load_robotwin_eval_records(args.compare_a)
        rec_b = load_robotwin_eval_records(args.compare_b)
        rep = compare_robotwin_runs(
            rec_a,
            rec_b,
            label_a=args.label_a,
            label_b=args.label_b,
            n_bootstrap=args.n_bootstrap,
            seed=args.camera_seed,
            allow_subset=bool(args.allow_subset),
        )
        if args.output_dir is not None:
            write_robotwin_comparison(rep, args.output_dir)
        print(json.dumps(rep, indent=2))
        return 0

    if args.episodes_per_task is None:
        args.episodes_per_task = (
            TRACK1_OFFICIAL_EPISODES_PER_TASK if args.track == TRACK1_NAME else TRACK2_DEFAULT_EPISODES_PER_TASK
        )
    if args.instruction_type is None:
        args.instruction_type = (
            TRACK1_OFFICIAL_INSTRUCTION_TYPE if args.track == TRACK1_NAME else TRACK2_DEFAULT_INSTRUCTION_TYPE
        )

    if args.diag1_plan is not None:
        tasks = resolve_task_list(args.tasks if args.tasks != "default" else "diag1_screen15", track=args.track)
        groups = resolve_groups(args.groups, track=args.track)
        policy_gpus = [g.strip() for g in args.policy_gpus.split(",") if g.strip()]
        sim_gpus = [g.strip() for g in args.sim_gpus.split(",") if g.strip()]
        plan = build_diag1_matrix_plan(
            args.diag1_plan,
            track=args.track,
            tasks=tasks,
            episodes_per_task=args.episodes_per_task,
            groups=groups,
            policy_gpus=policy_gpus,
            sim_gpus=sim_gpus,
            replicas_per_gpu=args.replicas_per_gpu,
            clients_per_server=args.clients_per_server,
            workers_per_sim_gpu=args.workers_per_sim_gpu,
            shared_gpu_workers=args.shared_gpu_workers,
            max_batch_size=args.max_batch_size,
            batch_wait_ms=args.batch_wait_ms,
            batch_buckets=args.batch_buckets,
            allow_shared_render_gpu=args.allow_shared_render_gpu,
            enable_single_gpu_mps=args.enable_single_gpu_mps,
            mps_pipe_dir=args.mps_pipe_dir,
            enable_sim_gpu_mps=args.enable_sim_gpu_mps,
            sim_mps_pipe_dir=args.sim_mps_pipe_dir,
            enable_colocated_mps=args.enable_colocated_mps,
            allow_colocated_multi_replica=args.allow_colocated_multi_replica,
            fast_curobo_planner=args.fast_curobo_planner,
            lpt_shards=args.lpt_shards,
            load_parallel=args.load_parallel,
        )
        print(json.dumps(plan, indent=2))
        return 0

    if args.build_manifests:
        return _run_build_manifests(args)

    if args.ckpt_dir is None:
        raise SystemExit("--ckpt-dir is required for evaluation or --dry-run")

    if getattr(args, "external_policy_name", None):
        ckpt_spec = make_external_checkpoint_spec(
            args.ckpt_dir,
            policy_name=str(args.external_policy_name),
            action_type=str(args.external_action_type),
            state_dim=args.external_state_dim,
            action_horizon=int(args.inference_horizon),
        )
    else:
        ckpt_spec = inspect_policy_checkpoint(args.ckpt_dir)
    tasks = resolve_task_list(args.tasks, track=args.track)
    groups = resolve_groups(args.groups, track=args.track)
    axes = resolve_axes(args.axes)
    policy_gpus = [g.strip() for g in args.policy_gpus.split(",") if g.strip()]
    sim_gpus = [g.strip() for g in args.sim_gpus.split(",") if g.strip()]

    plan = build_robotwin_launch_plan(
        ckpt_spec=ckpt_spec,
        track=args.track,
        tasks=tasks,
        episodes_per_task=args.episodes_per_task,
        groups=groups,
        axes=axes,
        instruction_type=args.instruction_type,
        policy_gpus=policy_gpus,
        replicas_per_gpu=args.replicas_per_gpu,
        sim_gpus=sim_gpus,
        clients_per_server=args.clients_per_server,
        base_port=args.port,
        inference_horizon=args.inference_horizon,
        skip_intra_chunk_obs=args.skip_intra_chunk_obs,
        lean_camera=args.lean_camera,
        watchdog_timeout_s=args.watchdog_timeout_s,
        load_parallel=args.load_parallel,
        ram_floor_gib=args.ram_floor_gib,
        load_headroom_gib=args.load_headroom_gib,
        compile_enabled=args.compile_enabled,
        dit_cache_enabled=args.dit_cache_enabled,
        mask_scene=args.mask_scene,
        mask_wrist=args.mask_wrist,
        hide_camera_mount=resolve_hide_camera_mount(
            args.track,
            args.hide_camera_mount,
            camera_range_default=RoboTwinViewRangeConfig.from_yaml(args.camera_range_config).hide_camera_mount,
        ),
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        batch_buckets=args.batch_buckets,
        allow_shared_render_gpu=args.allow_shared_render_gpu,
        enable_single_gpu_mps=args.enable_single_gpu_mps,
        mps_pipe_dir=args.mps_pipe_dir,
        enable_sim_gpu_mps=args.enable_sim_gpu_mps,
        sim_mps_pipe_dir=args.sim_mps_pipe_dir,
        enable_colocated_mps=args.enable_colocated_mps,
        allow_colocated_multi_replica=args.allow_colocated_multi_replica,
        policy_mps_thread_pct=args.policy_mps_thread_pct,
        sim_shared_mps_thread_pct=args.sim_shared_mps_thread_pct,
        workers_per_sim_gpu=args.workers_per_sim_gpu,
        shared_gpu_workers=args.shared_gpu_workers,
        numa_pin=args.numa_pin,
        dynamic_queue=args.dynamic_queue,
        queue_block_size=args.queue_block_size,
        prompt_cache_maxsize=args.prompt_cache_maxsize,
        fast_sim_hooks=args.fast_sim_hooks,
        parallel_dual_arm_plan=args.parallel_dual_arm_plan,
        fast_curobo_planner=args.fast_curobo_planner,
        lazy_curobo_batch=args.lazy_curobo_batch,
        shared_curobo_planner=args.shared_curobo_planner,
        curobo_reset_mode=args.curobo_reset_mode,
        lpt_shards=args.lpt_shards,
        robotwin_repo=args.robotwin_repo,
        qpos_control_mode=args.external_qpos_control_mode,
        target_fps=args.external_target_fps,
        step_limit_reference_fps=args.external_step_limit_reference_fps,
        worker_max_episodes=args.worker_max_episodes,
        max_vulkan_restarts=args.max_vulkan_restarts,
    )

    if args.dry_run:
        summary = {k: v for k, v in plan.items() if k not in ("shard_jobs", "all_jobs")}
        summary["external_servers_running"] = bool(args.external_servers_running)
        summary["sample_server_cmd"] = (
            []
            if args.external_servers_running
            else build_server_command(
                server_python=args.server_python,
                ckpt_spec=ckpt_spec,
                host=args.host,
                port=args.port,
                inference_horizon=args.inference_horizon,
                compile_enabled=args.compile_enabled,
                dit_cache_enabled=args.dit_cache_enabled,
                denoise_steps=args.denoise_steps,
                deploy_overrides=args.deploy_overrides,
                max_batch_size=args.max_batch_size,
                batch_wait_ms=args.batch_wait_ms,
                batch_buckets=args.batch_buckets,
                external_server_cmd=args.external_server_cmd,
                policy_gpu=policy_gpus[0],
                prompt_cache_maxsize=args.prompt_cache_maxsize,
            )
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.output_dir is None:
        raise SystemExit("--output-dir is required for live evaluation")

    out_dir = Path(args.output_dir).resolve()
    robotwin_repo_abs = Path(args.robotwin_repo).expanduser().resolve()
    manifest_dir_abs = Path(args.manifest_dir).expanduser().resolve()
    camera_range_cfg_abs = Path(args.camera_range_config).expanduser().resolve()
    shards_root = out_dir / "shards"
    servers_root = out_dir / "servers"
    shards_root.mkdir(parents=True, exist_ok=True)
    servers_root.mkdir(parents=True, exist_ok=True)

    # Verify all required sealed manifests exist BEFORE spawning any GPU server!
    mode = plan["manifest_mode"]
    for t in tasks:
        mp = manifest_file_path(manifest_dir_abs, mode, t)
        assert_manifest_track_compatible(
            load_robotwin_manifest(mp), track=args.track, task_name=t, min_episodes=args.episodes_per_task
        )

    plan_summary = {k: v for k, v in plan.items() if k not in ("shard_jobs", "all_jobs")}
    _atomic_write_json(out_dir / "launch_plan.json", plan_summary)

    # Pre-launch cross-shard resume sanitizer / overwrite cleaner (fail-fast BEFORE loading GPU servers!)
    expected_resume_meta = {
        "checkpoint_dir": ckpt_spec.ckpt_dir,
        "track": args.track,
        "manifest_mode": mode,
        "instruction_type": args.instruction_type,
        "inference_horizon": int(args.inference_horizon),
        "mask_scene": bool(args.mask_scene),
        "mask_wrist": bool(args.mask_wrist),
        "hide_camera_mount": bool(plan["hide_camera_mount"]),
    }
    active_shard_ids = (
        [int(cplan["shard_id"]) for cplan in plan["client_shards"]]
        if plan["dynamic_queue"]
        else [
            int(cplan["shard_id"])
            for cplan, s_jobs in zip(plan["client_shards"], plan["shard_jobs"])
            if s_jobs
        ]
    )
    pre_completed = prepare_shards_for_resume_or_overwrite(
        shards_root,
        expected_resume_meta,
        active_shard_ids=active_shard_ids,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite_results),
    )
    if args.resume and pre_completed:
        print(
            f"[robotwin-eval] Cross-shard --resume found {len(pre_completed)} previously completed episodes "
            f"across {shards_root}",
            flush=True,
        )

    queue_path = (out_dir / "dynamic_queue.json").resolve()
    lock_path = (out_dir / "dynamic_queue.lock").resolve()
    spawn_shards: list[dict[str, Any]] = []
    if plan["dynamic_queue"]:
        step_limits = load_robotwin_eval_step_limits(robotwin_repo_abs)
        queue_blocks = build_dynamic_queue_blocks(
            plan["all_jobs"],
            completed_keys=pre_completed,
            step_limits=step_limits,
            block_size=int(plan["queue_block_size"]),
            default_step_lim=DEFAULT_EVAL_STEP_LIMIT,
        )
        initialize_dynamic_queue(queue_path, lock_path, queue_blocks)
        spawn_shards = (
            list(plan["client_shards"][: min(len(plan["client_shards"]), len(queue_blocks))])
            if queue_blocks
            else []
        )
        spawned_sids = {int(c["shard_id"]) for c in spawn_shards}
        for sd in sorted(shards_root.glob("shard_*")):
            if not sd.is_dir():
                continue
            try:
                sd_num = int(sd.name.split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if sd_num not in spawned_sids and not (sd / "episode_results.jsonl").is_file():
                (sd / "episode_results.jsonl").touch(exist_ok=True)

    server_procs: list[subprocess.Popen[Any]] = []
    worker_rcs: dict[str, int] = {}
    watchdog_events: list[dict[str, Any]] = []
    recycle_events: list[dict[str, Any]] = []
    vulkan_recovery_events: list[dict[str, Any]] = []
    stop_reason = ""
    halted = False
    policy_gpu_set = {str(g) for g in policy_gpus}
    sim_gpu_set = {str(g) for g in sim_gpus}
    no_remaining_dynamic_work = bool(plan["dynamic_queue"] and not spawn_shards)

    try:
        if no_remaining_dynamic_work:
            worker_rcs = {"0": 0}
        else:
            # 1. Staged wave-by-wave launch of policy servers (or readiness check for pre-launched external WS servers)
            if args.external_servers_running:
                deadline = time.monotonic() + float(args.server_ready_timeout_s)
                for slot in plan["server_slots"]:
                    while not _default_ws_ping(args.host, int(slot["port"])):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"External WS server ws://{args.host}:{slot['port']} did not answer ping "
                                f"within {args.server_ready_timeout_s}s"
                            )
                        time.sleep(1.0)
            else:
                min_ram_gib = float(args.ram_floor_gib) + float(args.load_headroom_gib)
                for wave_idx, wave in enumerate(plan["server_load_waves"]):
                    avail_gib = available_ram_gib()
                    if avail_gib < min_ram_gib:
                        raise MemoryError(
                            f"Refusing to launch server wave {wave_idx}: MemAvailable={avail_gib:.1f} GiB "
                            f"< required {min_ram_gib:.1f} GiB (floor={args.ram_floor_gib}, headroom={args.load_headroom_gib})"
                        )
                    wave_items: list[tuple[Mapping[str, Any], subprocess.Popen[Any], Path]] = []
                    if args.enable_single_gpu_mps or args.enable_colocated_mps:
                        eff_pipe = plan["mps_pipe_dir"] or os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
                        flag_lbl = "--enable-colocated-mps" if args.enable_colocated_mps else "--enable-single-gpu-mps"
                        if eff_pipe and not (Path(eff_pipe) / "control").exists():
                            print(
                                f"[robotwin-eval][WARN] {flag_lbl} active, but control pipe not found at "
                                f"{Path(eff_pipe) / 'control'}; ensure nvidia-cuda-mps-control -d is running.",
                                file=sys.stderr,
                                flush=True,
                            )
                    for slot in wave:
                        sg = str(slot["policy_gpu"])
                        if args.enable_sim_gpu_mps:
                            strip_slot_mps = True
                            slot_pipe = None
                            slot_pct = None
                        elif args.enable_colocated_mps:
                            is_shared_pg = sg in sim_gpu_set
                            strip_slot_mps = not is_shared_pg
                            slot_pipe = plan["mps_pipe_dir"] if is_shared_pg else None
                            slot_pct = args.policy_mps_thread_pct if is_shared_pg else None
                        elif args.enable_single_gpu_mps:
                            strip_slot_mps = False
                            slot_pipe = plan["mps_pipe_dir"]
                            slot_pct = args.policy_mps_thread_pct
                        else:
                            strip_slot_mps = bool(
                                int(args.max_batch_size) > 1
                                or args.allow_shared_render_gpu
                                or bool(args.external_server_cmd)
                            )
                            slot_pipe = plan["mps_pipe_dir"]
                            slot_pct = None
                        srv_cmd = build_server_command(
                            server_python=args.server_python,
                            ckpt_spec=ckpt_spec,
                            host=args.host,
                            port=int(slot["port"]),
                            inference_horizon=args.inference_horizon,
                            compile_enabled=args.compile_enabled,
                            dit_cache_enabled=args.dit_cache_enabled,
                            denoise_steps=args.denoise_steps,
                            deploy_overrides=args.deploy_overrides,
                            max_batch_size=args.max_batch_size,
                            batch_wait_ms=args.batch_wait_ms,
                            batch_buckets=args.batch_buckets,
                            external_server_cmd=args.external_server_cmd,
                            policy_gpu=sg,
                            prompt_cache_maxsize=args.prompt_cache_maxsize,
                        )
                        srv_env = build_policy_server_env(
                            os.environ,
                            policy_gpu=sg,
                            strip_mps=strip_slot_mps,
                            mps_pipe_dir=slot_pipe,
                            mps_active_thread_pct=slot_pct,
                            clear_mps_thread_pct=bool(args.enable_colocated_mps or slot_pipe is not None),
                        )
                        log_path_s = servers_root / f"server_{slot['slot_id']:02d}.log"
                        srv_log = log_path_s.open("a", encoding="utf-8")
                        popen_kw: dict[str, Any] = {
                            "env": srv_env,
                            "stdout": srv_log,
                            "stderr": subprocess.STDOUT,
                            "start_new_session": True,
                        }
                        srv_preexec = _make_cpu_affinity_preexec(slot.get("cpu_affinity"))
                        if srv_preexec is not None:
                            popen_kw["preexec_fn"] = srv_preexec
                        proc = subprocess.Popen(srv_cmd, **popen_kw)
                        srv_log.close()
                        server_procs.append(proc)
                        wave_items.append((slot, proc, log_path_s))
                    wait_for_server_wave_ready(
                        wave_items,
                        host=args.host,
                        timeout_s=float(args.server_ready_timeout_s),
                    )

            # 2. Build SAPIEN client worker specs & supervise with recycle, Vulkan recovery, and PR #549 watchdog
            if args.enable_sim_gpu_mps:
                eff_sim_pipe_check = plan["sim_mps_pipe_dir"] or os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
                if not eff_sim_pipe_check:
                    print(
                        "[robotwin-eval][WARN] --enable-sim-gpu-mps active without --sim-mps-pipe-dir or "
                        "CUDA_MPS_PIPE_DIRECTORY; pass --sim-mps-pipe-dir or launch via run_robotwin_two_track.sh.",
                        file=sys.stderr,
                        flush=True,
                    )
                elif not (Path(eff_sim_pipe_check) / "control").exists():
                    print(
                        f"[robotwin-eval][WARN] --enable-sim-gpu-mps active, but control pipe not found at "
                        f"{Path(eff_sim_pipe_check) / 'control'}; ensure isolated sim-GPU nvidia-cuda-mps-control -d is running.",
                        file=sys.stderr,
                        flush=True,
                    )
            worker_entries: list[tuple[Mapping[str, Any], list[dict[str, Any]]]] = (
                [(cplan, []) for cplan in spawn_shards]
                if plan["dynamic_queue"]
                else [
                    (cplan, s_jobs)
                    for cplan, s_jobs in zip(plan["client_shards"], plan["shard_jobs"])
                    if s_jobs
                ]
            )
            worker_specs: list[dict[str, Any]] = []
            for cplan, s_jobs in worker_entries:
                sid = int(cplan["shard_id"])
                sdir = (shards_root / f"shard_{sid:02d}").resolve()
                sdir.mkdir(parents=True, exist_ok=True)
                jfile = (sdir / "assigned_jobs.json").resolve()
                _atomic_write_json(jfile, s_jobs)
                hb_path = sdir / "heartbeat"
                log_path = sdir / "client.log"

                w_cmd = [
                    str(args.client_python),
                    str(Path(__file__).resolve()),
                    "--worker-mode",
                    "--track",
                    args.track,
                    "--ckpt-dir",
                    ckpt_spec.ckpt_dir,
                    "--robotwin-repo",
                    str(robotwin_repo_abs),
                    "--manifest-dir",
                    str(manifest_dir_abs),
                    "--camera-range-config",
                    str(camera_range_cfg_abs),
                    "--instruction-type",
                    args.instruction_type,
                    "--camera-seed",
                    str(args.camera_seed),
                    "--host",
                    args.host,
                    "--port",
                    str(cplan["port"]),
                    "--inference-horizon",
                    str(args.inference_horizon),
                    "--request-timeout",
                    str(args.request_timeout),
                    "--shard-dir",
                    str(sdir),
                    "--jobs-json",
                    str(jfile),
                    "--session-id",
                    f"robotwin_shard_{sid:02d}",
                ]
                if cplan.get("cpu_affinity"):
                    w_cmd.extend(["--cpu-affinity", str(cplan["cpu_affinity"])])
                w_cmd.append("--fast-sim-hooks" if plan["fast_sim_hooks"] else "--no-fast-sim-hooks")
                if plan["parallel_dual_arm_plan"]:
                    w_cmd.append("--parallel-dual-arm-plan")
                if plan["dynamic_queue"]:
                    w_cmd.extend(
                        [
                            "--dynamic-queue-path",
                            str(queue_path),
                            "--dynamic-queue-lock",
                            str(lock_path),
                        ]
                    )
                if not args.skip_intra_chunk_obs:
                    w_cmd.append("--no-skip-intra-chunk-obs")
                if not args.lean_camera:
                    w_cmd.append("--no-lean-camera")
                if args.mask_scene:
                    w_cmd.append("--mask-scene")
                if args.mask_wrist:
                    w_cmd.append("--mask-wrist")
                w_cmd.append("--hide-camera-mount" if plan["hide_camera_mount"] else "--no-hide-camera-mount")
                if getattr(args, "external_policy_name", None):
                    w_cmd.extend(
                        [
                            "--external-policy-name",
                            str(args.external_policy_name),
                            "--external-action-type",
                            str(args.external_action_type),
                        ]
                    )
                    if args.external_state_dim is not None:
                        w_cmd.extend(["--external-state-dim", str(int(args.external_state_dim))])
                if plan["qpos_control_mode"] != "official_topp":
                    w_cmd.extend(["--external-qpos-control-mode", str(plan["qpos_control_mode"])])
                    if plan["target_fps"] is not None:
                        w_cmd.extend(["--external-target-fps", str(plan["target_fps"])])
                    if plan["step_limit_reference_fps"] is not None:
                        w_cmd.extend(
                            ["--external-step-limit-reference-fps", str(plan["step_limit_reference_fps"])]
                        )
                if plan["fast_curobo_planner"]:
                    w_cmd.append("--fast-curobo-planner")
                else:
                    if plan["lazy_curobo_batch"]:
                        w_cmd.append("--lazy-curobo-batch")
                    if plan["shared_curobo_planner"]:
                        w_cmd.append("--shared-curobo-planner")
                if plan["shared_curobo_planner"]:
                    w_cmd.extend(["--curobo-reset-mode", str(plan["curobo_reset_mode"])])
                if int(plan["worker_max_episodes"]) > 0:
                    w_cmd.extend(["--worker-max-episodes", str(int(plan["worker_max_episodes"]))])
                if args.resume:
                    w_cmd.append("--resume")
                if args.overwrite_results:
                    w_cmd.append("--overwrite-results")

                w_sgpu = str(cplan["sim_gpu"])
                preserve_w_mps = bool(
                    args.enable_single_gpu_mps or args.enable_sim_gpu_mps or args.enable_colocated_mps
                )
                w_pipe = plan["sim_mps_pipe_dir"] if args.enable_sim_gpu_mps else plan["mps_pipe_dir"]
                w_pct = (
                    args.sim_shared_mps_thread_pct
                    if (args.enable_colocated_mps and w_sgpu in policy_gpu_set)
                    else None
                )
                w_env = build_sim_worker_env(
                    os.environ,
                    sim_gpu=w_sgpu,
                    preserve_mps=preserve_w_mps,
                    mps_pipe_dir=w_pipe,
                    mps_active_thread_pct=w_pct,
                    clear_mps_thread_pct=bool(args.enable_colocated_mps or args.enable_sim_gpu_mps or w_pipe is not None),
                )
                worker_specs.append(
                    {
                        "shard_id": sid,
                        "shard_dir": sdir,
                        "heartbeat_path": hb_path,
                        "log_path": log_path,
                        "jsonl_path": sdir / "episode_results.jsonl",
                        "cmd": w_cmd,
                        "env": w_env,
                    }
                )

            sup = supervise_worker_processes(
                worker_specs,
                watchdog_timeout_s=float(args.watchdog_timeout_s),
                max_watchdog_restarts=int(args.max_watchdog_restarts),
                max_vulkan_restarts=int(plan["max_vulkan_restarts"]),
            )
            halted = bool(sup["halted"])
            stop_reason = str(sup["stop_reason"])
            worker_rcs = dict(sup["worker_returncodes"])
            watchdog_events = list(sup["watchdog_events"])
            recycle_events = list(sup["recycle_events"])
            vulkan_recovery_events = list(sup["vulkan_recovery_events"])
    except BaseException as exc:
        halted = True
        stop_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for sp in server_procs:
            _kill_process_group(sp)
        _atomic_write_json(
            out_dir / "launcher_metadata.json",
            {
                **plan_summary,
                "halted": halted,
                "stop_reason": stop_reason,
                "worker_returncodes": worker_rcs,
                "watchdog_events": watchdog_events,
                "recycle_events": recycle_events,
                "vulkan_recovery_events": vulkan_recovery_events,
            },
        )

    if halted:
        return 1

    records = load_robotwin_eval_records(out_dir)
    summary = summarize_robotwin_run(
        records,
        label=out_dir.name,
        n_bootstrap=args.n_bootstrap,
        seed=args.camera_seed,
        mask_scene=bool(args.mask_scene),
        mask_wrist=bool(args.mask_wrist),
    )
    _atomic_write_json(out_dir / "robotwin_summary.json", summary)
    return 0


__all__ = [
    "BATCHED_DEFAULT_BATCH_WAIT_MS",
    "BATCHED_DEFAULT_CLIENTS_PER_SERVER",
    "BATCHED_DEFAULT_LOAD_PARALLEL",
    "BATCHED_DEFAULT_MAX_BATCH_SIZE",
    "BATCHED_DEFAULT_POLICY_GPUS",
    "BATCHED_DEFAULT_PROMPT_CACHE_MAXSIZE",
    "BATCHED_DEFAULT_REPLICAS_PER_GPU",
    "BATCHED_DEFAULT_SIM_GPUS",
    "CUROBO_RESET_MODES",
    "CheckpointSpec",
    "ChunkAwareOpenWAMRoboTwinClient",
    "DEFAULT_DYNAMIC_QUEUE_BLOCK_SIZE",
    "DEFAULT_EVAL_STEP_LIMIT",
    "DEFAULT_INFERENCE_HORIZON",
    "DEFAULT_MAX_VULKAN_RESTARTS",
    "DEFAULT_POLICY_GPUS",
    "DEFAULT_SIM_GPUS",
    "DEFAULT_WATCHDOG_TIMEOUT_S",
    "DEFAULT_WORKER_MAX_EPISODES",
    "DIAG1_CHECKPOINT_CATALOG",
    "DIAG1_REFERENCE_FROM_SCRATCH",
    "DIAG1_REFERENCE_PRETRAINED",
    "EXIT_CODE_VULKAN_ERROR",
    "EXIT_CODE_WORKER_RECYCLE",
    "MPS_ENV_KEYS",
    "NUMA_PIN_MODES",
    "OFFICIAL_ST_SEED",
    "QPOS_CONTROL_MODES",
    "RECOMMENDED_MIN_NOFILE",
    "REQUIRED_WORKER_ENV",
    "ROBOTWIN_ALL_50_TASKS",
    "ROBOTWIN_DEPLOY_PROMPT_PREFIX",
    "ROBOTWIN_DIAG1_SCREEN_15_TASKS",
    "ROBOTWIN_STRATIFIED_20_TASKS",
    "SAPIEN_EPISODE_SCENE_ATTRS",
    "SingleActiveTaskEnvManager",
    "TRACK1_NAME",
    "TRACK1_OFFICIAL_EPISODES_PER_TASK",
    "TRACK1_OFFICIAL_INSTRUCTION_TYPE",
    "TRACK2_ALL_GROUPS",
    "TRACK2_AXES",
    "TRACK2_DEFAULT_EPISODES_PER_TASK",
    "TRACK2_DEFAULT_INSTRUCTION_TYPE",
    "TRACK2_NEW_GROUPS",
    "TRACK2_NAME",
    "VALID_TRACKS",
    "VULKAN_BUFFER_ERROR_PATTERNS",
    "apply_cpu_affinity",
    "apply_viewrange_group_pose_to_env",
    "assert_manifest_track_compatible",
    "assign_sim_gpu",
    "assign_units_to_shards_lpt",
    "available_ram_gib",
    "build_arg_parser",
    "build_colocated_mps_control_commands",
    "build_diag1_matrix_plan",
    "build_dynamic_queue_blocks",
    "build_policy_server_env",
    "build_respawn_worker_cmd",
    "build_robotwin_launch_plan",
    "build_server_command",
    "build_sim_gpu_mps_control_commands",
    "build_sim_worker_env",
    "build_single_gpu_mps_control_commands",
    "can_skip_exit_get_obs",
    "can_skip_intra_chunk_render",
    "check_ulimit_nofile",
    "check_worker_heartbeat_hung",
    "claim_next_queue_block",
    "compare_robotwin_runs",
    "complete_queue_block",
    "compute_contiguous_mps_gpus",
    "compute_fixed_period_sim_steps",
    "count_jsonl_records",
    "detect_vulkan_buffer_error",
    "eef20d_to_ee16d",
    "expected_manifest_mode_for_track",
    "format_cpulist",
    "format_robotwin_prompt",
    "has_pending_queue_blocks",
    "initialize_dynamic_queue",
    "inspect_policy_checkpoint",
    "install_chunked_predict_on_server",
    "install_fast_curobo_planner_patch",
    "install_fast_sim_hooks",
    "intra_chunk_render_skip",
    "load_completed_episode_keys",
    "load_robotwin_eval_records",
    "load_robotwin_eval_step_limits",
    "load_robotwin_manifest",
    "make_chunk_heartbeat_callback",
    "make_curobo_planner_cache_key",
    "make_external_checkpoint_spec",
    "make_isolated_mps_pipe_dir",
    "manifest_content_hash",
    "manifest_file_path",
    "parse_cpulist",
    "partition_server_load_waves",
    "prepare_shards_for_resume_or_overwrite",
    "prune_unread_static_cameras",
    "read_log_tail_since",
    "reset_curobo_planners_for_episode",
    "resolve_axes",
    "resolve_gpu_socket_cpus",
    "resolve_hide_camera_mount",
    "resolve_groups",
    "resolve_task_list",
    "resolve_track2_episode_axis",
    "robotwin_endpose_to_eef20d",
    "run_episode_rollout_loop",
    "sample_track2_eval_camera",
    "scale_step_limit_for_fixed_period",
    "seal_robotwin_manifest",
    "should_recycle_worker",
    "summarize_robotwin_run",
    "supervise_worker_processes",
    "take_fixed_period_qpos_action",
    "teardown_task_env",
    "validate_colocated_mps_topology",
    "validate_robotwin_run",
    "validate_sim_gpu_mps_topology",
    "validate_single_gpu_mps_topology",
    "verify_robotwin_manifest",
    "wait_for_server_wave_ready",
    "write_robotwin_comparison",
    "write_robotwin_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
