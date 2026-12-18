#!/usr/bin/env python3
"""Public evaluation CLI for RoboTwin 2.0-ViewRange.

Defaults to single-GPU execution with zero CUDA MPS and zero NUMA CPU pinning.
Supports single-GPU (--gpu 0), co-located multi-GPU (--gpus 0,1,...), and arbitrary
disjoint multi-GPU splits (--policy-gpus ... --sim-gpus ...) across any number of GPUs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.camera import DEFAULT_CAMERA_CONFIG_PATH
from robotwin_viewrange.evaluate import resolve_default_manifest, run_evaluation
from robotwin_viewrange.manifests import DEFAULT_MANIFESTS_DIR


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a policy on RoboTwin 2.0-ViewRange from a frozen manifest.")
    p.add_argument("--tier", choices=("full", "compact"), default="full")
    p.add_argument("--manifest", type=Path, default=None, help="Frozen JSONL manifest path (overrides --tier default).")
    p.add_argument("--camera-config", type=Path, default=DEFAULT_CAMERA_CONFIG_PATH)
    p.add_argument("--robotwin-repo", type=Path, required=True, help="Path to RoboTwin 2.0-Plus checkout.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=None, help="Native checkpoint directory.")

    # Subset filters
    p.add_argument("--tasks", type=str, default=None, help="Optional comma-separated task subset.")
    p.add_argument("--groups", type=str, default=None, help="Optional comma-separated camera group subset.")
    p.add_argument("--episodes-per-task", type=int, default=None, help="Optional episode prefix count per task.")

    # Single-GPU default or arbitrary multi-GPU layout (disjoint or co-located)
    p.add_argument(
        "--gpu",
        "--gpus",
        dest="gpu",
        type=str,
        default="0",
        help="GPU index or comma-separated GPU list for single-GPU or co-located multi-GPU evaluation, e.g. '0', '0,1', or '0,1,2,3' (default: '0').",
    )
    p.add_argument(
        "--policy-gpus",
        type=str,
        default=None,
        help="Optional comma-separated policy GPU IDs for disjoint multi-GPU setups, e.g. '0,1' (defaults to --gpu).",
    )
    p.add_argument(
        "--sim-gpus",
        type=str,
        default=None,
        help="Optional comma-separated simulation GPU IDs for disjoint multi-GPU setups, e.g. '2,3' (defaults to --gpu).",
    )
    p.add_argument("--server-python", type=Path, default=None)
    p.add_argument("--client-python", type=Path, default=None)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--inference-horizon", type=int, default=32)
    p.add_argument("--denoise-steps", type=int, default=None)

    # Third-party WebSocket policy bridge options
    p.add_argument("--external-policy-name", type=str, default=None)
    p.add_argument("--external-action-type", choices=("qpos", "ee"), default="ee")
    p.add_argument("--external-state-dim", type=int, default=None)
    p.add_argument("--external-server-cmd", type=str, default=None)
    p.add_argument("--external-servers-running", action="store_true")
    p.add_argument("--external-qpos-control-mode", choices=("official_topp", "fixed_period"), default="official_topp")
    p.add_argument("--external-target-fps", type=float, default=None)
    p.add_argument("--external-step-limit-reference-fps", type=float, default=None)

    # Optional acceleration flags (disabled by default for simplicity/portability)
    p.add_argument(
        "--batched-mode",
        action="store_true",
        help="Enable dynamic micro-batching defaults (max_batch_size=8, clients_per_server=8) across your selected GPUs.",
    )
    p.add_argument("--replicas-per-gpu", type=int, default=1)
    p.add_argument(
        "--clients-per-server",
        type=int,
        default=None,
        help="Simulation clients per policy server (default: 1, or 8 when --batched-mode is set).",
    )
    p.add_argument("--workers-per-sim-gpu", "--clients-per-sim-gpu", dest="workers_per_sim_gpu", type=int, default=None)
    p.add_argument("--shared-gpu-workers", type=int, default=None)
    p.add_argument(
        "--max-batch-size",
        type=int,
        default=None,
        help="Max dynamic micro-batch size on policy servers (default: 1, or 8 when --batched-mode is set).",
    )
    p.add_argument("--batch-wait-ms", type=float, default=8.0)
    p.add_argument("--batch-buckets", type=str, default=None)
    p.add_argument("--prompt-cache-maxsize", type=int, default=None)
    p.add_argument("--numa-pin", choices=("auto", "socket", "strict", "off"), default="off")
    p.add_argument("--dynamic-queue", action="store_true")
    p.add_argument("--queue-block-size", type=int, default=None)
    p.add_argument("--lpt-shards", action="store_true")
    p.add_argument("--fast-sim-hooks", action="store_true", default=False)
    p.add_argument("--parallel-dual-arm-plan", action="store_true", default=False)
    p.add_argument("--fast-curobo-planner", action="store_true", default=False)
    p.add_argument("--lazy-curobo-batch", action="store_true", default=False)
    p.add_argument("--shared-curobo-planner", action="store_true", default=False)
    p.add_argument("--curobo-reset-mode", choices=("task_switch", "episode", "none"), default=None)
    p.add_argument("--no-skip-intra-chunk-obs", dest="skip_intra_chunk_obs", action="store_false")
    p.set_defaults(skip_intra_chunk_obs=True)
    p.add_argument("--no-lean-camera", dest="lean_camera", action="store_false")
    p.set_defaults(lean_camera=True)
    p.add_argument("--enable-single-gpu-mps", action="store_true", default=False)
    p.add_argument("--mps-pipe-dir", type=Path, default=None)
    p.add_argument("--enable-colocated-mps", action="store_true", default=False)
    p.add_argument("--allow-colocated-multi-replica", action="store_true", default=False)
    p.add_argument("--enable-sim-gpu-mps", action="store_true", default=False)
    p.add_argument("--sim-mps-pipe-dir", type=Path, default=None)
    p.add_argument("--policy-mps-thread-pct", type=int, default=None)
    p.add_argument("--sim-shared-mps-thread-pct", type=int, default=None)
    p.add_argument("--worker-max-episodes", type=int, default=0)
    p.add_argument("--max-vulkan-restarts", type=int, default=None)
    p.add_argument("--watchdog-timeout-s", type=float, default=None)
    p.add_argument("--load-parallel", type=int, default=None)
    p.add_argument("--compile-enabled", type=str, default="false")
    p.add_argument("--dit-cache-enabled", type=str, default="false")

    # Control flags
    p.add_argument("--mask-scene", action="store_true")
    p.add_argument("--mask-wrist", action="store_true")
    p.add_argument("--no-verify-sha256", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite-results", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.ckpt_dir is None and args.external_policy_name is None:
        raise SystemExit("Provide either --ckpt-dir or --external-policy-name")

    manifest_path = (
        args.manifest
        if args.manifest is not None
        else resolve_default_manifest(args.tier, DEFAULT_MANIFESTS_DIR)
    )
    tasks_filter = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    groups_filter = [g.strip() for g in args.groups.split(",") if g.strip()] if args.groups else None

    return run_evaluation(
        manifest_path=manifest_path,
        robotwin_repo=args.robotwin_repo,
        output_dir=args.output_dir,
        camera_config=args.camera_config,
        ckpt_dir=args.ckpt_dir,
        external_policy_name=args.external_policy_name,
        external_action_type=args.external_action_type,
        external_state_dim=args.external_state_dim,
        external_server_cmd=args.external_server_cmd,
        external_servers_running=args.external_servers_running,
        external_qpos_control_mode=args.external_qpos_control_mode,
        external_target_fps=args.external_target_fps,
        external_step_limit_reference_fps=args.external_step_limit_reference_fps,
        tasks_filter=tasks_filter,
        groups_filter=groups_filter,
        max_episodes_per_task=args.episodes_per_task,
        gpu=args.gpu,
        policy_gpus=args.policy_gpus,
        sim_gpus=args.sim_gpus,
        batched_mode=args.batched_mode,
        replicas_per_gpu=args.replicas_per_gpu,
        clients_per_server=args.clients_per_server,
        workers_per_sim_gpu=args.workers_per_sim_gpu,
        shared_gpu_workers=args.shared_gpu_workers,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        batch_buckets=args.batch_buckets,
        prompt_cache_maxsize=args.prompt_cache_maxsize,
        numa_pin=args.numa_pin,
        dynamic_queue=args.dynamic_queue,
        queue_block_size=args.queue_block_size,
        lpt_shards=args.lpt_shards,
        fast_sim_hooks=args.fast_sim_hooks,
        parallel_dual_arm_plan=args.parallel_dual_arm_plan,
        fast_curobo_planner=args.fast_curobo_planner,
        lazy_curobo_batch=args.lazy_curobo_batch,
        shared_curobo_planner=args.shared_curobo_planner,
        curobo_reset_mode=args.curobo_reset_mode,
        skip_intra_chunk_obs=args.skip_intra_chunk_obs,
        lean_camera=args.lean_camera,
        enable_single_gpu_mps=args.enable_single_gpu_mps,
        mps_pipe_dir=args.mps_pipe_dir,
        enable_colocated_mps=args.enable_colocated_mps,
        allow_colocated_multi_replica=args.allow_colocated_multi_replica,
        enable_sim_gpu_mps=args.enable_sim_gpu_mps,
        sim_mps_pipe_dir=args.sim_mps_pipe_dir,
        policy_mps_thread_pct=args.policy_mps_thread_pct,
        sim_shared_mps_thread_pct=args.sim_shared_mps_thread_pct,
        worker_max_episodes=args.worker_max_episodes,
        max_vulkan_restarts=args.max_vulkan_restarts,
        watchdog_timeout_s=args.watchdog_timeout_s,
        load_parallel=args.load_parallel,
        inference_horizon=args.inference_horizon,
        denoise_steps=args.denoise_steps,
        compile_enabled=args.compile_enabled,
        dit_cache_enabled=args.dit_cache_enabled,
        server_python=args.server_python,
        client_python=args.client_python,
        host=args.host,
        port=args.port,
        mask_scene=args.mask_scene,
        mask_wrist=args.mask_wrist,
        verify_manifest_sha256=not args.no_verify_sha256,
        resume=args.resume,
        overwrite_results=args.overwrite_results,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
