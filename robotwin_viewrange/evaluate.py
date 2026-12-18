"""Public evaluation wrapper over frozen RoboTwin 2.0-ViewRange manifests.

Provides a clean default single-GPU configuration (no CUDA MPS daemon and no
NUMA CPU pinning required) while scaling cleanly to any number of GPUs (disjoint
or co-located) and optional simulator acceleration flags without altering
evaluation behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from robotwin_viewrange.camera import (
    ALL_50_TASKS,
    CAMERA_AXES,
    CAMERA_GROUPS,
    COMPACT_20_TASKS,
    DEFAULT_CAMERA_CONFIG_PATH,
)
from robotwin_viewrange.manifests import (
    DEFAULT_MANIFESTS_DIR,
    compute_file_sha256,
    load_eval_manifest,
)


def resolve_default_manifest(tier: str = "full", manifests_dir: Path = DEFAULT_MANIFESTS_DIR) -> Path:
    """Return the frozen manifest path for ``tier`` (``full`` or ``compact``)."""
    mdir = Path(manifests_dir)
    if tier == "full":
        return mdir / "eval_full_50x50x6.jsonl"
    if tier == "compact":
        return mdir / "eval_compact_20x5x6.jsonl"
    raise ValueError(f"Unsupported tier {tier!r}; expected 'full' or 'compact'")


def _canonical_json_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(body), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def materialize_sealed_task_manifests(
    rows: Sequence[Mapping[str, Any]],
    out_manifest_root: Path,
) -> tuple[list[str], list[str], int]:
    """Build sealed ``demo_clean/<task>.json`` files directly from frozen manifest rows."""
    by_task: dict[str, dict[int, tuple[int, str]]] = {}
    groups_seen: set[str] = set()
    for r in rows:
        task = str(r["task"])
        ep = int(r["episode"])
        seed = int(r["seed"])
        instr = str(r["instruction"])
        groups_seen.add(str(r["group"]))
        tmap = by_task.setdefault(task, {})
        if ep in tmap:
            prev_seed, prev_instr = tmap[ep]
            if prev_seed != seed or prev_instr != instr:
                raise ValueError(
                    f"Inconsistent seed/instruction for {task} ep={ep} in frozen manifest"
                )
        else:
            tmap[ep] = (seed, instr)

    if not by_task:
        raise ValueError("Frozen manifest selection is empty")

    tasks = sorted(by_task.keys())
    max_ep = max(max(ep_map.keys()) for ep_map in by_task.values())
    episodes_per_task = max_ep + 1
    demo_dir = Path(out_manifest_root) / "demo_clean"
    demo_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        ep_map = by_task[task]
        entries: list[dict[str, Any]] = []
        for ep in range(episodes_per_task):
            if ep not in ep_map:
                raise ValueError(
                    f"Frozen manifest selection for task {task!r} must have contiguous episodes 0..{max_ep}; missing {ep}"
                )
            seed, instr = ep_map[ep]
            entries.append(
                {
                    "episode": ep,
                    "instructions": {"seen": instr, "unseen": instr},
                    "seed": seed,
                }
            )
        body = {
            "benchmark": "robotwin",
            "entries": entries,
            "mode": "demo_clean",
            "task": task,
        }
        body["manifest_hash"] = "sha256:" + hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
        (demo_dir / f"{task}.json").write_text(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
            encoding="utf-8",
        )

    ordered_groups = [g for g in CAMERA_GROUPS if g in groups_seen]
    return tasks, ordered_groups, episodes_per_task


def _float_close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def consolidate_and_verify_eval_outputs(
    *,
    raw_output_dir: Path,
    final_output_dir: Path,
    expected_rows: Sequence[Mapping[str, Any]],
    frozen_manifest_sha256: str,
) -> dict[str, Any]:
    """Read shard outputs, verify bit-level agreement with the frozen manifest, and write public JSONL."""
    expected_by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {
        (str(r["group"]), str(r["task"]), int(r["episode"])): r for r in expected_rows
    }
    observed_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    shard_files = sorted((Path(raw_output_dir) / "shards").glob("*/episode_results.jsonl"))
    for sf in shard_files:
        for raw_line in sf.read_text(encoding="utf-8").splitlines():
            text = raw_line.strip()
            if not text:
                continue
            row = json.loads(text)
            key = (str(row["group"]), str(row["task"]), int(row["episode"]))
            observed_by_key[key] = row

    missing = sorted(set(expected_by_key.keys()) - set(observed_by_key.keys()))
    extra = sorted(set(observed_by_key.keys()) - set(expected_by_key.keys()))
    if missing or extra:
        raise AssertionError(
            f"Episode coverage mismatch: missing={len(missing)} (first={missing[:3]}), "
            f"extra={len(extra)} (first={extra[:3]})"
        )

    mismatches: list[str] = []
    public_lines: list[str] = []
    group_order = {g: i for i, g in enumerate(CAMERA_GROUPS)}

    for key in sorted(expected_by_key.keys(), key=lambda k: (group_order.get(k[0], 99), k[1], k[2])):
        exp = expected_by_key[key]
        obs = observed_by_key[key]
        if str(obs.get("axis")) != str(exp["axis"]):
            mismatches.append(f"{key}: axis {obs.get('axis')} != {exp['axis']}")
        if int(obs.get("seed", -1)) != int(exp["seed"]):
            mismatches.append(f"{key}: seed {obs.get('seed')} != {exp['seed']}")
        if str(obs.get("instruction", "")) != str(exp["instruction"]):
            mismatches.append(f"{key}: instruction mismatch")
        obs_pose = obs.get("camera_pose", {})
        exp_pose = exp["camera_pose"]
        clean_pose = {
            k: float(obs_pose[k])
            for k in ("az_deg", "el_deg", "pitch_deg", "roll_deg", "scale", "yaw_deg")
        }
        for k, exp_v in exp_pose.items():
            if not _float_close(clean_pose[k], float(exp_v)):
                mismatches.append(f"{key}: camera_pose[{k}] {clean_pose[k]} != {exp_v}")

        public_row = {
            "task": str(exp["task"]),
            "episode": int(exp["episode"]),
            "group": str(exp["group"]),
            "axis": str(exp["axis"]),
            "seed": int(exp["seed"]),
            "instruction": str(exp["instruction"]),
            "success": bool(obs["success"]),
            "steps": int(obs.get("steps", 0)),
            "camera_pose": clean_pose,
            "camera_mat44": exp["camera_mat44"],
            "frozen_manifest_sha256": frozen_manifest_sha256,
        }
        public_lines.append(json.dumps(public_row, sort_keys=True, ensure_ascii=True))

    if mismatches:
        raise AssertionError(
            f"Frozen manifest verification failed on {len(mismatches)} field(s); first={mismatches[:5]}"
        )

    out_dir = Path(final_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "episode_results.jsonl"
    out_jsonl.write_text("\n".join(public_lines) + "\n", encoding="utf-8")

    return {
        "episodes_verified": len(public_lines),
        "mismatches": 0,
        "output_jsonl": str(out_jsonl),
        "frozen_manifest_sha256": frozen_manifest_sha256,
    }


def run_evaluation(
    *,
    manifest_path: Path,
    robotwin_repo: Path,
    output_dir: Path,
    camera_config: Path = DEFAULT_CAMERA_CONFIG_PATH,
    ckpt_dir: Path | None = None,
    external_policy_name: str | None = None,
    external_action_type: str = "ee",
    external_state_dim: int | None = None,
    external_server_cmd: str | None = None,
    external_servers_running: bool = False,
    external_qpos_control_mode: str = "official_topp",
    external_target_fps: float | None = None,
    external_step_limit_reference_fps: float | None = None,
    tasks_filter: Sequence[str] | None = None,
    groups_filter: Sequence[str] | None = None,
    max_episodes_per_task: int | None = None,
    gpu: str = "0",
    policy_gpus: str | None = None,
    sim_gpus: str | None = None,
    replicas_per_gpu: int = 1,
    clients_per_server: int | None = None,
    workers_per_sim_gpu: int | None = None,
    shared_gpu_workers: int | None = None,
    batched_mode: bool = False,
    max_batch_size: int | None = None,
    batch_wait_ms: float = 8.0,
    batch_buckets: str | None = None,
    prompt_cache_maxsize: int | None = None,
    numa_pin: str = "off",
    dynamic_queue: bool = False,
    queue_block_size: int | None = None,
    lpt_shards: bool = False,
    fast_sim_hooks: bool = False,
    parallel_dual_arm_plan: bool = False,
    fast_curobo_planner: bool = False,
    lazy_curobo_batch: bool = False,
    shared_curobo_planner: bool = False,
    curobo_reset_mode: str | None = None,
    skip_intra_chunk_obs: bool = True,
    lean_camera: bool = True,
    enable_single_gpu_mps: bool = False,
    mps_pipe_dir: Path | None = None,
    enable_colocated_mps: bool = False,
    allow_colocated_multi_replica: bool = False,
    enable_sim_gpu_mps: bool = False,
    sim_mps_pipe_dir: Path | None = None,
    policy_mps_thread_pct: int | None = None,
    sim_shared_mps_thread_pct: int | None = None,
    worker_max_episodes: int = 0,
    max_vulkan_restarts: int | None = None,
    watchdog_timeout_s: float | None = None,
    load_parallel: int | None = None,
    inference_horizon: int = 32,
    denoise_steps: int | None = None,
    compile_enabled: str = "false",
    dit_cache_enabled: str = "false",
    server_python: Path | None = None,
    client_python: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9100,
    mask_scene: bool = False,
    mask_wrist: bool = False,
    verify_manifest_sha256: bool = True,
    resume: bool = False,
    overwrite_results: bool = False,
    dry_run: bool = False,
) -> int:
    """Run ViewRange evaluation from a frozen JSONL manifest."""
    from robotwin_viewrange._backend import eval_runner

    mpath = Path(manifest_path).resolve()
    rows = load_eval_manifest(mpath, verify_sha256=verify_manifest_sha256)
    manifest_sha = compute_file_sha256(mpath)

    if tasks_filter:
        tset = set(tasks_filter)
        rows = [r for r in rows if r["task"] in tset]
    if groups_filter:
        gset = set(groups_filter)
        rows = [r for r in rows if r["group"] in gset]
    if max_episodes_per_task is not None:
        rows = [r for r in rows if int(r["episode"]) < int(max_episodes_per_task)]
    if not rows:
        raise ValueError("No manifest episodes matched the requested filters")

    out_root = Path(output_dir).resolve()
    work_manifest_dir = out_root / "_work" / "manifests"
    raw_out_dir = out_root / "_raw"
    tasks, groups, episodes_per_task = materialize_sealed_task_manifests(rows, work_manifest_dir)

    pg_raw = policy_gpus if policy_gpus is not None else gpu
    sg_raw = sim_gpus if sim_gpus is not None else gpu
    pg_list = [g.strip() for g in str(pg_raw).split(",") if g.strip()]
    sg_list = [g.strip() for g in str(sg_raw).split(",") if g.strip()]
    if not pg_list or not sg_list:
        raise ValueError(
            f"policy_gpus and sim_gpus must be non-empty GPU lists, got policy={pg_raw!r}, sim={sg_raw!r}"
        )
    eff_pg = ",".join(pg_list)
    eff_sg = ",".join(sg_list)
    eff_clients = int(clients_per_server) if clients_per_server is not None else (8 if batched_mode else 1)
    eff_max_batch = int(max_batch_size) if max_batch_size is not None else (8 if batched_mode else 1)
    eff_load_parallel = (
        int(load_parallel) if load_parallel is not None else (max(1, len(pg_list)) if batched_mode else None)
    )
    if not enable_colocated_mps and not enable_sim_gpu_mps and not enable_single_gpu_mps:
        os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)
        os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)

    pkg_root = str(Path(__file__).resolve().parents[1])
    prev_pp = os.environ.get("PYTHONPATH", "")
    if pkg_root not in prev_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{prev_pp}" if prev_pp else pkg_root

    ckpt_arg = ckpt_dir if ckpt_dir is not None else out_root / "_external_policy"
    argv: list[str] = [
        "--track",
        "viewrange_eval",
        "--ckpt-dir",
        str(ckpt_arg),
        "--output-dir",
        str(raw_out_dir),
        "--robotwin-repo",
        str(Path(robotwin_repo).resolve()),
        "--manifest-dir",
        str(work_manifest_dir),
        "--camera-range-config",
        str(Path(camera_config).resolve()),
        "--tasks",
        ",".join(tasks),
        "--episodes-per-task",
        str(episodes_per_task),
        "--groups",
        ",".join(groups),
        "--axes",
        ",".join(CAMERA_AXES),
        "--instruction-type",
        "seen",
        "--camera-seed",
        str(int(rows[0].get("camera_seed", 2027))),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--policy-gpus",
        eff_pg,
        "--sim-gpus",
        eff_sg,
        "--replicas-per-gpu",
        str(int(replicas_per_gpu)),
        "--clients-per-server",
        str(eff_clients),
        "--max-batch-size",
        str(eff_max_batch),
        "--batch-wait-ms",
        str(float(batch_wait_ms)),
        "--numa-pin",
        str(numa_pin),
        "--inference-horizon",
        str(int(inference_horizon)),
        "--compile-enabled",
        str(compile_enabled),
        "--dit-cache-enabled",
        str(dit_cache_enabled),
        "--worker-max-episodes",
        str(int(worker_max_episodes)),
    ]

    if set(pg_list) & set(sg_list) and not enable_colocated_mps:
        argv.append("--allow-shared-render-gpu")
    if batched_mode:
        argv.append("--batched-mode")
    if workers_per_sim_gpu is not None:
        argv.extend(["--workers-per-sim-gpu", str(int(workers_per_sim_gpu))])
    if shared_gpu_workers is not None:
        argv.extend(["--shared-gpu-workers", str(int(shared_gpu_workers))])
    if batch_buckets is not None:
        argv.extend(["--batch-buckets", str(batch_buckets)])
    if prompt_cache_maxsize is not None:
        argv.extend(["--prompt-cache-maxsize", str(int(prompt_cache_maxsize))])
    if dynamic_queue:
        argv.append("--dynamic-queue")
    if queue_block_size is not None:
        argv.extend(["--queue-block-size", str(int(queue_block_size))])
    if lpt_shards:
        argv.append("--lpt-shards")
    argv.append("--fast-sim-hooks" if fast_sim_hooks else "--no-fast-sim-hooks")
    if parallel_dual_arm_plan:
        argv.append("--parallel-dual-arm-plan")
    if fast_curobo_planner:
        argv.append("--fast-curobo-planner")
    if lazy_curobo_batch:
        argv.append("--lazy-curobo-batch")
    if shared_curobo_planner:
        argv.append("--shared-curobo-planner")
    if curobo_reset_mode is not None:
        argv.extend(["--curobo-reset-mode", str(curobo_reset_mode)])
    if not skip_intra_chunk_obs:
        argv.append("--no-skip-intra-chunk-obs")
    if not lean_camera:
        argv.append("--no-lean-camera")
    if denoise_steps is not None:
        argv.extend(["--denoise-steps", str(int(denoise_steps))])
    if eff_load_parallel is not None:
        argv.extend(["--load-parallel", str(int(eff_load_parallel))])
    if enable_single_gpu_mps:
        argv.append("--enable-single-gpu-mps")
    if mps_pipe_dir is not None:
        argv.extend(["--mps-pipe-dir", str(mps_pipe_dir)])
    if enable_colocated_mps:
        argv.append("--enable-colocated-mps")
    if allow_colocated_multi_replica:
        argv.append("--allow-colocated-multi-replica")
    if enable_sim_gpu_mps:
        argv.append("--enable-sim-gpu-mps")
    if sim_mps_pipe_dir is not None:
        argv.extend(["--sim-mps-pipe-dir", str(sim_mps_pipe_dir)])
    if policy_mps_thread_pct is not None:
        argv.extend(["--policy-mps-thread-pct", str(int(policy_mps_thread_pct))])
    if sim_shared_mps_thread_pct is not None:
        argv.extend(["--sim-shared-mps-thread-pct", str(int(sim_shared_mps_thread_pct))])
    if max_vulkan_restarts is not None:
        argv.extend(["--max-vulkan-restarts", str(int(max_vulkan_restarts))])
    if watchdog_timeout_s is not None:
        argv.extend(["--watchdog-timeout-s", str(float(watchdog_timeout_s))])
    if server_python is not None:
        argv.extend(["--server-python", str(server_python)])
    if client_python is not None:
        argv.extend(["--client-python", str(client_python)])
    if external_policy_name is not None:
        argv.extend(["--external-policy-name", str(external_policy_name)])
        argv.extend(["--external-action-type", str(external_action_type)])
        if external_state_dim is not None:
            argv.extend(["--external-state-dim", str(int(external_state_dim))])
        if external_server_cmd is not None:
            argv.extend(["--external-server-cmd", str(external_server_cmd)])
        if external_servers_running:
            argv.append("--external-servers-running")
        argv.extend(["--external-qpos-control-mode", str(external_qpos_control_mode)])
        if external_target_fps is not None:
            argv.extend(["--external-target-fps", str(float(external_target_fps))])
        if external_step_limit_reference_fps is not None:
            argv.extend(["--external-step-limit-reference-fps", str(float(external_step_limit_reference_fps))])
    if mask_scene:
        argv.append("--mask-scene")
    if mask_wrist:
        argv.append("--mask-wrist")
    if resume:
        argv.append("--resume")
    if overwrite_results:
        argv.append("--overwrite-results")
    if dry_run:
        argv.append("--dry-run")

    rc = int(eval_runner.main(argv))
    if rc != 0 or dry_run:
        return rc

    consolidate_and_verify_eval_outputs(
        raw_output_dir=raw_out_dir,
        final_output_dir=out_root,
        expected_rows=rows,
        frozen_manifest_sha256=manifest_sha,
    )
    return 0


__all__ = [
    "consolidate_and_verify_eval_outputs",
    "materialize_sealed_task_manifests",
    "resolve_default_manifest",
    "run_evaluation",
]
