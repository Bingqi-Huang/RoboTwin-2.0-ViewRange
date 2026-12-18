# High-Throughput Evaluation & Re-Rendering Acceleration Guide

Evaluating `15,000` closed-loop bimanual episodes (`50` tasks × `50` episodes × `6` camera groups) on `300M–5B+` parameter World-Action Models is prohibitively slow under default RoboTwin 2.0 execution (~`1,150+` single-worker hours estimated for chunked `ee` policies if run step-by-step). A core engineering contribution of **RoboTwin 2.0-ViewRange** is a **100% protocol-preserving evaluation engine** built with zero edits to upstream RoboTwin 2.0-Plus source files.

Inspired by decoupled render-skipping ideas pioneered in [`MINT-SJTU/RoboScope-Kit`](https://github.com/MINT-SJTU/RoboScope-Kit) (which reported `13.2×–15.8×` speedups on static-camera `qpos` RoboTwin Easy tasks), ViewRange extends optimization deep into **end-effector (`ee`) cuRobo motion planning, PhysX substep passive-force coalescing, dual-CUDA-stream bimanual planning, compile-bucketed micro-batching, and lock-based dynamic work stealing**. The engine runs out of the box on a **single GPU** and scales cleanly across **any number of GPUs (`1..N`)**—sustaining **`~387–425 eps/h per GPU`** (`2,319–2,550 eps/h` or `~6.0 hours` for `15,000` Full-Tier episodes on a `6`-GPU reference node) and running **`4.59×` faster in wall-clock (`~3.06×` per GPU)** on end-to-end long-horizon tasks than an already-batched RoboScope-Kit-style baseline.

---

## 1. Measured Acceleration vs. Vanilla RoboTwin 2.0 & RoboScope-Kit

### End-to-End Throughput & Speedup Summary

| Stage / System | Key Configuration | Measured / Reference Speed | Speedup vs. Stage-1 Batched Baseline | Speedup vs. Vanilla RoboTwin 2.0 |
|---|---|---:|---:|---:|
| **Vanilla RoboTwin 2.0 (`eval_policy.py`)** | 1 serial worker, per-step `get_obs()` + policy RPC, eager cuRobo batch build, unused `front_camera` rendered | `~13 eps/h` *(est. from `31.3×` extra obs/RPC calls)* | — | `1.0×` |
| **Ref: [`MINT-SJTU/RoboScope-Kit`](https://github.com/MINT-SJTU/RoboScope-Kit)** | Static-camera `qpos` RoboTwin Easy (`central` render mode; unsupported for `ee` / dynamic ViewRange cameras) | `5,000` Easy `qpos` eps in `66 min` (`4× RTX PRO 5000`) | Reference | `13.2×` (`1` GPU) – `15.8×` (`4` GPUs) |
| **Stage 1: RoboScope-Style Single Worker** | `lean_camera` + `--inference-horizon` chunk skip + `--fast-curobo-planner` | **`29.06 eps/h`** (`123.88 s/ep` measured) | — | **`~2.2×`** *(1 worker)* |
| **Stage 1: RoboScope-Style Compact (1 GPU)** | `1 GPU`, `B=8` batched server + `8` sim clients + chunk skip + `lean_camera` | **`195–296 eps/h`** (`2.02–3.08 h` for `600` eps measured) | Baseline class (`1` GPU) | **`~15×–23×`** *(`1` GPU)* |
| **Stage 1: RoboScope-Style Batched (`parity36`)** | `B=8`, `2+2` GPUs, `lean_camera` + chunk skip + `fast_curobo_planner` | **`2,024.7 s`** (`33.7 min`, `64.0 eps/h` on `36` long-horizon eps) | **`1.00×`** | `~4.9×` *(`parity36`)* |
| **Stage 2a: ViewRange Engine (`+ Hooks & Queue`)** | `+ --fast-sim-hooks --dynamic-queue --lpt-shards` (`B=16`, `1+5` ref GPUs) | **`492.8 s`** (`8.2 min`, `263.0 eps/h` on `parity36`) | **`4.11×` faster** | `~20×` *(`parity36`)* |
| **Stage 2b: ViewRange Full Engine (`+ Dual-Stream`)** | `+ --parallel-dual-arm-plan` (`B=16`, dynamic queue; scales to any `1..N` GPUs; `6`-GPU ref shown) | **`~387–425 eps/h/GPU`** · `440.8 s` (`parity36`) · `2,319–2,550 eps/h` (`~6.0 h` / `15k` eps on `6`-GPU ref) | **`4.59×` total (`~3.06×` / GPU)** | **`~32×` / GPU · `~193×` on `6`-GPU ref** *(vs. 1-worker est.)* |

*Note on **Vanilla RoboTwin 2.0** baseline estimate:* Measuring 6 closed-loop `OpenWAM-Alpha-Sim-RoboTwin-Full` rollouts (`3,908` control steps, `125` chunks) with `--inference-horizon` chunk skipping active already takes `123.88 s/ep` (`29.06 eps/h` on 1 worker), of which `90.11%` sits inside `take_action()`. Without chunk skipping (`3,908` instead of `125` `get_obs()` + policy RPC calls = `31.3×` more calls) and without `lean_camera`, unoptimized step-by-step execution drops to `~12–13 eps/h`.

### Component Micro-Benchmarks (Observed on Hardware)

| Optimization Component | CLI Flag / Mechanism | Measured Speedup / Reduction | Bit-Exact / Parity Check |
|---|---|---:|---|
| **Intra-Chunk Render & RPC Skip** | `--inference-horizon` (on by default) | **`96.8%` fewer obs/RPC calls** (`125` vs `3,908` steps) | Exact physics stepping preserved |
| **Bit-Exact Passive-Force & Capture Hooks** | `--fast-sim-hooks` | **`85.3%–85.8%` fewer `_entity_qf` calls** (`370,796/434,620` & `607,838/708,412` eliminated) | Identical episode rollout trajectories |
| **Dual-CUDA-Stream Bimanual cuRobo** | `--parallel-dual-arm-plan` | **`1.40×` `plan_path` speedup** (`118.14 → 84.29 ms/pair`) | `10/10` exact MotionGen status parity |
| **Lazy & Shared cuRobo Planner** | `--fast-curobo-planner` | Removes per-task `motion_gen_batch` rebuilds | Resets cleanly on `--curobo-reset-mode` |
| **Compile-Bucketed Micro-Batching + Cache** | `--max-batch-size 16 --batch-buckets 1,4,8,12,16,24` | **`2.28×` cached / `2.73×` vs cold `B=1`** (`5.14 → 14.01 chunks/s`, `26.4 GiB` peak) | Within bf16 tolerance (`0.37 mm` cached off) |
| **Lock-Free Dynamic Queue & LPT Balance** | `--dynamic-queue --lpt-shards` | Eliminates tail stragglers across variable-step tasks | `100%` crash-safe with `--resume` |
| **Sequential Video-Action (`LingBot-VA`)** | `channels_last_3d` VAE + `FastKVCacheSlotPool` | **`8.3×` VAE speedup**; `~27.2 h` / `15k` eps (`6`-GPU ref) | Exact diffusion steps & keyframe sync |

Every optimization preserves exact initial scenes, camera matrices, seeds, instructions, and closed-loop rollout semantics without modifying a single file inside RoboTwin 2.0-Plus.

---

## 2. Included Lossless Optimizations in Detail

### A. Rollout & Simulator Execution Speedups

1. **Intra-Chunk Observation & SAPIEN Render Skipping (`--inference-horizon`, enabled by default)**
   - Policies predicting action chunks of length `H` (e.g., `H = 32`) do not need SAPIEN camera rendering or WebSocket round-trips on intermediate open-loop steps inside an already predicted chunk.
   - Unless `--no-skip-intra-chunk-obs` is passed, intermediate steps within a chunk skip redundant RGB rendering and policy server RPCs while stepping physics identically.

2. **Unread Camera Pruning (`lean_camera`, enabled by default)**
   - Drops unused static cameras (such as the upstream `front_camera`) right after scene setup (`setup_demo()`), eliminating unnecessary ray-traced / rasterized render passes on every observation call (disable with `--no-lean-camera` if needed).

3. **Bit-Exact Fast Simulator Hooks (`--fast-sim-hooks`)**
   - In `ee` episodes, over `90%` of single-worker runtime sits in `take_action()`. `--fast-sim-hooks` attaches zero-edit runtime hooks on top of the RoboTwin task environment:
     - Coalesces `_entity_qf` zeroing across physics substeps per epoch (cutting `_entity_qf` calls by **`85.3%–85.8%`**).
     - Queries only the active gripper joint state during single-arm moves.
     - Skips redundant SAPIEN observation captures at step `0` and immediately after episode termination.
     - Suppresses high-frequency step-level logging overhead.

4. **cuRobo Motion Planner Caching & Lazy Batching (`--fast-curobo-planner`, `--lazy-curobo-batch`, `--shared-curobo-planner`)**
   - `--lazy-curobo-batch`: Defers constructing and warming unused `CuroboPlanner.motion_gen_batch` graphs until the first actual batch call.
   - `--shared-curobo-planner`: Shares warmed `CuroboPlanner` singletons across compatible tasks inside each simulator worker keyed strictly by `(yml_path, origin_pose, active_joints, all_joints)`, resetting cleanly per `--curobo-reset-mode {task_switch,episode,none}` (default: `task_switch`).
   - `--fast-curobo-planner`: Enables both lazy batch initialization and cross-task planner sharing with low-overhead CUDA pose calls (`CuroboPose`).

5. **Dual-CUDA-Stream Bimanual Planning (`--parallel-dual-arm-plan`)**
   - Left and right arm cuRobo `plan_path` calls normally consume **`~64.5%`** of `ee` episode wall time sequentially (`32.22% + 32.27%`).
   - Enabling `--parallel-dual-arm-plan` overlaps left-arm and right-arm `plan_path` computations onto two dedicated CUDA streams via a persistent 2-worker thread pool (**`1.40×`** measured `plan_path` speedup, requires `--fast-sim-hooks`).

---

### B. Multi-GPU Serving, Micro-Batching & Scheduling

6. **Flexible Single-GPU / Disjoint or Co-Located Multi-GPU Serving + Dynamic Micro-Batching (`--gpus`, `--policy-gpus`, `--sim-gpus`, `--max-batch-size`, `--batch-buckets`)**
   - Supports any hardware size from `1` GPU (`--gpu 0`), to co-located `N`-GPU nodes (`--gpus 0,1,...,N-1` without CUDA MPS), to arbitrary disjoint policy/simulation GPU splits (`--policy-gpus` and `--sim-gpus`).
   - `--max-batch-size` (`> 1`, e.g., `8` or `16`), `--batch-wait-ms`, and `--batch-buckets` (e.g., `1,4,8,12,16,24`) enable compile-friendly dynamic request coalescing across concurrent WebSocket simulation clients, with `--prompt-cache-maxsize` caching encoded text prompt embeddings (`6.14 → 14.01 chunks/s`, `2.28×`).

7. **Crash-Safe Dynamic Work-Stealing Queue & LPT Shard Balancing (`--dynamic-queue`, `--lpt-shards`)**
   - Different RoboTwin tasks vary widely in episode step limits (`_eval_step_limit.yml`) and planning cost.
   - `--lpt-shards` assigns shards via deterministic Longest-Processing-Time-first bin packing weighted by task step limits to keep shard runtime skew minimal.
   - `--dynamic-queue` replaces static sharding with an `fcntl.flock` atomic work-stealing block queue (`--queue-block-size`) prioritized by task affinity to eliminate long-tail straggler GPUs.

8. **Socket-Local NUMA CPU Affinity (`--numa-pin`)**
   - `--numa-pin {auto,socket,strict,off}` binds policy servers and simulator workers to PCIe-local CPU cores and NUMA sockets (especially helpful on dual-socket hosts; defaults to `off` for single-GPU portability).

9. **Opt-In CUDA MPS Controls & Long-Run VRAM Safety Guards**
   - Multi-process rendering MPS remains off by default and can be opted into when sharing GPUs (`--enable-single-gpu-mps`, `--enable-sim-gpu-mps`, `--enable-colocated-mps`, `--policy-mps-thread-pct`, `--sim-shared-mps-thread-pct`).
   - `--worker-max-episodes N` cleanly recycles simulator worker OS processes every `N` episodes to reclaim long-lived SAPIEN/Vulkan/cuRobo VRAM allocations without losing progress; `--max-vulkan-restarts` and `--resume` recover cleanly from transient Vulkan allocation errors.

---

## 3. Ready-to-Use Evaluation Recipes

### Recipe 1: Single-GPU Portable Default (Zero MPS, Zero NUMA)

Best starting point for verifying a new adapter or running on a single workstation GPU:

```bash
python scripts/run_eval.py \
  --tier compact \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/compact_eval \
  --external-policy-name my_policy \
  --external-action-type ee \
  --external-server-cmd "python -m my_policy.serve --host {host} --port {port}" \
  --gpu 0
```

### Recipe 2: Single-GPU Accelerated (Lossless Simulator & Planner Hooks)

Enables zero-edit SAPIEN/cuRobo optimizations on a single GPU while still keeping MPS and NUMA pinning disabled:

```bash
python scripts/run_eval.py \
  --tier compact \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/compact_fast \
  --external-policy-name my_policy \
  --external-action-type ee \
  --external-server-cmd "python -m my_policy.serve --host {host} --port {port}" \
  --gpu 0 \
  --fast-sim-hooks \
  --fast-curobo-planner \
  --parallel-dual-arm-plan \
  --lpt-shards
```

### Recipe 3: Multi-GPU High-Throughput (Any N GPUs)

Works on **any number of GPUs** (`2`, `4`, `8`, or any `N` GPUs). Split GPUs cleanly between policy servers (`--policy-gpus`) and SAPIEN/cuRobo workers (`--sim-gpus`), or share GPUs co-located via `--gpus 0,1,...,N-1`—with dynamic work-stealing, socket-local NUMA affinity, planner caching, and periodic worker VRAM recycling (safe to `--resume` at any time):

```bash
# Example on 4 GPUs (2 policy + 2 simulation). Substitute any GPU lists for 2, 8, or N GPUs:
python scripts/run_eval.py \
  --tier full \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/full_fast \
  --external-policy-name my_policy \
  --external-action-type ee \
  --external-server-cmd "python -m my_policy.serve --host {host} --port {port} --gpu {gpu}" \
  --policy-gpus 0,1 \
  --sim-gpus 2,3 \
  --workers-per-sim-gpu 8 \
  --max-batch-size 16 \
  --batch-wait-ms 8.0 \
  --batch-buckets 1,4,8,12,16,24 \
  --fast-sim-hooks \
  --fast-curobo-planner \
  --parallel-dual-arm-plan \
  --dynamic-queue \
  --queue-block-size 5 \
  --lpt-shards \
  --numa-pin auto \
  --worker-max-episodes 25 \
  --resume
```

#### Choosing Flags for Any GPU Count (`1` to `N` GPUs)

| Host GPUs | Disjoint Split (Zero-MPS Recommended) | Co-Located Layout (1:1 Policy + Sim per GPU) | Notes |
|---:|---|---|---|
| **1 GPU** | `—` | `--gpu 0` (or add `--batched-mode`) | Recipe 1 / Recipe 2; ideal for debugging or compact runs |
| **2 GPUs** | `--policy-gpus 0 --sim-gpus 1 --workers-per-sim-gpu 8` | `--gpus 0,1 --batched-mode` | Cleanly separates policy inference from Vulkan rendering |
| **4 GPUs** | `--policy-gpus 0,1 --sim-gpus 2,3 --workers-per-sim-gpu 8` | `--gpus 0,1,2,3 --batched-mode` | Balanced `2+2` split; add `--fast-sim-hooks --dynamic-queue` |
| **8 GPUs** | `--policy-gpus 0,1,2,3,4,5 --sim-gpus 6,7 --workers-per-sim-gpu 8` | `--gpus 0,1,2,3,4,5,6,7 --batched-mode` | Adjust policy/sim ratio to match your model's inference cost |
| **Any `N` GPUs** | `--policy-gpus <POLICY_IDS> --sim-gpus <SIM_IDS>` | `--gpus <ALL_IDS>` (with `1` replica/GPU) | Throughput scales ~linearly at `~387–425 eps/h/GPU` (`ee`) |

Add `--dry-run` to any command above to inspect the resolved shards, GPUs, ports, and enabled hooks on CPU before touching any GPU.

---

## 4. Single-Pass Multi-Camera Dataset Re-Rendering

In [scripts/run_rerender.py](scripts/run_rerender.py):
- Renders all requested viewpoints (`head_camera`, `head_camera_pert_0`, `head_camera_pert_1`, and optionally wrists) inside **one shared SAPIEN physics replay pass** per episode.
- `--reuse-official-wrists` copies bit-exact wrist frames from the source HDF5s to halve SAPIEN ray-traced camera passes (`6 -> 3`, or pass `--no-reuse-official-wrists` to live-render wrists with the head-camera mount hidden).
- `--max-episodes-per-worker 15` recycles Vulkan/OIDN memory automatically every 15 episodes.
