<div align="center">

<img src="assets/hero_banner.png" alt="RoboTwin 2.0-ViewRange Benchmark Hero Banner" width="100%" />

<h1>RoboTwin 2.0-ViewRange</h1>

<p>
  <strong>A Wide-Range Camera Viewpoint Generalization Benchmark, Multi-View Dataset &amp; High-Throughput Lossless Evaluation Engine for World-Action and VLA Models</strong>
</p>

<p>
  <a href="https://bingqi-huang.github.io/RoboTwin-2.0-ViewRange/">
    <img src="https://img.shields.io/badge/Leaderboard-%F0%9F%8F%86%20Live%20GH%20Pages-0284c7?style=for-the-badge" alt="Live Leaderboard" />
  </a>
  <a href="https://huggingface.co/datasets/Bingqiii/RoboTwin-2.0-ViewRange">
    <img src="https://img.shields.io/badge/Dataset-%F0%9F%A4%97%20HuggingFace%20(43%20GB)-f59e0b?style=for-the-badge" alt="HuggingFace Dataset" />
  </a>
  <a href="ACCELERATION.md">
    <img src="https://img.shields.io/badge/Eval%20Engine-4.59x%20vs%20Batched%20%7C%201%20to%20N%20GPUs-e11d48?style=for-the-badge" alt="High-Throughput Engine" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge" alt="MIT License" />
  </a>
  <img src="https://img.shields.io/badge/Tasks-50%20Bimanual-6366f1?style=for-the-badge" alt="50 Bimanual Tasks" />
  <img src="https://img.shields.io/badge/Eval-24%20Models%20%7C%2015%2C000%20Full%20%7C%20600%20Compact-8b5cf6?style=for-the-badge" alt="Evaluation Tiers" />
</p>

<p>
  <a href="https://bingqi-huang.github.io/RoboTwin-2.0-ViewRange/">Project Page &amp; Leaderboard</a> &nbsp;·&nbsp;
  <a href="#high-throughput-lossless-evaluation-engine">Acceleration Engine</a> &nbsp;·&nbsp;
  <a href="#reference-leaderboard">Leaderboard (24 Models)</a> &nbsp;·&nbsp;
  <a href="#camera-groups--perturbation-ranges">Camera Protocol</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="DATASET.md">Dataset</a> &nbsp;·&nbsp;
  <a href="THIRD_PARTY_INTERFACE.md">Third-Party Adapter</a>
</p>

</div>

---

## Overview

The official *Camera Viewpoints* track of **RoboTwin 2.0-Plus** keeps the head camera close to its nominal pose: distance scales only within `[0.85, 1.0]`, orientation changes stay within `5 deg` about world axes, tabletop orbiting is disabled, the distance pivot sits below the tabletop (`z = 0.37 m`), and the static camera-mount pole remains visible. Because this range covers only small viewpoint perturbations, policies can generalize well there while failing dramatically once the camera orbits around the scene.

**RoboTwin 2.0-ViewRange** provides a complete benchmark suite, a `43 GB` multi-view training dataset, and a **high-throughput lossless evaluation engine** across all **50 `aloha-agilex` bimanual manipulation tasks** of RoboTwin 2.0:

- **High-Throughput Lossless Evaluation Engine (Core Contribution):** Extends chunk-aware render-skipping ideas ([MINT-SJTU/RoboScope-Kit](https://github.com/MINT-SJTU/RoboScope-Kit)) with bit-exact SAPIEN/PhysX simulator hooks (`85.3%` passive-force call reduction), dual-CUDA-stream cuRobo arm planning (`1.40×`), compile-bucketed dynamic micro-batching (`2.28×–2.73×`), and lock-based dynamic work stealing. Runs out of the box on a **single GPU** (`--gpu 0`) and scales linearly across **any number of GPUs** (`--gpus 0,1,...,N-1` co-located or any disjoint `--policy-gpus` / `--sim-gpus` split)—sustaining **`~387–425 eps/h per GPU`** (`~32×` per-GPU vs. Vanilla RoboTwin 2.0, **`4.59×` wall-clock / `~3.06×` per-GPU** on `parity36` vs. a RoboScope-style batched baseline, and `~6.0 hours` total for `15,000` Full-Tier `ee` episodes on a 6-GPU reference node).
- **Four Independent Perturbation Axes:** `distance` (`0.85x – 2.00x`), `azimuth` (`±1° – ±75°` orbit around world `+Z`), upward-only `elevation` (`+1° – +30°` with level horizon), and simultaneous 3-axis camera-local `rotation` (`±1° – ±10°` in `yaw, pitch, roll`), orbiting a tabletop pivot at `z = 0.74 m` (`z = 0.64 m` on `place_dual_shoes`) with the static mount pole visually hidden (`hide_camera_mount: true`).
- **Six Paired Camera Groups:** Separates seen viewpoints (`training_range`), an interior interpolation gap never seen in training (`held_out`), three progressively farther extrapolation bands (`near`, `middle`, `far`), and the unperturbed `normal` camera on **identical frozen episodes** (same seeds and instructions).
- **Two Official Evaluation Tiers:**
  - **Full Tier** (`15,000` episodes / model): `50` tasks × `50` episodes × `6` camera groups.
  - **Compact Tier** (`600` episodes / model): Official fast-screening tier (`20` stratified tasks × first `5` episodes × `6` camera groups, exact strict subset of Full Tier; carries wider bootstrap CIs and `40%/20%/20%/20%` axis weighting).
- **Standard Camera Inputs:** Perturbed `head_camera` (`320 × 240`) paired with both **unperturbed wrist cameras (`left_camera`, `right_camera`)** as standard policy inputs (`--mask-wrist` available for ablations).

<div align="center">
  <img src="assets/multiview_examples.png" alt="Real Rendered Head-Camera Views Across Perturbation Axes" width="100%" />
  <br />
  <sub><b>Real SAPIEN 3 renders across perturbation axes</b> on <code>blocks_ranking_rgb</code> from the ViewRange multi-view dataset.</sub>
</div>

---

## High-Throughput Lossless Evaluation Engine

Evaluating `15,000` closed-loop bimanual episodes with `ee` (cuRobo) control under default step-by-step RoboTwin 2.0 rollout takes an estimated `~1,150+` hours on a single worker. While [`MINT-SJTU/RoboScope-Kit`](https://github.com/MINT-SJTU/RoboScope-Kit) demonstrated `13.2×–15.8×` acceleration on static-camera `qpos` tasks (`5,000` Easy episodes in `66 min` on `4` GPUs), its centralized rendering pipeline does not support end-effector (`ee`) cuRobo motion planning or dynamic SAPIEN camera re-mounting.

RoboTwin 2.0-ViewRange packages a zero-upstream-edit, **100% bit-exact evaluation acceleration stack** built specifically for heavy `ee` and video-action WAM policies:

| System / Optimization Stage | Throughput / Wall-Clock | Speedup vs. Stage-1 Batched | Speedup vs. Vanilla RoboTwin 2.0 |
|---|---|---:|---:|
| **Vanilla RoboTwin 2.0** *(1 serial worker, per-step render/RPC)* | `~13 eps/h` *(est. from `31.3×` extra obs/RPC calls)* | — | `1.0×` |
| **Ref: [`RoboScope-Kit`](https://github.com/MINT-SJTU/RoboScope-Kit)** *(static-camera `qpos` Easy only)* | `5,000` Easy `qpos` eps in `66 min` (`4` GPUs) | Reference | `13.2×` (`1` GPU) – `15.8×` (`4` GPUs) |
| **Stage 1: RoboScope-Style Render Skip** *(`1` worker, `ee`)* | **`29.06 eps/h`** (`123.88 s/ep` measured) | — | `~2.2×` *(1 worker)* |
| **Stage 1: RoboScope-Style Batched** *(`B=8`, `2+2` GPUs, `parity36`)* | **`2,024.7 s`** (`33.7 min`, `64.0 eps/h`) | `1.00×` | `~4.9×` *(`parity36`)* |
| **Stage 2a: ViewRange Engine** *(`+ --fast-sim-hooks --dynamic-queue`, `B=16`, `1+5` ref)* | **`492.8 s`** (`8.2 min`, `263.0 eps/h` on `parity36`) | **`4.11×` (`~2.74×`/GPU)** | `~20×` *(`parity36`)* |
| **Stage 2b: ViewRange Full Engine** *(`+ --parallel-dual-arm-plan`, scales to `1..N` GPUs)* | **`~387–425 eps/h/GPU`** · `440.8 s` (`parity36`) · `2,319–2,550 eps/h` (`~6.0 h` on `6`-GPU ref) | **`4.59×` (`~3.06×`/GPU)** | **`~32×` / GPU · `~193×` on `6`-GPU ref** *(vs. 1-worker est.)* |

- **`96.8%` fewer SAPIEN obs/RPC calls** (`--inference-horizon` chunk skip + `lean_camera` unread camera pruning).
- **`85.3%–85.8%` redundant `_entity_qf` passive-force resets eliminated** (`--fast-sim-hooks`), plus **`1.40×` parallel left/right cuRobo planning** across two CUDA streams (`--parallel-dual-arm-plan`, `10/10` exact MotionGen status parity).
- **`2.28×–2.73×` policy server throughput** via compile-bucketed dynamic micro-batching & prompt caching (`5.14 → 14.01 chunks/s` at `B=16`, `26.4 GiB` peak VRAM).
- **`LingBot-VA` acceleration:** `channels_last_3d` VAE (`8.3×` speedup), contiguous KV-cache slot pool, and dynamic work stealing finish all `15,000` episodes in `~27.2 h` on our `6`-GPU reference node (scales across arbitrary `N` GPUs).

All optimization flags, micro-benchmarks, and single- / arbitrary multi-GPU launch recipes live in **[ACCELERATION.md](ACCELERATION.md)**.

---

## Camera Groups & Perturbation Ranges

Every perturbed evaluation or training camera modifies one axis relative to the nominal `aloha-agilex` `head_camera`:

| Axis | `normal` | `training_range` (Seen) | `held_out` (Never in Train) | `near` Band | `middle` Band | `far` Band | Geometry & Sampling Rule |
|---|---:|---:|---:|---:|---:|---:|---|
| **`distance`** (`scale`) | `1.00×` | `[0.85, 1.55]` \ `held_out` \ `[0.99, 1.01]` | `[1.23, 1.32]` | `(1.55, 1.70]` | `(1.70, 1.85]` | `(1.85, 2.00]` | Radial scale from tabletop pivot; excludes `[0.99, 1.01]` nominal deadband in training |
| **`azimuth`** (`\|az\|`) | `0°` | `[1°, 45°]` \ `[16°, 24°]` | `[16°, 24°]` | `(45°, 55°]` | `(55°, 65°]` | `(65°, 75°]` | Orbit around world `+Z`; random symmetric `±` sign |
| **`elevation`** (`+el`) | `0°` | `[1°, 8°]` \ `[5°, 6°]` | `[5°, 6°]` | `(8°, 15°]` | `(15°, 22°]` | `(22°, 30°]` | **Upward-only (`positive_only: true`)**, preserves level horizon (`cam_left[2] == 0`) |
| **`rotation`** (`yaw, pitch, roll`) | `(0°, 0°, 0°)` | Each `\|a\|` in `[1°, 7°]` \ `[4°, 6°]` | `[4°, 6°]` | `(7°, 8°]` | `(8°, 9°]` | `(9°, 10°]` | **All 3 local axes perturbed simultaneously** in intrinsic order `R_yaw_Z @ R_pitch_Y @ R_roll_X` |

<div align="center">
  <img src="assets/fig_cameras.png" alt="Camera Distribution Geometry Overview" width="100%" />
  <br />
  <sub><b>Geometric camera distribution comparison:</b> (a) LIBERO-Plus camera range axes (reference), and (b) <b>RoboTwin 2.0-ViewRange</b> 3D tabletop orbit geometry and evaluation bands.</sub>
</div>

<br />

<div align="center">
  <img src="assets/fig_app_views_robotwin.png" alt="Rendered RoboTwin Camera Views Across Groups and Axes" width="88%" />
  <br />
  <sub><b>Rendered RoboTwin 2.0-ViewRange camera groups</b> spanning <code>normal</code>, <code>training_range</code>, <code>held_out</code>, and out-of-range <code>near</code> / <code>middle</code> / <code>far</code> bands.</sub>
</div>

Full mathematical formulas, isolated `SeedSequence(2027)` seeding, and exact contrast with official RoboTwin 2.0-Plus are documented in [PROTOCOL.md](PROTOCOL.md).

---

## Reference Leaderboard

Interactive sortable tables, confidence intervals, degradation curves, weight-source links, and per-axis breakdowns live on the [**Live Leaderboard Website**](https://bingqi-huang.github.io/RoboTwin-2.0-ViewRange/) and in [results/LEADERBOARD.md](results/LEADERBOARD.md).

- **Track A (*ViewRange SFT*):** Checkpoints fine-tuned strictly on the official `2,500`-demonstration ViewRange multi-view training set.
- **Track B (*Off-the-Shelf / Unrestricted*):** Official public checkpoints evaluated zero-shot without ViewRange fine-tuning, as well as checkpoints trained with unrestricted external data.

### Full Tier (`50 tasks × 50 episodes × 6 groups = 15,000 episodes / model`, Success %)

Evaluates four open-weight RoboTwin checkpoints both **zero-shot (as released)** and after **standard multi-view supervised fine-tuning (+ ViewRange SFT)** on the ViewRange training set:

| Rank | Model | Base Weights | Training | Track | Normal | Training Range | Held Out | Near | Middle | Far | **New (mean)** | Official RoboTwin 2.0-Plus |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **LingBot-VA (RoboTwin) + ViewRange SFT** | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | ViewRange SFT | Track A | 80.4 | 77.0 | 75.9 | 56.4 | 37.1 | 26.1 | **39.9** | 60.8 |
| 2 | **OpenWAM-Alpha-Sim-RoboTwin-Full + ViewRange SFT** | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | ViewRange SFT | Track A | 90.6 | 88.2 | 76.3 | 52.2 | 24.6 | 16.5 | **31.1** | 57.4 |
| 3 | **OpenWAM-Study Dual-System IDM + ViewRange SFT** | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | ViewRange SFT | Track A | 90.1 | 85.5 | 80.2 | 45.1 | 20.7 | 12.0 | **25.9** | 61.0 |
| 4 | **OpenWAM-Study Single-System Vanilla + ViewRange SFT** | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | ViewRange SFT | Track A | 90.4 | 83.4 | 74.8 | 34.8 | 12.9 | 7.8 | **18.5** | 49.7 |
| 5 | **LingBot-VA (RoboTwin)** | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | Zero-Shot | Track B | 90.6 | 46.2 | 34.4 | 22.4 | 17.0 | 12.5 | **17.3** | 26.0 |
| 6 | **OpenWAM-Alpha-Sim-RoboTwin-Full** | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | Zero-Shot | Track B | 92.8 | 45.7 | 32.1 | 20.6 | 14.7 | 9.9 | **15.1** | 26.8 |
| 7 | **OpenWAM-Study Dual-System IDM** | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | Zero-Shot | Track B | 86.6 | 30.1 | 19.8 | 10.7 | 6.7 | 4.6 | **7.3** | 10.2 |
| 8 | **OpenWAM-Study Single-System Vanilla** | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | Zero-Shot | Track B | 84.6 | 26.7 | 18.8 | 9.0 | 6.1 | 5.3 | **6.8** | 8.4 |

### Compact Tier Highlights: External Public WAMs & OpenWAM Checkpoints (`600` Episodes / Model)

We evaluate **`24` real models** on the official `600`-episode Compact Tier—covering **6 external public WAM checkpoints** (`PICA-WAM`, `LingBot-VA`, `Faster-WAM`, `InternW0`, `Motus`, `ImageWAM`), **`14` official `OpenWAM-Alpha` & `OpenWAM-Study` checkpoints** (architectures & from-scratch visual encoders), and **`4` ViewRange SFT baselines**:

| Model | Category | Official Weight Source | Training | Normal | Training Range | Held Out | Near | Middle | Far | **New (mean)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LingBot-VA (RoboTwin) + ViewRange SFT** | ViewRange SFT | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | ViewRange SFT | 71 | 78 | 73 | 57 | 36 | 26 | **39.7** |
| **OpenWAM-Study Dual-System IDM + ViewRange SFT** | ViewRange SFT | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | ViewRange SFT | 92 | 91 | 85 | 52 | 27 | 20 | **33.0** |
| **OpenWAM-Alpha-Sim-RoboTwin-Full + ViewRange SFT** | ViewRange SFT | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | ViewRange SFT | 95 | 90 | 78 | 50 | 30 | 17 | **32.3** |
| **PICA-WAM (InternW0-Delta)** | External Public WAM | [`xdzouyd/PICA-WAM`](https://huggingface.co/xdzouyd/PICA-WAM) | Zero-Shot | 90 | 70 | 71 | 39 | 27 | 22 | **29.3** |
| **OpenWAM-Study Joint Self-Attn (Video Reads Action)** | OpenWAM-Study | [`OpenWAM/robotwin_dual_system_joint_self_attention_video_sees_action`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_video_sees_action) | Zero-Shot | 86 | 51 | 36 | 25 | 22 | 19 | **22.0** |
| **OpenWAM-Study Joint Self-Attn (Isolated)** | OpenWAM-Study | [`OpenWAM/robotwin_dual_system_joint_self_attention_isolated`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_isolated) | Zero-Shot | 92 | 56 | 39 | 23 | 22 | 17 | **20.7** |
| **OpenWAM-Study DINOv3 (From Scratch)** | OpenWAM-Study | [`OpenWAM/robotwin_dual_system_joint_self_attention_dinov3`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_dinov3) | Zero-Shot | 83 | 47 | 35 | 22 | 23 | 17 | **20.7** |
| **LingBot-VA (RoboTwin)** | External Public WAM | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | Zero-Shot | 91 | 49 | 36 | 24 | 14 | 12 | **16.7** |
| **Faster-WAM** | External Public WAM | [`hustvl/FasterWAM`](https://huggingface.co/hustvl/FasterWAM) | Zero-Shot | 95 | 48 | 35 | 21 | 12 | 9 | **14.0** |
| **InternW0 (RoboTwin-clean)** | External Public WAM | [`InternRobotics/InternW0-RoboTwin-clean`](https://huggingface.co/InternRobotics/InternW0-RoboTwin-clean) | Zero-Shot | 85 | 46 | 39 | 18 | 14 | 9 | **13.7** |
| **OpenWAM-Alpha-Sim-RoboTwin-Full** | OpenWAM-Alpha | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | Zero-Shot | 96 | 52 | 35 | 21 | 12 | 8 | **13.7** |
| **Motus (RoboTwin 2.0)** | External Public WAM | [`motus-robotics/Motus_robotwin2`](https://huggingface.co/motus-robotics/Motus_robotwin2) | Zero-Shot | 88 | 39 | 31 | 19 | 9 | 12 | **13.3** |
| **ImageWAM (FLUX.2-4B)** | External Public WAM | [`yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin`](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin) | Zero-Shot | 94 | 49 | 30 | 13 | 8 | 10 | **10.3** |

*See all **`24` Compact-Tier models** with 95% task-bootstrap confidence intervals, paired comparisons, and direct HuggingFace weight links in [results/LEADERBOARD.md](results/LEADERBOARD.md) and on the [**Live Leaderboard**](https://bingqi-huang.github.io/RoboTwin-2.0-ViewRange/).*

---

<a id="quickstart"></a>

## Quickstart

### 1. Install Package & Dependencies

Requires Python `>= 3.10` (plus a checkout of [RoboTwin 2.0-Plus](https://github.com/TianxingChen/RoboTwin) pinned to commit `8f07761` for closed-loop simulation; ViewRange patches environments dynamically at runtime with **zero upstream file edits**):

```bash
git clone https://github.com/Bingqi-Huang/RoboTwin-2.0-ViewRange.git
cd RoboTwin-2.0-ViewRange
pip install --no-build-isolation --no-deps -e .
```

All CLI scripts under `scripts/` also bootstrap the package path automatically and run directly (`python scripts/<tool>.py`).

### 2. Verify Frozen Evaluation Manifests (CPU Only)

```bash
python scripts/verify_manifests.py
```

### 3. Download the 43 GB Multi-View Training Dataset from HuggingFace

Hosted at [**Bingqiii/RoboTwin-2.0-ViewRange**](https://huggingface.co/datasets/Bingqiii/RoboTwin-2.0-ViewRange) under the **MIT License** (50 per-task `.tar` archives covering `2,500` clean replayed demonstrations × `5` camera streams + SHA-256 checksums):

```bash
hf download Bingqiii/RoboTwin-2.0-ViewRange \
  --repo-type dataset \
  --local-dir ./robotwin2_viewrange_data

mkdir -p ./robotwin2_viewrange_data/dataset
for f in ./robotwin2_viewrange_data/tasks/*.tar; do
  tar -xf "$f" -C ./robotwin2_viewrange_data/dataset/
done
```

See [DATASET.md](DATASET.md) for the full HDF5 schema (`observation/{head_camera, head_camera_pert_0, head_camera_pert_1, left_camera, right_camera}`), checksum verification, and single-pass SAPIEN re-rendering instructions (`scripts/run_rerender.py`).

### 4. Evaluate a Policy

Default execution runs on a single GPU (`--gpu 0`) with zero CUDA MPS and zero NUMA CPU pinning:

```bash
python scripts/run_eval.py \
  --tier compact \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/my_policy_compact \
  --external-policy-name my_policy \
  --external-action-type ee \
  --external-server-cmd "python -m my_policy.serve --host {host} --port {port}" \
  --gpu 0
```

Scale to **any number of GPUs** (`2`, `4`, `8`, or any `N` GPUs—disjoint or co-located) with the protocol-preserving acceleration hooks ([ACCELERATION.md](ACCELERATION.md)):

```bash
# Disjoint policy + simulation GPUs (works for any M+K split: e.g. 0 / 1, 0,1 / 2,3, or 0..5 / 6,7)
python scripts/run_eval.py \
  --tier full \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/my_policy_full \
  --external-policy-name my_policy \
  --external-action-type ee \
  --external-server-cmd "python -m my_policy.serve --host {host} --port {port} --gpu {gpu}" \
  --policy-gpus 0,1 --sim-gpus 2,3 --workers-per-sim-gpu 8 \
  --max-batch-size 16 --batch-buckets 1,4,8,12,16,24 \
  --fast-sim-hooks --fast-curobo-planner --parallel-dual-arm-plan \
  --dynamic-queue --lpt-shards --numa-pin auto --resume

# Or co-located across any N GPUs (e.g. --gpus 0,1,2,3 without disjoint splitting):
#   replace --policy-gpus/--sim-gpus with --gpus 0,1,2,3
```

Implement [robotwin_viewrange/example_adapter.py](robotwin_viewrange/example_adapter.py) (`ViewRangePolicy`) to connect any external PyTorch / JAX / VLA model over JSON WebSockets ([THIRD_PARTY_INTERFACE.md](THIRD_PARTY_INTERFACE.md)).

### 5. Score Results & Compute Paired Differences (CPU Only)

```bash
# Score one model across all 6 camera groups, New (mean), 4 axes, and 10,000 task-cluster bootstrap CIs
python scripts/score_results.py outputs/my_policy_full/episode_results.jsonl

# Paired comparison (ViewRange SFT minus Zero-Shot Official Checkpoint) on identical (group, task, episode) keys
python scripts/score_results.py \
  results/full_50x50x6/openwam_alpha_robotwin_full__official.jsonl \
  --compare results/full_50x50x6/openwam_alpha_robotwin_full__viewrange_sft.jsonl \
  --label-a "OpenWAM-Alpha-Sim-RoboTwin-Full" \
  --label-b "OpenWAM-Alpha-Sim-RoboTwin-Full + ViewRange SFT"
```

---

## Repository Structure

```text
RoboTwin-2.0-ViewRange/
├── README.md                        # Benchmark overview, acceleration highlights, and leaderboard
├── ACCELERATION.md                  # Measured speedups vs. Vanilla & RoboScope-Kit + recipes
├── PROTOCOL.md                      # Camera math, sampling rules, manifest & bootstrap protocol
├── DATASET.md                       # 43 GB multi-view training set, HuggingFace guide, HDF5 schema
├── THIRD_PARTY_INTERFACE.md         # JSON-over-WebSocket protocol & custom policy adapter guide
├── LICENSE & NOTICE                 # MIT License and upstream RoboTwin 2.0 / 2.0-Plus attribution
├── assets/                          # Hero mosaic banner, camera geometry & multi-view renders
├── figures/                         # Publication PDF figures
├── configs/camera_ranges.yaml       # Canonical perturbation bounds & nominal camera configuration
├── manifests/                       # Frozen eval manifests (15,000 / 600), training manifest, SHA-256
├── results/                         # Streamlined JSONLs (8 Full, 8 Official contrast, 24 Compact) & LEADERBOARD.md
├── docs/                            # GitHub Pages leaderboard site (index.html, app.js, styles.css, data/)
├── robotwin_viewrange/              # Python API (camera, manifests, evaluate, scoring, example_adapter)
├── scripts/                         # CLI tools (verify, generate, hash, package, run_rerender, run_eval, score)
└── tests/                           # CPU unit & integration test suite
```

---

## License & Citation

Released under the **MIT License** ([LICENSE](LICENSE)), preserving upstream MIT attribution for **RoboTwin 2.0** and **RoboTwin 2.0-Plus** ([NOTICE](NOTICE)).

```bibtex
@misc{robotwin2_viewrange,
  title  = {RoboTwin 2.0-ViewRange: A Wide-Range Camera Viewpoint Generalization Benchmark},
  author = {RoboTwin 2.0-ViewRange Contributors},
  year   = {2026},
  url    = {https://github.com/Bingqi-Huang/RoboTwin-2.0-ViewRange}
}
```
