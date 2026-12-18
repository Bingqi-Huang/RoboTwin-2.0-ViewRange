# RoboTwin 2.0-ViewRange Multi-View Training Dataset

This document describes the multi-view training dataset built by replaying the official RoboTwin 2.0 `aloha-agilex_clean_50` demonstrations across the `training_range` camera distribution, along with checksum verification, packaging tools, and faithful SAPIEN re-rendering instructions.

---

## 1. Overview & Scope

- **Source Demonstrations:** Official RoboTwin 2.0 `aloha-agilex_clean_50` trajectories (`50` tasks × `50` demonstrations = `2,500` demonstrations; upstream dataset [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) is **MIT Licensed**).
- **Rendered Camera Streams per Episode (`5` cameras):**
  1. `head_camera`: normal unperturbed `aloha-agilex` head camera (`320 x 240`).
  2. `head_camera_pert_0`: first perturbed head camera sampled strictly inside `training_range`.
  3. `head_camera_pert_1`: second perturbed head camera sampled strictly inside `training_range`.
  4. `left_camera`: unperturbed left gripper wrist camera (`320 x 240`, standard input).
  5. `right_camera`: unperturbed right gripper wrist camera (`320 x 240`, standard input).
- **Benchmark Boundary (Raw Data vs. Model Features):**
  - **Included in the ViewRange dataset:** The `2,500` multi-view demonstrations stored as `50` clean per-task `.tar` archives on HuggingFace ([`Bingqiii/RoboTwin-2.0-ViewRange`](https://huggingface.co/datasets/Bingqiii/RoboTwin-2.0-ViewRange), containing `5,000` HDF5 + instruction JSON files totaling `45,843,935,177` bytes = `42.69 GiB`, or `7,500` local files totaling `45,847,375,208` bytes with completion sidecars), plus `manifests/train_cameras.jsonl` and `manifests/train_data_raw_43gb.sha256`.
  - **Explicitly excluded:** Any model-specific pre-encoded latent caches (e.g., VAE feature stores) are tied to individual model visual encoders and do **not** belong to the benchmark.
- **License:** Distributed under the **MIT License**, matching both upstream [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) and **RoboTwin 2.0-Plus**.

---

## 1.5 Downloading from HuggingFace

The full `43 GB` multi-view training set is hosted at [`Bingqiii/RoboTwin-2.0-ViewRange`](https://huggingface.co/datasets/Bingqiii/RoboTwin-2.0-ViewRange) as `50` per-task `.tar` archives under `tasks/`:

```bash
hf download Bingqiii/RoboTwin-2.0-ViewRange \
  --repo-type dataset \
  --local-dir ./robotwin2_viewrange_data

mkdir -p ./robotwin2_viewrange_data/dataset
for f in ./robotwin2_viewrange_data/tasks/*.tar; do
  tar -xf "$f" -C ./robotwin2_viewrange_data/dataset/
done
```

Verify downloaded archives with `cd ./robotwin2_viewrange_data/tasks && sha256sum -c archives.sha256`.

---

## 2. Directory Layout & File Formats

Under `<DATA_ROOT>` (one directory per task from `ALL_50_TASKS`):

```text
<DATA_ROOT>/<task>/aloha-agilex_clean_50/
├── data/
│   └── episode0.hdf5 ... episode49.hdf5
├── instructions/
│   └── episode0.json ... episode49.json
└── meta/
    └── episode0.done.json ... episode49.done.json
```

### HDF5 Schema (`data/episode<N>.hdf5`)

Each HDF5 file stores one complete demonstration of length `T` frames:

- **`endpose/`**
  - `left_endpose`: `float64 (T, 7)` — left end-effector `[x, y, z, qw, qx, qy, qz]`
  - `left_gripper`: `float64 (T,)` — normalized left gripper opening
  - `right_endpose`: `float64 (T, 7)` — right end-effector `[x, y, z, qw, qx, qy, qz]`
  - `right_gripper`: `float64 (T,)` — normalized right gripper opening
- **`joint_action/`**
  - `left_arm`: `float64 (T, 6)` — left arm joint angles
  - `left_gripper`: `float64 (T,)` — left gripper target
  - `right_arm`: `float64 (T, 6)` — right arm joint angles
  - `right_gripper`: `float64 (T,)` — right gripper target
  - `vector`: `float64 (T, 14)` — concatenated 14-DoF action vector `[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]`
- **`observation/`** (five camera groups: `head_camera`, `head_camera_pert_0`, `head_camera_pert_1`, `left_camera`, `right_camera`)
  - `rgb`: `|S... (T,)` — JPEG-encoded byte buffer per frame (`320 x 240` RGB when decoded)
  - `cam2world_gl`: `float32 (T, 4, 4)` — OpenGL camera-to-world transform per frame
  - `extrinsic_cv`: `float32 (T, 3, 4)` — OpenCV world-to-camera extrinsic matrix per frame
  - `intrinsic_cv`: `float32 (T, 3, 3)` — pinhole camera intrinsic matrix per frame
- **`pointcloud`**: `float64 (T, 0)` (empty placeholder array).

Unused `front_camera` streams present in some upstream assets are pruned (`front_camera_pruned: true`).

### Instructions (`instructions/episode<N>.json`)

JSON object containing two `100`-string arrays: `{"seen": [...], "unseen": [...]}`.

### Canonical Training Camera Manifest (`manifests/train_cameras.jsonl`)

Standard one-JSON-object-per-line manifest covering all `2,500` demonstrations (`5,000` perturbed poses total, SHA-256 sidecar at `manifests/train_cameras.jsonl.sha256`). Each line records:

- `task` (`str`), `episode` (`0..49`), `episode_global_idx` (`0..2499`), `seed` (`int`), `length` (`T`), `table_z_bias` (`float`)
- `check_success` (`true` for all `2,500` episodes), `hide_camera_mount` (`true`), `reuse_official_wrists` (`false` — wrist views live-rendered with mount hidden), `front_camera_pruned` (`true`)
- `perturbed_cameras`: 2 entries (`head_camera_pert_0`, `head_camera_pert_1`), each with `camera_name`, `group` (`"training_range"`), `axis` (`"distance" | "azimuth" | "elevation" | "rotation"`), `pose` (`{scale, az_deg, el_deg, yaw_deg, pitch_deg, roll_deg}`), and `camera_mat44` (`4x4` SAPIEN matrix).

Axis assignment cycles via `axis_0 = axes[(2 * g) % 4]` and `axis_1 = axes[(2 * g + 1) % 4]` across global episode index `g = 0..2499`, yielding an exact uniform distribution of **`1,250` poses per axis** (`distance`, `azimuth`, `elevation`, `rotation`) with **zero** poses in `held_out`, **zero** poses in `near`/`middle`/`far`, and **zero** poses inside the `distance` deadband `[0.99, 1.01]`.

---

## 3. Verifying Checksums & Packaging by Task

### In-Place SHA-256 Verification (`7,500` Raw Files)

Verify the raw dataset against `manifests/train_data_raw_43gb.sha256` without copying any files (or regenerate checksums on another mirror with `<= 16` CPU workers):

```bash
# Verify existing dataset in place
python scripts/hash_training_data.py \
  --data-root <DATA_ROOT> \
  --verify manifests/train_data_raw_43gb.sha256 \
  --workers 8

# Compute fresh SHA-256 manifest (outputs relative paths under <DATA_ROOT>)
python scripts/hash_training_data.py \
  --data-root <DATA_ROOT> \
  --output train_data_raw.sha256 \
  --workers 8
```

### Per-Task Archival Packaging

Package the raw dataset into one deterministic `.tar.gz` archive per task plus `archives.sha256` (strictly skipping any non-benchmark feature caches):

```bash
# Dry-run file & byte count verification (7,500 files, 45,847,375,208 bytes across 50 tasks)
python scripts/package_training_data.py --data-root <DATA_ROOT> --dry-run

# Create clean per-task archives omitting internal meta/*.done.json sidecars (e.g. for public hosting)
python scripts/package_training_data.py \
  --data-root <DATA_ROOT> \
  --output-dir <ARCHIVE_OUTPUT_DIR> \
  --format tar \
  --exclude-internal-meta \
  --workers 8
```

---

## 4. Reproducing the Multi-View Render from Upstream `aloha-agilex_clean_50`

Using `scripts/run_rerender.py` with an unmodified checkout of **RoboTwin 2.0-Plus** (commit `8f07761`) and the official `aloha-agilex_clean_50` dataset:

```bash
# 1. CPU-only planning check
python scripts/run_rerender.py \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --clean50-root <PATH_TO_OFFICIAL_CLEAN50> \
  --output-dir <OUTPUT_DATA_ROOT> \
  --dry-run

# 2. Mandatory 20-episode (10 tasks x 2 episodes) SAPIEN pixel & pose verification gate
python scripts/run_rerender.py \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --clean50-root <PATH_TO_OFFICIAL_CLEAN50> \
  --output-dir <OUTPUT_DATA_ROOT> \
  --gpus 0 \
  --pixel-gate

# 3. Full 2,500-episode multi-camera replay (live-rendered wrists matching archived dataset)
#    Pass any single GPU (`--gpus 0`) or comma-separated multi-GPU list (`--gpus 0,1,2,3`).
python scripts/run_rerender.py \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --clean50-root <PATH_TO_OFFICIAL_CLEAN50> \
  --output-dir <OUTPUT_DATA_ROOT> \
  --k-views 2 \
  --seed 42 \
  --gpus 0 \
  --workers-per-gpu 2 \
  --max-episodes-per-worker 15 \
  --no-reuse-official-wrists \
  --resume
```

Camera sampling uses isolated per-episode RNGs keyed by `(seed, task_name, episode_idx)` so object initialization and recorded joint trajectories replay deterministically (`check_success: true`, zero joint drift vs. source HDF5, and nominal `head_camera` pixel parity verified within `MAE <= 1.5/255` and `SSIM >= 0.980` when wrist/mount conditions match). Pass `--reuse-official-wrists` (the wrapper default) to copy official wrist frames bit-for-bit and cut RT renders from 6 cameras to 3 (`head_camera`, `head_camera_pert_0`, `head_camera_pert_1`), or `--no-reuse-official-wrists` to re-render wrist cameras live with the head-camera mount hidden as done in the archived dataset.
