# RoboTwin 2.0-ViewRange Evaluation Protocol

This document specifies the exact camera parameterization, coordinate geometry, deterministic sampling, frozen manifest schema, scoring methodology, and relationship to the official RoboTwin 2.0-Plus *Camera Viewpoints* track. Canonical parameters are locked in [configs/camera_ranges.yaml](configs/camera_ranges.yaml) and implemented in [robotwin_viewrange/camera.py](robotwin_viewrange/camera.py).

---

## 1. Nominal Head Camera & Scene Geometry

All ViewRange evaluations and training renders use the `aloha-agilex` dual-arm embodiment on the 50 tasks of RoboTwin 2.0 (`ALL_50_TASKS`).

- **Nominal Head Camera (`head_camera`, D435):**
  - Position: `p_nom = [-0.032, -0.45, 1.35]` (meters, world Z-up frame)
  - Forward axis: `f_nom = [0.0, 0.6, -0.8]` (unit vector)
  - Left axis: `l_nom = [-1.0, 0.0, 0.0]` (unit vector)
  - Resolution & FOV: `320 x 240`, vertical `fovy = 37.0 deg`, `near = 0.1 m`, `far = 100.0 m`
- **Tabletop Orbit Pivot:**
  - `pivot = [0.0, 0.0, table_surface_z + table_z_bias]`
  - Default `table_surface_z = 0.74 m`; `place_dual_shoes` applies `table_z_bias = -0.1 m` (`pivot_z = 0.64 m`), while the other 49 tasks have `table_z_bias = 0.0`.
- **Minimum Safe Camera Height:** `cam_z >= 0.85 + table_z_bias` (checked for training poses in `assert_training_safe`).
- **Camera-Mount Pole Hiding (`hide_camera_mount: true`):** In SAPIEN 3, visual-only static links named `camera_base_link`, `camera_link1`, and `camera_link2` have visibility disabled at runtime without modifying any URDF or collision shapes, preventing the nominal pole from floating in front of orbited viewpoints.
- **Wrist Cameras (`left_camera`, `right_camera`):** Mounted on the left and right grippers; never perturbed and provided as standard inputs alongside `head_camera`.

---

## 2. Camera Perturbation Parameterization & 4x4 Transform

Every camera pose is represented by six scalars `(scale, az_deg, el_deg, yaw_deg, pitch_deg, roll_deg)` relative to `p_nom`, `R_nom = [f_nom, l_nom orthogonally completed, u_nom]`, and `pivot`:

Let `rel = p_nom - pivot`, `orig_dist = ||rel||`, and `orig_dir = rel / orig_dist`.

1. **Azimuth (`az_deg`):** Rotation about world vertical axis `z_world = [0, 0, 1]`:
   ```text
   R_az = Rodrigues([0, 0, 1], deg2rad(az_deg))
   dir_after_az = R_az @ orig_dir
   R_after_az = R_az @ R_nom
   ```
2. **Elevation (`el_deg`):** Orbit rotation raising the camera toward zenith while preserving a **level horizon** (`left_world_z == 0`):
   ```text
   horiz_tangent = normalize(cross(dir_after_az, [0, 0, 1]))
   R_el = Rodrigues(horiz_tangent, deg2rad(el_deg))
   new_dir = normalize(R_el @ R_az @ orig_dir)
   R_after_c2 = R_after_az @ Rodrigues([0, 1, 0], deg2rad(el_deg))
   ```
3. **Distance (`scale`):** Radial scaling from the tabletop pivot along the orbited viewing ray:
   ```text
   new_pos = pivot + new_dir * (orig_dist * scale)
   ```
4. **Camera-Local Rotation (`yaw_deg, pitch_deg, roll_deg`):** Intrinsic right-multiplied rotation about the camera's own Z (`yaw`), Y (`pitch`), and X (`roll`) axes:
   ```text
   R_local = Rodrigues([0, 0, 1], yaw_rad) @ Rodrigues([0, 1, 0], pitch_rad) @ Rodrigues([1, 0, 0], roll_rad)
   R_final = R_after_c2 @ R_local
   mat44 = [R_final[:, 0], R_final[:, 1], R_final[:, 2] | new_pos]
   ```

The output 4x4 matrix obeys the right-handed SAPIEN convention `[forward, left, up | position]` with `det(R_final) = +1`.

---

## 3. Exact Axis Ranges & Sampling Rules

Each perturbed camera perturbs **one** of the four axes per episode:

| Axis | Training Range | Held-Out Interval | Near Band | Middle Band | Far Band | Sign & Sampling Details |
|---|---|---|---|---|---|---|
| `distance` (`scale`) | `[0.85, 1.55]` minus `[1.23, 1.32]` and deadband `[0.99, 1.01]` | `[1.23, 1.32]` | `(1.55, 1.70]` | `(1.70, 1.85]` | `(1.85, 2.00]` | Continuous uniform by Lebesgue measure over disjoint training sub-intervals (`[0.85, 0.99]`, `[1.01, 1.23]`, `[1.32, 1.55]`). Half-open outer bands apply `lo + 1e-6` lower inset during sampling. |
| `azimuth` (`az_deg`) | `\|az\| in [1, 45]` minus `[16, 24]` | `[16, 24]` | `(45, 55]` | `(55, 65]` | `(65, 75]` | Signed symmetric: magnitude uniform across `[1, 16]` ∪ `[24, 45]` in training, then `+` or `-` chosen with probability `0.5`. |
| `elevation` (`el_deg`) | `[1, 8]` minus `[5, 6]` | `[5, 6]` | `(8, 15]` | `(15, 22]` | `(22, 30]` | **Upward-only (`positive_only: true`)**: always `el_deg > 0`. Training draws uniform by measure across `[1, 5]` ∪ `[6, 8]`. |
| `rotation` (`yaw, pitch, roll`) | Each `\|a\| in [1, 7]` minus `[4, 6]` | `[4, 6]` | `(7, 8]` | `(8, 9]` | `(9, 10]` | **All three local angles `(yaw_deg, pitch_deg, roll_deg)` perturbed simultaneously**, each independently drawn with random `+/-` sign from the active magnitude interval (`<= 10 deg` max magnitude per axis). Note: classifier assigns `rotation` to `held_out` if any angle lies in `[4, 6]` and `max(\|angles\|) <= 7`, and to outer bands by `max(\|angles\|)`. |

---

## 4. Deterministic Evaluation Manifests & Tiers

### Seeding & Episode-to-Axis Mapping

All 50 tasks share fixed source episodes (`manifests/source_episodes/<task>.json`) with locked simulator seeds and `"seen"` task instructions (`seed`, `instruction`, `source_task_manifest_hash`). For every `(group, task, episode_idx)`:

- **`normal` group:** `axis = "normal"`, identity pose `(1, 0, 0, 0, 0, 0)`.
- **Perturbed groups (`training_range`, `held_out`, `near`, `middle`, `far`):**
  - `axis = ("distance", "azimuth", "elevation", "rotation")[episode_idx % 4]`
  - `view_slot = CAMERA_GROUPS.index(group) * 16 + CAMERA_AXES.index(axis)`
  - `task_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(task_name)) & 0xFFFFFFFF`
  - Isolated `np.random.Generator` seeded via `SeedSequence([2027, task_hash, episode_idx, view_slot])`.
  - Crucially, the simulator environment's RNG is **never touched** by camera sampling, guaranteeing paired scenes across all 6 camera groups and all evaluated models.

### Axis Distribution Across Tiers

Because `episode_idx % 4` cycles sequentially across episodes `0..N-1`:

- **Full Tier (`manifests/eval_full_50x50x6.jsonl`, `15,000` episodes):** `50` tasks × `50` episodes (`0..49`) × `6` groups. In each perturbed group of `2,500` episodes:
  - `distance` (`ep % 4 == 0`, 13/task): `650` episodes (`26%`)
  - `azimuth` (`ep % 4 == 1`, 13/task): `650` episodes (`26%`)
  - `elevation` (`ep % 4 == 2`, 12/task): `600` episodes (`24%`)
  - `rotation` (`ep % 4 == 3`, 12/task): `600` episodes (`24%`)
- **Compact Tier (`manifests/eval_compact_20x5x6.jsonl`, `600` episodes):** Exact strict subset consisting of the first `5` episodes (`0..4`) of `20` stratified tasks (`COMPACT_20_TASKS`) × `6` groups (`100` episodes/group). In each perturbed group:
  - `distance`: `40` episodes (`40%`, episodes `0` and `4` per task)
  - `azimuth`: `20` episodes (`20%`, episode `1` per task)
  - `elevation`: `20` episodes (`20%`, episode `2` per task)
  - `rotation`: `20` episodes (`20%`, episode `3` per task)

---

## 5. Scoring Metrics & Statistical Uncertainty

Implemented in [robotwin_viewrange/scoring.py](robotwin_viewrange/scoring.py) and `scripts/score_results.py`:

- **Per-group success rate (%):** Mean episode success over all episodes in each of the 6 groups (`normal`, `training_range`, `held_out`, `near`, `middle`, `far`).
- **`New (mean)` (%):** Unweighted arithmetic average across the three out-of-range bands `mean(near, middle, far)` (`7,500` episodes in Full tier, `300` episodes in Compact tier — equal episode count per band).
- **Task-cluster 95% bootstrap confidence intervals:** Whole tasks are resampled with replacement `n_bootstrap = 10,000` times (`seed = 0`, 2.5th and 97.5th percentiles), preserving within-task correlation across episodes.
- **Paired differences (Model B minus Model A):** Computed on the intersection of aligned `(group, task, episode)` keys, using the same `10,000`-resample task-cluster bootstrap (`seed = 0`) for 95% CIs on per-group, `New (mean)`, and per-axis shifts (within `training_range`, `held_out`, or pooled `new` = `near + middle + far`).

---

## 6. Contrast with Official RoboTwin 2.0-Plus *Camera Viewpoints*

For reference comparisons, we also archive results on the unchanged official RoboTwin 2.0-Plus *Camera Viewpoints* configuration (`demo_camera.yml`, `50` tasks × `50` episodes = `2,500` episodes/model) under `results/official_camera_viewpoints/`. Key differences from ViewRange:

| Property | Official RoboTwin 2.0-Plus *Camera Viewpoints* | RoboTwin 2.0-ViewRange |
|---|---|---|
| Camera-mount pole | Visible (`hide_camera_mount: false`) | Hidden visually (`hide_camera_mount: true`) |
| Distance pivot | Legacy sub-table pivot `z = 0.37 m` (`table_height_bias + 0.74/2`) | Tabletop pivot `z = 0.74 m + table_z_bias` |
| Distance factor | `[0.85, 1.0]` | `[0.85, 1.55]` training, up to `2.00` eval |
| Tabletop orbit (azimuth/elevation) | Disabled (`c2.enabled: false`) | Enabled: azimuth to `75 deg`, upward elevation to `30 deg` |
| Camera rotation | World-frame axes, `[0, 5] deg` | Camera-local intrinsic `(yaw, pitch, roll)`, up to `10 deg` |
| Train/test split | Single distribution (no range/held-out/new partition) | Explicit `normal`, `training_range`, `held_out`, `near`, `middle`, `far` |
