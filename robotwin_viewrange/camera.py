"""Camera specification, sampling, classification, and 4x4 pose math for RoboTwin 2.0-ViewRange.

All geometry and sampling logic is kept strictly identical to the reference
experimental implementation while exposing a clean public API and terminology:

- Six camera groups: ``normal``, ``training_range``, ``held_out``, ``near``, ``middle``, ``far``.
- Four perturbation axes: ``distance``, ``azimuth``, ``elevation``, ``rotation``.
- Tabletop orbit pivot: ``[0.0, 0.0, 0.74 + table_z_bias]`` (where ``place_dual_shoes``
  uses ``table_z_bias = -0.1``).
- Z-up spherical orbit for azimuth (around world ``+Z``) and elevation (around the
  horizontal tangent ``cross(dir, +Z)`` with level camera horizon), radial distance
  scaling along the orbited ray, and camera-local yaw/pitch/roll right-multiplication.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

DEFAULT_CAMERA_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "camera_ranges.yaml"
)

CAMERA_GROUPS: tuple[str, ...] = (
    "normal",
    "training_range",
    "held_out",
    "near",
    "middle",
    "far",
)
NEW_CAMERA_GROUPS: tuple[str, ...] = ("near", "middle", "far")
CAMERA_AXES: tuple[str, ...] = ("distance", "azimuth", "elevation", "rotation")
DEFAULT_CAMERA_SEED = 2027

# Nominal aloha-agilex head_camera from RoboTwin2.0-Plus/assets/embodiments/aloha-agilex/config.yml
NOMINAL_ALOHA_HEAD_POS = np.array([-0.032, -0.45, 1.35], dtype=np.float64)
NOMINAL_ALOHA_HEAD_FORWARD = np.array([0.0, 0.6, -0.8], dtype=np.float64)
NOMINAL_ALOHA_HEAD_LEFT = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
NOMINAL_TABLE_SURFACE_Z = 0.74
TASK_TABLE_Z_BIAS: dict[str, float] = {"place_dual_shoes": -0.1}

NOMINAL_CAMERA_MOUNT_LINK_NAMES: tuple[str, ...] = (
    "camera_base_link",
    "camera_link1",
    "camera_link2",
)

ALL_50_TASKS: tuple[str, ...] = (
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

COMPACT_20_TASKS: tuple[str, ...] = (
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


def get_task_table_z_bias(task_name: str) -> float:
    """Return the task-specific table height offset relative to nominal z=0.74m."""
    return float(TASK_TABLE_Z_BIAS.get(str(task_name), 0.0))


def resolve_episode_axis(
    episode_idx: int,
    *,
    group: str = "training_range",
    axes: Sequence[str] = CAMERA_AXES,
) -> str:
    """Return the deterministic camera axis for an episode (``episode_idx % 4``)."""
    if group == "normal":
        return "normal"
    if not axes:
        raise ValueError("axes must be non-empty")
    return str(axes[int(episode_idx) % len(axes)])


def ensure_warp_torch_compat() -> bool:
    """Restore ``warp.torch`` alias for ``warp-lang >= 1.13`` (cuRobo compatibility)."""
    try:
        import warp as wp  # noqa: PLC0415
    except ImportError:
        return False
    if hasattr(wp, "torch"):
        sys.modules.setdefault("warp.torch", wp.torch)
        return True
    try:
        import warp._src.torch as _wp_torch  # noqa: PLC0415

        wp.torch = _wp_torch  # type: ignore[attr-defined]
        sys.modules.setdefault("warp.torch", _wp_torch)
        return True
    except ImportError:
        attrs = {k: getattr(wp, k) for k in dir(wp) if "torch" in k.lower()}
        if not attrs:
            return False
        ns = types.SimpleNamespace(**attrs)
        wp.torch = ns  # type: ignore[attr-defined]
        sys.modules.setdefault("warp.torch", ns)  # type: ignore[arg-type]
        return True


def _extract_sapien_obj_name(obj: Any) -> str:
    getter = getattr(obj, "get_name", None)
    if callable(getter):
        try:
            name = getter()
            if name:
                return str(name)
        except Exception:
            pass
    name = getattr(obj, "name", "")
    if name:
        return str(name)
    ent = getattr(obj, "entity", None)
    if ent is not None and ent is not obj:
        return _extract_sapien_obj_name(ent)
    return ""


def _hide_entity_render_components(link_obj: Any) -> bool:
    """Hide all SAPIEN 3 ``RenderBodyComponent`` (or SAPIEN 2 visual body) meshes on ``link_obj``."""
    hid_any = False
    entities: list[Any] = []
    seen_ents: set[int] = set()

    def _add_ent(candidate: Any) -> None:
        if candidate is not None and id(candidate) not in seen_ents:
            seen_ents.add(id(candidate))
            entities.append(candidate)

    ent_attr = getattr(link_obj, "entity", None)
    if ent_attr is not None:
        _add_ent(ent_attr)
    get_ent = getattr(link_obj, "get_entity", None)
    if callable(get_ent):
        try:
            _add_ent(get_ent())
        except Exception:
            pass
    _add_ent(link_obj)

    render_body_cls: Any = None
    try:
        import sapien  # noqa: PLC0415

        render_body_cls = getattr(getattr(sapien, "render", None), "RenderBodyComponent", None)
    except Exception:
        render_body_cls = None

    seen_comps: set[int] = set()
    for ent in entities:
        comps: list[Any] = []
        if render_body_cls is not None:
            find_fn = getattr(ent, "find_component_by_type", None)
            if callable(find_fn):
                try:
                    found = find_fn(render_body_cls)
                    if found is not None:
                        comps.append(found)
                except Exception:
                    pass
        get_comps = getattr(ent, "get_components", None)
        if callable(get_comps):
            try:
                comps.extend(get_comps() or ())
            except Exception:
                pass
        else:
            raw_comps = getattr(ent, "components", None)
            if raw_comps is not None:
                try:
                    comps.extend(raw_comps)
                except TypeError:
                    pass

        for comp in comps:
            if comp is None or id(comp) in seen_comps:
                continue
            is_render = False
            if render_body_cls is not None and isinstance(comp, render_body_cls):
                is_render = True
            else:
                cls_name = type(comp).__name__.lower()
                if (
                    "render" in cls_name
                    or hasattr(comp, "visibility")
                    or callable(getattr(comp, "set_visibility", None))
                    or hasattr(comp, "render_shapes")
                ):
                    is_render = True
            if not is_render:
                continue
            seen_comps.add(id(comp))
            comp_touched = False
            set_vis = getattr(comp, "set_visibility", None)
            if callable(set_vis):
                try:
                    set_vis(0.0)
                    comp_touched = True
                except Exception:
                    pass
            elif hasattr(comp, "visibility"):
                try:
                    comp.visibility = 0.0
                    comp_touched = True
                except Exception:
                    pass
            disable_rid = getattr(comp, "disable_render_id", None)
            if callable(disable_rid):
                try:
                    disable_rid()
                    comp_touched = True
                except Exception:
                    pass
            disable_fn = getattr(comp, "disable", None)
            if callable(disable_fn):
                try:
                    disable_fn()
                    comp_touched = True
                except Exception:
                    pass
            if comp_touched:
                hid_any = True

        get_vbs = getattr(ent, "get_visual_bodies", None)
        if callable(get_vbs):
            try:
                for vb in get_vbs() or ():
                    sv = getattr(vb, "set_visibility", None)
                    if callable(sv):
                        sv(0.0)
                        hid_any = True
            except Exception:
                pass

    return hid_any


def hide_nominal_camera_mount_visuals(
    task_env: Any,
    *,
    link_names: Sequence[str] = NOMINAL_CAMERA_MOUNT_LINK_NAMES,
) -> list[str]:
    """Hide static visual-only camera-mount pole links in SAPIEN 3 without editing URDFs."""
    target_names = {str(n) for n in link_names}
    if not target_names:
        return []

    candidate_links: list[Any] = []
    seen_arts: set[int] = set()
    seen_links: set[int] = set()

    def _collect_art(art: Any) -> None:
        if art is None or id(art) in seen_arts:
            return
        seen_arts.add(id(art))
        get_links = getattr(art, "get_links", None)
        if callable(get_links):
            try:
                for lk in get_links() or ():
                    if lk is not None and id(lk) not in seen_links:
                        seen_links.add(id(lk))
                        candidate_links.append(lk)
            except Exception:
                pass

    robot = getattr(task_env, "robot", None)
    if robot is not None:
        _collect_art(robot)
        for attr in ("left_entity", "right_entity", "_entity", "entity", "robot"):
            _collect_art(getattr(robot, attr, None))

    scene = getattr(task_env, "scene", None)
    if scene is not None:
        get_arts = getattr(scene, "get_all_articulations", None)
        if callable(get_arts):
            try:
                for art in get_arts() or ():
                    _collect_art(art)
            except Exception:
                pass
        get_actors = getattr(scene, "get_all_actors", None)
        if callable(get_actors):
            try:
                for actor in get_actors() or ():
                    if actor is not None and id(actor) not in seen_links:
                        seen_links.add(id(actor))
                        candidate_links.append(actor)
            except Exception:
                pass

    hidden_names: list[str] = []
    seen_names: set[str] = set()
    for link in candidate_links:
        name = _extract_sapien_obj_name(link)
        if name not in target_names:
            continue
        if _hide_entity_render_components(link) and name not in seen_names:
            seen_names.add(name)
            hidden_names.append(name)

    return hidden_names


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < eps:
        raise ValueError(f"Cannot normalize near-zero vector {arr!r}")
    return arr / norm


def _axangle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix matching ``transforms3d.axangles.axangle2mat``."""
    ax = _unit(axis)
    return Rotation.from_rotvec(ax * float(angle_rad)).as_matrix()


def build_camera_mat44(
    pos: np.ndarray,
    forward: np.ndarray,
    left: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Build right-handed SAPIEN 4x4 camera pose ``[forward, left, up | pos]``."""
    f = _unit(forward)
    l_raw = np.asarray(left, dtype=np.float64).reshape(3)
    l_orth = _unit(l_raw - float(np.dot(l_raw, f)) * f)
    u = (
        np.cross(f, l_orth)
        if up is None
        else _unit(up - float(np.dot(up, f)) * f - float(np.dot(up, l_orth)) * l_orth)
    )
    R = np.stack([f, l_orth, u], axis=1)
    if float(np.linalg.det(R)) < 0.0:
        raise ValueError(f"Camera rotation matrix is left-handed (det={np.linalg.det(R):.4f})")
    mat44 = np.eye(4, dtype=np.float64)
    mat44[:3, :3] = R
    mat44[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return mat44


def mat44_to_pos_quat_wxyz(mat44: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert SAPIEN 4x4 pose matrix to ``(pos[3], quat_wxyz[4])``."""
    mat = np.asarray(mat44, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) matrix, got {mat.shape}")
    xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    return mat[:3, 3].copy(), wxyz


def nominal_head_camera_mat44(
    pos: np.ndarray = NOMINAL_ALOHA_HEAD_POS,
    forward: np.ndarray = NOMINAL_ALOHA_HEAD_FORWARD,
    left: np.ndarray = NOMINAL_ALOHA_HEAD_LEFT,
) -> np.ndarray:
    """Return the exact nominal ``aloha-agilex`` ``head_camera`` 4x4 pose."""
    return build_camera_mat44(pos, forward, left)


@dataclass(frozen=True)
class CameraPose:
    """Six-parameter ViewRange camera perturbation coordinates."""

    scale: float = 1.0
    az_deg: float = 0.0
    el_deg: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    axis: str = "normal"

    @classmethod
    def normal(cls) -> "CameraPose":
        return cls(
            scale=1.0,
            az_deg=0.0,
            el_deg=0.0,
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            axis="normal",
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, axis: str | None = None) -> "CameraPose":
        return cls(
            scale=float(raw.get("scale", 1.0)),
            az_deg=float(raw.get("az_deg", 0.0)),
            el_deg=float(raw.get("el_deg", 0.0)),
            yaw_deg=float(raw.get("yaw_deg", 0.0)),
            pitch_deg=float(raw.get("pitch_deg", 0.0)),
            roll_deg=float(raw.get("roll_deg", 0.0)),
            axis=str(axis if axis is not None else raw.get("axis", "normal")),
        )

    def pose_params_dict(self) -> dict[str, float]:
        """Return the six canonical scalar pose parameters."""
        return {
            "scale": float(self.scale),
            "az_deg": float(self.az_deg),
            "el_deg": float(self.el_deg),
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraClassification:
    """ViewRange group classification result for a camera pose."""

    axis: str
    group: str
    region: str  # normal | training_range | held_out | new | custom
    is_training_allowed: bool
    is_held_out: bool
    is_new_camera: bool
    is_normal: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_camera_mat44(
    pose: CameraPose | Mapping[str, Any],
    *,
    nom_pos: np.ndarray = NOMINAL_ALOHA_HEAD_POS,
    nom_forward: np.ndarray = NOMINAL_ALOHA_HEAD_FORWARD,
    nom_left: np.ndarray = NOMINAL_ALOHA_HEAD_LEFT,
    table_surface_z: float = NOMINAL_TABLE_SURFACE_Z,
    table_z_bias: float = 0.0,
) -> np.ndarray:
    """Convert a ``CameraPose`` into a right-handed SAPIEN 4x4 camera matrix."""
    if not isinstance(pose, CameraPose):
        pose = CameraPose.from_mapping(pose)

    nom_mat = build_camera_mat44(nom_pos, nom_forward, nom_left)
    if (
        float(pose.scale) == 1.0
        and float(pose.az_deg) == 0.0
        and float(pose.el_deg) == 0.0
        and float(pose.yaw_deg) == 0.0
        and float(pose.pitch_deg) == 0.0
        and float(pose.roll_deg) == 0.0
    ):
        return nom_mat
    R_nom = nom_mat[:3, :3]
    p_nom = nom_mat[:3, 3]

    pivot = np.array([0.0, 0.0, float(table_surface_z) + float(table_z_bias)], dtype=np.float64)
    rel = p_nom - pivot
    orig_dist = float(np.linalg.norm(rel))
    if orig_dist < 1e-8:
        raise ValueError("Nominal camera coincides with orbit pivot")
    orig_dir = rel / orig_dist

    R_az = (
        _axangle_matrix(np.array([0.0, 0.0, 1.0]), np.deg2rad(float(pose.az_deg)))
        if float(pose.az_deg) != 0.0
        else np.eye(3, dtype=np.float64)
    )
    dir_after_az = R_az @ orig_dir

    if float(pose.el_deg) != 0.0:
        horiz_tangent = np.cross(dir_after_az, np.array([0.0, 0.0, 1.0]))
        if float(np.linalg.norm(horiz_tangent)) < 1e-8:
            raise ValueError("Camera is at the zenith pole; elevation axis is degenerate")
        R_el = _axangle_matrix(horiz_tangent, np.deg2rad(float(pose.el_deg)))
    else:
        R_el = np.eye(3, dtype=np.float64)

    R_orbit = R_el @ R_az
    new_dir = _unit(R_orbit @ orig_dir)
    R_after_az = R_az @ R_nom
    if float(pose.el_deg) != 0.0:
        R_after_c2 = R_after_az @ _axangle_matrix(np.array([0.0, 1.0, 0.0]), np.deg2rad(float(pose.el_deg)))
    else:
        R_after_c2 = R_after_az

    scale = float(pose.scale)
    if scale <= 0.0:
        raise ValueError(f"distance scale must be > 0, got {scale}")
    new_pos = pivot + new_dir * (orig_dist * scale)

    if float(pose.yaw_deg) != 0.0 or float(pose.pitch_deg) != 0.0 or float(pose.roll_deg) != 0.0:
        R_local_yaw = _axangle_matrix(np.array([0.0, 0.0, 1.0]), np.deg2rad(float(pose.yaw_deg)))
        R_local_pitch = _axangle_matrix(np.array([0.0, 1.0, 0.0]), np.deg2rad(float(pose.pitch_deg)))
        R_local_roll = _axangle_matrix(np.array([1.0, 0.0, 0.0]), np.deg2rad(float(pose.roll_deg)))
        R_local = R_local_yaw @ R_local_pitch @ R_local_roll
        R_final = R_after_c2 @ R_local
    else:
        R_final = R_after_c2

    return build_camera_mat44(new_pos, R_final[:, 0], R_final[:, 1], R_final[:, 2])


def _sample_from_disjoint_intervals(
    rng: np.random.Generator,
    intervals: Sequence[tuple[float, float]],
) -> float:
    """Sample uniformly by Lebesgue measure across disjoint continuous intervals."""
    lengths = np.array([hi - lo for lo, hi in intervals], dtype=np.float64)
    if np.any(lengths <= 0.0) or float(lengths.sum()) <= 0.0:
        raise ValueError(f"Invalid sampling intervals: {intervals}")
    probs = lengths / lengths.sum()
    idx = int(rng.choice(len(intervals), p=probs))
    lo, hi = intervals[idx]
    return float(rng.uniform(lo, hi))


def _sample_signed_annular(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Sample uniformly from ``[-hi, -lo] U [lo, hi]``."""
    if lo < 0.0 or hi <= lo:
        raise ValueError(f"Invalid annular bounds: [{lo}, {hi}]")
    mag = float(rng.uniform(lo, hi))
    return mag if float(rng.random()) < 0.5 else -mag


class CameraRangeSpec:
    """RoboTwin 2.0-ViewRange camera range sampler, classifier, and safety guard."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        if config is None:
            config = yaml.safe_load(DEFAULT_CAMERA_CONFIG_PATH.read_text(encoding="utf-8"))
        self.config: dict[str, Any] = dict(config)
        self.name: str = str(self.config.get("benchmark", "robotwin2_viewrange"))
        self.hide_camera_mount: bool = bool(self.config.get("hide_camera_mount", True))
        self.camera_seed: int = int(self.config.get("camera_seed", DEFAULT_CAMERA_SEED))

        nom = self.config.get("nominal_head_camera", {})
        self.nom_pos = np.array(nom.get("position", NOMINAL_ALOHA_HEAD_POS), dtype=np.float64)
        self.nom_forward = np.array(nom.get("forward", NOMINAL_ALOHA_HEAD_FORWARD), dtype=np.float64)
        self.nom_left = np.array(nom.get("left", NOMINAL_ALOHA_HEAD_LEFT), dtype=np.float64)
        self.table_surface_z = float(self.config.get("table_surface_z", NOMINAL_TABLE_SURFACE_Z))
        self.min_safe_camera_z = float(self.config.get("min_safe_camera_z", 0.85))

        axes_cfg = self.config["axes"]

        dist = axes_cfg["distance"]
        self.distance_nom = float(dist.get("nominal", 1.0))
        self.distance_deadband = float(dist.get("nominal_deadband", 0.01))
        self.distance_train_min = float(dist["training_range"][0])
        self.distance_train_max = float(dist["training_range"][1])
        self.distance_held_out_min = float(dist["held_out"][0])
        self.distance_held_out_max = float(dist["held_out"][1])
        self.distance_bands = {k: (float(v[0]), float(v[1])) for k, v in dist["bands"].items()}

        az = axes_cfg["azimuth"]
        self.azimuth_train_min = float(az["training_range_abs_deg"][0])
        self.azimuth_train_max = float(az["training_range_abs_deg"][1])
        self.azimuth_held_out_min = float(az["held_out_abs_deg"][0])
        self.azimuth_held_out_max = float(az["held_out_abs_deg"][1])
        self.azimuth_bands = {k: (float(v[0]), float(v[1])) for k, v in az["bands_abs_deg"].items()}

        el = axes_cfg["elevation"]
        self.elevation_positive_only = bool(el.get("positive_only", True))
        self.elevation_train_min = float(el["training_range_deg"][0])
        self.elevation_train_max = float(el["training_range_deg"][1])
        self.elevation_held_out_min = float(el["held_out_deg"][0])
        self.elevation_held_out_max = float(el["held_out_deg"][1])
        self.elevation_symmetric_held_out = bool(el.get("symmetric_held_out", not self.elevation_positive_only))
        self.elevation_bands = {k: (float(v[0]), float(v[1])) for k, v in el["bands_deg"].items()}

        rot = axes_cfg["rotation"]
        self.rotation_train_min = float(rot["training_range_abs_deg"][0])
        self.rotation_train_max = float(rot["training_range_abs_deg"][1])
        self.rotation_held_out_min = float(rot["held_out_abs_deg"][0])
        self.rotation_held_out_max = float(rot["held_out_abs_deg"][1])
        self.rotation_bands = {k: (float(v[0]), float(v[1])) for k, v in rot["bands_abs_deg"].items()}

        sampling = self.config.get("training_sampling", {})
        self.default_k_views = int(sampling.get("perturbed_views_per_episode", 2))
        self.balanced_axes: tuple[str, ...] = tuple(
            str(c) for c in sampling.get("axis_cycle", CAMERA_AXES)
        )
        raw_probs = sampling.get("axis_probs", {c: 1.0 / len(self.balanced_axes) for c in self.balanced_axes})
        self.axis_probs: dict[str, float] = {str(k): float(v) for k, v in raw_probs.items()}

        eps = 1e-6
        self._distance_train_intervals: list[tuple[float, float]] = [
            (self.distance_train_min, self.distance_nom - self.distance_deadband),
            (self.distance_nom + self.distance_deadband, self.distance_held_out_min - eps),
            (self.distance_held_out_max + eps, self.distance_train_max),
        ]
        self._azimuth_abs_train_intervals: list[tuple[float, float]] = [
            (self.azimuth_train_min, self.azimuth_held_out_min - eps),
            (self.azimuth_held_out_max + eps, self.azimuth_train_max),
        ]
        self._elevation_abs_train_intervals: list[tuple[float, float]] = [
            (self.elevation_train_min, self.elevation_held_out_min - eps),
            (self.elevation_held_out_max + eps, self.elevation_train_max),
        ]
        self._rotation_abs_train_intervals: list[tuple[float, float]] = [
            (self.rotation_train_min, self.rotation_held_out_min - eps),
            (self.rotation_held_out_max + eps, self.rotation_train_max),
        ]

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CAMERA_CONFIG_PATH) -> "CameraRangeSpec":
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(cfg)

    def _classify_scalar_band(
        self,
        axis: str,
        val: float,
        *,
        train_min: float,
        train_max: float,
        held_out_min: float,
        held_out_max: float,
        bands: Mapping[str, tuple[float, float]],
    ) -> CameraClassification:
        if held_out_min <= val <= held_out_max:
            return CameraClassification(axis, "held_out", "held_out", False, True, False, False)
        if train_min <= val <= train_max:
            return CameraClassification(axis, "training_range", "training_range", True, False, False, False)
        for band_name in NEW_CAMERA_GROUPS:
            lo, hi = bands[band_name]
            if lo < val <= hi:
                return CameraClassification(axis, band_name, "new", False, False, True, False)
        if val > bands["far"][1]:
            return CameraClassification(axis, "beyond_far", "new", False, False, True, False)
        return CameraClassification(axis, "inner_out_of_range", "custom", False, False, True, False)

    def classify(self, pose: CameraPose | Mapping[str, Any]) -> CameraClassification:
        """Classify a camera pose into its ViewRange group."""
        if not isinstance(pose, CameraPose):
            pose = CameraPose.from_mapping(pose)

        tol = 1e-9
        has_dist = abs(float(pose.scale) - self.distance_nom) > tol
        has_az = abs(float(pose.az_deg)) > tol
        has_el = abs(float(pose.el_deg)) > tol
        has_rot = (
            abs(float(pose.yaw_deg)) > tol
            or abs(float(pose.pitch_deg)) > tol
            or abs(float(pose.roll_deg)) > tol
        )

        if not (has_dist or has_az or has_el or has_rot):
            return CameraClassification("normal", "normal", "normal", False, False, False, True)

        active_axes = int(has_dist) + int(has_az) + int(has_el) + int(has_rot)
        if active_axes > 1:
            return CameraClassification("mixed", "mixed_compound", "custom", False, False, True, False)

        if has_dist:
            sc = float(pose.scale)
            if abs(sc - self.distance_nom) < self.distance_deadband:
                return CameraClassification("distance", "distance_deadband", "custom", False, False, False, False)
            return self._classify_scalar_band(
                "distance",
                sc,
                train_min=self.distance_train_min,
                train_max=self.distance_train_max,
                held_out_min=self.distance_held_out_min,
                held_out_max=self.distance_held_out_max,
                bands=self.distance_bands,
            )

        if has_az:
            return self._classify_scalar_band(
                "azimuth",
                abs(float(pose.az_deg)),
                train_min=self.azimuth_train_min,
                train_max=self.azimuth_train_max,
                held_out_min=self.azimuth_held_out_min,
                held_out_max=self.azimuth_held_out_max,
                bands=self.azimuth_bands,
            )

        if has_el:
            el = float(pose.el_deg)
            if self.elevation_positive_only and el < 0.0:
                return CameraClassification(
                    "elevation", "elevation_negative_out_of_protocol", "custom", False, False, True, False
                )
            ael = el if self.elevation_positive_only else abs(el)
            in_held_out = (
                (self.elevation_held_out_min <= ael <= self.elevation_held_out_max)
                if (self.elevation_positive_only or self.elevation_symmetric_held_out)
                else (self.elevation_held_out_min <= el <= self.elevation_held_out_max)
            )
            if in_held_out:
                return CameraClassification("elevation", "held_out", "held_out", False, True, False, False)
            if self.elevation_train_min <= ael <= self.elevation_train_max:
                return CameraClassification("elevation", "training_range", "training_range", True, False, False, False)
            for band_name in NEW_CAMERA_GROUPS:
                lo, hi = self.elevation_bands[band_name]
                if lo < ael <= hi:
                    return CameraClassification("elevation", band_name, "new", False, False, True, False)
            if ael > self.elevation_bands["far"][1]:
                return CameraClassification("elevation", "beyond_far", "new", False, False, True, False)
            return CameraClassification("elevation", "inner_out_of_range", "custom", False, False, True, False)

        mags = [abs(float(pose.yaw_deg)), abs(float(pose.pitch_deg)), abs(float(pose.roll_deg))]
        max_ang = max(mags)
        any_in_held_out = any(self.rotation_held_out_min <= a <= self.rotation_held_out_max for a in mags)
        if any_in_held_out and max_ang <= self.rotation_train_max:
            return CameraClassification("rotation", "held_out", "held_out", False, True, False, False)
        return self._classify_scalar_band(
            "rotation",
            max_ang,
            train_min=self.rotation_train_min,
            train_max=self.rotation_train_max,
            held_out_min=self.rotation_held_out_min,
            held_out_max=self.rotation_held_out_max,
            bands=self.rotation_bands,
        )

    def pose_to_mat44(self, pose: CameraPose | Mapping[str, Any], *, table_z_bias: float = 0.0) -> np.ndarray:
        """Compute the 4x4 SAPIEN camera pose matrix for ``pose``."""
        return compute_camera_mat44(
            pose,
            nom_pos=self.nom_pos,
            nom_forward=self.nom_forward,
            nom_left=self.nom_left,
            table_surface_z=self.table_surface_z,
            table_z_bias=table_z_bias,
        )

    def assert_training_safe(
        self,
        pose: CameraPose,
        *,
        table_z_bias: float = 0.0,
    ) -> CameraClassification:
        """Assert that a training pose is strictly inside ``training_range`` and above safe camera height."""
        cls = self.classify(pose)
        if not cls.is_training_allowed or cls.is_held_out or cls.is_new_camera or cls.is_normal or cls.group != "training_range":
            raise ValueError(
                f"ViewRange training-range violation: {pose} classified as axis={cls.axis!r}, group={cls.group!r}."
            )
        mat44 = self.pose_to_mat44(pose, table_z_bias=table_z_bias)
        cam_z = float(mat44[2, 3])
        min_z = self.min_safe_camera_z + float(table_z_bias)
        if cam_z < min_z:
            raise ValueError(
                f"ViewRange height safety violation: camera z={cam_z:.3f}m < min_safe_z={min_z:.3f}m for {pose}"
            )
        return cls

    def sample_training_camera(
        self,
        cam_rng: np.random.Generator,
        axis: str | None = None,
        *,
        table_z_bias: float = 0.0,
    ) -> tuple[CameraPose, CameraClassification, np.ndarray]:
        """Sample a single ``training_range`` camera pose using isolated ``cam_rng``."""
        if not isinstance(cam_rng, np.random.Generator):
            raise TypeError("Requires an isolated np.random.Generator.")
        if axis is None:
            cats = list(self.axis_probs.keys())
            probs = np.array([self.axis_probs[c] for c in cats], dtype=np.float64)
            probs = probs / probs.sum()
            axis = str(cam_rng.choice(cats, p=probs))

        if axis == "distance":
            sc = _sample_from_disjoint_intervals(cam_rng, self._distance_train_intervals)
            pose = CameraPose(scale=sc, axis="distance")
        elif axis == "azimuth":
            mag = _sample_from_disjoint_intervals(cam_rng, self._azimuth_abs_train_intervals)
            az = mag if float(cam_rng.random()) < 0.5 else -mag
            pose = CameraPose(az_deg=az, axis="azimuth")
        elif axis == "elevation":
            mag = _sample_from_disjoint_intervals(cam_rng, self._elevation_abs_train_intervals)
            el = mag if self.elevation_positive_only else (mag if float(cam_rng.random()) < 0.5 else -mag)
            pose = CameraPose(el_deg=el, axis="elevation")
        elif axis == "rotation":
            angs = []
            for _ in range(3):
                mag = _sample_from_disjoint_intervals(cam_rng, self._rotation_abs_train_intervals)
                angs.append(mag if float(cam_rng.random()) < 0.5 else -mag)
            pose = CameraPose(yaw_deg=angs[0], pitch_deg=angs[1], roll_deg=angs[2], axis="rotation")
        else:
            raise ValueError(f"Unsupported ViewRange axis: {axis!r}")

        cls = self.assert_training_safe(pose, table_z_bias=table_z_bias)
        mat44 = self.pose_to_mat44(pose, table_z_bias=table_z_bias)
        return pose, cls, mat44

    def sample_eval_band_camera(
        self,
        cam_rng: np.random.Generator,
        *,
        axis: str,
        group: str,
        table_z_bias: float = 0.0,
    ) -> tuple[CameraPose, CameraClassification, np.ndarray]:
        """Sample an evaluation pose inside ``held_out``, ``near``, ``middle``, or ``far``."""
        if not isinstance(cam_rng, np.random.Generator):
            raise TypeError("Requires an isolated np.random.Generator.")
        if group not in ("held_out", *NEW_CAMERA_GROUPS):
            raise ValueError(f"group must be one of ('held_out', 'near', 'middle', 'far'), got {group!r}")
        eps = 1e-6

        if axis == "distance":
            lo, hi = (self.distance_held_out_min, self.distance_held_out_max) if group == "held_out" else self.distance_bands[group]
            sc = float(cam_rng.uniform(lo + (0.0 if group == "held_out" else eps), hi))
            pose = CameraPose(scale=sc, axis="distance")
        elif axis == "azimuth":
            lo, hi = (self.azimuth_held_out_min, self.azimuth_held_out_max) if group == "held_out" else self.azimuth_bands[group]
            az = _sample_signed_annular(cam_rng, lo + (0.0 if group == "held_out" else eps), hi)
            pose = CameraPose(az_deg=az, axis="azimuth")
        elif axis == "elevation":
            lo, hi = (self.elevation_held_out_min, self.elevation_held_out_max) if group == "held_out" else self.elevation_bands[group]
            eff_lo = lo + (0.0 if group == "held_out" else eps)
            if self.elevation_positive_only or (group == "held_out" and not self.elevation_symmetric_held_out):
                el = float(cam_rng.uniform(eff_lo, hi))
            else:
                el = _sample_signed_annular(cam_rng, eff_lo, hi)
            pose = CameraPose(el_deg=el, axis="elevation")
        elif axis == "rotation":
            lo, hi = (self.rotation_held_out_min, self.rotation_held_out_max) if group == "held_out" else self.rotation_bands[group]
            eff_lo = lo + (0.0 if group == "held_out" else eps)
            angs = [_sample_signed_annular(cam_rng, eff_lo, hi) for _ in range(3)]
            pose = CameraPose(yaw_deg=angs[0], pitch_deg=angs[1], roll_deg=angs[2], axis="rotation")
        else:
            raise ValueError(f"Unsupported ViewRange axis: {axis!r}")

        cls = self.classify(pose)
        if cls.axis != axis or cls.group != group:
            raise AssertionError(f"Sampled pose {pose} classified as ({cls.axis!r}, {cls.group!r}), expected ({axis!r}, {group!r})")
        mat44 = self.pose_to_mat44(pose, table_z_bias=table_z_bias)
        return pose, cls, mat44

    def sample_camera(
        self,
        group: str,
        axis: str | None,
        cam_rng: np.random.Generator | None = None,
        *,
        table_z_bias: float = 0.0,
    ) -> tuple[CameraPose, CameraClassification, np.ndarray]:
        """Sample a pose given ``(group, axis)``."""
        if group not in CAMERA_GROUPS:
            raise ValueError(f"Unsupported camera group {group!r}; expected one of {CAMERA_GROUPS}")
        if group == "normal":
            pose = CameraPose.normal()
            cls = self.classify(pose)
            mat44 = self.pose_to_mat44(pose, table_z_bias=table_z_bias)
            return pose, cls, mat44
        if cam_rng is None:
            raise TypeError("cam_rng (np.random.Generator) is required for non-normal groups")
        if group == "training_range":
            return self.sample_training_camera(cam_rng, axis=axis, table_z_bias=table_z_bias)
        if axis is None:
            raise ValueError(f"axis is required when group={group!r}")
        return self.sample_eval_band_camera(cam_rng, axis=axis, group=group, table_z_bias=table_z_bias)

    def sample_balanced_episode_cameras(
        self,
        cam_rng: np.random.Generator,
        k: int | None = None,
        *,
        episode_global_idx: int = 0,
        table_z_bias: float = 0.0,
    ) -> list[tuple[CameraPose, CameraClassification, np.ndarray]]:
        """Sample ``k`` axis-balanced ``training_range`` cameras per demonstration episode."""
        num_views = self.default_k_views if k is None else int(k)
        if num_views <= 0:
            raise ValueError(f"k must be >= 1, got {num_views}")
        axes = self.balanced_axes
        n_axes = len(axes)
        start = (int(episode_global_idx) * num_views) % n_axes
        return [
            self.sample_training_camera(
                cam_rng,
                axis=axes[(start + slot) % n_axes],
                table_z_bias=table_z_bias,
            )
            for slot in range(num_views)
        ]


def make_isolated_cam_rng(
    base_seed: int,
    task_name: str,
    episode_idx: int,
    view_slot: int = 0,
) -> np.random.Generator:
    """Create a deterministic isolated ``np.random.Generator`` keyed by ``(seed, task, ep, slot)``."""
    task_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(task_name)) & 0xFFFFFFFF
    ss = np.random.SeedSequence([int(base_seed), int(task_hash), int(episode_idx), int(view_slot)])
    return np.random.default_rng(ss)


_DEFAULT_SPEC_CACHE: CameraRangeSpec | None = None


def _default_spec() -> CameraRangeSpec:
    global _DEFAULT_SPEC_CACHE
    if _DEFAULT_SPEC_CACHE is None:
        _DEFAULT_SPEC_CACHE = CameraRangeSpec.from_yaml(DEFAULT_CAMERA_CONFIG_PATH)
    return _DEFAULT_SPEC_CACHE


def sample_camera(
    group: str,
    axis: str | None,
    cam_rng: np.random.Generator | None = None,
    *,
    spec: CameraRangeSpec | None = None,
    table_z_bias: float = 0.0,
) -> tuple[CameraPose, CameraClassification, np.ndarray]:
    """Sample a ViewRange camera pose, classification, and 4x4 matrix for ``(group, axis)``."""
    active_spec = _default_spec() if spec is None else spec
    return active_spec.sample_camera(group, axis, cam_rng, table_z_bias=table_z_bias)


def sample_eval_camera(
    group: str,
    task_name: str,
    episode_idx: int,
    *,
    axis: str | None = None,
    spec: CameraRangeSpec | None = None,
    camera_seed: int = DEFAULT_CAMERA_SEED,
    table_z_bias: float | None = None,
) -> tuple[CameraPose, CameraClassification, np.ndarray]:
    """Deterministically sample the benchmark evaluation camera for ``(group, task_name, episode_idx)``."""
    if group not in CAMERA_GROUPS:
        raise ValueError(f"Unsupported group {group!r}; expected one of {CAMERA_GROUPS}")
    active_spec = _default_spec() if spec is None else spec
    eff_bias = get_task_table_z_bias(task_name) if table_z_bias is None else float(table_z_bias)

    if group == "normal":
        return active_spec.sample_camera("normal", "normal", None, table_z_bias=eff_bias)

    eff_axis = resolve_episode_axis(episode_idx, group=group) if axis is None else str(axis)
    if eff_axis not in CAMERA_AXES:
        raise ValueError(f"Unsupported axis {eff_axis!r}; expected one of {CAMERA_AXES}")

    slot = CAMERA_GROUPS.index(group) * 16 + CAMERA_AXES.index(eff_axis)
    cam_rng = make_isolated_cam_rng(int(camera_seed), task_name, int(episode_idx), view_slot=slot)
    return active_spec.sample_camera(group, eff_axis, cam_rng, table_z_bias=eff_bias)


def classify_camera(
    pose: CameraPose | Mapping[str, Any],
    *,
    spec: CameraRangeSpec | None = None,
) -> CameraClassification:
    """Classify a camera pose into its ViewRange group and axis."""
    active_spec = _default_spec() if spec is None else spec
    return active_spec.classify(pose)


def pose_to_mat44(
    pose: CameraPose | Mapping[str, Any],
    *,
    spec: CameraRangeSpec | None = None,
    table_z_bias: float = 0.0,
) -> np.ndarray:
    """Convert a camera pose into a 4x4 SAPIEN ``[forward, left, up | pos]`` matrix."""
    active_spec = _default_spec() if spec is None else spec
    return active_spec.pose_to_mat44(pose, table_z_bias=table_z_bias)


__all__ = [
    "ALL_50_TASKS",
    "CAMERA_AXES",
    "CAMERA_GROUPS",
    "COMPACT_20_TASKS",
    "DEFAULT_CAMERA_CONFIG_PATH",
    "DEFAULT_CAMERA_SEED",
    "NEW_CAMERA_GROUPS",
    "NOMINAL_ALOHA_HEAD_FORWARD",
    "NOMINAL_ALOHA_HEAD_LEFT",
    "NOMINAL_ALOHA_HEAD_POS",
    "NOMINAL_CAMERA_MOUNT_LINK_NAMES",
    "NOMINAL_TABLE_SURFACE_Z",
    "TASK_TABLE_Z_BIAS",
    "CameraClassification",
    "CameraPose",
    "CameraRangeSpec",
    "build_camera_mat44",
    "classify_camera",
    "compute_camera_mat44",
    "ensure_warp_torch_compat",
    "get_task_table_z_bias",
    "hide_nominal_camera_mount_visuals",
    "make_isolated_cam_rng",
    "mat44_to_pos_quat_wxyz",
    "nominal_head_camera_mat44",
    "pose_to_mat44",
    "resolve_episode_axis",
    "sample_camera",
    "sample_eval_camera",
]
