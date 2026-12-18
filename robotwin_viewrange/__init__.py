"""RoboTwin 2.0-ViewRange public benchmark package."""

from robotwin_viewrange.camera import (
    ALL_50_TASKS,
    CAMERA_AXES,
    CAMERA_GROUPS,
    COMPACT_20_TASKS,
    NEW_CAMERA_GROUPS,
    CameraClassification,
    CameraPose,
    CameraRangeSpec,
    classify_camera,
    get_task_table_z_bias,
    pose_to_mat44,
    resolve_episode_axis,
    sample_camera,
    sample_eval_camera,
)

__all__ = [
    "ALL_50_TASKS",
    "CAMERA_AXES",
    "CAMERA_GROUPS",
    "COMPACT_20_TASKS",
    "NEW_CAMERA_GROUPS",
    "CameraClassification",
    "CameraPose",
    "CameraRangeSpec",
    "classify_camera",
    "get_task_table_z_bias",
    "pose_to_mat44",
    "resolve_episode_axis",
    "sample_camera",
    "sample_eval_camera",
]
__version__ = "1.0.0"
