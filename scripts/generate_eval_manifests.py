#!/usr/bin/env python3
"""Generate deterministic frozen evaluation manifests for RoboTwin 2.0-ViewRange."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.camera import DEFAULT_CAMERA_CONFIG_PATH, DEFAULT_CAMERA_SEED
from robotwin_viewrange.manifests import DEFAULT_MANIFESTS_DIR, generate_eval_manifests


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate frozen RoboTwin 2.0-ViewRange evaluation manifests.")
    p.add_argument(
        "--source-manifests-dir",
        type=Path,
        default=DEFAULT_MANIFESTS_DIR / "source_episodes",
        help="Directory holding the 50 per-task demo_clean JSON episode manifests.",
    )
    p.add_argument(
        "--camera-config",
        type=Path,
        default=DEFAULT_CAMERA_CONFIG_PATH,
        help="Path to camera_ranges.yaml.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MANIFESTS_DIR,
        help="Directory to write eval_full_50x50x6.jsonl and eval_compact_20x5x6.jsonl.",
    )
    p.add_argument("--camera-seed", type=int, default=DEFAULT_CAMERA_SEED)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    rep = generate_eval_manifests(
        source_manifests_dir=args.source_manifests_dir,
        camera_config_path=args.camera_config,
        output_dir=args.output_dir,
        camera_seed=args.camera_seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
