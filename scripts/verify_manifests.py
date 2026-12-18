#!/usr/bin/env python3
"""Verify frozen evaluation manifests (SHA-256, strict subset, and independent range rules)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.manifests import DEFAULT_MANIFESTS_DIR, verify_frozen_manifests


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify frozen RoboTwin 2.0-ViewRange manifests.")
    p.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    args = p.parse_args(argv)
    rep = verify_frozen_manifests(args.manifests_dir)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
