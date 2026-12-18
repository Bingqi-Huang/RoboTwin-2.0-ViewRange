#!/usr/bin/env python3
"""Public CLI wrapper for RoboTwin 2.0-ViewRange multi-camera training data re-rendering."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from robotwin_viewrange.camera import DEFAULT_CAMERA_CONFIG_PATH


def _translate_args(argv: list[str]) -> list[str]:
    translated: list[str] = []
    has_config = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--camera-config":
            has_config = True
            translated.append("--camera-range-config")
            i += 1
            if i < len(argv):
                translated.append(argv[i])
        elif tok.startswith("--camera-config="):
            has_config = True
            translated.append("--camera-range-config=" + tok.split("=", 1)[1])
        else:
            if tok == "--camera-range-config" or tok.startswith("--camera-range-config="):
                has_config = True
            translated.append(tok)
        i += 1
    if not has_config:
        translated.extend(["--camera-range-config", str(DEFAULT_CAMERA_CONFIG_PATH)])
    return translated


def main(argv: list[str] | None = None) -> int:
    # Enforce single-thread BLAS/OMP and strip CUDA MPS environment by default.
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")
    os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)

    pkg_root = str(_PKG_ROOT)
    prev_pp = os.environ.get("PYTHONPATH", "")
    if pkg_root not in prev_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{prev_pp}" if prev_pp else pkg_root

    from robotwin_viewrange._backend import rerender

    raw_args = sys.argv[1:] if argv is None else list(argv)
    return int(rerender.main(_translate_args(raw_args)))


if __name__ == "__main__":
    raise SystemExit(main())
