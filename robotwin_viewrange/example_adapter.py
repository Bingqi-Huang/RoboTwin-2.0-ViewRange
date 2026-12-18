#!/usr/bin/env python3
"""Minimal third-party WebSocket policy server adapter for RoboTwin 2.0-ViewRange.

Implements the exact JSON-over-WebSocket protocol spoken by the ViewRange
evaluation runner:

1. ``{"type": "ping"}``
   -> ``{"type": "pong", "action_type": "ee"|"qpos", "action_horizon": H, "backend": "..."}``
2. ``{"type": "reset", "session_id": "..."}``
   -> ``{"type": "reset_ack", "session_id": "..."}``
3. ``{"type": "obs", "session_id": "...", "images": {...}, "prompt": "...",
      "state": [...], "return_chunk": true, "chunk_horizon": H}``
   -> ``{"type": "action", "actions": [[...], ...]}``

Replace :class:`HoldStatePolicy` with your own model wrapper to evaluate any
policy on RoboTwin 2.0-ViewRange without modifying the benchmark runner.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import threading
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

ROBOTWIN_PROMPT_PREFIX = (
    "A video recorded from a robot's point of view executing the following instruction: "
)


def strip_prompt_prefix(prompt: str, *, prefix: str = ROBOTWIN_PROMPT_PREFIX) -> str:
    """Strip the default RoboTwin prompt wrapper to recover the raw instruction."""
    text = str(prompt or "").strip()
    if text.startswith(prefix):
        stripped = text[len(prefix) :].strip()
        if stripped:
            return stripped
    return text


def decode_b64_rgb(b64_str: str | None) -> np.ndarray | None:
    """Decode a base64 PNG/JPEG image string into an ``(H, W, 3)`` uint8 RGB array."""
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as img:
        return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


class ViewRangePolicy:
    """Minimal abstract interface for third-party policies evaluated on ViewRange."""

    def reset(self, session_id: str) -> None:
        """Reset any internal history/buffers for ``session_id``."""

    def predict_chunk(
        self,
        *,
        session_id: str,
        head_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray | None,
        right_wrist_rgb: np.ndarray | None,
        state: np.ndarray,
        instruction: str,
        chunk_horizon: int,
    ) -> np.ndarray:
        """Return an action chunk of shape ``(chunk_horizon, action_dim)``."""
        raise NotImplementedError


class HoldStatePolicy(ViewRangePolicy):
    """Reference baseline/smoke adapter that holds the current robot state."""

    def __init__(self, *, action_type: str = "ee") -> None:
        if action_type not in ("ee", "qpos"):
            raise ValueError(f"Unsupported action_type={action_type!r}; expected 'ee' or 'qpos'")
        self.action_type = action_type
        self.expected_dim = 20 if action_type == "ee" else 14

    def reset(self, session_id: str) -> None:
        _ = session_id

    def predict_chunk(
        self,
        *,
        session_id: str,
        head_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray | None,
        right_wrist_rgb: np.ndarray | None,
        state: np.ndarray,
        instruction: str,
        chunk_horizon: int,
    ) -> np.ndarray:
        _ = (session_id, head_rgb, left_wrist_rgb, right_wrist_rgb, instruction)
        vec = np.asarray(state, dtype=np.float32).reshape(-1)
        if vec.size != self.expected_dim:
            raise ValueError(f"Expected {self.expected_dim}-D state for {self.action_type}, got {vec.size}")
        return np.tile(vec[None, :], (max(1, int(chunk_horizon)), 1))


class ViewRangePolicyBridge:
    """Thread-safe JSON WebSocket protocol handler with per-session isolation."""

    def __init__(
        self,
        policy: ViewRangePolicy,
        *,
        action_type: str = "ee",
        action_horizon: int = 32,
        backend_name: str = "viewrange_example_adapter",
    ) -> None:
        if action_type not in ("ee", "qpos"):
            raise ValueError(f"Unsupported action_type={action_type!r}; expected 'ee' or 'qpos'")
        self.policy = policy
        self.action_type = str(action_type)
        self.action_horizon = max(1, int(action_horizon))
        self.backend_name = str(backend_name)
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def handle_message(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        msg_type = msg.get("type")
        if msg_type == "ping":
            return {
                "type": "pong",
                "action_type": self.action_type,
                "action_horizon": self.action_horizon,
                "replan_steps": self.action_horizon,
                "backend": self.backend_name,
            }

        if msg_type == "reset":
            session_id = str(msg.get("session_id") or "default")
            with self._lock:
                self._sessions[session_id] = {"step_count": 0}
                self.policy.reset(session_id)
            return {"type": "reset_ack", "session_id": session_id}

        if msg_type == "obs":
            session_id = str(msg.get("session_id") or "default")
            images = msg.get("images") or {}
            head_b64 = images.get("head_camera") or images.get("cam_high")
            left_b64 = images.get("left_wrist_camera") or images.get("left_camera")
            right_b64 = images.get("right_wrist_camera") or images.get("right_camera")
            head_rgb = decode_b64_rgb(head_b64)
            if head_rgb is None:
                return {
                    "type": "error",
                    "code": "obs_validation_error",
                    "message": "Missing head_camera image in obs payload",
                }
            left_rgb = decode_b64_rgb(left_b64)
            right_rgb = decode_b64_rgb(right_b64)

            raw_state = msg.get("state")
            if raw_state is None:
                return {
                    "type": "error",
                    "code": "obs_validation_error",
                    "message": "Missing state vector in obs payload",
                }
            state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
            instruction = strip_prompt_prefix(str(msg.get("prompt") or ""))
            req_horizon = int(msg.get("chunk_horizon") or self.action_horizon)
            return_chunk = bool(msg.get("return_chunk", req_horizon > 1))

            with self._lock:
                sess = self._sessions.setdefault(session_id, {"step_count": 0})
                chunk = self.policy.predict_chunk(
                    session_id=session_id,
                    head_rgb=head_rgb,
                    left_wrist_rgb=left_rgb,
                    right_wrist_rgb=right_rgb,
                    state=state,
                    instruction=instruction,
                    chunk_horizon=req_horizon,
                )
                sess["step_count"] += 1

            arr = np.asarray(chunk, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            actions_list = [[float(x) for x in row] for row in arr[:req_horizon]]
            if return_chunk:
                return {"type": "action", "actions": actions_list}
            return {"type": "action", "action": actions_list[0]}

        return {
            "type": "error",
            "code": "unknown_message_type",
            "message": f"Unsupported message type: {msg_type!r}",
        }


async def serve_websocket(
    bridge: ViewRangePolicyBridge,
    *,
    host: str = "127.0.0.1",
    port: int = 9200,
    ready_event: asyncio.Event | None = None,
) -> None:
    """Run an async WebSocket policy server using ``websockets``."""
    from websockets.asyncio.server import serve

    async def _handler(ws: Any) -> None:
        async for raw_msg in ws:
            try:
                payload = json.loads(raw_msg)
                resp = bridge.handle_message(payload)
            except Exception as exc:
                resp = {"type": "error", "code": "internal_error", "message": str(exc)}
            await ws.send(json.dumps(resp))

    async with serve(_handler, host, int(port), max_size=None, ping_interval=None):
        if ready_event is not None:
            ready_event.set()
        await asyncio.Future()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the minimal ViewRange WebSocket policy adapter.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=9200)
    p.add_argument("--action-type", choices=("ee", "qpos"), default="ee")
    p.add_argument("--action-horizon", type=int, default=32)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    policy = HoldStatePolicy(action_type=args.action_type)
    bridge = ViewRangePolicyBridge(
        policy,
        action_type=args.action_type,
        action_horizon=args.action_horizon,
    )
    print(
        f"[viewrange-adapter] Serving {bridge.backend_name} on ws://{args.host}:{args.port} "
        f"(action_type={args.action_type}, horizon={args.action_horizon})",
        flush=True,
    )
    try:
        asyncio.run(serve_websocket(bridge, host=args.host, port=args.port))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
