# Third-Party Model Interface

Any policy—regardless of model architecture, framework, or action space—can be evaluated on RoboTwin 2.0-ViewRange over a lightweight JSON-over-WebSocket protocol without modifying the benchmark runner or the RoboTwin 2.0-Plus codebase.

A runnable minimal adapter and `HoldStatePolicy` reference implementation live in [robotwin_viewrange/example_adapter.py](robotwin_viewrange/example_adapter.py).

---

## 1. WebSocket Wire Protocol

The evaluation runner acts as the WebSocket **client** (per environment session) and speaks three JSON request/response pairs to the policy **server**:

### 1.1 Health Check (`ping` -> `pong`)

Request:
```json
{"type": "ping"}
```

Response:
```json
{
  "type": "pong",
  "action_type": "ee",
  "action_horizon": 32,
  "replan_steps": 32,
  "backend": "my_policy_server"
}
```
- `action_type`: `"ee"` (20-D bimanual end-effector poses converted internally to 16-D simulator commands, or raw 16-D) or `"qpos"` (14-D bimanual joint angles + grippers).

### 1.2 Episode Reset (`reset` -> `reset_ack`)

Request at the start of every episode:
```json
{"type": "reset", "session_id": "robotwin-pid12345-abcd1234"}
```

Response:
```json
{"type": "reset_ack", "session_id": "robotwin-pid12345-abcd1234"}
```
Servers **must** isolate temporal buffers/KV-caches by `session_id` if multiple client workers connect concurrently (`--clients-per-server > 1`).

### 1.3 Observation & Action Prediction (`obs` -> `action`)

Request:
```json
{
  "type": "obs",
  "session_id": "robotwin-pid12345-abcd1234",
  "images": {
    "head_camera": "<base64 PNG RGB, 320x240>",
    "left_wrist_camera": "<base64 PNG RGB, 320x240 | null>",
    "right_wrist_camera": "<base64 PNG RGB, 320x240 | null>"
  },
  "prompt": "A video recorded from a robot's point of view executing the following instruction: <task instruction>",
  "state": [0.0, ...],
  "return_chunk": true,
  "chunk_horizon": 32
}
```
- **Images:** Base64-encoded PNG (your server should accept any PNG/JPEG readable by PIL as `RGB`). Both wrist cameras are included by default (`--mask-wrist` sets them to `null`; `--mask-scene` zeroes out `head_camera` pixels).
- **Prompt:** Includes the prefix `"A video recorded from a robot's point of view executing the following instruction: "`. Use `strip_prompt_prefix(prompt)` from `robotwin_viewrange.example_adapter` to recover the raw instruction text.
- **State Vector:**
  - When `--external-action-type qpos`: `14-D` float list matching HDF5 `joint_action/vector` `[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]`.
  - When `--external-action-type ee`: `20-D` float list containing bimanual end-effector position (`3`), 6D continuous orientation (`6`), and gripper (`1`) for the left arm followed by the right arm (`10 + 10 = 20`).

Response (chunked execution, recommended when `--inference-horizon > 1`):
```json
{
  "type": "action",
  "actions": [
    [...],
    [...]
  ]
}
```
For single-step execution (`return_chunk: false`), either `{"type": "action", "action": [...]}` or `{"type": "action", "actions": [[...]]}` is accepted.

---

## 2. Implementing a Custom Adapter

Subclass `ViewRangePolicy` in [robotwin_viewrange/example_adapter.py](robotwin_viewrange/example_adapter.py):

```python
from pathlib import Path
import numpy as np
from robotwin_viewrange.example_adapter import ViewRangePolicy, ViewRangePolicyBridge, serve_websocket

class MyPolicy(ViewRangePolicy):
    def __init__(self, ckpt_path: str) -> None:
        self.model = load_my_model(ckpt_path)

    def reset(self, session_id: str) -> None:
        self.model.clear_history(session_id)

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
        return self.model.act(
            head_rgb=head_rgb,
            left_wrist_rgb=left_wrist_rgb,
            right_wrist_rgb=right_wrist_rgb,
            state=state,
            instruction=instruction,
            horizon=chunk_horizon,
        )  # shape (chunk_horizon, action_dim)
```

Test the protocol locally with the built-in `HoldStatePolicy` baseline:

```bash
python -m robotwin_viewrange.example_adapter --host 127.0.0.1 --port 9100 --action-type ee --action-horizon 32
```

---

## 3. Launching Evaluation via `scripts/run_eval.py`

### Option A: Runner-Managed Policy Server (`--external-server-cmd`)

`scripts/run_eval.py` expands `{host}`, `{port}`, `{gpu}`, `{ckpt_dir}`, `{server_python}`, and `{inference_horizon}` in `--external-server-cmd`:

```bash
python scripts/run_eval.py \
  --tier full \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/my_policy_full \
  --external-policy-name my_policy \
  --external-action-type qpos \
  --external-state-dim 14 \
  --external-server-cmd "python -m my_pkg.serve_viewrange --host {host} --port {port} --gpu {gpu}" \
  --inference-horizon 16 \
  --gpu 0
```

If your model operates at a specific control rate in `qpos` mode, you can optionally configure `--external-qpos-control-mode {official_topp,fixed_period}`, `--external-target-fps`, and `--external-step-limit-reference-fps`.

To scale across any number of GPUs, pass either co-located `--gpus 0,1,...` or disjoint `--policy-gpus <IDS> --sim-gpus <IDS>` together with acceleration flags (see [ACCELERATION.md](ACCELERATION.md)).

### Option B: Connect to an Already-Running Server (`--external-servers-running`)

Useful when your model runs in a separate Conda/Docker environment:

```bash
# Terminal 1: Start your policy server on port 9100
python -m my_pkg.serve_viewrange --host 127.0.0.1 --port 9100

# Terminal 2: Run the ViewRange evaluation client against 127.0.0.1:9100
python scripts/run_eval.py \
  --tier full \
  --robotwin-repo <PATH_TO_ROBOTWIN2_PLUS> \
  --output-dir outputs/my_policy_full \
  --external-policy-name my_policy \
  --external-action-type qpos \
  --external-servers-running \
  --host 127.0.0.1 \
  --port 9100 \
  --gpu 0
```

Upon completion, `scripts/run_eval.py` verifies every episode's `axis`, `seed`, `instruction`, and `camera_pose` against the frozen manifest (raising an error on any discrepancy) and writes the consolidated `episode_results.jsonl` ready for `scripts/score_results.py`.
