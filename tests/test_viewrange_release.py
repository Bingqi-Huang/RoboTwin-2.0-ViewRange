"""CPU unit and integration tests for the RoboTwin 2.0-ViewRange release package."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import tarfile

import numpy as np
from PIL import Image
import pytest
import websockets

from robotwin_viewrange.camera import (
    ALL_50_TASKS,
    CAMERA_AXES,
    CAMERA_GROUPS,
    COMPACT_20_TASKS,
    CameraPose,
    classify_camera,
    get_task_table_z_bias,
    nominal_head_camera_mat44,
    pose_to_mat44,
    sample_camera,
    sample_eval_camera,
)
from robotwin_viewrange.evaluate import (
    consolidate_and_verify_eval_outputs,
    materialize_sealed_task_manifests,
    resolve_default_manifest,
    run_evaluation,
)
from robotwin_viewrange.example_adapter import (
    HoldStatePolicy,
    ROBOTWIN_PROMPT_PREFIX,
    ViewRangePolicyBridge,
    strip_prompt_prefix,
)
from robotwin_viewrange.manifests import (
    DEFAULT_MANIFESTS_DIR,
    generate_eval_manifests,
    independent_check_pose_range,
    load_eval_manifest,
    verify_file_sha256,
    verify_frozen_manifests,
)
from robotwin_viewrange.scoring import (
    compare_runs,
    format_score_markdown,
    load_eval_records,
    score_run,
)

REL_ROOT = Path(__file__).resolve().parents[1]


def test_camera_tasks_and_table_bias() -> None:
    assert len(ALL_50_TASKS) == 50
    assert len(COMPACT_20_TASKS) == 20
    assert set(COMPACT_20_TASKS).issubset(set(ALL_50_TASKS))
    assert get_task_table_z_bias("adjust_bottle") == 0.0
    assert get_task_table_z_bias("place_dual_shoes") == -0.1


def test_camera_sampling_classification_and_mat44() -> None:
    p_norm, cls_norm, m_norm = sample_camera("normal", "normal")
    assert cls_norm.group == "normal" and cls_norm.is_normal
    assert np.allclose(m_norm, nominal_head_camera_mat44(), atol=1e-12)

    rng = np.random.default_rng(1234)
    seen_el = []
    for _ in range(10):
        pose, cls, mat44 = sample_camera("training_range", "elevation", rng)
        assert cls.group == "training_range" and cls.is_training_allowed
        assert pose.el_deg > 0.0
        seen_el.append(pose.el_deg)
        # Level horizon: local left vector has zero world Z component.
        assert abs(float(mat44[2, 1])) < 1e-12
        assert abs(float(np.linalg.det(mat44[:3, :3])) - 1.0) < 1e-12
    assert min(seen_el) >= 1.0

    # Deadband & negative elevation rejections in classification
    assert classify_camera(CameraPose(scale=1.005, axis="distance")).region == "custom"
    assert classify_camera(CameraPose(el_deg=-3.0, axis="elevation")).region == "custom"

    # Rotation perturbs all 3 axes simultaneously inside the requested band
    p_rot, cls_rot, m_rot = sample_camera("held_out", "rotation", np.random.default_rng(99))
    assert cls_rot.group == "held_out" and cls_rot.is_held_out
    assert 4.0 <= abs(p_rot.yaw_deg) <= 6.0
    assert 4.0 <= abs(p_rot.pitch_deg) <= 6.0
    assert 4.0 <= abs(p_rot.roll_deg) <= 6.0
    assert np.allclose(m_rot, pose_to_mat44(p_rot), atol=1e-12)

    # place_dual_shoes tabletop pivot bias changes orbited distance/elevation position
    p_dist, _, m_default = sample_eval_camera("far", "adjust_bottle", 0)
    _, _, m_biased = sample_eval_camera("far", "adjust_bottle", 0, table_z_bias=-0.1)
    assert not np.allclose(m_default[:3, 3], m_biased[:3, 3])
    assert p_dist.axis == "distance"


def test_frozen_manifests_verified_and_strict_subset() -> None:
    rep = verify_frozen_manifests(DEFAULT_MANIFESTS_DIR)
    assert rep["full_count"] == 15000
    assert rep["compact_count"] == 600
    assert rep["strict_subset_ok"] is True
    assert rep["independent_range_violations"] == 0

    for g in CAMERA_GROUPS:
        for ax in CAMERA_AXES:
            p, _, _ = sample_eval_camera(g, "adjust_bottle", CAMERA_AXES.index(ax))
            independent_check_pose_range(g, "normal" if g == "normal" else ax, p.pose_params_dict())


def test_manifest_regeneration_determinism_and_sha_tamper(tmp_path: Path) -> None:
    rep1 = generate_eval_manifests(output_dir=tmp_path / "a")
    rep2 = generate_eval_manifests(output_dir=tmp_path / "b")
    assert rep1["full_sha256"] == rep2["full_sha256"]
    assert rep1["compact_sha256"] == rep2["compact_sha256"]
    assert verify_file_sha256(tmp_path / "a" / "eval_compact_20x5x6.jsonl") == rep1["compact_sha256"]

    compact_copy = tmp_path / "a" / "eval_compact_20x5x6.jsonl"
    compact_copy.write_text(compact_copy.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_eval_manifest(compact_copy, verify_sha256=True)


def test_scoring_determinism_and_paired_diff() -> None:
    rec_a = load_eval_records(
        REL_ROOT / "results" / "full_50x50x6" / "openwam_alpha_robotwin_full__official.jsonl"
    )
    rec_b = load_eval_records(
        REL_ROOT / "results" / "full_50x50x6" / "openwam_alpha_robotwin_full__viewrange_sft.jsonl"
    )

    s1 = score_run(rec_a, n_bootstrap=500, seed=0)
    s2 = score_run(rec_a, n_bootstrap=500, seed=0)
    assert s1 == s2
    assert isinstance(format_score_markdown(s1), str)

    cmp_ab = compare_runs(
        rec_a,
        rec_b,
        label_a="Official Checkpoint",
        label_b="ViewRange SFT",
        n_bootstrap=500,
        seed=0,
    )
    assert cmp_ab["groups"]["new_cameras"]["diff_pp"] > 0.0

    with pytest.raises(ValueError, match="Unpaired records"):
        compare_runs(rec_a[:100], rec_b, allow_subset=False)
    cmp_sub = compare_runs(rec_a[:100], rec_b, allow_subset=True, n_bootstrap=100, seed=0)
    assert cmp_sub["n_episodes"] == 100


def test_leaderboard_and_no_verification_traces() -> None:
    assert not (REL_ROOT / "VERIFICATION.md").exists()
    lb_results = REL_ROOT / "results" / "leaderboard.json"
    lb_docs = REL_ROOT / "docs" / "data" / "leaderboard.json"
    assert lb_results.is_file() and lb_docs.is_file()
    assert lb_results.read_text(encoding="utf-8") == lb_docs.read_text(encoding="utf-8")
    lb = json.loads(lb_results.read_text(encoding="utf-8"))
    full_models = lb["full_tier"]["models"]
    compact_models = lb["compact_tier"]["models"]
    assert len(full_models) == 8
    assert len(compact_models) == 24
    for entry in [*full_models, *compact_models]:
        assert entry["base_weights_url"].startswith("https://huggingface.co/")


def test_evaluate_dry_run_consolidation_and_mismatch(tmp_path: Path) -> None:
    manifest = resolve_default_manifest("compact")
    rows = [r for r in load_eval_manifest(manifest) if r["task"] == "adjust_bottle" and r["episode"] < 2]
    assert len(rows) == 12

    rc = run_evaluation(
        manifest_path=manifest,
        robotwin_repo=tmp_path / "dummy_robotwin",
        output_dir=tmp_path / "dry_out",
        external_policy_name="example_hold_state",
        external_action_type="ee",
        tasks_filter=["adjust_bottle"],
        max_episodes_per_task=2,
        gpu="0",
        dry_run=True,
    )
    assert rc == 0

    # Accelerated --dry-run flag forwarding (CPU-only config validation)
    rc_acc = run_evaluation(
        manifest_path=manifest,
        robotwin_repo=tmp_path / "dummy_robotwin",
        output_dir=tmp_path / "dry_acc",
        external_policy_name="example_hold_state",
        external_action_type="ee",
        tasks_filter=["adjust_bottle"],
        max_episodes_per_task=2,
        policy_gpus="0",
        sim_gpus="0",
        fast_sim_hooks=True,
        fast_curobo_planner=True,
        lazy_curobo_batch=True,
        shared_curobo_planner=True,
        curobo_reset_mode="episode",
        parallel_dual_arm_plan=True,
        dynamic_queue=True,
        queue_block_size=2,
        lpt_shards=True,
        max_batch_size=4,
        batch_buckets="1,2,4,8",
        prompt_cache_maxsize=256,
        numa_pin="auto",
        dry_run=True,
    )
    assert rc_acc == 0

    sealed_dir = tmp_path / "sealed"
    tasks, groups, eps = materialize_sealed_task_manifests(rows, sealed_dir)
    assert tasks == ["adjust_bottle"] and len(groups) == 6 and eps == 2
    assert (sealed_dir / "demo_clean" / "adjust_bottle.json").is_file()

    # Valid consolidation
    raw_dir = tmp_path / "raw_ok"
    shard = raw_dir / "shards" / "shard0"
    shard.mkdir(parents=True)
    (shard / "episode_results.jsonl").write_text(
        "\n".join(json.dumps({**r, "success": (i % 2 == 0), "steps": 100}) for i, r in enumerate(rows)) + "\n",
        encoding="utf-8",
    )
    rep = consolidate_and_verify_eval_outputs(
        raw_output_dir=raw_dir,
        final_output_dir=tmp_path / "final_ok",
        expected_rows=rows,
        frozen_manifest_sha256="sha256:dummy",
    )
    assert rep["episodes_verified"] == 12 and rep["mismatches"] == 0

    # Pose tampering detection
    bad_rows = [dict(rows[0]), *rows[1:]]
    bad_rows[0]["camera_pose"] = {**rows[0]["camera_pose"], "scale": 9.99}
    raw_bad = tmp_path / "raw_bad"
    (raw_bad / "shards" / "shard0").mkdir(parents=True)
    (raw_bad / "shards" / "shard0" / "episode_results.jsonl").write_text(
        "\n".join(json.dumps({**r, "success": True, "steps": 100}) for r in bad_rows) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="verification failed"):
        consolidate_and_verify_eval_outputs(
            raw_output_dir=raw_bad,
            final_output_dir=tmp_path / "final_bad",
            expected_rows=rows,
            frozen_manifest_sha256="sha256:dummy",
        )


def test_example_adapter_websocket_protocol() -> None:
    assert strip_prompt_prefix(f"{ROBOTWIN_PROMPT_PREFIX}Pick bottle") == "Pick bottle"
    img = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    async def _run_roundtrip() -> None:
        bridge = ViewRangePolicyBridge(HoldStatePolicy(action_type="ee"), action_type="ee", action_horizon=4)

        async def handler(ws: Any) -> None:
            async for raw in ws:
                await ws.send(json.dumps(bridge.handle_message(json.loads(raw))))

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        async with websockets.serve(handler, "127.0.0.1", port):
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "ping"}))
                pong = json.loads(await ws.recv())
                assert pong["type"] == "pong" and pong["action_type"] == "ee"

                await ws.send(json.dumps({"type": "reset", "session_id": "s1"}))
                ack = json.loads(await ws.recv())
                assert ack == {"type": "reset_ack", "session_id": "s1"}

                await ws.send(
                    json.dumps(
                        {
                            "type": "obs",
                            "session_id": "s1",
                            "images": {"head_camera": b64_png, "left_wrist_camera": b64_png, "right_wrist_camera": b64_png},
                            "prompt": f"{ROBOTWIN_PROMPT_PREFIX}Pick bottle",
                            "state": [0.5] * 20,
                            "return_chunk": True,
                            "chunk_horizon": 4,
                        }
                    )
                )
                act = json.loads(await ws.recv())
                assert act["type"] == "action" and len(act["actions"]) == 4 and len(act["actions"][0]) == 20

                await ws.send(json.dumps({"type": "obs", "session_id": "s1", "images": {}}))
                err = json.loads(await ws.recv())
                assert err["type"] == "error"

    asyncio.run(_run_roundtrip())


def test_training_hash_and_package_exclude_caches(tmp_path: Path) -> None:
    import importlib.util

    def _load_script(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(name, REL_ROOT / "scripts" / f"{name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    hash_mod = _load_script("hash_training_data")
    pkg_mod = _load_script("package_training_data")

    data_root = tmp_path / "dataset"
    ep_dir = data_root / "adjust_bottle" / "aloha-agilex_clean_50"
    (ep_dir / "data").mkdir(parents=True)
    (ep_dir / "instructions").mkdir(parents=True)
    (ep_dir / "meta").mkdir(parents=True)
    (ep_dir / "data" / "episode0.hdf5").write_bytes(b"hdf5-payload")
    (ep_dir / "instructions" / "episode0.json").write_text('{"seen":["a"],"unseen":["b"]}', encoding="utf-8")
    (ep_dir / "meta" / "episode0.done.json").write_text("{}", encoding="utf-8")
    # Non-benchmark model cache directory that MUST be ignored
    (data_root / "wan22_latents_cache").mkdir(parents=True)
    (data_root / "wan22_latents_cache" / "dummy.pt").write_bytes(b"ignore-me")

    sha_file = tmp_path / "raw.sha256"
    assert hash_mod.main(["--data-root", str(data_root), "--tasks", "adjust_bottle", "--output", str(sha_file), "--workers", "1"]) == 0
    lines = sha_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert all("wan22_latents_cache" not in ln for ln in lines)
    assert hash_mod.main(["--data-root", str(data_root), "--verify", str(sha_file), "--workers", "1"]) == 0

    out_archives = tmp_path / "archives"
    assert pkg_mod.main(["--data-root", str(data_root), "--output-dir", str(out_archives), "--tasks", "adjust_bottle", "--workers", "1"]) == 0
    tar_path = out_archives / "adjust_bottle.tar.gz"
    assert tar_path.is_file() and (out_archives / "archives.sha256").is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
    assert len(names) == 3 and all("wan22_latents_cache" not in n for n in names)

    out_clean_archives = tmp_path / "clean_archives"
    assert (
        pkg_mod.main(
            [
                "--data-root",
                str(data_root),
                "--output-dir",
                str(out_clean_archives),
                "--tasks",
                "adjust_bottle",
                "--format",
                "tar",
                "--exclude-internal-meta",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    with tarfile.open(out_clean_archives / "adjust_bottle.tar", "r:") as tf_clean:
        clean_names = tf_clean.getnames()
    assert len(clean_names) == 2 and all("/meta/" not in n for n in clean_names)

    # Verify checksum tamper detection
    (ep_dir / "data" / "episode0.hdf5").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hash_mod.main(["--data-root", str(data_root), "--verify", str(sha_file), "--workers", "1"])


def test_arbitrary_multi_gpu_topologies_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    from robotwin_viewrange._backend import eval_runner

    run_eval_spec = importlib.util.spec_from_file_location("vr_run_eval", REL_ROOT / "scripts" / "run_eval.py")
    assert run_eval_spec and run_eval_spec.loader
    run_eval_mod = importlib.util.module_from_spec(run_eval_spec)
    run_eval_spec.loader.exec_module(run_eval_mod)

    # Without sysfs/proc NUMA info, socket fallback must be 0 regardless of GPU index and balance across arbitrary GPUs.
    assert eval_runner._gpu_socket_index("4", sysfs_root=tmp_path / "nosys", proc_driver_root=tmp_path / "noproc") == 0
    monkeypatch.setattr(eval_runner, "_gpu_socket_index", lambda *_a, **_k: 0)
    assert eval_runner.assign_sim_gpu("0", ["2", "3"], policy_index=0) == "2"
    assert eval_runner.assign_sim_gpu("1", ["2", "3"], policy_index=1) == "3"

    base_args = [
        "--tier", "compact",
        "--tasks", "adjust_bottle",
        "--episodes-per-task", "2",
        "--robotwin-repo", str(tmp_path / "dummy_robotwin"),
        "--external-policy-name", "example_hold_state",
        "--external-action-type", "ee",
        "--dry-run",
    ]

    def _run_dry(name: str, extra: list[str]) -> dict[str, Any]:
        rc = run_eval_mod.main([*base_args, "--output-dir", str(tmp_path / name), *extra])
        assert rc == 0
        out = capsys.readouterr().out
        return json.loads(out)

    # 1-GPU default
    s1 = _run_dry("d1", ["--gpu", "0"])
    assert s1["policy_gpus"] == ["0"]
    assert s1["sim_gpus"] == ["0"]
    assert s1["allow_shared_render_gpu"] is True

    # 2-GPU disjoint
    s2 = _run_dry("d2", ["--policy-gpus", "0", "--sim-gpus", "1"])
    assert s2["policy_gpus"] == ["0"]
    assert s2["sim_gpus"] == ["1"]
    assert s2["allow_shared_render_gpu"] is False

    # 4-GPU disjoint (2+2)
    s4d = _run_dry("d4d", ["--policy-gpus", "0,1", "--sim-gpus", "2,3", "--workers-per-sim-gpu", "4"])
    assert s4d["policy_gpus"] == ["0", "1"]
    assert s4d["sim_gpus"] == ["2", "3"]
    assert {sh["sim_gpu"] for sh in s4d["client_shards"]} == {"2", "3"}
    assert len(s4d["client_shards"]) == 8

    # 4-GPU co-located via --gpus alias
    s4c = _run_dry("d4c", ["--gpus", "0,1,2,3"])
    assert s4c["policy_gpus"] == ["0", "1", "2", "3"]
    assert s4c["sim_gpus"] == ["0", "1", "2", "3"]
    assert s4c["allow_shared_render_gpu"] is True

    # 8-GPU disjoint + --batched-mode must preserve all 8 GPUs and set batched defaults
    s8b = _run_dry("d8b", ["--policy-gpus", "0,1,2,3,4,5", "--sim-gpus", "6,7", "--workers-per-sim-gpu", "8", "--batched-mode"])
    assert s8b["policy_gpus"] == ["0", "1", "2", "3", "4", "5"]
    assert s8b["sim_gpus"] == ["6", "7"]
    assert s8b["max_batch_size"] == 8
    assert s8b["clients_per_server"] == 8
    assert s8b["load_parallel"] == 6
    assert {sh["sim_gpu"] for sh in s8b["client_shards"]} == {"6", "7"}


def test_release_public_terminology_and_hygiene() -> None:
    forbidden_parts = [
        "envel" + "ope",
        r"\bshe" + r"lls?\b",
        "cen" + "sus",
        r"\bIn" + r"Env\b",
        r"\bC2" + r"az\b",
        r"\bC2" + r"el\b",
        "t2_50" + "x50",
        "track1_" + "demo_camera",
        "track2_" + "clean_zup",
        r"VERIF" + r"ICATION\.md",
        r"\bSC" + r"VC\b",
        r"\bMV-" + r"Aug\b",
        r"\bmv_" + r"aug\b",
        r"\bMulti-" + r"stream\b",
        r"\bUnified-" + r"stream\b",
        r"\bCas" + r"caded\b",
        r"wan" + r"db",
        r"--policy-gpus\s+1,2,4,5",
        r"--sim-gpus\s+0,3",
        r"(?:^|[\s'\"(=])/(?:h" + r"ome|nv" + r"me\d*|da" + r"ta0\d+|m" + r"nt)/",
    ]
    forbidden = re.compile("(" + "|".join(forbidden_parts) + ")", re.IGNORECASE)
    hits: list[str] = []
    for p in sorted(REL_ROOT.rglob("*")):
        if "__pycache__" in p.parts or p.is_dir() or p.suffix in (".pdf", ".sha256", ".png", ".jpg", ".jpeg") or p == Path(__file__).resolve():
            continue
        if p.name == "NOTICE" or "VERIF" + "ICATION" in p.name.upper():
            if "VERIF" + "ICATION" in p.name.upper():
                hits.append(f"path:{p.relative_to(REL_ROOT)}")
        text = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix in (".json", ".jsonl"):
            text = re.sub(r"sha256:[0-9a-fA-F]{64}", "sha256:HEX", text)
        for i, line in enumerate(text.splitlines(), 1):
            if m := forbidden.search(line):
                hits.append(f"{p.relative_to(REL_ROOT)}:{i}:{m.group(0)}")
    assert not hits, f"Found forbidden terms: {hits[:10]}"
