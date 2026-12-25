"""Integration tests for adaptive GPU S1 screening inside the InferRSI harness."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from gpu_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _gpu_s1 as screening
from inferrsi.harness.executor.serving import _plan
from inferrsi.harness.executor.serving.gpu_s1 import AdaptiveS1Engine, StepCostOracle, worker as gpu_worker


@pytest.fixture
def gpu_task(tmp_path):
    conditions = {
        "runtime": "vllm_cuda",
        "model": "qwen3-8b",
        "precision": "bf16",
        "effective_config": {
            "gpu_sku": "RTX_4060_Laptop",
            "hardware_profile": {
                "model": "qwen3-8b",
                "devices": 1,
                "parallelism": {"tp": 1, "pp": 1, "dp": 1, "expert_parallel": False},
            },
            "quantization": "w4a16",
            "kv_cache_dtype": "auto",
            "cuda_graph": True,
            "block_size": 16,
            "gpu_memory_utilization": 0.90,
        },
    }
    settings = {
        "protocol_id": "vllm-gpu-serving-v1",
        "conditions": conditions,
        "ranking": ["tpot_ms"],
        "objectives": [
            {"id": "ttft_ms", "direction": "minimize", "unit": "ms"},
            {"id": "tpot_ms", "direction": "minimize", "unit": "ms"},
            {"id": "throughput", "direction": "maximize", "unit": "tok/s"},
        ],
    }
    case = {
        "model": "qwen3-8b",
        "sku": "RTX_4060_Laptop",
        "tp": 1,
        "steps": [
            {"phase": "prefill", "lengths": [512]},
            {"phase": "decode", "lengths": [512, 512]},
            {"phase": "decode", "lengths": [512, 512, 512, 512]},
        ],
        "history": {"cold": [100.0]},
        "reuse": 10,
        "noise": 0.03,
        "calibrate_on_baseline": True,
        "graph": {"entry": "model.py"},
    }
    policy = settings["gpu_screening"] = prepare.prepare(settings, case)
    _plan.validate_gpu_screening(settings)

    # Create retained baseline and candidate workspaces
    base_dir = tmp_path / "attempts/base/candidate"
    base_dir.mkdir(parents=True)
    parent_src = (
        "def forward(x, r, w):\n"
        "    h = x + r\n"
        "    y = rms_norm(h, w)\n"
        "    z = y.clone()\n"
        "    return z\n"
    )
    (base_dir / "model.py").write_text(parent_src, encoding="utf-8")

    cand_dir = tmp_path / "attempts/r01/candidate"
    cand_dir.mkdir(parents=True)
    cand_src = (
        "def forward(x, r, w):\n"
        "    y = fused_add_rms_norm(x, r, w)\n"
        "    return y\n"
    )
    (cand_dir / "model.py").write_text(cand_src, encoding="utf-8")

    baseline_attempt = {
        "kind": "baseline",
        "attempt_id": "base",
        "path": "attempts/base",
        "stage_id": "s0",
        "protocol_id": settings["protocol_id"],
        "conditions": conditions,
        "measurements": {"values": {"ttft_ms": 18.0, "tpot_ms": 9.5, "throughput": 105.0}},
    }
    pending = {
        "kind": "round",
        "attempt_id": "r01",
        "path": "attempts/r01",
        "stage_id": "s0",
        "protocol_id": settings["protocol_id"],
        "parent": baseline_attempt,
        "pre_check": {"snapshot_id": "snap-01"},
        "conditions": conditions,
        "evaluation_deadline": time.time() + 60.0,
    }
    plan = {"candidate_name": "candidate", "evaluation_settings": settings}
    return plan, baseline_attempt, pending, policy, case


def _read_private(root: Path, attempt_id: str, name: str) -> dict:
    return json.loads((root / f".private/gpu_s1/{attempt_id}/{name}.json").read_bytes())


def test_prepare_and_validate_generic_gpu_screening(gpu_task, monkeypatch):
    plan, _, _, policy, case = gpu_task
    settings = plan["evaluation_settings"]
    assert policy["table"] and len(policy["table"]) == 3
    assert policy["calibrate_on_baseline"] is True
    assert policy["calibration"]["status"] == "uncalibrated_roofline"

    # Cache hit reuses table without invoking worker again
    monkeypatch.setattr(prepare, "predict", lambda *_: pytest.fail("should reuse cache"))
    reused = prepare.prepare(settings, case, cached=policy)
    assert reused["table"] == policy["table"]

    # Ascend SKU must be rejected by GPU screening prepare and validator
    bad_case = dict(case, sku="Ascend910_9362")
    with pytest.raises(ValueError, match="non-Ascend GPU"):
        prepare.prepare(settings, bad_case)

    bad_settings = json.loads(json.dumps(settings))
    bad_settings["gpu_screening"]["adaptive"] = {"audit_rate": 0.9}
    with pytest.raises(ValueError, match="Out-of-range"):
        _plan.validate_gpu_screening(bad_settings)


def test_baseline_auto_calibration_and_deferred_worker_cleanup(gpu_task, tmp_path, monkeypatch):
    from inferrsi.harness.executor import local_process
    from inferrsi.harness.manager import _state

    plan, baseline_attempt, pending, _, case = gpu_task
    settings = plan["evaluation_settings"]
    deferred_case = dict(case)
    deferred_case.pop("history")
    settings["gpu_screening"] = prepare.prepare(settings, deferred_case)
    _plan.validate_gpu_screening(settings)
    assert settings["gpu_screening"]["table"] == []
    assert "deferred" in settings["gpu_screening"]

    # Baseline finishes with real TTFT/TPOT + Kineto summary
    kineto = {
        "top_operators": [
            {"name": "flash_attn_fwd", "self_cuda_time_us": 420.0},
            {"name": "cublas_gemm_bf16", "self_cuda_time_us": 480.0},
            {"name": "rms_norm_kernel", "self_cuda_time_us": 100.0},
        ]
    }
    base_record = {
        "cleanup_verified": True,
        "measurements": {
            "values": {"ttft_ms": 24.0, "tpot_ms": 11.2, "throughput": 89.0},
            "step_anchors": [
                {"step": {"phase": "prefill", "lengths": [512]}, "observed_ms": 24.0},
                {"step": {"phase": "decode", "lengths": [512, 512]}, "observed_ms": 11.2},
                {"step": {"phase": "decode", "lengths": [512, 512, 512, 512]}, "observed_ms": 16.5},
            ],
        },
        "profile": {"kineto_summary": kineto},
    }
    attempt = screening.Attempt(tmp_path, plan, baseline_attempt, None)
    attempt.service, attempt.ready, attempt.cleaned = 10.0, 20.0, 35.0
    attempt.finish(base_record, time.time() + 30.0)

    # Verify baseline calibration persisted and deferred worker ran cleanly via isolated -I -B worker
    assert not _state._service_preparation_pending(tmp_path, baseline_attempt)
    history = json.loads((tmp_path / ".private/gpu_s1/history.json").read_bytes())
    group, = history["groups"]
    assert group["baseline_calibration"]["status"] == "baseline_anchored"
    assert group["baseline_calibration"]["anchor_count"] == 3
    assert group["baseline_calibration"]["has_kineto_hotspots"] is True
    assert len(group["prepared"]["table"]) == 3

    # Also verify unverified deferred cleanup is flagged by _state._service_preparation_pending
    fail_tmp = tmp_path / "unverified"
    fail_tmp.mkdir()
    monkeypatch.setattr(
        local_process,
        "execute_command",
        Mock(return_value={"status": "completed", "cleanup_verified": False}),
    )
    attempt2 = screening.Attempt(fail_tmp, plan, baseline_attempt, None)
    attempt2.service, attempt2.ready, attempt2.cleaned = 10.0, 20.0, 35.0
    attempt2.finish(base_record, time.time() + 30.0)
    assert _state._service_preparation_pending(fail_tmp, baseline_attempt)


def test_graph_diff_prediction_and_closed_loop_settlement(gpu_task, tmp_path):
    plan, baseline_attempt, pending, _, _ = gpu_task
    settings = plan["evaluation_settings"]

    # 1. Baseline calibrates the generic model
    base_attempt = screening.Attempt(tmp_path, plan, baseline_attempt, None)
    base_attempt.service, base_attempt.ready, base_attempt.cleaned = 1.0, 11.0, 31.0
    base_attempt.finish(
        {
            "cleanup_verified": True,
            "measurements": baseline_attempt["measurements"],
            "profile": {"kineto_summary": {"gemm": 50.0, "attention": 35.0, "norm": 15.0}},
        },
        time.time() + 30.0,
    )

    # 2. Candidate r01 fuses add+rms_norm and removes clone -> AST diff predicts improvement
    round_attempt = screening.Attempt(tmp_path, plan, pending, None)
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed"
    assert s1["track"] == "graph"
    assert s1["calibration_status"] == "baseline_anchored"
    assert s1["phys_relative_change"] < 0.0
    assert s1["layer_edits"] == {"split_norm": -1, "clone": -1}

    # 3. Round finishes with S3 preview + S4 measurement -> feedback updates AdaptiveS1Engine
    round_attempt.service, round_attempt.ready, round_attempt.cleaned = 1.0, 5.0, 25.0
    cand_record = {
        "cleanup_verified": True,
        "screening": {
            "measurements": {"values": {"ttft_ms": 16.5, "tpot_ms": 8.6, "throughput": 116.0}}
        },
        "measurements": {"values": {"ttft_ms": 16.2, "tpot_ms": 8.5, "throughput": 118.0}},
        "assessment": {"verdict": "PASS", "reason": "improved"},
    }
    round_attempt.finish(cand_record, time.time() + 30.0)

    fb = _read_private(tmp_path, "r01", "feedback")
    assert len(fb["updates"]) == 2  # both S3 preview and full S4 fed back
    assert fb["updates"][-1]["fidelity"] == "s4"
    assert fb["updates"][-1]["actual_relative_change"] == pytest.approx(8.5 / 9.5 - 1.0, rel=1e-6)
    assert fb["promoted"] is False

    # 4. Settlement promotes r01 -> bumps regime_epoch and updates lineage head
    settled_record = {
        **pending,
        "selected": True,
        "assessment": {"verdict": "PASS", "reason": "improved"},
        "execution": cand_record,
    }
    screening.record_settlement(tmp_path, plan, settled_record)
    fb_after = _read_private(tmp_path, "r01", "feedback")
    assert fb_after["promoted"] is True
    assert fb_after["regime_epoch"] == 1

    # 5. Post-campaign accounting reports both attempt accuracy and adaptive learning progress
    acct = account.report(tmp_path)
    assert len(acct["attempts"]) == 1
    assert acct["attempts"][0]["promoted"] is True
    assert acct["attempts"][0]["actual_relative_change"] is not None
    assert len(acct["adaptive_progress"]) == 1
    assert acct["adaptive_progress"][0]["observed_rounds"] == 2
    assert acct["adaptive_progress"][0]["regime_epoch"] == 1


def test_maximize_objective_inverts_to_latency_convention(gpu_task, tmp_path):
    plan, baseline_attempt, pending, _, _ = gpu_task
    plan["evaluation_settings"]["ranking"] = ["throughput"]
    # Candidate improves throughput by +25% (105 -> 131.25) => equivalent latency change = 105/131.25 - 1 = -0.20
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    fb = screening.record_round_feedback(
        tmp_path,
        plan,
        pending,
        {
            "measurements": {"values": {"throughput": 131.25}},
            "assessment": {"verdict": "PASS", "reason": "improved"},
        },
        promoted=False,
    )
    assert fb is not None
    assert fb["updates"][-1]["actual_relative_change"] == pytest.approx(-0.20, rel=1e-6)


def test_scheduler_window_replay_and_skip_guards(gpu_task, tmp_path, monkeypatch):
    plan, baseline_attempt, pending, policy, _ = gpu_task
    policy["window"] = {
        "phase": "decode",
        "entry": "scheduler.py",
        "requests": [{"length": 512}, {"length": 512, "arrival_ms": 1.0}],
        "parent_batches": [[0], [1]],
    }
    policy["steps"].append({"phase": "decode", "lengths": [512]})
    cand_dir = tmp_path / "attempts/r01/candidate"
    (cand_dir / "scheduler.py").write_text(
        "def evaluate(requests, table):\n    return [[0, 1]]\n", encoding="utf-8"
    )
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *args, **kwargs: [[[0, 1]]])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed" and s1["track"] == "scheduler"
    assert s1["window_ms"] < s1["parent_ms"]
    assert s1["phys_relative_change"] < 0.0

    # Deployment mismatch skips cleanly
    bad_pending = dict(pending, attempt_id="r02", conditions=dict(pending["conditions"], model="other"))
    screening.begin(tmp_path, plan, bad_pending, ["R2_scheduler"])
    assert _read_private(tmp_path, "r02", "s1")["s1"] == {
        "status": "skipped",
        "reason": "deployment_changed",
    }

    # Opt-in skip_hot_switch skips hot Box switches cleanly
    policy["skip_hot_switch"] = True
    hot_pending = dict(pending, attempt_id="r03")
    screening.begin(tmp_path, plan, hot_pending, [], hot=True)
    assert _read_private(tmp_path, "r03", "s1")["s1"] == {
        "status": "skipped",
        "reason": "hot_switch",
    }


def test_zero_config_auto_activation_without_prepare_py(gpu_task, tmp_path):
    """Standard GPU vLLM campaigns need NO gpu_screening block and NO manual prepare.py."""
    plan, baseline_attempt, pending, _, _ = gpu_task
    settings = plan["evaluation_settings"]
    # Remove gpu_screening completely -> plain standard InferRSI evaluation.json!
    settings.pop("gpu_screening")

    assert screening.is_active(settings, plan=plan) is True
    resolved = screening.resolve_policy(settings, plan=plan)
    assert resolved is not None and resolved["auto_resolved"] is True
    assert resolved["calibrate_on_baseline"] is True
    assert resolved["preparation_seconds"] == 0.0

    # 1. Baseline finishes -> auto-calibrates generic base model on CPU
    base_attempt = screening.Attempt(tmp_path, plan, baseline_attempt, None)
    base_attempt.service, base_attempt.ready, base_attempt.cleaned = 1.0, 10.0, 28.0
    base_attempt.finish(
        {
            "cleanup_verified": True,
            "measurements": baseline_attempt["measurements"],
            "profile": {"kineto_summary": {"gemm": 55.0, "attention": 35.0, "norm": 10.0}},
        },
        time.time() + 30.0,
    )

    # 2. Candidate round automatically discovers changed model.py (no graph.entry needed!)
    round_attempt = screening.Attempt(tmp_path, plan, pending, None)
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed"
    assert s1["track"] == "graph"
    assert s1["calibration_status"] == "baseline_anchored"
    assert s1["layer_edits"] == {"split_norm": -1, "clone": -1}
    assert s1["phys_relative_change"] < 0.0

    # 3. Round measurement + settlement automatically feed back and promote parent
    round_attempt.service, round_attempt.ready, round_attempt.cleaned = 1.0, 5.0, 22.0
    cand_record = {
        "cleanup_verified": True,
        "measurements": {"values": {"ttft_ms": 16.0, "tpot_ms": 8.4, "throughput": 119.0}},
        "assessment": {"verdict": "PASS", "reason": "improved"},
    }
    round_attempt.finish(cand_record, time.time() + 30.0)
    screening.record_settlement(
        tmp_path,
        plan,
        {**pending, "selected": True, "assessment": cand_record["assessment"], "execution": cand_record},
    )
    fb = _read_private(tmp_path, "r01", "feedback")
    assert fb["promoted"] is True and fb["regime_epoch"] == 1

    # 4. Lightweight partial override works cleanly without prepare.py
    settings["gpu_screening"] = {"noise": 0.05, "adaptive": {"audit_rate": 0.1}}
    _plan.validate_gpu_screening(settings)
    assert screening.resolve_policy(settings)["noise"] == 0.05

    # 5. Explicit opt-out disables GPU S1 cleanly
    settings["gpu_screening"] = {"enabled": False}
    _plan.validate_gpu_screening(settings)
    assert screening.is_active(settings) is False

    # 6. Non-GPU (Ascend / CPU) campaigns remain silently inactive
    ascend_settings = json.loads(json.dumps(settings))
    ascend_settings.pop("gpu_screening")
    ascend_settings["conditions"]["runtime"] = "CANN"
    ascend_settings["conditions"]["effective_config"]["gpu_sku"] = "Ascend910_9362"
    assert screening.is_active(ascend_settings) is False
