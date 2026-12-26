"""Integration tests for adaptive GPU S1 screening inside the InferRSI harness."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from gpu_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _gpu_s1 as screening
from inferrsi.harness.executor.serving import _plan
from inferrsi.harness.executor.serving.gpu_s1 import AdaptiveS1Engine, get_hardware_spec
from inferrsi.harness.executor.serving.gpu_s1 import worker as gpu_worker
from tests.fixtures.service_reuse import begin, call, diagnose, settings, submit
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness import test_screening_stage_box_ready as box
from tests.harness.test_screening_replay import _make_service_campaign

requires_genz = pytest.mark.skipif(
    not screening.backend_available(), reason="requires inferrsi[gpu-s1]"
)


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
    cand_src = "def forward(x, r, w):\n    y = fused_add_rms_norm(x, r, w)\n    return y\n"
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
        "parent": dict(baseline_attempt, path="attempts/base/candidate"),
        "pre_check": {"snapshot_id": "snap-01"},
        "conditions": conditions,
        "evaluation_deadline": time.time() + 60.0,
    }
    plan = {"candidate_name": "candidate", "evaluation_settings": settings}
    return plan, baseline_attempt, pending, policy, case


def _read_private(root: Path, attempt_id: str, name: str) -> dict:
    return json.loads((root / f".private/gpu_s1/{attempt_id}/{name}.json").read_bytes())


@requires_genz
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
    bad_settings["gpu_screening"]["adaptive"] = {"aci_alpha": 0.9}
    with pytest.raises(ValueError, match="Out-of-range"):
        _plan.validate_gpu_screening(bad_settings)


@requires_genz
def test_custom_sku_alias_survives_preparation_prediction_and_settlement(gpu_task, tmp_path):
    plan, base, pending, _, case = gpu_task
    settings = plan["evaluation_settings"]
    config = settings["conditions"]["effective_config"]
    config["gpu_sku"] = "New Card"
    path = tmp_path / "card.json"
    path.write_text(json.dumps(dict(get_hardware_spec(case["sku"]).to_dict(), sku="NEW_CARD")))
    policy = settings["gpu_screening"] = prepare.prepare(
        settings, dict(case, sku="new-card"), custom_hw_path=path
    )
    assert policy["table"]
    _plan.validate_gpu_screening(settings)
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["status"] == "completed" and result["calibration_status"] == "baseline_anchored"
    config["gpu_sku"] = "Other"
    assert screening.resolve_policy(settings) is None


def _settled(pending, *, selected=False, measurements=None, **extra):
    execution = {
        "cleanup_verified": True,
        "elapsed_seconds": 30.0,
        "measurements": measurements or pending.get("measurements"),
        **extra,
    }
    return dict(
        pending,
        assessment={"verdict": "PASS", "quality_passed": True},
        execution=execution,
        selected=selected,
    )


@pytest.mark.parametrize("automatic", [False, True])
@requires_genz
def test_graph_diff_prediction_and_closed_loop_settlement(gpu_task, tmp_path, automatic):
    plan, base, pending, _, _ = gpu_task
    if automatic:
        del plan["evaluation_settings"]["gpu_screening"]
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed" and s1["track"] == "graph"
    assert s1["calibration_status"] == "baseline_anchored"
    assert s1["phys_relative_change"] < 0
    assert s1["layer_edits"] == {"split_norm": -1, "clone": -1}
    record = _settled(
        pending,
        selected=True,
        measurements={"values": {"ttft_ms": 16.2, "tpot_ms": 8.5}},
        screening={"measurements": {"values": {"tpot_ms": 8.6}}},
    )
    screening.record_settlement(tmp_path, plan, record)
    screening.record_settlement(tmp_path, plan, record)
    fb = _read_private(tmp_path, "r01", "feedback")
    (update,) = fb["updates"]
    assert update["fidelity"] == "s4"
    assert update["actual_relative_change"] == pytest.approx(8.5 / 9.5 - 1)
    assert update["s3_relative_change"] == pytest.approx(8.6 / 9.5 - 1)
    assert update["abs_error"] == pytest.approx(abs(s1["relative_change"] - (8.5 / 9.5 - 1)))
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.live_calibration.anchor_count == 4
    assert engine.lineage_head_id == "r01"
    assert fb["promoted"] and fb["regime_epoch"] == 1
    acct = account.report(tmp_path)
    assert acct["attempts"][0]["promoted"]
    assert acct["adaptive_progress"][0]["observed_rounds"] == 1


@requires_genz
def test_account_uses_recorded_elapsed_time_and_rejects_symlinks(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    screening.predict(tmp_path, plan, pending)
    path = screening._path(tmp_path, pending, "s1")
    path.with_suffix(".time.json").write_text('{"seconds": 1000}')
    (row,) = account.report(tmp_path)["attempts"]
    assert row["s1_seconds"] == _read_private(tmp_path, "r01", "s1")["elapsed_seconds"]
    try:
        path.with_name("feedback.json").symlink_to(path)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(ValueError, match="Symbolic"):
        account.report(tmp_path)


@requires_genz
def test_maximize_objective_inverts_to_latency_convention(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    plan["evaluation_settings"]["ranking"] = ["throughput"]
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    record = _settled(pending, measurements={"values": {"throughput": 131.25}})
    screening.record_settlement(tmp_path, plan, record)
    fb = _read_private(tmp_path, "r01", "feedback")
    assert not fb["promoted"]
    assert fb["updates"][0]["actual_relative_change"] == pytest.approx(-0.20)


@requires_genz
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
    bad_pending = dict(
        pending, attempt_id="r02", conditions=dict(pending["conditions"], model="other")
    )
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

    settings["gpu_screening"] = {"noise": 0.05, "adaptive": {"lcb_z": 1.2}}
    _plan.validate_gpu_screening(settings)
    assert screening.resolve_policy(settings)["noise"] == 0.05
    settings["gpu_screening"] = {"enabled": False}
    assert not screening.is_active(settings)
    del settings["gpu_screening"]
    settings["conditions"]["runtime"] = "CANN"
    assert not screening.is_active(settings)


def _gpu_settings():
    config = settings()
    config["conditions"].update(
        runtime="vllm_cuda",
        model="qwen3-8b",
        precision="bf16",
        topology="one-gpu",
        effective_config={"gpu_sku": "L20X"},
    )
    return config


@pytest.mark.parametrize("history", [{}, {"cold": [100]}])
def test_prepared_settings_pass_full_service_validation(history, gpu_task):
    config = _gpu_settings()
    case = dict(gpu_task[-1], sku="L20X", history=history)
    config["gpu_screening"] = prepare.prepare(
        config, case, calibration={"anchors_digest": "legacy"}
    )
    _plan.validate_service_settings(config)
    assert "anchors_digest" not in config["gpu_screening"]["calibration"]


@pytest.mark.parametrize("mode", ["default", "l0", "multistage"])
@requires_genz
def test_real_session_detects_model_change(tmp_path, capsys, mode):
    task = _make_service_campaign(tmp_path, capsys, "service")
    task["config"].write_text(json.dumps(_gpu_settings()))
    if mode != "default":
        task["start"].extend(["--candidate-pre-check", mode])
    repo = task["repo"]
    layer = repo / "models/layer.py"
    with layer.open("a") as out:
        out.write("def forward(x):\n    return x.clone()\n")
    box._git(repo, "commit", "-qam", "Model with clone")
    begin(task)
    layer.write_text(
        "CONFIG = {'version': 'candidate', 'a': 60, 'b': 60, 'quality': 1}\n"
        "def forward(x):\n    return x\n"
    )
    box._git(repo, "commit", "-qam", "Remove clone")
    call(
        task,
        "round",
        "--candidate",
        repo,
        "--hypothesis",
        "Remove clone",
        expected=2 if mode == "multistage" else 0,
    )
    root = task["root"]
    record = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    aid = record["attempt_id"]
    pred = _read_private(root, aid, "s1")["s1"]
    assert pred["track"] == "graph" and pred["layer_edits"] == {"clone": -1}
    if mode == "multistage":
        # The CPU fixture supplies no S2 measurement. A failed settlement cannot train S1.
        assert pred["buckets"] == ["R3_model_graph"]
        assert record["assessment"]["verdict"] == "INCONCLUSIVE"
        assert not screening._path(root, record, "feedback").exists()
    else:
        assert _read_private(root, aid, "feedback")["updates"][0]["fidelity"] == "s4"


@pytest.mark.parametrize("mode", ["automatic", "prepared", "staged"])
@requires_genz
def test_refresh_uses_current_deployment_and_reference(campaign, mode):
    from tests.apps.test_staged_evaluation import change_formal, configure

    config = _gpu_settings()
    root = campaign["root"]
    staged = mode == "staged"
    if mode == "prepared":
        config["gpu_screening"] = prepare.prepare(
            config,
            dict(
                model="qwen3-8b",
                sku="L20X",
                tp=1,
                reuse=2,
                steps=[{"phase": "decode", "lengths": [512]}],
                history={"cold": [100.0]},
            ),
        )
    if staged:
        configure(campaign, limit=2, boundaries=(1,))
        config["staged_evaluation"] = json.loads(campaign["config"].read_text())[
            "staged_evaluation"
        ]
        change_formal(campaign, conditions=config["conditions"], gpu_screening={"noise": 0.08})
        config["gpu_screening"] = {"enabled": False}
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    submit(campaign, version="one", a=90)
    if staged:
        extra = ["--next-stage"]
    else:
        path = root.parent / "updated.json"
        path.write_text(json.dumps(dict(config["conditions"], id="updated", workload="updated")))
        extra = ["--conditions", path]
    call(campaign, "refresh-references", "--reason", "Update workload", *extra)
    records = json.loads((root / "state.json").read_bytes())["attempts"]
    refresh = records[-1]
    engine = AdaptiveS1Engine.load(screening._adaptive_path(root, refresh))
    assert engine.lineage_head_id == refresh["execution"]["references"][-1]["attempt_id"]
    assert engine.lineage_head_id.endswith("-parent")
    assert (
        _read_private(root, refresh["attempt_id"], "reference")["seconds"]
        < refresh["elapsed_seconds"]
    )
    diagnose(campaign)
    submit(campaign, version="two", a=80)
    row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    doc = _read_private(root, row["attempt_id"], "s1")
    assert doc["s1"]["status"] == "completed"
    if staged:
        assert doc["protocol_id"] == "formal" and doc["s1"]["aci_quantile"] == 0.08
    if mode == "prepared":
        assert doc["charge_seconds"] == 0
        assert doc["budget_seconds"] < 10


@pytest.mark.skipif(sys.platform != "linux", reason="Resident Box uses Unix sockets")
@requires_genz
def test_resident_box_learns_after_cleanup(tmp_path, monkeypatch):
    leases = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases))
    monkeypatch.setattr(box, "settings", _gpu_settings)
    root, candidate = box._formal_box_screening_campaign(tmp_path, "failed_result")
    try:
        completed, _ = box._run_round_cli(root, candidate, leases)
        row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
        assert completed.returncode == 0, completed.stderr
        assert row["execution"]["evaluation_path"] == "box"
        assert row["execution"]["cleanup_verified"] and row["selected"]
        fb = _read_private(root, row["attempt_id"], "feedback")
        assert fb["promoted"] and len(fb["updates"]) == 1
        assert fb["updates"][0]["actual_relative_change"] == pytest.approx(-0.2)
    finally:
        box.retire_resident_box(root)


@requires_genz
def test_recovery_after_publication_interruption(gpu_task, tmp_path, monkeypatch):
    plan, base, pending, _, _ = gpu_task
    original = screening.durable_write_json

    def interrupt(path, *args, **kwargs):
        if path.name == "history.json":
            raise InterruptedError
        original(path, *args, **kwargs)

    for record in (
        _settled(base),
        _settled(pending, selected=True, measurements=base["measurements"]),
    ):
        if record["kind"] == "round":
            screening.predict(tmp_path, plan, pending)
        with monkeypatch.context() as m:
            m.setattr(screening, "durable_write_json", interrupt)
            screening.record_settlement(tmp_path, plan, record)
        assert screening._path(tmp_path, record, "reference").exists()
        screening.record_settlement(tmp_path, plan, record)
    (group,) = json.loads((tmp_path / ".private/gpu_s1/history.json").read_bytes())["groups"]
    assert group["attempts"] == ["base", "r01"]
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.round_counter == 1 and engine.live_calibration.anchor_count == 4


@pytest.mark.parametrize("persistent", [False, True])
@requires_genz
def test_interrupted_feedback_published_once(gpu_task, tmp_path, monkeypatch, persistent):
    plan, base, pending, _, _ = gpu_task
    original = screening.durable_write_json
    failed = False

    def interrupt(path, *args, **kwargs):
        nonlocal failed
        if path.name == "feedback.json" and (persistent or not failed):
            failed = True
            raise InterruptedError
        original(path, *args, **kwargs)

    screening.predict(tmp_path, plan, pending)
    with monkeypatch.context() as m:
        m.setattr(screening, "durable_write_json", interrupt)
        screening.record_settlement(
            tmp_path, plan, _settled(pending, measurements=base["measurements"])
        )
    assert failed and screening._path(tmp_path, pending, "feedback").exists() != persistent
    later = dict(pending, attempt_id="r02")
    screening.predict(tmp_path, plan, later)
    screening.record_settlement(tmp_path, plan, _settled(later, measurements=base["measurements"]))
    (group,) = json.loads((tmp_path / ".private/gpu_s1/history.json").read_bytes())["groups"]
    assert group["attempts"] == ["r01", "r02"] and group["cold"] == [30, 30]
    assert _read_private(tmp_path, "r01", "feedback")["updates"][0]["attempt_id"] == "r01"
    assert AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending)).round_counter == 2


@pytest.mark.parametrize("explicit", [True, False])
@requires_genz
def test_promoted_parent_supersedes_frozen_source_and_l0_paths(gpu_task, tmp_path, explicit):
    from inferrsi.harness.evaluator import _l1_timing

    plan, _, pending, policy, _ = gpu_task
    pending["parent"]["kind"] = "candidate"
    candidate = tmp_path / pending["path"] / "candidate"
    if explicit:
        policy["graph"]["parent_source"] = (candidate / "model.py").read_text()
    else:
        del policy["graph"]
        # model.py was changed in the parent and reverted to baseline in the candidate.
        (tmp_path / ".private").mkdir()
        for aid, changed in (("base", "model.py"), ("r01", "scheduler.py")):
            handoff = dict(
                attempt_id=aid,
                baseline_id="original",
                snapshot_id=aid,
                route={"file_buckets": {changed: ["R3_model_graph"]}},
            )
            _l1_timing.evidence_path(tmp_path, aid, "l0").write_text(
                json.dumps({"handoff": handoff})
            )
            _l1_timing.evidence_path(tmp_path, aid, "admission").write_text(
                json.dumps({"snapshot_id": aid})
            )
    screening.predict(tmp_path, plan, pending)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["layer_edits"]["clone"] == -1


@requires_genz
def test_cold_fallback_replaces_hot_skip_and_preserves_route(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    policy["skip_hot_switch"] = True
    screening.predict(tmp_path, plan, pending, box=True, hot=True)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["reason"] == "hot_switch"
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    doc = _read_private(tmp_path, "r01", "s1")
    assert doc["startup"] == "cold"
    assert doc["s1"]["buckets"] == ["R3_model_graph"] and doc["s1"]["track"] == "graph"


@requires_genz
def test_scheduler_reprices_promoted_parent_and_charges_full_cost(gpu_task, tmp_path, monkeypatch):
    plan, base, pending, policy, _ = gpu_task
    del policy["graph"]
    policy["window"] = {
        "phase": "decode",
        "entry": "scheduler.py",
        "requests": [{"length": 512}, {"length": 512}],
        "parent_batches": [[0], [1]],
    }
    policy["steps"].append({"phase": "decode", "lengths": [512]})
    (tmp_path / pending["path"] / "candidate/scheduler.py").write_text(
        "def evaluate(a,b): return [[0,1]]"
    )
    batches = [[0, 1]]
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **kw: [batches])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    promoted = _settled(pending, selected=True, measurements=base["measurements"])
    screening.record_settlement(tmp_path, plan, promoted)
    # Both schedulers now split the requests under the updated cost table.
    batches = [[0], [1]]
    later = dict(
        pending,
        attempt_id="r02",
        parent=dict(
            pending,
            path="attempts/r01/candidate",
            kind="candidate",
            measurements=base["measurements"],
        ),
    )
    history = tmp_path / ".private/gpu_s1/history.json"
    data = json.loads(history.read_bytes())
    data["groups"][0]["preparation_seconds"] = 1.25
    history.write_text(json.dumps(data))
    screening.begin(tmp_path, plan, later, ["R2_scheduler"])
    row = _read_private(tmp_path, "r02", "s1")
    assert row["preparation_seconds"] == 1.25 and row["charge_seconds"] == 0.125
    assert row["s1"]["relative_change"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "verdict,quality,cleanup",
    [("FAIL", False, True), ("INCONCLUSIVE", True, True), ("PASS", True, False)],
)
def test_unverified_results_do_not_write_history(gpu_task, tmp_path, verdict, quality, cleanup):
    plan, base, pending, _, _ = gpu_task
    row = _settled(pending, measurements=base["measurements"], cleanup_verified=cleanup)
    row["assessment"].update(verdict=verdict, quality_passed=quality)
    screening.record_settlement(tmp_path, plan, row)
    assert not (tmp_path / ".private/gpu_s1").exists()


def test_gpu_s1_reads_verified_kineto_and_rejects_other_bindings(gpu_task, tmp_path):
    from inferrsi.harness.profiler import decode_profile
    from inferrsi.harness.records.profile_evidence import retain_profile
    from tests.harness.test_profile_evidence import _receipt

    _, base, _, _, _ = gpu_task
    raw = json.dumps(
        {
            "traceEvents": [
                {
                    "ph": "X",
                    "cat": "kernel",
                    "pid": 1,
                    "tid": 2,
                    "ts": 1,
                    "dur": 9,
                    "name": "cublas_gemm",
                    "args": {"device": 0, "stream": 2},
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "pid": 2,
                    "tid": 1,
                    "ts": 1,
                    "dur": 999,
                    "name": "rms_norm",
                },
            ]
        }
    ).encode()
    path = tmp_path / "capture"
    path.write_bytes(raw)
    receipt = _receipt(raw, decoder="kineto-summary-v1")
    retain_profile(tmp_path, path, receipt, decode=decode_profile)
    base["attempt_id"] = receipt.attempt_id
    binding = dict(service_id=receipt.service_id, revision=receipt.revision)
    profile = dict(
        profile_evidence={"capture_id": receipt.capture_id},
        binding=binding,
        conditions=base["conditions"],
    )
    execution = dict(profile=profile, binding=binding)
    assert screening._hotspots(tmp_path, execution, base)["gemm"] == 1.0
    assert screening._hotspots(tmp_path, execution, dict(base, attempt_id="other")) is None


@requires_genz
def test_real_s4_task_without_sku_and_explicit_model_path(tmp_path):
    from inferrsi.harness.executor.serving.gpu_s1 import get_model_spec
    from inferrsi.harness.executor.serving.hardware import configure_hardware

    config = _gpu_settings()
    config["conditions"]["effective_config"] = {}
    task = json.loads((Path(__file__).parents[2] / "trace/s4_vllm/task.json").read_bytes())
    configure_hardware(config, task)
    policy = screening.resolve_policy(config)
    deploy = gpu_worker.parse_deployment(policy["identity"])
    assert deploy.sku == "generic" and not deploy.cuda_graph
    assert deploy.gpu_memory_utilization == 0.73
    assert get_model_spec(deploy.model).hidden_size == 1536

    folder = tmp_path / "local-model"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                hidden_size=512,
                num_hidden_layers=4,
                intermediate_size=1024,
                num_attention_heads=8,
                num_key_value_heads=4,
            )
        )
    )
    config["conditions"].update(model="other", effective_config={"model_path": str(folder)})
    assert screening.resolve_policy(config)["hf_config_path"] == str(folder / "config.json")
    case = dict(
        model="other",
        sku="L20X",
        tp=1,
        reuse=1,
        history={"cold": [10.0]},
        steps=[{"phase": "decode", "lengths": [4]}],
    )
    assert prepare.prepare(config, case)["table"][0]["ms"] > 0
    config["conditions"]["runtime"] = "cuda"
    config["conditions"]["effective_config"] = {}
    config["conditions"]["model"] = "qwen3-8b"
    assert not screening.is_active(config)


@pytest.mark.parametrize("flag", ["--enable-expert-parallel", "-ep", "--no-enable-expert-parallel"])
def test_gpu_short_parallel_flags_and_expert_consistency(flag):
    config = _gpu_settings()
    config["conditions"]["effective_config"]["hardware_profile"] = dict(
        devices=12, serve_args=["-tp", "2", "-pp=2", "-dp", "3", flag]
    )
    identity = screening.resolve_policy(config)["identity"]
    dep = gpu_worker.parse_deployment(identity)
    ep = 1 if flag.startswith("--no-") else 6
    assert (dep.tp, dep.pp, dep.dp, dep.ep) == (2, 2, 3, ep)
    with pytest.raises(ValueError, match="expert parallelism"):
        gpu_worker.parse_deployment(dict(identity, ep=ep + 1))


def test_pd_uses_each_roles_devices_and_launch_settings():
    config = _gpu_settings()
    profile = dict(
        devices=3,
        model="qwen3-8b",
        prefill=dict(devices=2, parallelism={"tp": 2}, serve_args=["--tensor-parallel-size=2"]),
        decode=dict(devices=1, parallelism={"tp": 1}, serve_args=["--enforce-eager"]),
    )
    config["conditions"]["effective_config"]["hardware_profile"] = profile
    identity = screening.resolve_policy(config)["identity"]
    assert gpu_worker.parse_deployment(identity).tp == 2
    decode = gpu_worker.parse_deployment(identity, phase="decode")
    assert decode.tp == 1 and not decode.cuda_graph
    profile["devices"] = 4
    assert not screening.is_active(config)


def test_anchor_units_and_no_unrelated_minimize_fallback(gpu_task):
    plan, base, _, policy, _ = gpu_task
    opts = plan["evaluation_settings"]
    opts["objectives"][0]["unit"] = ""
    opts["objectives"][1]["unit"] = "requests"
    assert not screening._extract_anchors_from_record(base, policy, opts)
    opts["objectives"][0]["unit"] = "s"
    (anchor,) = screening._extract_anchors_from_record(base, policy, opts)
    assert anchor.observed_ms == 18000


@requires_genz
def test_retained_deployment_features_survive_rejected_round_and_refresh(gpu_task, tmp_path):
    plan, base, pending, policy, _ = gpu_task
    del policy["graph"]
    policy["deployment"] = {"entry": "deployment.json"}
    parent = tmp_path / pending["parent"]["path"]
    candidate = tmp_path / pending["path"] / "candidate"
    (candidate / "model.py").write_bytes((parent / "model.py").read_bytes())
    (parent / "deployment.json").write_text('{"cuda_graph":false}')
    (candidate / "deployment.json").write_text('{"cuda_graph":true}')
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    result = _settled(pending, measurements=base["measurements"])
    screening.record_settlement(tmp_path, plan, result)
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    modes = {
        row["id"]: row["components"]["cuda_graph_hit"]
        for row in engine.to_dict()["anchors"]
        if row["anchor"]["step"]["phase"] == "decode"
    }
    assert modes == {"base": False, "r01": True}
    refresh = dict(base, attempt_id="refresh", kind="refresh")
    settled = _settled(
        refresh, references=[dict(pending["parent"], attempt_id="new")], runs=[result["execution"]]
    )
    screening.record_settlement(tmp_path, plan, settled)
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.lineage_head_id == "new"
    assert not engine.to_dict()["anchors"][-1]["components"]["cuda_graph_hit"]


@pytest.mark.parametrize("concurrency", [1, 2, 3, 4, 8, 16])
def test_matrix_steps_preserve_token_counts_and_concurrency(concurrency):
    from inferrsi.harness.evaluator._s4_matrix import matrix
    from inferrsi.harness.executor.serving.gpu_s1.workload import matrix_latency

    config = _gpu_settings()
    config["sampling"] = {"s4": {"profile": "mixed", "concurrency": concurrency}}
    policy = screening.resolve_policy(config)
    steps = screening._policy_steps(policy)
    assert max(len(step.lengths) for step in steps) == concurrency
    groups = screening.matrix_steps(json.loads(json.dumps(policy))["_matrix"])
    for request in matrix("mixed"):
        assert sum(groups[request.kind].values()) == pytest.approx(request.output_tokens)
    assert matrix_latency(groups, dict.fromkeys(steps, 5.0)) == pytest.approx(5)
    config["gpu_screening"] = {"steps": [{"phase": "decode", "lengths": [12]}]}
    assert len(screening._policy_steps(screening.resolve_policy(config))) == 1


def test_scheduler_matrix_prices_waiting_and_decode_only_for_complete_work():
    from inferrsi.harness.evaluator._s4_matrix import matrix
    from inferrsi.harness.executor.serving.gpu_s1.workload import scheduler_latency

    config = {"profile": "short", "concurrency": 1}
    requests = matrix("short")
    window = {
        "requests": [
            {"prompt": r.ordinal, "length": r.input_tokens // (2 if r.kind == "P" else 1)}
            for r in requests
        ]
    }
    timeline = [(i + 1, 1.0, [i]) for i in range(len(requests))]
    decode = {r.kind: 10 for r in requests}
    assert scheduler_latency(config, window, timeline, decode) == pytest.approx(11)
    config["concurrency"] = 4
    assert scheduler_latency(config, window, timeline, decode) > 11
    assert scheduler_latency(config, window, timeline[:-1], decode) is None


@requires_genz
def test_deployment_and_kernel_artifacts_are_compared_as_data(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    del policy["graph"]
    before = tmp_path / pending["parent"]["path"]
    after = tmp_path / pending["path"] / "candidate"
    (after / "model.py").write_bytes((before / "model.py").read_bytes())
    policy["deployment"] = {"entry": "deployment.json"}
    (before / "deployment.json").write_text('{"cuda_graph":true}')
    (after / "deployment.json").write_text('{"cuda_graph":false}')
    screening.predict(tmp_path, plan, pending)
    report = _read_private(tmp_path, "r01", "s1")["s1"]
    assert report["track"] == "config" and report["relative_change"] > 0
    del policy["deployment"]
    policy["kernel"] = {"entry": "sample.ptxas"}
    (before / "sample.ptxas").write_text("Used 20 registers, 0 bytes spill stores")
    (after / "sample.ptxas").write_text("Used 28 registers, 16 bytes spill stores")
    screening.begin(tmp_path, plan, dict(pending, attempt_id="r02"), ["R1_kernel"])
    report = _read_private(tmp_path, "r02", "s1")["s1"]
    assert report["track"] == "kernel" and report["resource_delta"]["n_regs"] == 8
    assert report["reason"] == "increased_spills" and report["advice"] == "unknown"


@requires_genz
def test_large_graph_parser_timeout_preserves_attempt_budget(gpu_task, tmp_path, monkeypatch):
    plan, _, pending, _, _ = gpu_task
    source = tmp_path / pending["path"] / "candidate/model.py"
    source.write_text("def f(x): return x.clone()\n" * 10000)

    def timeout(cmd, *, timeout, **kwargs):
        assert 0 < timeout <= 1.0
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", timeout)
    screening.predict(tmp_path, plan, pending, deadline=time.time() + 1)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["reason"] == "deadline"


@requires_genz
def test_large_model_after_128_files_and_symlink_guard(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    del policy["graph"]
    before = tmp_path / pending["parent"]["path"]
    after = tmp_path / pending["path"] / "candidate"
    for root in (before, after):
        for i in range(130):
            (root / f"a{i}.py").write_text("n = 1")
        model = root / "model.py"
        model.write_text("#" + "x" * 65536 + "\n" + model.read_text())
    screening.predict(tmp_path, plan, pending)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["layer_edits"]["clone"] == -1
    try:
        (after / "alias.py").symlink_to(before / "model.py")
    except OSError:
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(ValueError):
        screening._read(after, "alias.py")
    with pytest.raises(ValueError):
        screening._read(after, "../model.py")
    policy["hf_config_path"] = str(after / "alias.py")
    assert screening.resolve_policy(plan["evaluation_settings"]) is None


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
@requires_genz
def test_multistage_box_reuses_service_and_learns_from_verified_s4(tmp_path, monkeypatch):
    from tests.harness import test_s4

    leases = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases))
    monkeypatch.setattr(test_s4, "settings", _gpu_settings)
    root, candidate = box._formal_box_screening_campaign(tmp_path, "s4")
    try:
        base = json.loads((root / "state.json").read_bytes())["attempts"][0]
        path = screening._adaptive_path(root, base)
        engine = AdaptiveS1Engine.load(path)
        assert engine.baseline_calibration.anchor_count == 14
        assert engine.baseline_calibration.status == "baseline_anchored"
        for number, delay in enumerate((500, 70), start=1):
            box._commit_engine(candidate, f"1 + value, {delay}", "scheduler")
            completed, _ = box._run_round_cli(root, candidate, leases)
            assert completed.returncode == 0, completed.stderr
            row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
            doc = _read_private(root, row["attempt_id"], "s1")
            assert doc["s1"]["buckets"] == ["R2_scheduler"]
            hot = number == 2
            assert row["execution"]["resident"]["reused"] is hot
            assert doc["startup"] == ("hot" if hot else "cold")
            fb = _read_private(root, row["attempt_id"], "feedback")
            assert fb["promoted"] is hot
            (update,) = fb["updates"]
            assert (update["actual_relative_change"] < 0) is hot
            engine = AdaptiveS1Engine.load(path)
            assert engine.round_counter == number
            assert engine.lineage_head_id == (row if hot else base)["attempt_id"]
    finally:
        box.retire_resident_box(root)


def test_missing_gpu_s1_extra_skips_cleanly_like_mindie(gpu_task, tmp_path, monkeypatch):
    import importlib.util

    plan, base, pending, _, case = gpu_task
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "GenZ" else real_find_spec(name, *a, **kw),
    )

    # Plan validation still works in pure Python without genz-llm installed.
    settings = json.loads(json.dumps(plan["evaluation_settings"]))
    _plan.validate_gpu_screening(settings)

    # prepare.py marks unavailable instead of failing when gpu-s1 extra is absent.
    prepared = prepare.prepare(settings, case)
    assert prepared["unavailable"] == "missing_gpu_s1_extra"
    assert prepared["table"] == []

    # Settlement skips cleanly without creating adaptive state.
    screening.record_settlement(tmp_path, plan, _settled(base))
    assert not (tmp_path / ".private/gpu_s1/adaptive").exists()

    # Round prediction records a clean skip and account.report records zero S1 consumers.
    screening.predict(tmp_path, plan, pending)
    doc = _read_private(tmp_path, "r01", "s1")
    assert doc["s1"] == {"status": "skipped", "reason": "missing_gpu_s1_extra"}
    assert all(row.get("consumers") == 0 for row in account.report(tmp_path)["attempts"])

    # Auto-resolved campaign without pre-preparation also skips cleanly with zero accounting rows.
    auto_root = tmp_path / "auto"
    auto_plan = json.loads(json.dumps(plan))
    auto_plan["evaluation_settings"].pop("gpu_screening", None)
    screening.predict(auto_root, auto_plan, pending)
    auto_doc = _read_private(auto_root, "r01", "s1")
    assert auto_doc["s1"] == {"status": "skipped", "reason": "missing_gpu_s1_extra"}
    assert account.report(auto_root)["attempts"] == []
