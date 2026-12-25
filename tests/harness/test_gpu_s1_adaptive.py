"""Closed-loop adaptive GPU S1 calibration tests (L1-L4 + multi-round RSI trajectory)."""

from __future__ import annotations

import math

import pytest

from inferrsi.harness.executor.serving.gpu_s1 import (
    AdaptiveS1Engine,
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    OpDeltaOverlay,
    S1Estimator,
    StepCostOracle,
    StepSpec,
    fit_calibration,
    get_hardware_spec,
)


def test_generic_rtx4060_skus_and_auto_eager_floor():
    from inferrsi.harness.executor.serving.gpu_s1 import ModelSpec

    hw_laptop = get_hardware_spec("RTX 4060 Laptop GPU")
    hw_desktop = get_hardware_spec("NVIDIA GeForce RTX 4060")
    assert hw_laptop.sku == "RTX_4060_Laptop" and hw_laptop.sm_arch == 89 and hw_laptop.num_sms == 24
    assert hw_desktop.sku == "RTX_4060" and hw_desktop.sm_arch == 89

    # Small model fitting comfortably in 8 GB VRAM (mirroring the RTX 4060 Laptop calibration regime)
    tiny_model = ModelSpec(
        name="tiny-llama-63m",
        num_hidden_layers=8,
        hidden_size=768,
        intermediate_size=2048,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=64,
        vocab_size=32000,
    )
    dep = DeploymentSpec(model="tiny-llama-63m", sku="RTX_4060_Laptop", tp=1, cuda_graph=True)
    oracle = StepCostOracle(dep, model=tiny_model)

    # Simulate realistic GPU baseline: host dispatch plateau of 4.2ms for short prefills <= 512,
    # scaled device slope (beta_compute=0.55, beta_memory=0.90) for larger prefills & graph decodes.
    plateau_ms = 4.2
    true_bc, true_bm = 0.55, 0.90
    steps = [
        StepSpec("prefill", (64,)),
        StepSpec("prefill", (128,)),
        StepSpec("prefill", (256,)),
        StepSpec("prefill", (512,)),
        StepSpec("prefill", (1024,)),
        StepSpec("prefill", (2048,)),
        StepSpec("prefill", (4096,)),
        StepSpec("decode", (256,)),
        StepSpec("decode", (512, 512)),
        StepSpec("decode", (512, 512, 512, 512)),
    ]
    anchors: list[AnchorSample] = []
    for s in steps:
        comp = oracle.predict_step_components(s)
        device_ms = true_bc * comp["compute_ms"] + true_bm * comp["memory_ms"]
        if not comp["cuda_graph_hit"]:
            obs = max(plateau_ms, device_ms + comp["overhead_ms"])
        else:
            obs = device_ms + comp["overhead_ms"]
        anchors.append(AnchorSample(step=s, observed_ms=obs))

    linear = fit_calibration(oracle, anchors, auto_eager_floor=False)
    auto = fit_calibration(oracle, anchors, auto_eager_floor=True)
    assert linear.eager_baseline_floor_ms == 0.0
    assert auto.eager_baseline_floor_ms == pytest.approx(plateau_ms, rel=0.05)
    assert auto.loo_mape is not None and linear.loo_mape is not None
    assert auto.loo_mape < linear.loo_mape * 0.6


def test_layer1_rls_learns_true_per_edit_microsecond_costs():
    engine = AdaptiveS1Engine(noise=0.03)
    num_layers = 16
    parent_ms = 20.0
    # True hidden costs on this GPU differ markedly from the generic prior (clone=20, split_norm=24, launch=8).
    true_us = {"clone": 44.0, "split_norm": 52.0, "launch": 2.0}
    prior_us = {"clone": 20.0, "split_norm": 24.0, "launch": 8.0}

    early_errs: list[float] = []
    late_errs: list[float] = []

    schedule = [
        {"clone": 1},
        {"split_norm": -1},
        {"launch": -8},
        {"clone": -1, "launch": -4},
        {"split_norm": 1},
        {"clone": 2},
        {"split_norm": -1, "clone": -1},
        {"launch": 10},
        {"clone": -1},
        {"split_norm": -2},
        {"launch": -12},
        {"clone": 1, "split_norm": 1},
    ]

    for idx, edits in enumerate(schedule, start=1):
        prior_delta_ms = sum(c * num_layers * prior_us[k] / 1000.0 for k, c in edits.items())
        true_delta_ms = sum(c * num_layers * true_us[k] / 1000.0 for k, c in edits.items())
        phys_rel = prior_delta_ms / parent_ms
        actual_rel = true_delta_ms / parent_ms

        pred = engine.predict(
            phys_delta=phys_rel,
            track="graph",
            parent_ms=parent_ms,
            exec_mode="prefill",
            layer_edits=edits,
            num_layers=num_layers,
            attempt_id=f"r{idx}",
        )
        err = abs(pred.rls_relative_change - actual_rel)
        if idx <= 4:
            early_errs.append(err)
        elif idx >= 9:
            late_errs.append(err)

        engine.observe(
            attempt_id=f"r{idx}",
            parent_id="base",
            track="graph",
            phys_delta=phys_rel,
            actual_delta=actual_rel,
            parent_ms=parent_ms,
            exec_mode="prefill",
            layer_edits=edits,
            num_layers=num_layers,
        )

    learned = engine.rls.learned_costs_us()["prefill"]
    assert abs(learned["clone"] - true_us["clone"]) < 8.0
    assert abs(learned["split_norm"] - true_us["split_norm"]) < 8.0
    assert abs(learned["launch"] - true_us["launch"]) < 3.0
    assert sum(late_errs) / len(late_errs) < (sum(early_errs) / len(early_errs)) * 0.35


def test_layer2_per_track_gp_isolation_and_ood_uncertainty():
    engine = AdaptiveS1Engine(noise=0.03)

    # Feed 10 config rounds with positive +6% bias, and 10 graph rounds with -5% bias.
    for i in range(10):
        x = (i - 4.5) * 0.2
        engine.observe(
            attempt_id=f"cfg_{i}",
            parent_id="base",
            track="config",
            phys_delta=0.05 * x,
            actual_delta=0.05 * x + 0.06,
            features={"feat_a": x, "delta_tp": 1.0},
        )
        engine.observe(
            attempt_id=f"grp_{i}",
            parent_id="base",
            track="graph",
            phys_delta=0.05 * x,
            actual_delta=0.05 * x - 0.05,
            features={"feat_a": x, "delta_ops": -2.0},
        )

    cfg_pred = engine.predict(
        phys_delta=0.0,
        track="config",
        features={"feat_a": 0.0, "delta_tp": 1.0},
        attempt_id="q_cfg",
    )
    grp_pred = engine.predict(
        phys_delta=0.0,
        track="graph",
        features={"feat_a": 0.0, "delta_ops": -2.0},
        attempt_id="q_grp",
    )
    ood_pred = engine.predict(
        phys_delta=0.0,
        track="graph",
        features={"feat_a": 50.0, "delta_ops": -200.0},
        attempt_id="q_ood",
    )

    # Config and graph residuals stay separated with opposite signs
    assert cfg_pred.gp_relative_change > 0.03
    assert grp_pred.gp_relative_change < -0.02
    # Out-of-distribution point has strictly higher epistemic uncertainty than in-distribution point
    assert ood_pred.uncertainty > grp_pred.uncertainty


def test_layer3_multifidelity_s3_bridge_and_effect_memory():
    engine = AdaptiveS1Engine(noise=0.03)
    # Pair several S3 -> S4 measurements where S4 is 0.75 * S3 (Amdahl damping from serving overhead)
    for i, s3_val in enumerate((-0.20, -0.10, 0.05, 0.16, -0.14), start=1):
        s4_val = 0.75 * s3_val
        aid = f"pair_{i}"
        engine.observe(
            attempt_id=aid,
            parent_id="base",
            track="graph",
            phys_delta=s3_val,
            actual_delta=s3_val,
            fidelity="s3",
            regime="memory_bandwidth",
            edit_signature="split_norm:-",
        )
        engine.observe(
            attempt_id=aid,
            parent_id="base",
            track="graph",
            phys_delta=s3_val,
            actual_delta=s4_val,
            fidelity="s4",
            regime="memory_bandwidth",
            edit_signature="split_norm:-",
        )

    assert engine.fidelity_bridge.slope < 0.95
    assert abs(engine.fidelity_bridge.map_s3_to_s4(-0.20) - (-0.15)) < 0.04

    hint = engine.effect_memory.lookup(
        track="graph", regime="memory_bandwidth", edit_signature="split_norm:-"
    )
    assert hint is not None
    assert hint["count"] == 10
    assert hint["best_observed_rel"] <= -0.15


def test_layer4_lcb_aci_tier_a_precedence_and_audit_sampling():
    engine = AdaptiveS1Engine(noise=0.03, audit_rate=0.20, lcb_z=1.0)
    # Early uncertainty is large (~0.12) + ACI (~0.024): borderline +5% must stay unknown (no false prune)
    borderline = engine.predict(
        phys_delta=0.05,
        track="config",
        attempt_id="border_1",
    )
    assert borderline.advice == "unknown"

    # Tier A hard cliff ALWAYS stays regression regardless of uncertainty
    cliff = engine.predict(
        phys_delta=0.04,
        track="graph",
        attempt_id="cliff_1",
        has_tier_a_cliff=True,
    )
    assert cliff.advice == "regression"
    assert cliff.audit_sampled is False

    # Large surprise false-prune error (predicted +0.20 when actual was -0.05) widens ACI immediately
    q_before = engine.aci_quantile
    engine.observe(
        attempt_id="surprise_1",
        parent_id="base",
        track="config",
        phys_delta=0.20,
        actual_delta=-0.05,
    )
    assert engine.aci_quantile > q_before

    # Consecutive accurate rounds smoothly tighten ACI quantile
    q_after_spike = engine.aci_quantile
    for i in range(15):
        engine.observe(
            attempt_id=f"ok_{i}",
            parent_id="base",
            track="config",
            phys_delta=-0.05,
            actual_delta=-0.05,
        )
    assert engine.aci_quantile < q_after_spike

    # Deterministic shadow audit sampling triggers on a fraction of borderline regressions
    engine.aci_quantile = 0.005
    engine.live_calibration = CalibrationProfile(fit_mape=0.01, loo_mape=0.01, status="baseline_anchored")
    audited = [
        engine.predict(phys_delta=0.06, track="config", attempt_id=f"cand_{i}").audit_sampled
        for i in range(50)
    ]
    assert any(audited) and not all(audited)


def test_closed_loop_36_round_rsi_trajectory_improves_across_regime_shift(tmp_path):
    """End-to-end 36-round RSI simulation with baseline anchoring and Round-18 parent promotion.

    Proves that S1 starts from the generic base model, calibrates on baseline measurements,
    learns unmodeled stack/edit costs online, survives a Round-18 bottleneck shift when a
    winner is promoted to the new parent, and achieves strictly lower late-half error and
    high ranking correlation with zero false prunes.
    """
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X", tp=1, precision="bf16", cuda_graph=True)
    steps = [StepSpec("prefill", (512,)), StepSpec("decode", (512, 512, 512, 512))]
    estimator = S1Estimator()
    base_oracle = StepCostOracle(dep)

    # Step 0: Anchor generic base model from baseline measurements (real GPU runs ~1.25x compute, 0.85x mem)
    baseline_anchors = []
    for s in (
        StepSpec("prefill", (512,)),
        StepSpec("prefill", (1024,)),
        StepSpec("decode", (512, 512)),
        StepSpec("decode", (512, 512, 512, 512)),
    ):
        c = base_oracle.predict_step_components(s)
        obs = 0.4 + 1.25 * c["compute_ms"] + 0.85 * c["memory_ms"] + c["overhead_ms"]
        baseline_anchors.append(AnchorSample(step=s, observed_ms=obs))

    engine = AdaptiveS1Engine(noise=0.03)
    cal = engine.calibrate_baseline(
        base_oracle,
        baseline_anchors,
        baseline_attempt_id="baseline",
        kineto_hotspots={"attention": 0.45, "gemm": 0.35, "norm": 0.10, "other": 0.10},
    )
    assert cal.status == "baseline_anchored"
    assert cal.fit_mape is not None and cal.fit_mape < 0.05

    parent_id = "baseline"
    # True hidden edit cost regime 0 (Rounds 1..18) vs regime 1 after promotion (Rounds 19..36)
    regime_costs = {
        0: {"clone": 55.0, "split_norm": 60.0, "launch": 14.0},
        1: {"clone": 32.0, "split_norm": 38.0, "launch": 10.0},
    }
    patterns = [
        ({"split_norm": -1}, -0.02),
        ({"clone": 1}, 0.02),
        ({"launch": -6}, -0.015),
        ({"clone": -1, "launch": -4}, -0.025),
        ({"split_norm": 1}, 0.025),
        ({"launch": 8}, 0.02),
        ({"split_norm": -2}, -0.035),
        ({"clone": 2}, 0.04),
        ({"launch": -10}, -0.025),
    ]

    false_prunes = 0
    for r in range(1, 37):
        edits, extra_bias = patterns[(r - 1) % len(patterns)]
        overlay = OpDeltaOverlay(
            source="graph_diff",
            layer_edits=edits,
            delta_kernel_launches_per_layer=edits.get("launch", 0),
            delta_bytes_per_layer=float(edits.get("clone", 0) * 8_000_000),
            features={f"edit_{k}": float(v) for k, v in edits.items()},
        )
        report = estimator.evaluate_round(
            parent_deployment=dep,
            steps=steps,
            overlay=overlay,
            adaptive_engine=engine,
            attempt_id=f"round_{r:02d}",
            noise=0.03,
        )
        assert report.status == "completed" and report.relative_change is not None
        assert report.parent_ms is not None

        # True ground truth from current bottleneck regime
        regime_idx = 0 if r <= 18 else 1
        costs = regime_costs[regime_idx]
        layers = base_oracle.model.num_hidden_layers
        true_delta_ms = sum(cnt * layers * costs[k] / 1000.0 for k, cnt in edits.items())
        actual_rel = true_delta_ms / report.parent_ms + extra_bias

        if actual_rel < -0.03 and report.advice == "regression":
            false_prunes += 1

        promoted = r == 18
        new_anchors = None
        new_kineto = None
        if promoted:
            # New promoted parent is 15% faster on memory and shifts hotspot shares toward GEMM
            new_anchors = [
                AnchorSample(step=a.step, observed_ms=a.observed_ms * 0.88)
                for a in baseline_anchors
            ]
            new_kineto = {"attention": 0.30, "gemm": 0.52, "norm": 0.08, "other": 0.10}

        ap = report.details["adaptive"]
        engine.observe(
            attempt_id=f"round_{r:02d}",
            parent_id=parent_id,
            track=report.track,
            phys_delta=ap["phys_relative_change"],
            actual_delta=actual_rel,
            features=report.details["features"],
            parent_ms=report.parent_ms,
            exec_mode=report.details["exec_mode"],
            layer_edits=edits,
            num_layers=layers,
            regime=report.details["regime"],
            edit_signature=report.details["edit_signature"],
            promoted=promoted,
            measured_anchors=new_anchors,
            kineto_hotspots=new_kineto,
            base_oracle=base_oracle,
        )
        if promoted:
            parent_id = f"round_{r:02d}"

    summary = engine.progress_summary()
    assert summary["observed_rounds"] == 36
    assert summary["regime_epoch"] == 1
    assert summary["active_expert"] in ("physics_rls", "physics_gp")
    assert false_prunes == 0
    assert summary["late_half"]["mae"] < summary["early_half"]["mae"]
    assert summary["late_half"]["mae"] < summary["late_half"]["prior_mae"]
    assert summary["late_half"]["spearman_rho"] is not None and summary["late_half"]["spearman_rho"] >= 0.85

    # Verify JSON persistence round-trip reproduces identical predictions
    state_file = tmp_path / "adaptive_state.json"
    engine.save(state_file)
    reloaded = AdaptiveS1Engine.load(state_file)
    p1 = engine.predict(
        phys_delta=-0.04,
        track="graph",
        features={"edit_split_norm": -1.0},
        parent_ms=25.0,
        exec_mode="mixed",
        layer_edits={"split_norm": -1},
        num_layers=36,
        attempt_id="verify",
    )
    p2 = reloaded.predict(
        phys_delta=-0.04,
        track="graph",
        features={"edit_split_norm": -1.0},
        parent_ms=25.0,
        exec_mode="mixed",
        layer_edits={"split_norm": -1},
        num_layers=36,
        attempt_id="verify",
    )
    assert math.isclose(p1.relative_change, p2.relative_change, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(p1.uncertainty, p2.uncertainty, rel_tol=1e-12, abs_tol=1e-12)
    assert p1.active_expert == p2.active_expert
