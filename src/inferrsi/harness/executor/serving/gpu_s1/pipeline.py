"""Unified S1 performance estimation pipeline integrating tracks C1-C4 and AdaptiveS1Engine.

Pure Python standard library only.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .adaptive import AdaptiveS1Engine
from .anchor_calibrator import extract_kineto_hotspots, fit_calibration
from .compiler_audit import CompilerAuditReport, audit_kernel_artifacts
from .contracts import (
    Advice,
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    HardwareSpec,
    ModelSpec,
    MutationTrack,
    OpDeltaOverlay,
    S1Report,
    StepCostRow,
    StepSpec,
    Tier,
    classify_advice,
    is_positive_finite,
    normalize_dtype,
)
from .graph_diff import GraphDiffReport, diff_graph_files, diff_graph_sources
from .residual_calibrator import OnlineResidualCalibrator
from .scheduler_replay import (
    SimRequest,
    VirtualClockSimulator,
    compare_scheduler_policies,
    compare_scheduler_windows,
    run_sandboxed_decisions,
    window_ms,
)
from .specs import get_hardware_spec, get_model_spec
from .step_oracle import StepCostOracle, compare_deployments

_DEFAULT_EVAL_STEPS: tuple[StepSpec, ...] = (
    StepSpec(phase="prefill", lengths=(512,)),
    StepSpec(phase="decode", lengths=(512, 512, 512, 512)),
)


def _dtype_bytes(precision: str) -> int:
    norm = normalize_dtype(precision, "bf16")
    if norm == "fp32":
        return 4
    if norm in ("fp8", "int8"):
        return 1
    return 2


def _default_window_steps(window: dict[str, Any]) -> list[StepSpec]:
    phase = window["phase"]
    prefix = int(window.get("prefix", 0))
    reqs = window.get("requests", [])
    seen: set[tuple[int, ...]] = set()
    steps: list[StepSpec] = []

    def _add(lengths: Sequence[int]) -> None:
        key = tuple(int(x) for x in lengths)
        if key and key not in seen:
            seen.add(key)
            steps.append(StepSpec(phase=phase, lengths=key, prefix=prefix))

    for batch in window.get("parent_batches", []):
        _add([reqs[i]["length"] for i in batch])
    for req in reqs:
        _add([req["length"]])
    if reqs:
        _add([req["length"] for req in reqs])
    return steps


class _OverlayOracleAdapter:
    def __init__(self, oracle: StepCostOracle, overlay: OpDeltaOverlay | None) -> None:
        self._oracle = oracle
        self._overlay = overlay

    def predict_step(self, step: StepSpec) -> StepCostRow:
        return self._oracle.predict_step(step, overlay=self._overlay)

    def kv_capacity_blocks(self) -> int:
        return self._oracle.kv_capacity_blocks()


def _attach_hotspot_share(
    overlay: OpDeltaOverlay | None,
    calibration: CalibrationProfile | None,
) -> OpDeltaOverlay | None:
    if overlay is None or calibration is None or not calibration.hotspot_shares:
        return overlay
    if overlay.hotspot_family and overlay.hotspot_share is None:
        share = calibration.hotspot_shares.get(overlay.hotspot_family)
        if share is not None:
            return OpDeltaOverlay(
                source=overlay.source,
                delta_bytes_per_layer=overlay.delta_bytes_per_layer,
                delta_flops_per_layer=overlay.delta_flops_per_layer,
                delta_kernel_launches_per_layer=overlay.delta_kernel_launches_per_layer,
                delta_host_syncs_per_step=overlay.delta_host_syncs_per_step,
                delta_graph_breaks_per_step=overlay.delta_graph_breaks_per_step,
                op_runtime_multipliers=dict(overlay.op_runtime_multipliers),
                hotspot_family=overlay.hotspot_family,
                hotspot_share=float(share),
                cliff_reasons=overlay.cliff_reasons,
                features=dict(overlay.features),
                reference_tokens=overlay.reference_tokens,
                delta_bytes_per_token=overlay.delta_bytes_per_token,
                delta_flops_per_token=overlay.delta_flops_per_token,
                layer_edits=dict(overlay.layer_edits),
            )
    return overlay


def _infer_exec_mode(steps: Sequence[StepSpec], deployment: DeploymentSpec) -> str:
    phases = {s.phase for s in steps}
    if phases == {"prefill"}:
        return "prefill"
    if phases == {"decode"}:
        if deployment.cuda_graph:
            max_bs = max((len(s.lengths) for s in steps), default=1)
            if deployment.cudagraph_capture_sizes and max_bs <= max(deployment.cudagraph_capture_sizes):
                return "graph_decode"
        return "eager_decode"
    return "mixed"


def _build_edit_signature(
    track: str,
    overlay: OpDeltaOverlay | None,
    parent_dep: DeploymentSpec,
    cand_dep: DeploymentSpec,
) -> str:
    parts: list[str] = []
    if parent_dep != cand_dep:
        for field_name in ("tp", "pp", "dp", "ep", "precision", "quantization", "kv_cache_dtype", "cuda_graph"):
            p_val = getattr(parent_dep, field_name)
            c_val = getattr(cand_dep, field_name)
            if p_val != c_val:
                parts.append(f"{field_name}:{p_val}->{c_val}")
    if overlay is not None:
        edits = overlay.measured_edits()
        if edits:
            for k in sorted(edits):
                sign = "+" if edits[k] > 0 else "-"
                parts.append(f"{k}:{sign}")
        elif overlay.hotspot_family:
            parts.append(f"op:{overlay.hotspot_family}")
        elif overlay.delta_kernel_launches_per_layer:
            sign = "+" if overlay.delta_kernel_launches_per_layer > 0 else "-"
            parts.append(f"launches:{sign}")
    return ",".join(parts) if parts else track


class S1Estimator:
    """Unified CPU-only S1 estimator across C1-C4 with optional closed-loop AdaptiveS1Engine."""

    def __init__(
        self,
        *,
        custom_hw_path: Path | str | None = None,
        hf_config_path: Path | str | None = None,
    ) -> None:
        self.custom_hw_path = Path(custom_hw_path) if custom_hw_path is not None else None
        self.hf_config_path = Path(hf_config_path) if hf_config_path is not None else None

    def _resolve_paths(
        self,
        custom_hw_path: Path | str | None,
        hf_config_path: Path | str | None,
    ) -> tuple[Path | None, Path | None]:
        hw = Path(custom_hw_path) if custom_hw_path is not None else self.custom_hw_path
        hf = Path(hf_config_path) if hf_config_path is not None else self.hf_config_path
        return hw, hf

    def estimate_steps(
        self,
        deployment: DeploymentSpec,
        steps: Sequence[StepSpec],
        *,
        calibration: CalibrationProfile | None = None,
        overlay: OpDeltaOverlay | None = None,
        hardware: HardwareSpec | None = None,
        model: ModelSpec | None = None,
        custom_hw_path: Path | str | None = None,
        hf_config_path: Path | str | None = None,
    ) -> list[StepCostRow]:
        hw_path, hf_path = self._resolve_paths(custom_hw_path, hf_config_path)
        resolved_overlay = _attach_hotspot_share(overlay, calibration)
        oracle = StepCostOracle(
            deployment,
            hardware=hardware,
            model=model,
            calibration=calibration,
            custom_hw_path=hw_path,
            hf_config_path=hf_path,
        )
        return oracle.predict_table(steps, overlay=resolved_overlay)

    def calibrate(
        self,
        deployment: DeploymentSpec,
        anchors: Sequence[AnchorSample],
        *,
        kineto_summary: dict[str, Any] | None = None,
        ridge: float = 1e-4,
        auto_eager_floor: bool = True,
        custom_hw_path: Path | str | None = None,
        hf_config_path: Path | str | None = None,
    ) -> CalibrationProfile:
        hw_path, hf_path = self._resolve_paths(custom_hw_path, hf_config_path)
        oracle = StepCostOracle(deployment, custom_hw_path=hw_path, hf_config_path=hf_path)
        hotspot_shares = extract_kineto_hotspots(kineto_summary) if kineto_summary else None
        return fit_calibration(
            oracle,
            anchors,
            ridge=ridge,
            hotspot_shares=hotspot_shares,
            auto_eager_floor=auto_eager_floor,
        )

    def evaluate_round(
        self,
        *,
        parent_deployment: DeploymentSpec,
        candidate_deployment: DeploymentSpec | None = None,
        steps: Sequence[StepSpec] | None = None,
        step_weights: Sequence[float] | None = None,
        window: dict[str, Any] | None = None,
        candidate_scheduler_path: Path | str | None = None,
        parent_scheduler_path: Path | str | None = None,
        parent_batches: Sequence[Sequence[int]] | None = None,
        parent_window_ms: float | None = None,
        sim_requests: Sequence[SimRequest] | None = None,
        parent_policy: str | Callable[..., Any] | None = None,
        candidate_policy: str | Callable[..., Any] | None = None,
        sim_kwargs: dict[str, Any] | None = None,
        scheduler_timeout_s: float = 5.0,
        use_bwrap: bool = True,
        parent_graph_path: Path | str | None = None,
        candidate_graph_path: Path | str | None = None,
        parent_graph_source: str | None = None,
        candidate_graph_source: str | None = None,
        graph_kwargs: dict[str, Any] | None = None,
        kernel_audit_kwargs: dict[str, Any] | None = None,
        calibration: CalibrationProfile | None = None,
        overlay: OpDeltaOverlay | None = None,
        residual_calibrator: OnlineResidualCalibrator | None = None,
        adaptive_engine: AdaptiveS1Engine | None = None,
        attempt_id: str = "",
        noise: float = 0.03,
        custom_hw_path: Path | str | None = None,
        hf_config_path: Path | str | None = None,
    ) -> S1Report:
        cpu_started = time.process_time()
        hw_path, hf_path = self._resolve_paths(custom_hw_path, hf_config_path)

        # Prefer the adaptive engine's live re-anchored calibration when present
        active_cal = calibration
        if active_cal is None and adaptive_engine is not None:
            active_cal = adaptive_engine.live_calibration

        cand_deployment = candidate_deployment if candidate_deployment is not None else parent_deployment
        parent_hw = get_hardware_spec(parent_deployment.sku, custom_path=hw_path)
        cand_hw = get_hardware_spec(cand_deployment.sku, custom_path=hw_path)
        parent_model = get_model_spec(parent_deployment.model, hf_config_path=hf_path)

        has_config = candidate_deployment is not None and candidate_deployment != parent_deployment
        has_window_sched = window is not None and candidate_scheduler_path is not None
        has_sim_sched = sim_requests is not None and (
            parent_policy is not None or candidate_policy is not None
        )
        has_sched = has_window_sched or has_sim_sched
        has_graph = (
            parent_graph_path is not None and candidate_graph_path is not None
        ) or (
            parent_graph_source is not None and candidate_graph_source is not None
        )
        has_kernel = kernel_audit_kwargs is not None
        overlay_is_graph = overlay is not None and overlay.source == "graph_diff"
        overlay_is_kernel = overlay is not None and overlay.source in ("compiler_audit", "kernel_launch")
        eff_graph = has_graph or overlay_is_graph
        eff_kernel = has_kernel or overlay_is_kernel

        active_count = int(has_config) + int(has_sched) + int(eff_graph) + int(eff_kernel)
        if active_count > 1:
            track: MutationTrack = "hybrid"
        elif eff_kernel:
            track = "kernel"
        elif eff_graph:
            track = "graph"
        elif has_sched:
            track = "scheduler"
        else:
            track = "config"

        details: dict[str, Any] = {
            "active_tracks": {
                "config": has_config,
                "scheduler": has_sched,
                "graph": eff_graph,
                "kernel": eff_kernel,
            },
            "parent_deployment": parent_deployment.to_dict(),
            "candidate_deployment": cand_deployment.to_dict(),
        }

        merged_overlay: OpDeltaOverlay | None = overlay
        graph_report: GraphDiffReport | None = None
        kernel_report: CompilerAuditReport | None = None

        if has_graph:
            g_kw: dict[str, Any] = {
                "hidden_size": parent_model.hidden_size,
                "dtype_bytes": _dtype_bytes(cand_deployment.precision),
                "hardware": cand_hw,
            }
            if graph_kwargs:
                g_kw.update(graph_kwargs)
            if parent_graph_path is not None and candidate_graph_path is not None:
                graph_report = diff_graph_files(Path(parent_graph_path), Path(candidate_graph_path), **g_kw)
            else:
                assert parent_graph_source is not None and candidate_graph_source is not None
                graph_report = diff_graph_sources(parent_graph_source, candidate_graph_source, **g_kw)
            details["graph_diff"] = graph_report.to_dict()
            merged_overlay = (
                graph_report.overlay
                if merged_overlay is None
                else merged_overlay.merge(graph_report.overlay)
            )

        if has_kernel:
            k_kw = dict(kernel_audit_kwargs or {})
            k_kw.setdefault("hardware", cand_hw)
            if (
                active_cal is not None
                and active_cal.hotspot_shares
                and k_kw.get("hotspot_family")
                and k_kw.get("hotspot_share") is None
            ):
                share = active_cal.hotspot_shares.get(str(k_kw["hotspot_family"]))
                if share is not None:
                    k_kw["hotspot_share"] = share
            kernel_report = audit_kernel_artifacts(**k_kw)
            details["compiler_audit"] = kernel_report.to_dict()
            merged_overlay = (
                kernel_report.overlay
                if merged_overlay is None
                else merged_overlay.merge(kernel_report.overlay)
            )

        merged_overlay = _attach_hotspot_share(merged_overlay, active_cal)
        if merged_overlay is not None:
            details["merged_overlay"] = merged_overlay.to_dict()

        parent_ms: float | None = None
        candidate_ms: float | None = None
        phys_rel: float | None = None
        status = "completed"
        base_advice: Advice = "unknown"
        base_reason = "ok"
        eval_steps: list[StepSpec] = list(steps) if steps else list(_DEFAULT_EVAL_STEPS)
        dominant_regime = "unknown"

        if has_window_sched:
            assert window is not None and candidate_scheduler_path is not None
            eval_steps = list(steps) if steps else _default_window_steps(window)
            parent_oracle = StepCostOracle(
                parent_deployment, hardware=parent_hw, model=parent_model,
                calibration=active_cal, custom_hw_path=hw_path, hf_config_path=hf_path,
            )
            if not has_config and merged_overlay is None:
                pred_rows = parent_oracle.predict_table(eval_steps)
                if pred_rows:
                    dominant_regime = pred_rows[0].bottleneck
                table_rows = [r.to_inferrsi_row() for r in pred_rows]
                sched_report = compare_scheduler_windows(
                    window, table_rows, Path(candidate_scheduler_path),
                    parent_source=Path(parent_scheduler_path) if parent_scheduler_path else None,
                    parent_batches=parent_batches, parent_ms=parent_window_ms,
                    noise=noise, timeout_s=scheduler_timeout_s, use_bwrap=use_bwrap,
                )
                status = sched_report.status
                parent_ms = sched_report.parent_ms
                candidate_ms = sched_report.candidate_ms
                phys_rel = sched_report.relative_change
                base_advice = sched_report.advice
                base_reason = sched_report.reason
                details["scheduler_replay"] = sched_report.details
            else:
                cand_oracle = StepCostOracle(
                    cand_deployment, hardware=cand_hw, calibration=active_cal,
                    custom_hw_path=hw_path, hf_config_path=hf_path,
                )
                p_rows = parent_oracle.predict_table(eval_steps)
                if p_rows:
                    dominant_regime = p_rows[0].bottleneck
                parent_table = [r.to_inferrsi_row() for r in p_rows]
                cand_table = [
                    r.to_inferrsi_row() for r in cand_oracle.predict_table(eval_steps, overlay=merged_overlay)
                ]
                cand_run = run_sandboxed_decisions(
                    Path(candidate_scheduler_path), list(window["requests"]), cand_table,
                    timeout_s=scheduler_timeout_s, use_bwrap=use_bwrap,
                )
                details["scheduler_replay"] = {"candidate_run": cand_run}
                if cand_run.get("status") != "completed":
                    status = "inconclusive"
                    base_advice = "unknown"
                    base_reason = str(cand_run.get("reason", "scheduler_sandbox_failed"))
                else:
                    cand_win_ms = window_ms(window, cand_table, cand_run["batches"])
                    p_ms = parent_window_ms
                    if p_ms is None:
                        if parent_scheduler_path is not None:
                            p_run = run_sandboxed_decisions(
                                Path(parent_scheduler_path), list(window["requests"]), parent_table,
                                timeout_s=scheduler_timeout_s, use_bwrap=use_bwrap,
                            )
                            details["scheduler_replay"]["parent_run"] = p_run
                            if p_run.get("status") == "completed":
                                p_ms = window_ms(window, parent_table, p_run["batches"])
                        else:
                            p_batches = parent_batches or window.get("parent_batches")
                            if p_batches is not None:
                                p_ms = window_ms(window, parent_table, p_batches)
                    if cand_win_ms is None or not is_positive_finite(p_ms):
                        status = "inconclusive"
                        base_advice = "unknown"
                        base_reason = "uncovered_window"
                    else:
                        parent_ms = float(p_ms)
                        candidate_ms = float(cand_win_ms)
                        phys_rel = candidate_ms / parent_ms - 1.0
                        base_advice = classify_advice(phys_rel, noise)
                        base_reason = "ok"
        elif has_sim_sched:
            assert sim_requests is not None
            parent_oracle = StepCostOracle(
                parent_deployment, hardware=parent_hw, model=parent_model,
                calibration=active_cal, custom_hw_path=hw_path, hf_config_path=hf_path,
            )
            p_pol = parent_policy if parent_policy is not None else "fcfs"
            c_pol = candidate_policy if candidate_policy is not None else p_pol
            if not has_config and merged_overlay is None:
                sim_report = compare_scheduler_policies(
                    parent_oracle, sim_requests, p_pol, c_pol, noise=noise, sim_kwargs=sim_kwargs,
                )
                status = sim_report.status
                parent_ms = sim_report.parent_ms
                candidate_ms = sim_report.candidate_ms
                phys_rel = sim_report.relative_change
                base_advice = sim_report.advice
                base_reason = sim_report.reason
                details["scheduler_sim"] = sim_report.details
            else:
                cand_oracle = StepCostOracle(
                    cand_deployment, hardware=cand_hw, calibration=active_cal,
                    custom_hw_path=hw_path, hf_config_path=hf_path,
                )
                kw = dict(sim_kwargs or {})
                p_sim = VirtualClockSimulator(parent_oracle, **kw)
                c_sim = VirtualClockSimulator(_OverlayOracleAdapter(cand_oracle, merged_overlay), **kw)
                p_metrics = p_sim.run(sim_requests, policy=p_pol)
                c_metrics = c_sim.run(sim_requests, policy=c_pol)
                parent_ms = p_metrics.window_ms
                candidate_ms = c_metrics.window_ms
                if is_positive_finite(parent_ms) and is_positive_finite(candidate_ms):
                    phys_rel = candidate_ms / parent_ms - 1.0
                    base_advice = classify_advice(phys_rel, noise)
                    base_reason = "ok"
                else:
                    status = "inconclusive"
                    base_advice = "unknown"
                    base_reason = "invalid_simulation_window"
                details["scheduler_sim"] = {
                    "parent_metrics": p_metrics.to_dict(),
                    "candidate_metrics": c_metrics.to_dict(),
                }
        else:
            cmp_report = compare_deployments(
                parent_deployment, cand_deployment, eval_steps, weights=step_weights,
                calibration=active_cal, overlay=merged_overlay, noise=noise,
                custom_hw_path=hw_path, hf_config_path=hf_path,
            )
            status = cmp_report.status
            parent_ms = cmp_report.parent_ms
            candidate_ms = cmp_report.candidate_ms
            phys_rel = cmp_report.relative_change
            base_advice = cmp_report.advice
            base_reason = cmp_report.reason
            details["step_comparison"] = cmp_report.details
            p_tab = cmp_report.details.get("parent_table") or []
            if p_tab:
                dominant_regime = str(p_tab[0].get("bottleneck", "unknown"))

        cliff_reasons: list[str] = []
        if merged_overlay is not None:
            cliff_reasons.extend(merged_overlay.cliff_reasons)
        if kernel_report is not None:
            for reason in kernel_report.cliff_reasons:
                if reason not in cliff_reasons:
                    cliff_reasons.append(reason)

        has_tier_a_regression = bool(
            (graph_report is not None and graph_report.tier == "tier_a_cliff" and graph_report.advice == "regression")
            or (
                kernel_report is not None
                and (
                    (kernel_report.tier == "tier_a_cliff" and kernel_report.advice == "regression")
                    or kernel_report.candidate.compile_error is not None
                    or kernel_report.candidate.occupancy.active_blocks_per_sm == 0
                )
            )
            or bool(cliff_reasons)
        )
        has_tier_a_improvement = bool(
            not has_tier_a_regression
            and (
                (graph_report is not None and graph_report.tier == "tier_a_cliff" and graph_report.advice == "improvement")
                or (
                    kernel_report is not None
                    and kernel_report.tier == "tier_a_cliff"
                    and kernel_report.advice == "improvement"
                )
            )
        )

        pure_tier_c = False
        if not has_config and not has_sched and not has_tier_a_regression and not has_tier_a_improvement:
            if has_kernel and not has_graph and kernel_report is not None:
                if kernel_report.tier == "tier_c_microarch" and kernel_report.advice == "unknown":
                    pure_tier_c = True
            elif has_graph and not has_kernel and graph_report is not None:
                if graph_report.tier == "tier_c_microarch" and graph_report.advice == "unknown":
                    pure_tier_c = True
            elif has_graph and has_kernel and graph_report is not None and kernel_report is not None:
                if (
                    graph_report.tier == "tier_c_microarch"
                    and graph_report.advice == "unknown"
                    and kernel_report.tier == "tier_c_microarch"
                    and kernel_report.advice == "unknown"
                ):
                    pure_tier_c = True

        # Assemble unified numeric feature vector for adaptive / residual calibration
        exec_mode = _infer_exec_mode(eval_steps, cand_deployment)
        active_tokens = sum(
            (sum(s.prefill_tokens) if s.prefill_tokens else (sum(s.lengths) if s.phase == "prefill" else len(s.lengths)))
            for s in eval_steps
        ) / max(1, len(eval_steps))
        res_features: dict[str, float] = {}
        if phys_rel is not None:
            res_features = {
                "phys_relative_change": float(phys_rel),
                "delta_tp": float(cand_deployment.tp - parent_deployment.tp),
                "delta_pp": float(cand_deployment.pp - parent_deployment.pp),
                "delta_dp": float(cand_deployment.dp - parent_deployment.dp),
                "delta_ep": float(cand_deployment.ep - parent_deployment.ep),
                "delta_cuda_graph": float(int(cand_deployment.cuda_graph) - int(parent_deployment.cuda_graph)),
                "exec_is_prefill": 1.0 if exec_mode == "prefill" else 0.0,
                "exec_is_eager_decode": 1.0 if exec_mode == "eager_decode" else 0.0,
                "exec_is_graph_decode": 1.0 if exec_mode == "graph_decode" else 0.0,
                "log_active_tokens": math.log2(max(1.0, float(active_tokens))),
            }
            if is_positive_finite(parent_ms):
                res_features["log_parent_ms"] = math.log2(max(1e-3, float(parent_ms)))
            if merged_overlay is not None:
                res_features.update(merged_overlay.features)
                res_features.setdefault("delta_bytes_per_layer", float(merged_overlay.delta_bytes_per_layer))
                res_features.setdefault("delta_flops_per_layer", float(merged_overlay.delta_flops_per_layer))
                res_features.setdefault(
                    "delta_kernel_launches_per_layer", float(merged_overlay.delta_kernel_launches_per_layer)
                )
                res_features.setdefault("delta_host_syncs_per_step", float(merged_overlay.delta_host_syncs_per_step))
                res_features.setdefault(
                    "delta_graph_breaks_per_step", float(merged_overlay.delta_graph_breaks_per_step)
                )
                for ek, ec in merged_overlay.layer_edits.items():
                    res_features[f"edit_{ek}"] = float(ec)
        details["features"] = res_features
        edit_sig = _build_edit_signature(track, merged_overlay, parent_deployment, cand_deployment)
        details["exec_mode"] = exec_mode
        details["regime"] = dominant_regime
        details["edit_signature"] = edit_sig

        final_rel = phys_rel
        uncertainty: float | None = None
        adaptive_advice: Advice | None = None

        if adaptive_engine is not None and phys_rel is not None and status == "completed":
            ap = adaptive_engine.predict(
                phys_delta=phys_rel,
                track=track,
                features=res_features,
                parent_ms=parent_ms,
                exec_mode=exec_mode,
                layer_edits=dict(merged_overlay.layer_edits) if merged_overlay is not None else None,
                overlay=merged_overlay,
                num_layers=parent_model.num_hidden_layers,
                regime=dominant_regime,
                edit_signature=edit_sig,
                attempt_id=attempt_id,
                has_tier_a_cliff=has_tier_a_regression,
                pure_tier_c=pure_tier_c,
            )
            final_rel = ap.relative_change
            uncertainty = ap.uncertainty
            adaptive_advice = ap.advice
            details["adaptive"] = ap.to_dict()
        elif residual_calibrator is not None and phys_rel is not None and status == "completed":
            cal_pred, sigma, cal_mode = residual_calibrator.predict(phys_rel, res_features)
            uncertainty = sigma
            res_info: dict[str, Any] = {
                "mode": cal_mode,
                "phys_relative_change": phys_rel,
                "calibrated_relative_change": cal_pred,
                "uncertainty": sigma,
            }
            if has_tier_a_regression:
                if cal_mode == "calibrated" and classify_advice(cal_pred, noise) != "regression":
                    res_info["overridden_by_tier_a_cliff"] = True
                    final_rel = max(phys_rel, cal_pred)
                elif cal_mode == "calibrated":
                    final_rel = cal_pred
            elif pure_tier_c:
                res_info["preserved_tier_c_unknown"] = True
                final_rel = phys_rel
            elif cal_mode == "calibrated":
                final_rel = cal_pred
            details["residual_calibration"] = res_info

        if status != "completed":
            tier: Tier = "unclassified"
            advice: Advice = "unknown"
            reason = base_reason
        elif has_tier_a_regression:
            tier = "tier_a_cliff"
            advice = "regression"
            if cliff_reasons:
                reason = "tier_a_cliff: " + "; ".join(cliff_reasons)
            elif kernel_report is not None and kernel_report.tier == "tier_a_cliff":
                reason = kernel_report.reason
            elif graph_report is not None and graph_report.tier == "tier_a_cliff":
                reason = graph_report.reason
            else:
                reason = "tier_a_cliff_regression"
        elif pure_tier_c and (adaptive_advice is None or adaptive_advice == "unknown"):
            tier = "tier_c_microarch"
            advice = "unknown"
            if kernel_report is not None and kernel_report.tier == "tier_c_microarch":
                reason = kernel_report.reason
            elif graph_report is not None and graph_report.tier == "tier_c_microarch":
                reason = graph_report.reason
            else:
                reason = "tier_c_microarch_unpredictable_on_cpu"
        else:
            if adaptive_advice is not None:
                advice = adaptive_advice
            else:
                advice = classify_advice(final_rel, noise) if final_rel is not None else base_advice
            if has_tier_a_improvement:
                tier = "tier_a_cliff"
                if kernel_report is not None and kernel_report.tier == "tier_a_cliff":
                    reason = kernel_report.reason
                elif graph_report is not None and graph_report.tier == "tier_a_cliff":
                    reason = graph_report.reason
                else:
                    reason = base_reason
            elif (
                has_config
                or has_sched
                or (graph_report is not None and graph_report.tier == "tier_b_coarse")
                or (kernel_report is not None and kernel_report.tier == "tier_b_coarse")
            ):
                tier = "tier_b_coarse"
                if base_reason == "ok" and graph_report is not None and not has_config and not has_sched:
                    reason = graph_report.reason
                elif base_reason == "ok" and kernel_report is not None and not has_config and not has_sched:
                    reason = kernel_report.reason
                else:
                    reason = base_reason
            elif (
                (graph_report is not None and graph_report.tier == "tier_c_microarch")
                or (kernel_report is not None and kernel_report.tier == "tier_c_microarch")
            ):
                tier = "tier_c_microarch"
                reason = base_reason
            else:
                tier = "unclassified"
                reason = base_reason

        if parent_ms is not None and final_rel is not None and final_rel != phys_rel and status == "completed":
            candidate_ms = parent_ms * (1.0 + final_rel)

        cpu_seconds = max(0.0, time.process_time() - cpu_started)
        cal_status = active_cal.status if active_cal is not None else "uncalibrated_roofline"
        return S1Report(
            status=status,  # type: ignore[arg-type]
            advice=advice,
            tier=tier,
            track=track,
            reason=reason,
            parent_ms=parent_ms,
            candidate_ms=candidate_ms,
            relative_change=final_rel,
            uncertainty=uncertainty,
            noise=float(noise),
            cpu_seconds=cpu_seconds,
            calibration_status=cal_status,
            details=details,
        )
