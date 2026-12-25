"""Roofline + per-operator physics StepCostOracle with OpDeltaOverlay & CalibrationProfile.

Pure Python standard library only. Zero vLLM/PyTorch/NumPy/InferRSI dependencies.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    CalibrationProfile,
    DeploymentSpec,
    HardwareSpec,
    ModelSpec,
    OpDeltaOverlay,
    S1Report,
    StepCostRow,
    StepSpec,
    classify_advice,
    edit_scale,
    normalize_dtype,
)
from .specs import get_hardware_spec, get_model_spec

OP_FAMILIES: tuple[str, ...] = (
    "gemm",
    "attention",
    "norm",
    "rope",
    "moe",
    "kv_cache",
    "comm",
    "other",
)

# Soft roofline overlap imperfection factor within a single kernel:
# t_op = max(t_compute, t_memory) + _ROOFLINE_OVERLAP * min(t_compute, t_memory)
_ROOFLINE_OVERLAP = 0.15

_DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "nvfp4": 0.5625,  # 4-bit value + E4M3 block-16 scale
    "int4": 0.53125,  # 4-bit value + group-128 FP16 scale
}


def _dtype_bytes(dtype: str) -> float:
    norm = normalize_dtype(dtype, "bf16")
    return _DTYPE_BYTES.get(norm, 2.0)


def _resolve_quant_physics(
    hardware: HardwareSpec,
    precision: str,
    quantization: str,
) -> tuple[float, float, float, float]:
    """Return (weight_bytes, act_bytes, gemm_tflops, attn_tflops) for a deployment."""
    prec = normalize_dtype(precision, "bf16")
    q = (quantization or "none").strip().casefold()

    base_fp16_tflops = hardware.bf16_tflops if prec == "bf16" else hardware.fp16_tflops
    if prec == "fp32":
        base_compute = hardware.fp32_tflops
    elif prec == "fp8":
        base_compute = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.bf16_tflops
    elif prec == "nvfp4":
        base_compute = (
            hardware.nvfp4_tflops
            if hardware.nvfp4_tflops > 0.0
            else (hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.bf16_tflops)
        )
    else:
        base_compute = base_fp16_tflops

    attn_tflops = hardware.fp32_tflops if prec == "fp32" else base_fp16_tflops
    res_bytes = _dtype_bytes(prec)

    if q in ("", "none", "bf16", "fp16", "fp32"):
        if q in ("bf16", "fp16", "fp32"):
            q_bytes = _dtype_bytes(q)
            q_tflops = (
                hardware.fp32_tflops
                if q == "fp32"
                else (hardware.bf16_tflops if q == "bf16" else hardware.fp16_tflops)
            )
            return q_bytes, res_bytes, q_tflops, attn_tflops
        return res_bytes, res_bytes, base_compute, attn_tflops

    if q in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic", "fp8_static", "fp8_block"):
        tflops = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else (base_fp16_tflops * 0.92)
        return 1.0, 1.0, tflops, attn_tflops

    if q in ("w8a8", "w8a8_dynamic", "w8a8_static", "w8a8c8", "int8", "smoothquant"):
        tflops = hardware.int8_tops if hardware.int8_tops > 0.0 else (base_fp16_tflops * 0.92)
        return 1.0, 1.0, tflops, attn_tflops

    if q in ("w4a8", "w4a8_dynamic", "w4a8c8"):
        # W4A8 includes group-128 scales and a dequantization discount.
        base_8b = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.int8_tops
        tflops = (base_8b * 0.90) if base_8b > 0.0 else (base_fp16_tflops * 0.88)
        return 0.53125, 1.0, tflops, attn_tflops

    if q in ("w4a16", "awq", "gptq", "int4", "marlin"):
        # W4A16 includes group-128 scales and dequantization overhead.
        return 0.53125, res_bytes, base_fp16_tflops * 0.88, attn_tflops

    if q in ("nvfp4", "fp4"):
        if hardware.nvfp4_tflops > 0.0:
            tflops = hardware.nvfp4_tflops
        elif hardware.fp8_tflops > 0.0:
            tflops = hardware.fp8_tflops * 0.90
        else:
            tflops = base_fp16_tflops * 0.88
        return 0.5625, 0.5625, tflops, attn_tflops

    # Unknown quantization string: conservative fallback to precision
    return res_bytes, res_bytes, base_compute, attn_tflops


def _roofline_split(c_ms: float, m_ms: float) -> tuple[float, float]:
    """Split a kernel's soft-roofline latency into (compute_share, memory_share).

    The sum equals max(c_ms, m_ms) + _ROOFLINE_OVERLAP * min(c_ms, m_ms).
    """
    if c_ms >= m_ms:
        return c_ms, _ROOFLINE_OVERLAP * m_ms
    return _ROOFLINE_OVERLAP * c_ms, m_ms


class StepCostOracle:
    """Physics-based analytical GPU step cost oracle supporting calibration & code overlays."""

    def __init__(
        self,
        deployment: DeploymentSpec,
        *,
        hardware: HardwareSpec | None = None,
        model: ModelSpec | None = None,
        calibration: CalibrationProfile | None = None,
        custom_hw_path: Path | None = None,
        hf_config_path: Path | None = None,
    ) -> None:
        if deployment.tp < 1 or deployment.pp < 1 or deployment.dp < 1 or deployment.ep < 1:
            raise ValueError(
                f"Parallelism degrees must be >= 1: tp={deployment.tp}, pp={deployment.pp}, "
                f"dp={deployment.dp}, ep={deployment.ep}"
            )
        if deployment.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {deployment.block_size}")
        if not (0.0 < deployment.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {deployment.gpu_memory_utilization}"
            )

        self.decode_oracle = None
        self.deployment = deployment
        self.hardware = (
            hardware
            if hardware is not None
            else get_hardware_spec(deployment.sku, custom_path=custom_hw_path)
        )
        self.model = (
            model
            if model is not None
            else get_model_spec(deployment.model, hf_config_path=hf_config_path)
        )
        self.calibration = calibration if calibration is not None else CalibrationProfile()

        (
            self._weight_bytes,
            self._act_bytes,
            self._gemm_tflops,
            self._attn_tflops,
        ) = _resolve_quant_physics(self.hardware, deployment.precision, deployment.quantization)
        self.activation_bytes = _dtype_bytes(deployment.precision)
        self._kv_dtype = deployment.effective_kv_dtype()
        self._kv_bytes = _dtype_bytes(self._kv_dtype)
        # FlashAttention-3 FP8 support on Hopper/Blackwell when KV cache is FP8
        if (
            self._kv_dtype == "fp8"
            and self.hardware.sm_arch >= 90
            and self.hardware.fp8_tflops > 0.0
        ):
            self._attn_tflops = self.hardware.fp8_tflops * 0.78

    def _layers_per_gpu(self) -> float:
        return self.model.num_hidden_layers / float(self.deployment.pp)

    def _moe_layer_counts_per_gpu(self) -> tuple[float, float]:
        """Return (dense_layers_per_gpu, moe_layers_per_gpu)."""
        l_gpu = self._layers_per_gpu()
        if self.model.num_experts <= 1:
            return l_gpu, 0.0
        freq = max(1, self.model.moe_layer_freq)
        moe_layers = l_gpu / float(freq)
        dense_layers = max(0.0, l_gpu - moe_layers)
        return dense_layers, moe_layers

    def _attn_proj_params_per_layer_gpu(self) -> float:
        m = self.model
        tp = float(self.deployment.tp)
        h = float(m.hidden_size)
        if m.is_mla:
            r_kv = float(m.kv_lora_rank or 512)
            d_rope = float(m.qk_rope_head_dim or 64)
            d_nope = float(m.qk_nope_head_dim or m.head_dim)
            d_v = float(m.v_head_dim or m.head_dim)
            n_q = float(m.num_attention_heads)
            r_q = min(h, max(r_kv * 3.0, 1536.0))
            q_params = h * r_q + r_q * n_q * (d_nope + d_rope)
            kv_down_params = h * (r_kv + d_rope)
            kv_up_params = r_kv * n_q * (d_nope + d_v)
            o_params = (n_q * d_v) * h
            return (q_params + kv_down_params + kv_up_params + o_params) / tp

        q_dim = float(m.num_attention_heads * m.head_dim)
        kv_dim = float(m.num_key_value_heads * m.head_dim)
        total = 2.0 * h * (q_dim + kv_dim)
        return total / tp

    def _kv_bytes_per_token_per_layer_gpu(self) -> float:
        m = self.model
        if m.is_mla:
            latent_dim = float((m.kv_lora_rank or 512) + (m.qk_rope_head_dim or 64))
            return latent_dim * self._kv_bytes
        # KV heads are sharded across TP, with at least 1 KV head per rank when tp > n_kv
        n_kv_gpu = max(1.0, float(m.num_key_value_heads) / float(self.deployment.tp))
        return 2.0 * n_kv_gpu * float(m.head_dim) * self._kv_bytes

    def _expert_tp(self) -> float:
        # EP partitions the existing device group. Only the remaining ranks shard each expert.
        dep = self.deployment
        return float(dep.tp) if dep.ep == 1 else max(1.0, dep.tp * dep.dp / dep.ep)

    def _weight_memory_gb(self) -> float:
        m = self.model
        tp = float(self.deployment.tp)
        pp = float(self.deployment.pp)
        ep = float(self.deployment.ep)
        h = float(m.hidden_size)
        i_dense = float(m.intermediate_size)
        mlp_mult = 3.0 if m.is_gated_mlp else 2.0

        dense_layers_gpu, moe_layers_gpu = self._moe_layer_counts_per_gpu()
        attn_params_gpu = self._attn_proj_params_per_layer_gpu()

        dense_mlp_params_gpu = (mlp_mult * h * i_dense) / tp
        i_moe = float(m.moe_intermediate_size or m.intermediate_size)
        routed_params_gpu = (float(m.num_experts) * mlp_mult * h * i_moe) / (self._expert_tp() * ep)
        shared_params_gpu = (float(m.num_shared_experts) * mlp_mult * h * i_moe) / tp
        router_params = h * float(m.num_experts)

        layer_quant_params = (
            (dense_layers_gpu + moe_layers_gpu) * attn_params_gpu
            + dense_layers_gpu * dense_mlp_params_gpu
            + moe_layers_gpu * (routed_params_gpu + shared_params_gpu)
        )
        # Embeddings, LM head, router, and norms typically stay in residual precision (BF16/FP16)
        unquant_params = (
            (2.0 * float(m.vocab_size) * h) / (tp * pp)
            + (dense_layers_gpu + moe_layers_gpu) * (2.0 * h)
            + moe_layers_gpu * router_params
        )
        total_bytes = (
            layer_quant_params * self._weight_bytes + unquant_params * self.activation_bytes
        )
        return total_bytes / float(1024**3)

    def kv_capacity_blocks(self) -> int:
        """Compute physical KV cache blocks fitting on one GPU."""
        budget_gb = self.hardware.vram_gb * self.deployment.gpu_memory_utilization
        weight_gb = self._weight_memory_gb()
        # Reserve for CUDA context, cuBLAS/FlashAttention workspace, and transient activations
        activation_reserve_gb = min(
            budget_gb * 0.15,
            max(0.5, 0.04 * self.hardware.vram_gb + 0.05 * weight_gb),
        )
        avail_gb = budget_gb - weight_gb - activation_reserve_gb
        if avail_gb <= 0.0:
            return 0
        bytes_per_block = (
            float(self.deployment.block_size)
            * self._layers_per_gpu()
            * self._kv_bytes_per_token_per_layer_gpu()
        )
        if bytes_per_block <= 0.0:
            return 0
        return int((avail_gb * float(1024**3)) // bytes_per_block)

    def _effective_launch_us(self, cuda_graph_hit: bool) -> float:
        hw = self.hardware
        if self.calibration.launch_overhead_us is not None:
            eager_us = max(0.0, float(self.calibration.launch_overhead_us))
            if cuda_graph_hit:
                ratio = hw.launch_overhead_cudagraph_us / max(0.1, hw.launch_overhead_eager_us)
                return eager_us * ratio
            return eager_us
        return hw.launch_overhead_cudagraph_us if cuda_graph_hit else hw.launch_overhead_eager_us

    def _parse_step_tokens(self, step: StepSpec) -> dict[str, float]:
        """Decompose prefill/decode/mix step into active tokens, attention pairs, and KV traffic."""
        step.validate()
        if step.phase == "prefill" and not step.prefill_tokens:
            active_tokens = 0
            attn_pairs_prefill = 0.0
            kv_read_tokens = 0
            kv_write_tokens = 0
            total_context = 0
            for length in step.lengths:
                new_tok = max(1, length - step.prefix)
                cached_prefix = max(0, length - new_tok)
                active_tokens += new_tok
                attn_pairs_prefill += float(new_tok) * (float(cached_prefix) + 0.5 * float(new_tok))
                kv_read_tokens += cached_prefix + new_tok
                kv_write_tokens += new_tok
                total_context += max(length, cached_prefix + new_tok)
            return {
                "active_tokens": float(active_tokens),
                "num_seqs": float(len(step.lengths)),
                "attn_pairs_prefill": attn_pairs_prefill,
                "attn_pairs_decode": 0.0,
                "kv_read_tokens": float(kv_read_tokens),
                "kv_write_tokens": float(kv_write_tokens),
                "total_context": float(total_context),
            }

        if step.phase == "decode":
            bs = len(step.lengths)
            ctx_sum = sum(step.lengths)
            return {
                "active_tokens": float(bs),
                "num_seqs": float(bs),
                "attn_pairs_prefill": 0.0,
                "attn_pairs_decode": float(ctx_sum),
                "kv_read_tokens": float(ctx_sum),
                "kv_write_tokens": float(bs),
                "total_context": float(ctx_sum),
            }

        # Mixed batches and chunked prefill carry per-request prefix lengths.
        active_tokens = 0
        attn_pairs_prefill = 0.0
        attn_pairs_decode = 0.0
        kv_read_tokens = 0
        kv_write_tokens = 0
        total_context = 0
        num_seqs = 0

        if step.prefill_tokens or step.decode_contexts:
            for idx, q_len in enumerate(step.prefill_tokens):
                pref = (
                    step.prefill_prefixes[idx] if idx < len(step.prefill_prefixes) else step.prefix
                )
                active_tokens += q_len
                attn_pairs_prefill += float(q_len) * (float(pref) + 0.5 * float(q_len))
                kv_read_tokens += pref + q_len
                kv_write_tokens += q_len
                total_context += pref + q_len
                num_seqs += 1
            for ctx in step.decode_contexts:
                active_tokens += 1
                attn_pairs_decode += float(ctx)
                kv_read_tokens += ctx
                kv_write_tokens += 1
                total_context += ctx
                num_seqs += 1
        else:
            # Fallback when mix step supplies only `lengths` (+ optional `prefix`)
            for length in step.lengths:
                new_tok = max(1, length - step.prefix)
                cached_prefix = max(0, length - new_tok)
                active_tokens += new_tok
                attn_pairs_prefill += float(new_tok) * (float(cached_prefix) + 0.5 * float(new_tok))
                kv_read_tokens += cached_prefix + new_tok
                kv_write_tokens += new_tok
                total_context += max(length, cached_prefix + new_tok)
                num_seqs += 1

        return {
            "active_tokens": float(active_tokens),
            "num_seqs": float(max(1, num_seqs)),
            "attn_pairs_prefill": attn_pairs_prefill,
            "attn_pairs_decode": attn_pairs_decode,
            "kv_read_tokens": float(kv_read_tokens),
            "kv_write_tokens": float(kv_write_tokens),
            "total_context": float(total_context),
        }

    def _compute_raw_components(self, step: StepSpec) -> dict[str, Any]:
        """Compute full uncalibrated physics breakdown including per-op compute/memory shares."""
        tok_info = self._parse_step_tokens(step)
        t_active = tok_info["active_tokens"]
        num_seqs = tok_info["num_seqs"]
        attn_pairs_prefill = tok_info["attn_pairs_prefill"]
        attn_pairs_decode = tok_info["attn_pairs_decode"]
        kv_read_tokens = tok_info["kv_read_tokens"]
        kv_write_tokens = tok_info["kv_write_tokens"]
        total_context = tok_info["total_context"]

        hw = self.hardware
        m = self.model
        dep = self.deployment
        tp = float(dep.tp)
        pp = float(dep.pp)
        ep = float(dep.ep)

        h = float(m.hidden_size)
        i_dense = float(m.intermediate_size)
        n_q = float(m.num_attention_heads)
        n_kv = float(m.num_key_value_heads)
        d = float(m.head_dim)
        n_q_gpu = max(1.0, n_q / tp)
        n_kv_gpu = max(1.0, n_kv / tp)
        mlp_mult = 3.0 if m.is_gated_mlp else 2.0

        # A single step traverses all pipeline stages, while memory residency is per rank.
        layers = float(m.num_hidden_layers)
        dense_layers, moe_layers = self._moe_layer_counts_per_gpu()
        dense_layers *= pp
        moe_layers *= pp

        # Effective hardware rates (per millisecond)
        eff_gemm_flops_ms = max(1e-6, self._gemm_tflops * hw.default_compute_eff * 1e9)
        eff_attn_flops_ms = max(1e-6, self._attn_tflops * hw.default_compute_eff * 1e9)
        eff_fp32_flops_ms = max(1e-6, hw.fp32_tflops * hw.default_compute_eff * 1e9)
        eff_hbm_bytes_ms = max(1e-6, hw.hbm_bw_gb_s * hw.default_memory_eff * 1e6)
        # Bidirectional interconnect -> unidirectional send/recv link bandwidth per GPU
        eff_comm_unidir_bytes_ms = max(
            1e-6, (hw.interconnect_bw_gb_s * 0.5) * hw.default_comm_eff * 1e6
        )

        # 1. GEMM family: attention projections + dense MLP + LM head
        attn_proj_params = self._attn_proj_params_per_layer_gpu()
        dense_mlp_params = (mlp_mult * h * i_dense) / tp
        lm_head_params = (h * float(m.vocab_size)) / tp

        gemm_flops = (
            layers * (2.0 * t_active * attn_proj_params)
            + dense_layers * (2.0 * t_active * dense_mlp_params)
            + 2.0 * num_seqs * lm_head_params
        )
        attn_proj_act_bytes = t_active * (h + (n_q_gpu + 2.0 * n_kv_gpu) * d + h) * self._act_bytes
        dense_mlp_act_bytes = t_active * (h + 2.0 * (i_dense / tp) + h) * self._act_bytes
        gemm_bytes = (
            layers * (attn_proj_params * self._weight_bytes + attn_proj_act_bytes)
            + dense_layers * (dense_mlp_params * self._weight_bytes + dense_mlp_act_bytes)
            + lm_head_params * self.activation_bytes
            + num_seqs * (h + float(m.vocab_size) / tp) * self.activation_bytes
        )

        # 2. MoE family (only when num_experts > 1)
        moe_flops = 0.0
        moe_bytes = 0.0
        if moe_layers > 0.0:
            e_tot = float(m.num_experts)
            k_top = float(min(m.num_experts, m.num_experts_per_tok))
            i_moe = float(m.moe_intermediate_size or m.intermediate_size)
            expert_tp = self._expert_tp()
            routed_tokens = t_active * (dep.dp if ep > 1 else 1)
            expert_params_single = (mlp_mult * h * i_moe) / expert_tp

            # Expected distinct activated experts in a batch of t_active tokens (coupon collector)
            p_not_chosen = max(0.0, 1.0 - (k_top / e_tot))
            e_active_total = e_tot * (1.0 - (p_not_chosen**routed_tokens))
            e_active_gpu = min(e_tot / ep, e_active_total / ep)

            shared_params_gpu = (float(m.num_shared_experts) * mlp_mult * h * i_moe) / tp
            router_flops_layer = 2.0 * t_active * h * e_tot
            routed_flops_layer = 2.0 * (routed_tokens / ep) * k_top * expert_params_single
            shared_flops_layer = 2.0 * t_active * shared_params_gpu

            moe_flops = moe_layers * (router_flops_layer + routed_flops_layer + shared_flops_layer)
            moe_weight_bytes_layer = (
                e_active_gpu * expert_params_single * self._weight_bytes
                + shared_params_gpu * self._weight_bytes
                + h * e_tot * self.activation_bytes
            )
            moe_act_bytes_layer = (routed_tokens / ep) * k_top * (
                h + 2.0 * (i_moe / expert_tp) + h
            ) * self._act_bytes + (
                t_active
                * float(m.num_shared_experts)
                * (h + 2.0 * (i_moe / tp) + h)
                * self._act_bytes
                if m.num_shared_experts > 0
                else 0.0
            )
            moe_bytes = moe_layers * (moe_weight_bytes_layer + moe_act_bytes_layer)

        # 3. Attention family (FlashAttention / PagedAttention / MLA)
        kv_bytes_per_tok_layer = self._kv_bytes_per_token_per_layer_gpu()
        if m.is_mla:
            r_kv = float(m.kv_lora_rank or 512)
            d_rope = float(m.qk_rope_head_dim or 64)
            d_nope = float(m.qk_nope_head_dim or d)
            d_v = float(m.v_head_dim or d)
            attn_flops = layers * (
                2.0 * attn_pairs_prefill * n_q_gpu * (d_nope + d_rope + d_v)
                + 2.0 * attn_pairs_decode * n_q_gpu * (2.0 * r_kv + d_rope)
            )
            attn_qo_bytes = layers * (
                t_active * n_q_gpu * (d_nope + d_rope + d_v) * self.activation_bytes
            )
        else:
            attn_flops = layers * (4.0 * (attn_pairs_prefill + attn_pairs_decode) * n_q_gpu * d)
            attn_qo_bytes = layers * (2.0 * t_active * n_q_gpu * d * self.activation_bytes)

        attn_kv_read_bytes = layers * kv_read_tokens * kv_bytes_per_tok_layer
        attn_bytes = attn_qo_bytes + attn_kv_read_bytes

        # 4. KV cache management (reshape_and_cache writes + block-table indexing)
        kv_cache_flops = layers * (
            kv_write_tokens * kv_bytes_per_tok_layer / max(0.5, self._kv_bytes)
        )
        kv_cache_bytes = layers * (2.0 * kv_write_tokens * kv_bytes_per_tok_layer)

        # 5. Norm family (2 RMSNorms per layer + final norm)
        norm_flops = (2.0 * layers + 1.0) * (5.0 * t_active * h)
        norm_bytes = (2.0 * layers + 1.0) * (3.0 * t_active * h * self.activation_bytes)

        # 6. RoPE family
        if m.is_mla:
            rope_elems = t_active * (n_q_gpu + 1.0) * float(m.qk_rope_head_dim or 64)
        else:
            rope_elems = t_active * (n_q_gpu + n_kv_gpu) * d
        rope_flops = layers * (6.0 * rope_elems)
        rope_bytes = layers * (2.0 * rope_elems * self.activation_bytes)

        # 7. Other family (SiLU/GeLU activation, residual adds, embedding lookup)
        act_width = (i_dense / tp) if dense_layers > 0.0 else 0.0
        other_flops = dense_layers * (4.0 * t_active * act_width) + layers * (2.0 * t_active * h)
        other_bytes = (
            dense_layers * (3.0 * t_active * act_width * self.activation_bytes)
            + layers * (2.0 * t_active * h * self.activation_bytes)
            + t_active * h * self.activation_bytes
        )

        # 8. Communication family (TP AllReduce + EP All-to-All + PP P2P)
        comm_ms = 0.0
        comm_bytes = 0.0
        if dep.tp > 1:
            ar_msg_bytes = t_active * h * self.activation_bytes
            ring_vol = 2.0 * ((tp - 1.0) / tp) * ar_msg_bytes
            ar_bw_ms = ring_vol / eff_comm_unidir_bytes_ms
            ar_lat_ms = (hw.interconnect_latency_us * (1.0 + 0.15 * math.log2(tp))) / 1000.0
            # 2 AllReduces per layer (post-attention + post-MLP/MoE)
            comm_ms += layers * 2.0 * (ar_bw_ms + ar_lat_ms)
            comm_bytes += layers * 2.0 * ring_vol

        if dep.ep > 1 and moe_layers > 0.0:
            k_top = float(min(m.num_experts, m.num_experts_per_tok))
            a2a_vol = ((ep - 1.0) / ep) * (routed_tokens / ep) * k_top * h * self.activation_bytes
            a2a_bw_ms = a2a_vol / eff_comm_unidir_bytes_ms
            a2a_lat_ms = (hw.interconnect_latency_us * (1.0 + 0.20 * math.log2(ep))) / 1000.0
            # Dispatch + combine per MoE layer
            comm_ms += moe_layers * 2.0 * (a2a_bw_ms + a2a_lat_ms)
            comm_bytes += moe_layers * 2.0 * a2a_vol

        if dep.pp > 1:
            pp_msg_bytes = t_active * h * self.activation_bytes
            pp_bw_ms = pp_msg_bytes / eff_comm_unidir_bytes_ms
            pp_lat_ms = hw.interconnect_latency_us / 1000.0
            comm_ms += (pp - 1) * (pp_bw_ms + pp_lat_ms)
            comm_bytes += (pp - 1) * pp_msg_bytes

        # Per-family compute & memory raw times -> soft-roofline attribution
        fam_raw: dict[str, tuple[float, float]] = {
            "gemm": (gemm_flops / eff_gemm_flops_ms, gemm_bytes / eff_hbm_bytes_ms),
            "attention": (attn_flops / eff_attn_flops_ms, attn_bytes / eff_hbm_bytes_ms),
            "norm": (norm_flops / eff_fp32_flops_ms, norm_bytes / eff_hbm_bytes_ms),
            "rope": (rope_flops / eff_fp32_flops_ms, rope_bytes / eff_hbm_bytes_ms),
            "moe": (moe_flops / eff_gemm_flops_ms, moe_bytes / eff_hbm_bytes_ms),
            "kv_cache": (kv_cache_flops / eff_fp32_flops_ms, kv_cache_bytes / eff_hbm_bytes_ms),
            "other": (other_flops / eff_fp32_flops_ms, other_bytes / eff_hbm_bytes_ms),
        }

        op_c_share: dict[str, float] = {}
        op_m_share: dict[str, float] = {}
        op_breakdown_ms: dict[str, float] = {}
        total_compute_ms = 0.0
        total_memory_ms = 0.0
        for fam in ("gemm", "attention", "norm", "rope", "moe", "kv_cache", "other"):
            c_raw, m_raw = fam_raw[fam]
            c_part, m_part = _roofline_split(c_raw, m_raw)
            op_c_share[fam] = c_part
            op_m_share[fam] = m_part
            op_breakdown_ms[fam] = c_part + m_part
            total_compute_ms += c_part
            total_memory_ms += m_part
        op_breakdown_ms["comm"] = comm_ms

        # CUDA Graph eligibility & kernel launch overhead
        active_tokens_int = int(round(t_active))
        cuda_graph_hit = bool(
            dep.cuda_graph
            and step.phase == "decode"
            and dep.cudagraph_capture_sizes
            and active_tokens_int <= max(dep.cudagraph_capture_sizes)
        )
        kernels_per_dense = 11.0 + (2.0 if dep.tp > 1 else 0.0)
        kernels_per_moe = 14.0 + (2.0 if dep.tp > 1 else 0.0) + (2.0 if dep.ep > 1 else 0.0)
        total_kernels = dense_layers * kernels_per_dense + moe_layers * kernels_per_moe + 3.0
        raw_launch_us = (
            hw.launch_overhead_cudagraph_us if cuda_graph_hit else hw.launch_overhead_eager_us
        )
        overhead_ms = (total_kernels * raw_launch_us) / 1000.0

        total_flops = (
            gemm_flops
            + moe_flops
            + attn_flops
            + kv_cache_flops
            + norm_flops
            + rope_flops
            + other_flops
        )
        total_bytes = (
            gemm_bytes
            + moe_bytes
            + attn_bytes
            + kv_cache_bytes
            + norm_bytes
            + rope_bytes
            + other_bytes
            + comm_bytes
        )
        kv_memory_gb = (self._layers_per_gpu() * total_context * kv_bytes_per_tok_layer) / float(
            1024**3
        )
        weight_memory_gb = self._weight_memory_gb()

        return {
            "compute_ms": total_compute_ms,
            "memory_ms": total_memory_ms,
            "comm_ms": comm_ms,
            "overhead_ms": overhead_ms,
            "total_flops": total_flops,
            "total_bytes": total_bytes,
            "kv_memory_gb": kv_memory_gb,
            "weight_memory_gb": weight_memory_gb,
            "op_breakdown_ms": op_breakdown_ms,
            "cuda_graph_hit": cuda_graph_hit,
            "active_tokens": active_tokens_int,
            # Internal detailed shares used by predict_step for exact calibration + overlay scaling
            "_op_c_share": op_c_share,
            "_op_m_share": op_m_share,
            "_total_kernels": total_kernels,
            "_eff_hbm_bytes_ms": eff_hbm_bytes_ms,
            "_eff_gemm_flops_ms": eff_gemm_flops_ms,
        }

    def predict_step_components(self, step: StepSpec) -> dict[str, Any]:
        """Return raw uncalibrated physics breakdown for a single inference step."""
        if step.phase == "decode" and self.decode_oracle is not None:
            return self.decode_oracle.predict_step_components(step)
        raw = self._compute_raw_components(step)
        return {
            "compute_ms": raw["compute_ms"],
            "memory_ms": raw["memory_ms"],
            "comm_ms": raw["comm_ms"],
            "overhead_ms": raw["overhead_ms"],
            "total_flops": raw["total_flops"],
            "total_bytes": raw["total_bytes"],
            "kv_memory_gb": raw["kv_memory_gb"],
            "weight_memory_gb": raw["weight_memory_gb"],
            "op_breakdown_ms": dict(raw["op_breakdown_ms"]),
            "cuda_graph_hit": raw["cuda_graph_hit"],
            "active_tokens": raw["active_tokens"],
        }

    def incremental_target(self) -> dict[str, Any]:
        """Identify the layer geometry and deployment used for marginal measurements."""
        dep, model = self.deployment, self.model
        return dict(
            sku=self.hardware.sku,
            hidden=model.hidden_size,
            intermediate=model.intermediate_size,
            layers=model.num_hidden_layers,
            heads=model.num_attention_heads,
            kv_heads=model.num_key_value_heads,
            experts=model.num_experts,
            precision=dep.precision,
            quantization=dep.quantization,
            kv_dtype=dep.effective_kv_dtype(),
            tp=dep.tp,
            pp=dep.pp,
            dp=dep.dp,
            ep=dep.ep,
            runtime=dep.runtime,
        )

    def _measured_edits(
        self,
        step: StepSpec,
        raw: dict[str, Any],
        overlay: OpDeltaOverlay,
    ) -> dict[str, float] | None:
        """Interpolate measured net milliseconds per edit across active token counts."""
        cal = self.calibration
        if (
            not cal.incremental_costs_us
            or step.phase == "mix"
            or step.prefix
            or step.prefill_tokens
        ):
            return None
        if cal.incremental_target != self.incremental_target():
            return None
        mode = (
            "prefill"
            if step.phase == "prefill"
            else ("graph_decode" if raw["cuda_graph_hit"] else "eager_decode")
        )
        rows = cal.incremental_costs_us.get(mode)
        edits = overlay.measured_edits()
        tokens = raw["active_tokens"]
        if not edits or not rows or tokens > rows[-1]["tokens"]:
            return None
        left = rows[0]
        for right in rows:
            if right["tokens"] >= tokens:
                break
            left = right
        if not edits.keys() <= (left.keys() & right.keys()):
            return None
        distance = right["tokens"] - left["tokens"]
        fraction = (tokens - left["tokens"]) / distance if distance else 0.0
        return {
            key: count
            * edit_scale(key, self.model.num_hidden_layers)
            * (left[key] + fraction * (right[key] - left[key]))
            for key, count in edits.items()
        }

    def predict_step(self, step: StepSpec, *, overlay: OpDeltaOverlay | None = None) -> StepCostRow:
        """Predict step latency with optional operation deltas."""
        return self._predict_step(step, overlay, "delta")

    def _predict_step(
        self, step: StepSpec, overlay: OpDeltaOverlay | None, side: str
    ) -> StepCostRow:
        raw = self._compute_raw_components(step)
        cal = self.calibration
        hw = self.hardware
        layers = float(self.model.num_hidden_layers)

        op_c_share: dict[str, float] = raw["_op_c_share"]
        op_m_share: dict[str, float] = raw["_op_m_share"]

        # Apply CalibrationProfile multipliers to each op family cleanly
        cal_op_c: dict[str, float] = {}
        cal_op_m: dict[str, float] = {}
        cal_ops: dict[str, float] = {}
        for fam in ("gemm", "attention", "norm", "rope", "moe", "kv_cache", "other"):
            cal_op_c[fam] = cal.beta_compute * op_c_share[fam]
            cal_op_m[fam] = cal.beta_memory * op_m_share[fam]
            cal_ops[fam] = cal_op_c[fam] + cal_op_m[fam]
        cal_ops["comm"] = cal.beta_comm * raw["comm_ms"]

        cal_compute_ms = sum(cal_op_c.values())
        cal_memory_ms = sum(cal_op_m.values())
        cal_comm_ms = cal_ops["comm"]
        cuda_graph_hit = raw["cuda_graph_hit"]
        eff_launch_us = self._effective_launch_us(cuda_graph_hit)
        cal_overhead_ms = (raw["_total_kernels"] * eff_launch_us) / 1000.0
        alpha_ms = cal.alpha_host_ms
        if not cuda_graph_hit and cal.eager_baseline_floor_ms:
            # Host dispatch can overlap GPU execution. Attribute only its uncovered
            # portion to the baseline, retaining explicit mutation costs below.
            device_ms = cal_compute_ms + cal_memory_ms + cal_comm_ms
            cal_overhead_ms = max(
                cal_overhead_ms, cal.eager_baseline_floor_ms - alpha_ms - device_ms
            )
        total_flops = raw["total_flops"]
        total_bytes = raw["total_bytes"]

        measured = self._measured_edits(step, raw, overlay) if overlay else None
        if measured is not None:
            assert overlay is not None
            # The anchor uses fused operators and has no extra copies or barriers.
            # Charge removed work to the parent in a comparison. A stand-alone
            # overlay retains the existing signed-delta interpretation.
            if side == "parent":
                measured = {k: -v for k, v in measured.items() if v < 0}
            elif side == "candidate":
                measured = {k: v for k, v in measured.items() if v > 0}
            # Retain traffic diagnostics without adding the analytic copy cost
            # on top of the measured latency. SwiGLU materializes an MLP-width tensor.
            counts = overlay.measured_edits()
            elements = sum(
                (abs(counts[k]) if side != "delta" else counts[k])
                * (self.model.intermediate_size if k == "split_silu" else self.model.hidden_size)
                for k in measured
                if k in ("clone", "copy_into", "split_silu", "split_norm")
            )
            total_bytes = max(
                0.0,
                total_bytes + 2 * raw["active_tokens"] * elements * self.activation_bytes * layers,
            )
            cal_overhead_ms = max(0.0, cal_overhead_ms + sum(measured.values()))
            overlay = None
        elif side == "parent":
            overlay = None

        if overlay is not None:
            base_device_ms = max(1e-9, sum(cal_ops.values()))

            # 1. Per-operator runtime multipliers (respecting Amdahl hotspot share when supplied)
            for fam, mult in overlay.op_runtime_multipliers.items():
                fam_key = fam if fam in OP_FAMILIES else "other"
                if not math.isfinite(mult) or mult <= 0.0:
                    continue

                use_explicit_share = (
                    overlay.hotspot_family == fam
                    and overlay.hotspot_share is not None
                    and math.isfinite(overlay.hotspot_share)
                )
                use_kineto_share = (
                    not use_explicit_share
                    and fam_key in cal.hotspot_shares
                    and cal.hotspot_shares[fam_key] > 0.0
                    and (overlay.hotspot_family is None or overlay.hotspot_family == fam)
                )

                if use_explicit_share:
                    share = max(0.0, min(1.0, float(overlay.hotspot_share)))  # type: ignore[arg-type]
                    delta_ms = base_device_ms * share * (mult - 1.0)
                    # Floor total device time at 5% of base to avoid non-physical negative latency
                    min_delta = -0.95 * (cal_compute_ms + cal_memory_ms + cal_comm_ms)
                    actual_delta = max(min_delta, delta_ms)
                elif use_kineto_share:
                    share = max(0.0, min(1.0, float(cal.hotspot_shares[fam_key])))
                    delta_ms = base_device_ms * share * (mult - 1.0)
                    min_delta = -0.95 * (cal_compute_ms + cal_memory_ms + cal_comm_ms)
                    actual_delta = max(min_delta, delta_ms)
                else:
                    old_val = cal_ops.get(fam_key, 0.0)
                    actual_delta = old_val * (mult - 1.0)

                old_val = cal_ops.get(fam_key, 0.0)
                cal_ops[fam_key] = max(0.0, old_val + actual_delta)

                if fam_key == "comm":
                    cal_comm_ms = max(0.0, cal_comm_ms + actual_delta)
                else:
                    if old_val > 1e-12:
                        c_frac = cal_op_c.get(fam_key, 0.0) / old_val
                    else:
                        c_frac = 0.5 if fam_key in ("gemm", "attention", "moe") else 0.0
                    dc = actual_delta * c_frac
                    dm = actual_delta * (1.0 - c_frac)
                    new_c = cal_compute_ms + dc
                    new_m = cal_memory_ms + dm
                    if new_c < 0.0:
                        new_m = max(0.0, new_m + new_c)
                        new_c = 0.0
                    if new_m < 0.0:
                        new_c = max(0.0, new_c + new_m)
                        new_m = 0.0
                    cal_compute_ms = new_c
                    cal_memory_ms = new_m

            # Byte traffic from fusion or additional copies.
            layer_bytes, layer_flops = overlay.layer_cost(raw["active_tokens"])
            if layer_bytes != 0.0:
                delta_total_bytes = layer_bytes * layers
                delta_mem_ms = cal.beta_memory * (delta_total_bytes / raw["_eff_hbm_bytes_ms"])
                cal_memory_ms = max(0.0, cal_memory_ms + delta_mem_ms)
                total_bytes = max(0.0, total_bytes + delta_total_bytes)
                target_fam = (
                    overlay.hotspot_family if overlay.hotspot_family in OP_FAMILIES else "other"
                )
                cal_ops[target_fam] = max(0.0, cal_ops[target_fam] + delta_mem_ms)

            # 3. FLOP delta per layer
            if layer_flops != 0.0:
                delta_total_flops = layer_flops * layers
                delta_comp_ms = cal.beta_compute * (delta_total_flops / raw["_eff_gemm_flops_ms"])
                cal_compute_ms = max(0.0, cal_compute_ms + delta_comp_ms)
                total_flops = max(0.0, total_flops + delta_total_flops)
                target_fam = (
                    overlay.hotspot_family if overlay.hotspot_family in OP_FAMILIES else "other"
                )
                cal_ops[target_fam] = max(0.0, cal_ops[target_fam] + delta_comp_ms)

            # 4. Kernel launch delta per layer
            if overlay.delta_kernel_launches_per_layer != 0:
                delta_launch_ms = (
                    float(overlay.delta_kernel_launches_per_layer) * layers * eff_launch_us
                ) / 1000.0
                cal_overhead_ms = max(0.0, cal_overhead_ms + delta_launch_ms)

            # A graph diff describes one decoder block. Explicit step overrides already sum it.
            if overlay.delta_host_syncs_per_step != 0:
                syncs = overlay.delta_host_syncs_per_step
                if overlay.source == "graph_diff":
                    syncs *= layers
                delta_sync_ms = syncs * hw.host_sync_penalty_us / 1000.0
                cal_overhead_ms = max(0.0, cal_overhead_ms + delta_sync_ms)

            # 6. Graph break penalty per step (new dynamo/CUDA graph break)
            if overlay.delta_graph_breaks_per_step != 0:
                delta_gb_ms = (
                    float(overlay.delta_graph_breaks_per_step) * hw.graph_break_penalty_us
                ) / 1000.0
                cal_overhead_ms = max(0.0, cal_overhead_ms + delta_gb_ms)
                if overlay.delta_graph_breaks_per_step > 0 and cuda_graph_hit:
                    cuda_graph_hit = False

        total_overhead_ms = cal_overhead_ms + alpha_ms
        total_ms = max(1e-4, cal_compute_ms + cal_memory_ms + cal_comm_ms + total_overhead_ms)

        # Determine dominant bottleneck
        parts = (
            ("compute", cal_compute_ms),
            ("memory_bandwidth", cal_memory_ms),
            ("communication", cal_comm_ms),
            ("launch_overhead", total_overhead_ms),
        )
        bottleneck = max(parts, key=lambda kv: kv[1])[0]

        lengths_out = step.lengths
        if step.phase == "mix" and not lengths_out:
            lengths_out = tuple(step.prefill_tokens) + tuple(step.decode_contexts)

        return StepCostRow(
            phase=step.phase,
            lengths=lengths_out,
            prefix=step.prefix,
            prefill_tokens=step.prefill_tokens,
            prefill_prefixes=step.prefill_prefixes,
            decode_contexts=step.decode_contexts,
            ms=total_ms,
            bottleneck=bottleneck,
            calibration=cal.status,
            compute_ms=cal_compute_ms,
            memory_ms=cal_memory_ms,
            comm_ms=cal_comm_ms,
            overhead_ms=total_overhead_ms,
            total_flops=total_flops,
            total_bytes=total_bytes,
            kv_memory_gb=raw["kv_memory_gb"],
            weight_memory_gb=raw["weight_memory_gb"],
            op_breakdown_ms=cal_ops,
            cuda_graph_hit=cuda_graph_hit,
            measured_edits_ms=measured,
        )

    def predict_table(
        self,
        steps: Sequence[StepSpec],
        *,
        overlay: OpDeltaOverlay | None = None,
    ) -> list[StepCostRow]:
        """Predict step cost rows for a sequence of steps."""
        return [self.predict_step(step, overlay=overlay) for step in steps]


def capacity_failure(
    parent: StepCostOracle, candidate: StepCostOracle, noise: float
) -> S1Report | None:
    """Check physical feasibility before assigning latency to a deployment pair."""
    if parent.hardware.sku == "generic" or candidate.hardware.sku == "generic":
        return None
    blocks = {
        "parent_kv_blocks": parent.kv_capacity_blocks(),
        "candidate_kv_blocks": candidate.kv_capacity_blocks(),
    }
    if blocks["parent_kv_blocks"] <= 0:
        return S1Report(
            status="inconclusive",
            reason="parent_vram_oom",
            noise=noise,
            calibration_status=parent.calibration.status,
            details=blocks,
        )
    if blocks["candidate_kv_blocks"] <= 0:
        return S1Report(
            advice="regression",
            tier="tier_a_cliff",
            reason="vram_oom_cliff",
            noise=noise,
            calibration_status=parent.calibration.status,
            details=blocks,
        )
    return None


def compare_deployments(
    parent: DeploymentSpec,
    candidate: DeploymentSpec,
    steps: Sequence[StepSpec],
    *,
    weights: Sequence[float] | None = None,
    calibration: CalibrationProfile | None = None,
    overlay: OpDeltaOverlay | None = None,
    noise: float = 0.03,
    custom_hw_path: Path | None = None,
    hf_config_path: Path | None = None,
) -> S1Report:
    """Compare parent vs candidate deployments across a weighted suite of inference steps."""
    parent_oracle = StepCostOracle(
        parent,
        calibration=calibration,
        custom_hw_path=custom_hw_path,
        hf_config_path=hf_config_path,
    )
    cand_oracle = StepCostOracle(
        candidate,
        calibration=calibration,
        custom_hw_path=custom_hw_path,
        hf_config_path=hf_config_path,
    )

    failure = capacity_failure(parent_oracle, cand_oracle, noise)
    if failure is not None:
        return failure

    return compare_oracle_steps(
        parent_oracle, cand_oracle, steps, weights=weights, overlay=overlay, noise=noise
    )


def compare_oracle_steps(
    parent_oracle: StepCostOracle,
    cand_oracle: StepCostOracle,
    steps: Sequence[StepSpec],
    *,
    weights: Sequence[float] | None,
    overlay: OpDeltaOverlay | None,
    noise: float,
    decode_pair=None,
) -> S1Report:
    """Compare two capacity-checked oracles on the same weighted workload."""
    parent = parent_oracle.deployment
    candidate = cand_oracle.deployment
    t0 = time.perf_counter()
    if not steps:
        raise ValueError("steps must be non-empty")

    if weights is not None:
        if len(weights) != len(steps):
            raise ValueError(
                f"weights length ({len(weights)}) must match steps length ({len(steps)})"
            )
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must be finite non-negative numbers with positive sum")
        step_weights = [float(w) for w in weights]
    else:
        step_weights = [1.0] * len(steps)

    parent_rows, cand_rows = [], []
    for step in steps:
        before, after = (
            decode_pair if decode_pair and step.phase == "decode" else (parent_oracle, cand_oracle)
        )
        if (
            overlay
            and before.deployment == after.deployment
            and before.calibration.incremental_costs_us
        ):
            parent_rows.append(before._predict_step(step, overlay, "parent"))
            cand_rows.append(after._predict_step(step, overlay, "candidate"))
        else:
            parent_rows.append(before.predict_step(step))
            cand_rows.append(after.predict_step(step, overlay=overlay))

    parent_kv_blocks = None if parent.sku == "generic" else parent_oracle.kv_capacity_blocks()
    cand_kv_blocks = None if candidate.sku == "generic" else cand_oracle.kv_capacity_blocks()

    # RLS exposures express one step. Keep both latency scales invariant to replication.
    total_weight = sum(step_weights)
    parent_ms = sum(w * r.ms for w, r in zip(step_weights, parent_rows)) / total_weight
    cand_ms = sum(w * r.ms for w, r in zip(step_weights, cand_rows)) / total_weight
    rel_change = (cand_ms - parent_ms) / parent_ms if parent_ms > 0.0 else None

    per_step_rel = [
        (c.ms - p.ms) / p.ms if p.ms > 0.0 else 0.0 for p, c in zip(parent_rows, cand_rows)
    ]

    cal = parent_oracle.calibration
    if cal.loo_mape is not None:
        uncertainty = max(noise, cal.loo_mape)
    elif cal.fit_mape is not None:
        uncertainty = max(noise, cal.fit_mape)
    else:
        uncertainty = 0.15

    # Determine mutation track
    has_config_diff = parent != candidate or (
        decode_pair and decode_pair[0].deployment != decode_pair[1].deployment
    )
    has_overlay = overlay is not None and overlay.source != "none"
    if has_config_diff and has_overlay:
        track = "hybrid"
    elif has_overlay:
        if overlay.source == "graph_diff":  # type: ignore[union-attr]
            track = "graph"
        elif overlay.source in ("compiler_audit", "kernel_launch"):  # type: ignore[union-attr]
            track = "kernel"
        else:
            track = "hybrid"
    else:
        track = "config"

    overlay_cliffs = overlay.cliff_reasons if overlay is not None else ()
    if overlay_cliffs:
        advice = "regression"
        tier = "tier_a_cliff"
        reason = f"tier_a_cliff:{','.join(overlay_cliffs)}"
    else:
        advice = classify_advice(rel_change, noise=noise)
        if advice != "unknown":
            tier = "tier_b_coarse"
            reason = "ok"
        else:
            tier = "tier_c_microarch" if has_overlay else "unclassified"
            reason = "within_noise_band"

    cpu_s = time.perf_counter() - t0
    return S1Report(
        status="completed",
        advice=advice,
        tier=tier,
        track=track,
        reason=reason,
        parent_ms=parent_ms,
        candidate_ms=cand_ms,
        relative_change=rel_change,
        uncertainty=uncertainty,
        noise=noise,
        cpu_seconds=cpu_s,
        calibration_status=cal.status,
        details={
            "parent_table": [r.to_dict() for r in parent_rows],
            "candidate_table": [r.to_dict() for r in cand_rows],
            "per_step_relative_change": per_step_rel,
            "parent_kv_blocks": parent_kv_blocks,
            "candidate_kv_blocks": cand_kv_blocks,
            "parent_deployment": parent.to_dict(),
            "candidate_deployment": candidate.to_dict(),
            "overlay": overlay.to_dict() if overlay is not None else None,
        },
    )
