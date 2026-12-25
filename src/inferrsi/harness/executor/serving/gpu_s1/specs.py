"""Hardware and model specification registry plus HuggingFace config.json parser.

Pure Python standard library only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .contracts import HardwareSpec, ModelSpec

# Architecture-specific SM occupancy hardware limits
_SM80_LIMITS: dict[str, int] = {
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "max_blocks_per_sm": 32,
    "max_regs_per_sm": 65536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit": 256,
    "max_smem_per_sm_bytes": 164 * 1024,  # 167936
    "max_smem_per_block_bytes": 164 * 1024,
    "warp_schedulers_per_sm": 4,
}

_SM89_LIMITS: dict[str, int] = {
    "max_threads_per_sm": 1536,
    "max_warps_per_sm": 48,
    "max_blocks_per_sm": 24,
    "max_regs_per_sm": 65536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit": 256,
    "max_smem_per_sm_bytes": 100 * 1024,  # 102400
    "max_smem_per_block_bytes": 100 * 1024,
    "warp_schedulers_per_sm": 4,
}

_SM90_LIMITS: dict[str, int] = {
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "max_blocks_per_sm": 32,
    "max_regs_per_sm": 65536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit": 256,
    "max_smem_per_sm_bytes": 228 * 1024,  # 233472
    "max_smem_per_block_bytes": 228 * 1024,
    "warp_schedulers_per_sm": 4,
}

_SM100_LIMITS: dict[str, int] = {
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "max_blocks_per_sm": 32,
    "max_regs_per_sm": 65536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit": 256,
    "max_smem_per_sm_bytes": 233 * 1024,  # 238592
    "max_smem_per_block_bytes": 233 * 1024,
    "warp_schedulers_per_sm": 4,
}


HARDWARE_SPECS: dict[str, HardwareSpec] = {
    "L4": HardwareSpec(
        sku="L4",
        sm_arch=89,
        num_sms=58,
        vram_gb=24.0,
        hbm_bw_gb_s=300.0,
        l2_cache_mb=48.0,
        fp32_tflops=30.3,
        fp16_tflops=121.0,
        bf16_tflops=121.0,
        fp8_tflops=242.0,
        int8_tops=242.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.62,
        default_memory_eff=0.72,
        default_comm_eff=0.65,
        **_SM89_LIMITS,
    ),
    "L20": HardwareSpec(
        sku="L20",
        sm_arch=89,
        num_sms=92,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=59.8,
        fp16_tflops=119.5,
        bf16_tflops=119.5,
        fp8_tflops=239.0,
        int8_tops=239.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
        **_SM89_LIMITS,
    ),
    "L20X": HardwareSpec(
        sku="L20X",
        sm_arch=89,
        num_sms=92,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=59.8,
        fp16_tflops=119.5,
        bf16_tflops=119.5,
        fp8_tflops=239.0,
        int8_tops=239.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
        **_SM89_LIMITS,
    ),
    "L40S": HardwareSpec(
        sku="L40S",
        sm_arch=89,
        num_sms=142,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=91.6,
        fp16_tflops=362.05,
        bf16_tflops=362.05,
        fp8_tflops=733.0,
        int8_tops=733.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
        **_SM89_LIMITS,
    ),
    "RTX_4090": HardwareSpec(
        sku="RTX_4090",
        sm_arch=89,
        num_sms=128,
        vram_gb=24.0,
        hbm_bw_gb_s=1008.0,
        l2_cache_mb=72.0,
        fp32_tflops=82.6,
        fp16_tflops=165.2,
        bf16_tflops=165.2,
        fp8_tflops=330.3,
        int8_tops=330.3,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.64,
        default_memory_eff=0.75,
        default_comm_eff=0.62,
        **_SM89_LIMITS,
    ),
    "RTX_4060": HardwareSpec(
        sku="RTX_4060",
        sm_arch=89,
        num_sms=24,
        vram_gb=8.0,
        hbm_bw_gb_s=272.0,
        l2_cache_mb=24.0,
        fp32_tflops=15.1,
        fp16_tflops=60.4,
        bf16_tflops=60.4,
        fp8_tflops=120.8,
        int8_tops=120.8,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=32.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.62,
        default_memory_eff=0.72,
        default_comm_eff=0.62,
        **_SM89_LIMITS,
    ),
    "RTX_4060_Laptop": HardwareSpec(
        sku="RTX_4060_Laptop",
        sm_arch=89,
        num_sms=24,
        vram_gb=8.0,
        hbm_bw_gb_s=256.0,
        l2_cache_mb=32.0,
        fp32_tflops=14.6,
        fp16_tflops=58.4,
        bf16_tflops=58.4,
        fp8_tflops=116.8,
        int8_tops=116.8,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=32.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.60,
        default_memory_eff=0.72,
        default_comm_eff=0.62,
        **_SM89_LIMITS,
    ),
    "A100_40G": HardwareSpec(
        sku="A100_40G",
        sm_arch=80,
        num_sms=108,
        vram_gb=40.0,
        hbm_bw_gb_s=1555.0,
        l2_cache_mb=40.0,
        fp32_tflops=19.5,
        fp16_tflops=312.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=600.0,
        interconnect_latency_us=8.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.72,
        **_SM80_LIMITS,
    ),
    "A100_80G": HardwareSpec(
        sku="A100_80G",
        sm_arch=80,
        num_sms=108,
        vram_gb=80.0,
        hbm_bw_gb_s=2039.0,
        l2_cache_mb=40.0,
        fp32_tflops=19.5,
        fp16_tflops=312.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=600.0,
        interconnect_latency_us=8.0,
        default_compute_eff=0.65,
        default_memory_eff=0.75,
        default_comm_eff=0.72,
        **_SM80_LIMITS,
    ),
    "H100_SXM": HardwareSpec(
        sku="H100_SXM",
        sm_arch=90,
        num_sms=132,
        vram_gb=80.0,
        hbm_bw_gb_s=3350.0,
        l2_cache_mb=50.0,
        fp32_tflops=67.0,
        fp16_tflops=989.5,
        bf16_tflops=989.5,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=6.0,
        default_compute_eff=0.68,
        default_memory_eff=0.76,
        default_comm_eff=0.75,
        **_SM90_LIMITS,
    ),
    "H100_PCIE": HardwareSpec(
        sku="H100_PCIE",
        sm_arch=90,
        num_sms=114,
        vram_gb=80.0,
        hbm_bw_gb_s=2000.0,
        l2_cache_mb=50.0,
        fp32_tflops=51.0,
        fp16_tflops=756.0,
        bf16_tflops=756.0,
        fp8_tflops=1513.0,
        int8_tops=1513.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=128.0,
        interconnect_latency_us=12.0,
        default_compute_eff=0.66,
        default_memory_eff=0.74,
        default_comm_eff=0.68,
        **_SM90_LIMITS,
    ),
    "H200_SXM": HardwareSpec(
        sku="H200_SXM",
        sm_arch=90,
        num_sms=132,
        vram_gb=141.0,
        hbm_bw_gb_s=4800.0,
        l2_cache_mb=50.0,
        fp32_tflops=67.0,
        fp16_tflops=989.5,
        bf16_tflops=989.5,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=6.0,
        default_compute_eff=0.68,
        default_memory_eff=0.77,
        default_comm_eff=0.75,
        **_SM90_LIMITS,
    ),
    "H20": HardwareSpec(
        sku="H20",
        sm_arch=90,
        num_sms=78,
        vram_gb=96.0,
        hbm_bw_gb_s=4000.0,
        l2_cache_mb=60.0,
        fp32_tflops=44.0,
        fp16_tflops=148.0,
        bf16_tflops=148.0,
        fp8_tflops=296.0,
        int8_tops=296.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=6.0,
        default_compute_eff=0.70,
        default_memory_eff=0.78,
        default_comm_eff=0.75,
        **_SM90_LIMITS,
    ),
    "H800_SXM": HardwareSpec(
        sku="H800_SXM",
        sm_arch=90,
        num_sms=132,
        vram_gb=80.0,
        hbm_bw_gb_s=3350.0,
        l2_cache_mb=50.0,
        fp32_tflops=67.0,
        fp16_tflops=989.5,
        bf16_tflops=989.5,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        nvfp4_tflops=0.0,
        interconnect_bw_gb_s=400.0,
        interconnect_latency_us=7.0,
        default_compute_eff=0.68,
        default_memory_eff=0.76,
        default_comm_eff=0.72,
        **_SM90_LIMITS,
    ),
    "B200_SXM": HardwareSpec(
        sku="B200_SXM",
        sm_arch=100,
        num_sms=148,
        vram_gb=192.0,
        hbm_bw_gb_s=8000.0,
        l2_cache_mb=126.0,
        fp32_tflops=80.0,
        fp16_tflops=2250.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        int8_tops=4500.0,
        nvfp4_tflops=9000.0,
        interconnect_bw_gb_s=1800.0,
        interconnect_latency_us=5.0,
        default_compute_eff=0.68,
        default_memory_eff=0.78,
        default_comm_eff=0.76,
        **_SM100_LIMITS,
    ),
}

_HARDWARE_ALIASES: dict[str, str] = {
    "L4": "L4",
    "L4_24G": "L4",
    "L4_24GB": "L4",
    "L20": "L20",
    "L20_48G": "L20",
    "L20_48GB": "L20",
    "L20X": "L20X",
    "L20_X": "L20X",
    "L20X_48G": "L20X",
    "L20X_48GB": "L20X",
    "L40S": "L40S",
    "L40_S": "L40S",
    "L40S_48G": "L40S",
    "L40S_48GB": "L40S",
    "RTX_4090": "RTX_4090",
    "RTX4090": "RTX_4090",
    "4090": "RTX_4090",
    "RTX_4060": "RTX_4060",
    "RTX4060": "RTX_4060",
    "4060": "RTX_4060",
    "RTX_4060_LAPTOP": "RTX_4060_Laptop",
    "RTX4060_LAPTOP": "RTX_4060_Laptop",
    "RTX_4060_LAPTOP_GPU": "RTX_4060_Laptop",
    "4060_LAPTOP": "RTX_4060_Laptop",
    "A100": "A100_80G",
    "A100_80G": "A100_80G",
    "A100_80GB": "A100_80G",
    "A100_SXM_80G": "A100_80G",
    "A100_SXM4_80GB": "A100_80G",
    "A100_PCIE_80GB": "A100_80G",
    "A100_40G": "A100_40G",
    "A100_40GB": "A100_40G",
    "A100_SXM_40G": "A100_40G",
    "A100_SXM4_40GB": "A100_40G",
    "A100_PCIE_40GB": "A100_40G",
    "H100": "H100_SXM",
    "H100_SXM": "H100_SXM",
    "H100_SXM5": "H100_SXM",
    "H100_80G": "H100_SXM",
    "H100_80GB": "H100_SXM",
    "H100_SXM5_80GB": "H100_SXM",
    "H100_80GB_HBM3": "H100_SXM",
    "H100_PCIE": "H100_PCIE",
    "H100_PCIE_80G": "H100_PCIE",
    "H100_PCIE_80GB": "H100_PCIE",
    "H100_NVL": "H100_PCIE",
    "H200": "H200_SXM",
    "H200_SXM": "H200_SXM",
    "H200_141G": "H200_SXM",
    "H200_141GB": "H200_SXM",
    "H200_SXM_141GB": "H200_SXM",
    "H20": "H20",
    "H20_96G": "H20",
    "H20_96GB": "H20",
    "H20_SXM": "H20",
    "H20_SXM5": "H20",
    "H800": "H800_SXM",
    "H800_SXM": "H800_SXM",
    "H800_80G": "H800_SXM",
    "H800_80GB": "H800_SXM",
    "H800_80GB_HBM3": "H800_SXM",
    "B200": "B200_SXM",
    "B200_SXM": "B200_SXM",
    "B200_192G": "B200_SXM",
    "B200_192GB": "B200_SXM",
    "B200_180G": "B200_SXM",
    "B200_180GB": "B200_SXM",
}

_VENDOR_PREFIXES = ("NVIDIA", "GEFORCE", "TESLA", "QUADRO", "HGX", "DGX")


def _normalize_sku_key(sku: str) -> str:
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", sku.strip().upper()) if t]
    while len(tokens) > 1 and tokens[0] in _VENDOR_PREFIXES:
        tokens.pop(0)
    return "_".join(tokens)


def get_hardware_spec(sku: str, custom_path: Path | None = None) -> HardwareSpec:
    """Resolve an NVIDIA GPU SKU string (or custom JSON spec) to a HardwareSpec."""
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError(f"Hardware SKU must be a non-empty string, got {sku!r}")

    norm = _normalize_sku_key(sku)

    if custom_path is not None:
        p = Path(custom_path)
        if not p.is_file():
            raise FileNotFoundError(f"Custom hardware spec file not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Custom hardware spec JSON must be an object: {p}")
        # Single HardwareSpec JSON object
        if "num_sms" in raw and "hbm_bw_gb_s" in raw:
            spec = HardwareSpec.from_dict(raw)
            if not norm or _normalize_sku_key(spec.sku) == norm or sku == spec.sku:
                return spec
            # Even if sku string differs slightly when user explicitly passes a single-spec file,
            # return the custom spec directly.
            return spec
        # Dictionary mapping SKU names -> HardwareSpec objects
        for k, v in raw.items():
            if isinstance(v, dict) and (_normalize_sku_key(str(k)) == norm or str(k).casefold() == sku.casefold()):
                entry = dict(v)
                entry.setdefault("sku", str(k))
                return HardwareSpec.from_dict(entry)

    canonical = _HARDWARE_ALIASES.get(norm, norm)
    if canonical in HARDWARE_SPECS:
        return HARDWARE_SPECS[canonical]

    # Fallback: try stripping trailing PCIe/SXM/memory tokens
    for alias, target in _HARDWARE_ALIASES.items():
        if norm.startswith(alias + "_"):
            return HARDWARE_SPECS[target]

    raise ValueError(
        f"Unknown hardware SKU: {sku!r} (normalized: {norm!r}). "
        f"Known SKUs: {', '.join(sorted(HARDWARE_SPECS))}"
    )


MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen3-8b": ModelSpec(
        name="qwen3-8b",
        num_hidden_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        is_gated_mlp=True,
    ),
    "qwen3-32b": ModelSpec(
        name="qwen3-32b",
        num_hidden_layers=64,
        hidden_size=5120,
        intermediate_size=25600,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        is_gated_mlp=True,
    ),
    "qwen3-30b-a3b": ModelSpec(
        name="qwen3-30b-a3b",
        num_hidden_layers=48,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        is_gated_mlp=True,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        num_shared_experts=0,
        moe_layer_freq=1,
    ),
    "qwen4-35b-a3b": ModelSpec(
        name="qwen4-35b-a3b",
        num_hidden_layers=40,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=248320,
        max_position_embeddings=262144,
        is_gated_mlp=True,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        num_shared_experts=1,
        moe_layer_freq=1,
    ),
    "llama-3.1-8b": ModelSpec(
        name="llama-3.1-8b",
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
        is_gated_mlp=True,
    ),
    "llama-3.1-70b": ModelSpec(
        name="llama-3.1-70b",
        num_hidden_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
        is_gated_mlp=True,
    ),
    "deepseek-v3": ModelSpec(
        name="deepseek-v3",
        num_hidden_layers=61,
        hidden_size=7168,
        intermediate_size=18432,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        vocab_size=129280,
        max_position_embeddings=163840,
        is_gated_mlp=True,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=2048,
        num_shared_experts=1,
        moe_layer_freq=1,
        is_mla=True,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "meta-llama-3.1-8b": "llama-3.1-8b",
    "llama3.1-8b": "llama-3.1-8b",
    "llama-3-8b": "llama-3.1-8b",
    "llama3-8b": "llama-3.1-8b",
    "meta-llama-3.1-70b": "llama-3.1-70b",
    "llama3.1-70b": "llama-3.1-70b",
    "llama-3-70b": "llama-3.1-70b",
    "llama3-70b": "llama-3.1-70b",
    "qwen3.5-35b-a3b": "qwen4-35b-a3b",
    "deepseek-v3-0324": "deepseek-v3",
    "deepseek-r1": "deepseek-v3",
}

_STRIP_SUFFIXES: tuple[str, ...] = (
    "-w4a8c8",
    "-w8a8c8",
    "-w4a8-dynamic",
    "-w8a8-dynamic",
    "-w8a8-static",
    "-fp8-dynamic",
    "-fp8-static",
    "-fp8-block",
    "-fp8-e4m3",
    "-fp8",
    "-bf16",
    "-fp16",
    "-fp32",
    "-nvfp4",
    "-fp4",
    "-w4a8",
    "-w8a8",
    "-w4a16",
    "-awq",
    "-gptq",
    "-int4",
    "-int8",
    "-gguf",
    "-smoothquant",
    "-quantized",
    "-quant",
    "-instruct",
    "-thinking",
    "-chat",
    "-base",
    "-it",
    "-hf",
)

_NON_GATED_MODEL_TYPES = frozenset({"gpt2", "gptj", "gpt_neox", "opt", "bloom", "falcon", "bert", "roberta"})


def _normalize_model_name(name: str) -> str:
    raw = name.strip().rstrip("/\\")
    if "/" in raw or "\\" in raw:
        parts = [p for p in re.split(r"[/\\]+", raw) if p]
        raw = parts[-1] if parts else raw
    key = raw.casefold().replace("_", "-").replace(" ", "-")
    key = re.sub(r"-+", "-", key).strip("-")

    changed = True
    while changed:
        changed = False
        if key in MODEL_PRESETS or key in _MODEL_ALIASES:
            break
        for suffix in _STRIP_SUFFIXES:
            if key.endswith(suffix) and len(key) > len(suffix):
                key = key[: -len(suffix)].rstrip("-")
                changed = True
                break
        if not changed:
            # Strip trailing 4-digit release tags such as -2507 or -0324 when not an exact match
            m_date = re.search(r"-(?:20)?\d{4}$", key)
            if m_date and m_date.start() > 0:
                key = key[: m_date.start()].rstrip("-")
                changed = True
    return _MODEL_ALIASES.get(key, key)


def _parse_hf_config_dict(cfg: dict[str, Any], fallback_name: str) -> ModelSpec:
    # Support multimodal configs that nest transformer dimensions under text_config / llm_config.
    text_cfg = cfg.get("text_config") or cfg.get("llm_config")
    src = text_cfg if isinstance(text_cfg, dict) and ("hidden_size" in text_cfg or "num_hidden_layers" in text_cfg) else cfg

    num_layers = src.get("num_hidden_layers") or src.get("n_layer") or src.get("num_layers")
    hidden_size = src.get("hidden_size") or src.get("n_embd") or src.get("d_model")
    num_heads = src.get("num_attention_heads") or src.get("n_head") or src.get("num_heads")
    if not num_layers or not hidden_size or not num_heads:
        raise ValueError(
            "HuggingFace config.json missing required fields "
            "(num_hidden_layers, hidden_size, num_attention_heads)"
        )

    num_layers_i = int(num_layers)
    hidden_size_i = int(hidden_size)
    num_heads_i = int(num_heads)
    num_kv_heads_i = int(src.get("num_key_value_heads") or src.get("n_kv_head") or num_heads_i)
    head_dim_i = int(src.get("head_dim") or (hidden_size_i // num_heads_i))
    intermediate_i = int(src.get("intermediate_size") or src.get("n_inner") or src.get("ffn_hidden_size") or (4 * hidden_size_i))
    vocab_size_i = int(src.get("vocab_size") or cfg.get("vocab_size") or 152064)
    max_pos_i = int(src.get("max_position_embeddings") or src.get("n_positions") or 32768)

    model_type = str(src.get("model_type") or cfg.get("model_type") or "").casefold()
    if "is_gated_mlp" in src:
        is_gated = bool(src["is_gated_mlp"])
    else:
        is_gated = model_type not in _NON_GATED_MODEL_TYPES

    # MoE extraction across Qwen/Mixtral/DeepSeek/Llama4 HF conventions
    num_experts_raw = (
        src.get("num_local_experts")
        or src.get("num_experts")
        or src.get("n_routed_experts")
        or 1
    )
    num_experts_i = int(num_experts_raw)
    if num_experts_i > 1:
        num_experts_per_tok_i = int(
            src.get("num_experts_per_tok")
            or src.get("num_selected_experts")
            or src.get("top_k")
            or 2
        )
        moe_inter_i = int(src.get("moe_intermediate_size") or intermediate_i)
        shared_raw = src.get("n_shared_experts") or src.get("num_shared_experts") or 0
        if not shared_raw and int(src.get("shared_expert_intermediate_size") or 0) > 0:
            shared_raw = 1
        num_shared_i = int(shared_raw)
        moe_freq_i = int(src.get("moe_layer_freq") or src.get("decoder_sparse_step") or 1)
    else:
        num_experts_per_tok_i = 1
        moe_inter_i = 0
        num_shared_i = 0
        moe_freq_i = 1

    # MLA extraction (DeepSeek-V2/V3/R1)
    kv_lora_rank_i = int(src.get("kv_lora_rank") or 0)
    qk_rope_dim_i = int(src.get("qk_rope_head_dim") or 0)
    qk_nope_dim_i = int(src.get("qk_nope_head_dim") or 0)
    v_head_dim_i = int(src.get("v_head_dim") or 0)
    is_mla = bool(src.get("is_mla", False)) or kv_lora_rank_i > 0

    name = str(cfg.get("name") or cfg.get("_name_or_path") or fallback_name).strip() or fallback_name
    if "/" in name or "\\" in name:
        parts = [p for p in re.split(r"[/\\]+", name) if p]
        if parts:
            name = parts[-1]

    return ModelSpec(
        name=name,
        num_hidden_layers=num_layers_i,
        hidden_size=hidden_size_i,
        intermediate_size=intermediate_i,
        num_attention_heads=num_heads_i,
        num_key_value_heads=num_kv_heads_i,
        head_dim=head_dim_i,
        vocab_size=vocab_size_i,
        max_position_embeddings=max_pos_i,
        is_gated_mlp=is_gated,
        num_experts=num_experts_i,
        num_experts_per_tok=num_experts_per_tok_i,
        moe_intermediate_size=moe_inter_i,
        num_shared_experts=num_shared_i,
        moe_layer_freq=max(1, moe_freq_i),
        is_mla=is_mla,
        kv_lora_rank=kv_lora_rank_i,
        qk_rope_head_dim=qk_rope_dim_i,
        qk_nope_head_dim=qk_nope_dim_i,
        v_head_dim=v_head_dim_i,
    )


def _resolve_config_json_path(candidate: Path) -> Path | None:
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        cfg_file = candidate / "config.json"
        if cfg_file.is_file():
            return cfg_file
    return None


def get_model_spec(model_or_path: str | Path, hf_config_path: Path | None = None) -> ModelSpec:
    """Resolve a model name, directory, or HuggingFace config.json into a ModelSpec."""
    if hf_config_path is not None:
        resolved = _resolve_config_json_path(Path(hf_config_path))
        if resolved is None:
            raise FileNotFoundError(f"HuggingFace config.json not found at: {hf_config_path}")
        cfg = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected JSON object in {resolved}")
        fallback = Path(model_or_path).name if str(model_or_path).strip() else resolved.parent.name
        return _parse_hf_config_dict(cfg, fallback_name=fallback)

    # Check if model_or_path itself points to a local config.json file or model directory
    p = Path(model_or_path)
    resolved = _resolve_config_json_path(p)
    if resolved is not None:
        cfg = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected JSON object in {resolved}")
        fallback = p.parent.name if p.is_file() else p.name
        return _parse_hf_config_dict(cfg, fallback_name=fallback)

    if isinstance(model_or_path, Path) and p.suffix == ".json" and not p.exists():
        raise FileNotFoundError(f"Model config file not found: {p}")

    model_str = str(model_or_path)
    if not model_str.strip():
        raise ValueError("model_or_path must be non-empty")

    norm = _normalize_model_name(model_str)
    if norm in MODEL_PRESETS:
        return MODEL_PRESETS[norm]

    raise ValueError(
        f"Unknown model {model_or_path!r} (normalized: {norm!r}) and no local config.json found. "
        f"Known presets: {', '.join(sorted(MODEL_PRESETS))}"
    )


def load_hf_quant_config(path: Path) -> dict[str, Any]:
    """Load optional hf_quant_config.json or quantization_config from HuggingFace config.json."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Quantization config path not found: {p}")

    if p.is_dir():
        for filename in ("hf_quant_config.json", "quantize_config.json", "quant_config.json"):
            candidate = p / filename
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                return dict(data) if isinstance(data, dict) else {}
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                qcfg = cfg.get("quantization_config")
                if isinstance(qcfg, dict):
                    return dict(qcfg)
        return {}

    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("quantization_config"), dict):
        return dict(data["quantization_config"])
    return dict(data)
