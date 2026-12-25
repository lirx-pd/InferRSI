"""S1-D: Pure-CPU Kernel Compiler & SASS/TTGIR/Occupancy Audit (R1_kernel).

Pure Python standard library core implementing exact `<cuda_occupancy.h>` occupancy &
wave-quantization math, PTXAS/cuobjdump/SASS/TTGIR static parsers, optional CPU-only
Triton/CUDA compilation wrappers, and honest Tier A/B/C kernel diff auditing.
"""

from __future__ import annotations

import inspect
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .contracts import Advice, HardwareSpec, OpDeltaOverlay, Tier

# ---------------------------------------------------------------------------
# Public immutable data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OccupancyResult:
    """Exact SM occupancy and wave-quantization result."""

    sm_arch: int
    active_blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    theoretical_occupancy: float
    limiting_factor: str  # "registers" | "shared_memory" | "warps" | "blocks" | "invalid"
    waves: int | None = None
    wave_efficiency: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KernelCompileMetrics:
    """Extracted compile-time resource, occupancy, SASS, and TTGIR metrics for one kernel."""

    kernel_name: str
    sm_arch: int
    n_regs: int | None
    spill_stores_bytes: int
    spill_loads_bytes: int
    stack_frame_bytes: int
    shared_bytes: int
    tmem_bytes: int
    threads_per_block: int
    occupancy: OccupancyResult
    sass_total_insts: int = 0
    sass_stl_ldl_count: int = 0
    sass_ldg128_count: int = 0
    sass_ldg_narrow_count: int = 0
    sass_tensor_core_count: int = 0
    sass_ffma_count: int = 0
    sass_barrier_count: int = 0
    sass_static_stall_proxy: float = 0.0
    ttgir_convert_layout_count: int = 0
    ttgir_async_tma_count: int = 0
    compile_error: str | None = None
    source_mode: str = "artifacts"
    has_ttgir: bool = False
    has_spill_counts: bool = True
    has_shared_bytes: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["occupancy"] = self.occupancy.to_dict()
        return data


@dataclass(frozen=True)
class CompilerAuditReport:
    """Parent vs candidate kernel compiler/artifact audit report."""

    parent: KernelCompileMetrics
    candidate: KernelCompileMetrics
    overlay: OpDeltaOverlay
    tier: Tier
    advice: Advice
    reason: str
    cliff_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent.to_dict(),
            "candidate": self.candidate.to_dict(),
            "overlay": self.overlay.to_dict(),
            "tier": self.tier,
            "advice": self.advice,
            "reason": self.reason,
            "cliff_reasons": list(self.cliff_reasons),
        }


# ---------------------------------------------------------------------------
# Exact <cuda_occupancy.h> SM occupancy & wave-quantization calculator
# ---------------------------------------------------------------------------


def compute_occupancy(
    hardware: HardwareSpec,
    *,
    regs_per_thread: int | None,
    smem_bytes: int,
    threads_per_block: int,
    grid_size: int | None = None,
) -> OccupancyResult:
    """Compute exact CUDA SM occupancy and optional wave-quantization efficiency.

    Models per-warp register rounding (`reg_alloc_unit`), warp-scheduler sub-partition
    register allocation (`warp_schedulers_per_sm`), per-block/per-SM shared memory limits,
    max warps/threads per SM, and max resident blocks per SM across SM80/SM89/SM90/SM100.
    """
    max_warps = hardware.max_warps_per_sm
    if threads_per_block <= 0 or (regs_per_thread is not None and regs_per_thread < 0) or smem_bytes < 0 or max_warps <= 0:
        return OccupancyResult(
            sm_arch=hardware.sm_arch,
            active_blocks_per_sm=0,
            active_warps_per_sm=0,
            max_warps_per_sm=max_warps,
            theoretical_occupancy=0.0,
            limiting_factor="invalid",
            waves=None,
            wave_efficiency=None,
        )

    max_threads_per_block = min(1024, hardware.max_threads_per_sm)
    warps_per_block = math.ceil(threads_per_block / 32)

    if threads_per_block > max_threads_per_block or warps_per_block > max_warps:
        return OccupancyResult(
            sm_arch=hardware.sm_arch,
            active_blocks_per_sm=0,
            active_warps_per_sm=0,
            max_warps_per_sm=max_warps,
            theoretical_occupancy=0.0,
            limiting_factor="warps",
            waves=None,
            wave_efficiency=None,
        )

    if smem_bytes > hardware.max_smem_per_block_bytes or smem_bytes > hardware.max_smem_per_sm_bytes:
        return OccupancyResult(
            sm_arch=hardware.sm_arch,
            active_blocks_per_sm=0,
            active_warps_per_sm=0,
            max_warps_per_sm=max_warps,
            theoretical_occupancy=0.0,
            limiting_factor="shared_memory",
            waves=None,
            wave_efficiency=None,
        )

    if regs_per_thread is None:
        return OccupancyResult(hardware.sm_arch, 0, 0, max_warps, 0.0, "unavailable")

    if regs_per_thread > hardware.max_regs_per_thread:
        return OccupancyResult(
            sm_arch=hardware.sm_arch,
            active_blocks_per_sm=0,
            active_warps_per_sm=0,
            max_warps_per_sm=max_warps,
            theoretical_occupancy=0.0,
            limiting_factor="registers",
            waves=None,
            wave_efficiency=None,
        )

    # Register limit (exact <cuda_occupancy.h> warp-granular sub-partition math)
    if regs_per_thread == 0:
        blocks_by_regs = hardware.max_blocks_per_sm
    else:
        alloc_unit = max(1, hardware.reg_alloc_unit)
        regs_per_warp = math.ceil((regs_per_thread * 32) / alloc_unit) * alloc_unit
        schedulers = max(1, hardware.warp_schedulers_per_sm)
        regs_per_subpartition = hardware.max_regs_per_sm // schedulers
        max_warps_per_subpartition = regs_per_subpartition // regs_per_warp
        max_warps_by_regs = max_warps_per_subpartition * schedulers
        # Also bounded by total block register file ceiling
        blocks_by_regs_warp = max_warps_by_regs // warps_per_block
        blocks_by_regs_total = hardware.max_regs_per_sm // (regs_per_warp * warps_per_block)
        blocks_by_regs = min(blocks_by_regs_warp, blocks_by_regs_total)

    # Shared memory limit
    if smem_bytes > 0:
        blocks_by_smem = hardware.max_smem_per_sm_bytes // smem_bytes
    else:
        blocks_by_smem = hardware.max_blocks_per_sm

    # Warps / threads limit
    blocks_by_warps = min(
        max_warps // warps_per_block,
        hardware.max_threads_per_sm // threads_per_block,
    )

    blocks_by_max = hardware.max_blocks_per_sm
    active_blocks = min(blocks_by_max, blocks_by_regs, blocks_by_smem, blocks_by_warps)
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / float(max_warps)

    if active_blocks == 0:
        if blocks_by_smem == 0:
            limiting_factor = "shared_memory"
        elif blocks_by_regs == 0:
            limiting_factor = "registers"
        else:
            limiting_factor = "warps"
    elif (
        blocks_by_regs == active_blocks
        and blocks_by_regs < blocks_by_warps
        and (smem_bytes == 0 or blocks_by_regs <= blocks_by_smem)
    ):
        limiting_factor = "registers"
    elif smem_bytes > 0 and blocks_by_smem == active_blocks and blocks_by_smem < blocks_by_warps:
        limiting_factor = "shared_memory"
    elif blocks_by_max == active_blocks and blocks_by_max < blocks_by_warps:
        limiting_factor = "blocks"
    else:
        limiting_factor = "warps"

    waves: int | None = None
    wave_efficiency: float | None = None
    if grid_size is not None and grid_size > 0 and active_blocks > 0 and hardware.num_sms > 0:
        full_wave_blocks = hardware.num_sms * active_blocks
        waves = math.ceil(grid_size / full_wave_blocks)
        wave_efficiency = grid_size / float(waves * full_wave_blocks)

    return OccupancyResult(
        sm_arch=hardware.sm_arch,
        active_blocks_per_sm=active_blocks,
        active_warps_per_sm=active_warps,
        max_warps_per_sm=max_warps,
        theoretical_occupancy=occupancy,
        limiting_factor=limiting_factor,
        waves=waves,
        wave_efficiency=wave_efficiency,
    )


# ---------------------------------------------------------------------------
# PTXAS / cuobjdump / SASS / TTGIR static artifact parsers
# ---------------------------------------------------------------------------

_RE_PTXAS_REGS = re.compile(r"\bUsed\s+(\d+)\s+registers\b", re.IGNORECASE)
_RE_PTXAS_SMEM = re.compile(r"\b(\d+)\s+bytes\s+smem\b", re.IGNORECASE)
_RE_PTXAS_CMEM = re.compile(r"\b(\d+)\s+bytes\s+cmem(?:\[\d+\])?\b", re.IGNORECASE)
_RE_PTXAS_LMEM = re.compile(r"\b(\d+)\s+bytes\s+lmem\b", re.IGNORECASE)
_RE_PTXAS_TMEM = re.compile(r"\b(\d+)\s+bytes\s+tmem\b", re.IGNORECASE)
_RE_PTXAS_STACK = re.compile(r"\b(\d+)\s+bytes\s+stack\s+frame\b", re.IGNORECASE)
_RE_PTXAS_SPILL_ST = re.compile(r"\b(\d+)\s+bytes\s+spill\s+stores\b", re.IGNORECASE)
_RE_PTXAS_SPILL_LD = re.compile(r"\b(\d+)\s+bytes\s+spill\s+loads\b", re.IGNORECASE)
_RE_PTXAS_BARRIERS = re.compile(r"\bused\s+(\d+)\s+barriers?\b", re.IGNORECASE)
_RE_PTXAS_SM = re.compile(r"\bfor\s+'?sm_(\d+)[a-z]?'?", re.IGNORECASE)


def parse_ptxas_verbose(text: str) -> dict[str, int]:
    """Parse `ptxas -v` / `nvcc -Xptxas=-v` output into resource counts."""
    n_regs = max((int(m.group(1)) for m in _RE_PTXAS_REGS.finditer(text)), default=0)
    shared_bytes = max((int(m.group(1)) for m in _RE_PTXAS_SMEM.finditer(text)), default=0)
    cmem_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_CMEM.finditer(text))
    lmem_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_LMEM.finditer(text))
    tmem_bytes = max((int(m.group(1)) for m in _RE_PTXAS_TMEM.finditer(text)), default=0)
    stack_frame_bytes = max((int(m.group(1)) for m in _RE_PTXAS_STACK.finditer(text)), default=0)
    spill_stores_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_ST.finditer(text))
    spill_loads_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_LD.finditer(text))
    barriers = max((int(m.group(1)) for m in _RE_PTXAS_BARRIERS.finditer(text)), default=0)

    result: dict[str, int] = {
        "n_regs": n_regs,
        "shared_bytes": shared_bytes,
        "cmem_bytes": cmem_bytes,
        "lmem_bytes": lmem_bytes,
        "tmem_bytes": tmem_bytes,
        "stack_frame_bytes": stack_frame_bytes,
        "spill_stores_bytes": spill_stores_bytes,
        "spill_loads_bytes": spill_loads_bytes,
        "barriers": barriers,
    }
    sm_match = _RE_PTXAS_SM.search(text)
    if sm_match:
        result["sm_arch"] = int(sm_match.group(1))
    return result


_RE_CUOBJ_REG = re.compile(r"\bREG\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_STACK = re.compile(r"\bSTACK\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_SHARED = re.compile(r"\b(?:SHARED|SMEM)\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_LOCAL = re.compile(r"\bLOCAL\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_CMEM = re.compile(r"\bCONSTANT(?:\[\d+\])?\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_TMEM = re.compile(r"\bTMEM\s*:\s*(\d+)\b", re.IGNORECASE)
_RE_CUOBJ_BAR = re.compile(r"\bBARRIERS?\s*:\s*(\d+)\b", re.IGNORECASE)


def parse_cuobjdump_resources(text: str) -> dict[str, int]:
    """Parse `cuobjdump --dump-resource-usage` output (`REG:N STACK:M SHARED:K LOCAL:L`)."""
    return {
        "n_regs": max((int(m.group(1)) for m in _RE_CUOBJ_REG.finditer(text)), default=0),
        "stack_frame_bytes": max((int(m.group(1)) for m in _RE_CUOBJ_STACK.finditer(text)), default=0),
        "shared_bytes": max((int(m.group(1)) for m in _RE_CUOBJ_SHARED.finditer(text)), default=0),
        "local_bytes": sum(int(m.group(1)) for m in _RE_CUOBJ_LOCAL.finditer(text)),
        "cmem_bytes": sum(int(m.group(1)) for m in _RE_CUOBJ_CMEM.finditer(text)),
        "tmem_bytes": max((int(m.group(1)) for m in _RE_CUOBJ_TMEM.finditer(text)), default=0),
        "barriers": max((int(m.group(1)) for m in _RE_CUOBJ_BAR.finditer(text)), default=0),
    }


# SASS instruction matching
_RE_SASS_ADDR_PREFIX = re.compile(r"^\s*(?:/\*\s*[0-9a-fA-F]+\s*\*/|0x[0-9a-fA-F]+:)\s*")
_RE_SASS_PRED = re.compile(r"^@!?U?P\d+T?\s+|^@!?PT\s+")
_RE_SASS_OPCODE = re.compile(r"^([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)\b")
_RE_SASS_STALL_CTRL = re.compile(r"(?<=:)\s*S(\d{1,2})\b|\bstall\s*[:=]\s*(\d+)\b", re.IGNORECASE)
_RE_SASS_HEADER_PREFIX = re.compile(
    r"^\s*(?:Fatbin|code\s+for|Function\s*:|arch\s*=|\.|//|#|-+|=+|Resource\s+usage)",
    re.IGNORECASE,
)

_SASS_TENSOR_CORE_BASES: frozenset[str] = frozenset(
    {
        "HMMA",
        "IMMA",
        "DMMA",
        "BMMA",
        "QMMA",
        "GMMA",
        "WGMMA",
        "HGMMA",
        "QGMMA",
        "IGMMA",
        "BGMMA",
        "UTCMMA",
        "UTCHMMA",
        "UTCQMMA",
        "UTCIMMA",
        "UTCOMMA",
        "TCGEN05",
    }
)
_SASS_FFMA_BASES: frozenset[str] = frozenset({"FFMA", "FADD", "HFMA2", "HADD2", "DFMA", "DADD"})
_SASS_BARRIER_BASES: frozenset[str] = frozenset(
    {"BAR", "BSYNC", "WARPSYNC", "MEMBAR", "FENCE", "DEPBAR", "SYNCS"}
)
_SASS_NON_OPCODE_WORDS: frozenset[str] = frozenset(
    {"FUNCTION", "FATBIN", "CODE", "COMMON", "GLOBAL", "CONSTANT", "SHARED", "LOCAL", "REG", "STACK"}
)


def parse_sass_features(sass_text: str) -> dict[str, Any]:
    """Extract instruction mix, spill counts, vectorization, Tensor Core ops, and stall proxy from SASS."""
    total_insts = 0
    stl_ldl_count = 0
    ldg128_count = 0
    ldg_narrow_count = 0
    tensor_core_count = 0
    ffma_count = 0
    barrier_count = 0
    total_stalls = 0.0
    explicit_stall_lines = 0

    for raw_line in sass_text.splitlines():
        line = raw_line.strip()
        if not line or _RE_SASS_HEADER_PREFIX.match(line):
            continue
        if line.endswith(":") and ";" not in line:
            continue

        # Check for address prefix (`/*0010*/` or `0x0010:`)
        has_addr = False
        m_addr = _RE_SASS_ADDR_PREFIX.match(line)
        if m_addr:
            has_addr = True
            body = line[m_addr.end() :].lstrip()
        else:
            body = line

        # Skip dual-issue braces `{ ... }` wrapper if present
        if body.startswith("{") or body.startswith("}"):
            body = body.lstrip("{} ").strip()

        # Strip optional predicate `@P0` / `@!P1`
        m_pred = _RE_SASS_PRED.match(body)
        if m_pred:
            body = body[m_pred.end() :].lstrip()

        m_op = _RE_SASS_OPCODE.match(body)
        if not m_op:
            continue

        opcode = m_op.group(1)
        base = opcode.split(".", 1)[0]
        mods = set(opcode.split(".")[1:])

        # Guard against non-SASS uppercase metadata lines if there's no addr prefix or `;`
        if not has_addr and ";" not in raw_line:
            if base in _SASS_NON_OPCODE_WORDS or ":" in body.split()[0]:
                continue

        total_insts += 1

        # Classify instruction category & fallback latency weight
        is_spill = base in {"STL", "LDL"}
        is_async_vec = base in {"LDGSTS", "UTMALDG", "UTMASTG", "CP_ASYNC"} or base.startswith("UTMA")
        is_ldg_stg = base in {"LDG", "STG"}
        is_vec_128 = is_async_vec or (is_ldg_stg and bool(mods & {"128", "256"}))
        is_narrow_ldg = is_ldg_stg and not (mods & {"128", "256"})
        is_tc = (
            base in _SASS_TENSOR_CORE_BASES
            or (base.startswith("UTC") and "MMA" in base)
            or base.endswith("MMA")
        )
        is_ffma = base in _SASS_FFMA_BASES
        is_barrier = base in _SASS_BARRIER_BASES

        if is_spill:
            stl_ldl_count += 1
            default_stall = 28.0
        elif is_vec_128:
            ldg128_count += 1
            default_stall = 8.0
        elif is_narrow_ldg:
            ldg_narrow_count += 1
            default_stall = 14.0
        elif is_tc:
            tensor_core_count += 1
            default_stall = 12.0
        elif is_barrier:
            barrier_count += 1
            default_stall = 16.0
        elif is_ffma:
            ffma_count += 1
            default_stall = 2.0
        elif base in {"LDS", "STS"}:
            default_stall = 6.0
        elif base == "MUFU":
            default_stall = 8.0
        elif base == "NOP":
            default_stall = 1.0
        else:
            default_stall = 2.0

        # Check explicit nvdisasm -c stall hint if present
        stall_match = _RE_SASS_STALL_CTRL.search(raw_line)
        if stall_match:
            val_str = stall_match.group(1) if stall_match.group(1) is not None else stall_match.group(2)
            total_stalls += float(int(val_str))
            explicit_stall_lines += 1
        else:
            total_stalls += default_stall

    avg_stall = (total_stalls / total_insts) if total_insts > 0 else 0.0
    ldg_total = ldg128_count + ldg_narrow_count
    vec_ratio = (ldg128_count / ldg_total) if ldg_total > 0 else 1.0

    return {
        "sass_total_insts": total_insts,
        "sass_stl_ldl_count": stl_ldl_count,
        "sass_ldg128_count": ldg128_count,
        "sass_ldg_narrow_count": ldg_narrow_count,
        "sass_tensor_core_count": tensor_core_count,
        "sass_ffma_count": ffma_count,
        "sass_barrier_count": barrier_count,
        "sass_static_stall_proxy": round(avg_stall, 4),
        "sass_total_stall_cycles": round(total_stalls, 4),
        "sass_vectorized_ratio": round(vec_ratio, 4),
        "has_explicit_stall_hints": explicit_stall_lines > 0,
    }


_RE_TTGIR_CONVERT = re.compile(r"\b(?:ttg|triton_gpu)\.convert_layout\b")
_RE_TTGIR_ASYNC_COPY = re.compile(r"\b(?:ttg|triton_gpu)\.async_copy\w*\b")
_RE_TTGIR_ASYNC_TMA = re.compile(r"\b(?:ttng|triton_nvidia_gpu)\.async_tma\w*\b")
_RE_TTGIR_DOT = re.compile(r"\b(?:(?:ttg|triton_gpu)\.dot_op|tt\.dot)\b")
_RE_TTGIR_WGMMA = re.compile(r"\b(?:ttng|triton_nvidia_gpu)\.warp_group_dot\b")
_RE_TTGIR_TCGEN5 = re.compile(r"\b(?:ttng|triton_nvidia_gpu)\.tc_gen5_mma\b")
_RE_TTGIR_SHARED = re.compile(r'"?(?:ttg|triton_gpu)\.shared"?\s*=\s*(\d+)')
_RE_TTGIR_TMEM = re.compile(r'"?(?:ttg|ttng|triton_nvidia_gpu)\.tensor_memory_size"?\s*=\s*(\d+)')


def parse_ttgir_features(ttgir_text: str) -> dict[str, int]:
    """Parse Triton TTGIR / TritonNvidiaGPU MLIR features."""
    convert_layout = len(_RE_TTGIR_CONVERT.findall(ttgir_text))
    async_copy = len(_RE_TTGIR_ASYNC_COPY.findall(ttgir_text))
    async_tma = len(_RE_TTGIR_ASYNC_TMA.findall(ttgir_text))
    dot_op = len(_RE_TTGIR_DOT.findall(ttgir_text))
    wg_dot = len(_RE_TTGIR_WGMMA.findall(ttgir_text))
    tc_gen5 = len(_RE_TTGIR_TCGEN5.findall(ttgir_text))
    shared_bytes = max((int(m.group(1)) for m in _RE_TTGIR_SHARED.finditer(ttgir_text)), default=0)
    tmem_bytes = max((int(m.group(1)) for m in _RE_TTGIR_TMEM.finditer(ttgir_text)), default=0)

    return {
        "ttgir_convert_layout_count": convert_layout,
        "ttgir_async_copy_count": async_copy,
        "ttgir_async_tma_count": async_tma,
        "ttgir_async_total_count": async_copy + async_tma,
        "ttgir_dot_op_count": dot_op,
        "ttgir_warp_group_dot_count": wg_dot,
        "ttgir_tc_gen5_mma_count": tc_gen5,
        "ttgir_shared_bytes": shared_bytes,
        "ttgir_tensor_memory_bytes": tmem_bytes,
    }


# ---------------------------------------------------------------------------
# Artifact aggregation & optional CPU-only Triton / CUDA compilation wrappers
# ---------------------------------------------------------------------------


def _read_text_or_path(value: str | Path | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value.read_text(encoding="utf-8")
    return value


def _extract_cubin_metrics(cubin_path: Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Run optional `cuobjdump` / `nvdisasm` on a compiled cubin on CPU."""
    cuobj_res: dict[str, int] = {}
    sass_res: dict[str, Any] = {}

    cuobjdump = shutil.which("cuobjdump")
    nvdisasm = shutil.which("nvdisasm")

    if cuobjdump:
        proc = subprocess.run(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            cuobj_res = parse_cuobjdump_resources(proc.stdout)

    if nvdisasm:
        proc = subprocess.run(
            [nvdisasm, "-c", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            sass_res = parse_sass_features(proc.stdout)

    if not sass_res and cuobjdump:
        proc = subprocess.run(
            [cuobjdump, "-sass", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            sass_res = parse_sass_features(proc.stdout)

    return cuobj_res, sass_res


def analyze_kernel_artifacts(
    hardware: HardwareSpec,
    *,
    kernel_name: str = "kernel",
    ptxas_text: str | Path | None = None,
    cuobjdump_text: str | Path | None = None,
    sass_text: str | Path | None = None,
    ttgir_text: str | Path | None = None,
    n_regs: int | None = None,
    shared_bytes: int | None = None,
    tmem_bytes: int | None = None,
    stack_frame_bytes: int | None = None,
    spill_stores_bytes: int | None = None,
    spill_loads_bytes: int | None = None,
    threads_per_block: int = 256,
    grid_size: int | None = None,
    compile_error: str | None = None,
    source_mode: str = "artifacts",
) -> KernelCompileMetrics:
    """Build `KernelCompileMetrics` from any combination of PTXAS/cuobjdump/SASS/TTGIR artifacts."""
    ptxas_raw = _read_text_or_path(ptxas_text)
    cuobj_raw = _read_text_or_path(cuobjdump_text)
    sass_raw = _read_text_or_path(sass_text)
    ttgir_raw = _read_text_or_path(ttgir_text)

    ptxas = parse_ptxas_verbose(ptxas_raw) if ptxas_raw else {}
    cuobj = parse_cuobjdump_resources(cuobj_raw) if cuobj_raw else {}
    sass = parse_sass_features(sass_raw) if sass_raw else {}
    ttgir = parse_ttgir_features(ttgir_raw) if ttgir_raw else {}

    eff_regs = n_regs if n_regs is not None else (ptxas.get("n_regs") or cuobj.get("n_regs") or None)
    eff_shared = (
        shared_bytes
        if shared_bytes is not None
        else (ptxas.get("shared_bytes") or cuobj.get("shared_bytes") or ttgir.get("ttgir_shared_bytes") or 0)
    )
    eff_tmem = (
        tmem_bytes
        if tmem_bytes is not None
        else (ptxas.get("tmem_bytes") or cuobj.get("tmem_bytes") or ttgir.get("ttgir_tensor_memory_bytes") or 0)
    )
    eff_stack = (
        stack_frame_bytes
        if stack_frame_bytes is not None
        else (ptxas.get("stack_frame_bytes") or cuobj.get("stack_frame_bytes") or 0)
    )
    eff_spill_st = spill_stores_bytes if spill_stores_bytes is not None else ptxas.get("spill_stores_bytes", 0)
    eff_spill_ld = spill_loads_bytes if spill_loads_bytes is not None else ptxas.get("spill_loads_bytes", 0)
    # If only cuobjdump LOCAL bytes is present with no explicit ptxas spill counts, treat non-zero local as spill load+store proxy
    if eff_spill_st == 0 and eff_spill_ld == 0 and cuobj.get("local_bytes", 0) > 0:
        eff_spill_st = cuobj["local_bytes"]
        eff_spill_ld = cuobj["local_bytes"]

    if compile_error:
        occ = OccupancyResult(
            sm_arch=hardware.sm_arch,
            active_blocks_per_sm=0,
            active_warps_per_sm=0,
            max_warps_per_sm=hardware.max_warps_per_sm,
            theoretical_occupancy=0.0,
            limiting_factor="invalid",
            waves=None,
            wave_efficiency=None,
        )
    else:
        occ = compute_occupancy(
            hardware,
            regs_per_thread=eff_regs,
            smem_bytes=eff_shared,
            threads_per_block=threads_per_block,
            grid_size=grid_size,
        )

    return KernelCompileMetrics(
        kernel_name=kernel_name,
        sm_arch=hardware.sm_arch,
        n_regs=eff_regs,
        spill_stores_bytes=eff_spill_st,
        spill_loads_bytes=eff_spill_ld,
        stack_frame_bytes=eff_stack,
        shared_bytes=eff_shared,
        tmem_bytes=eff_tmem,
        threads_per_block=threads_per_block,
        occupancy=occ,
        sass_total_insts=int(sass.get("sass_total_insts", 0)),
        sass_stl_ldl_count=int(sass.get("sass_stl_ldl_count", 0)),
        sass_ldg128_count=int(sass.get("sass_ldg128_count", 0)),
        sass_ldg_narrow_count=int(sass.get("sass_ldg_narrow_count", 0)),
        sass_tensor_core_count=int(sass.get("sass_tensor_core_count", 0)),
        sass_ffma_count=int(sass.get("sass_ffma_count", 0)),
        sass_barrier_count=int(sass.get("sass_barrier_count", 0)),
        sass_static_stall_proxy=float(sass.get("sass_static_stall_proxy", 0.0)),
        ttgir_convert_layout_count=int(ttgir.get("ttgir_convert_layout_count", 0)),
        ttgir_async_tma_count=int(ttgir.get("ttgir_async_total_count", 0)),
        compile_error=compile_error,
        source_mode=source_mode,
        has_ttgir=bool(ttgir_raw and ttgir_raw.strip()),
        has_spill_counts=bool(
            spill_stores_bytes is not None or spill_loads_bytes is not None
            or _RE_PTXAS_SPILL_ST.search(ptxas_raw or "") or _RE_PTXAS_SPILL_LD.search(ptxas_raw or "")
            or _RE_CUOBJ_LOCAL.search(cuobj_raw or "")
        ),
        has_shared_bytes=bool(
            shared_bytes is not None or _RE_PTXAS_SMEM.search(ptxas_raw or "")
            or _RE_CUOBJ_SHARED.search(cuobj_raw or "") or ttgir.get("ttgir_shared_bytes")
        ),
    )


def compile_triton_cpu(
    kernel_fn: Any,
    signature: dict[str, str],
    hardware: HardwareSpec,
    *,
    constants: dict[str, Any] | None = None,
    num_warps: int = 4,
    num_stages: int = 3,
    grid_size: int | None = None,
    kernel_name: str | None = None,
    raise_on_missing: bool = False,
) -> KernelCompileMetrics:
    """Compile a Triton `@triton.jit` kernel on a CPU-only host via `triton.compile(ASTSource, GPUTarget)`.

    Installs a lightweight mock `DriverBase` when no CUDA driver is active (Triton #6150).
    Returns `KernelCompileMetrics` with `compile_error="triton_unavailable: ..."` (or raises
    `RuntimeError("triton_unavailable")` if `raise_on_missing=True`) when Triton is not installed.
    """
    name = kernel_name or getattr(kernel_fn, "__name__", "triton_kernel")
    threads_per_block = max(32, num_warps * 32)
    try:
        import triton  # type: ignore[import-not-found]
        from triton.backends.compiler import GPUTarget  # type: ignore[import-not-found]
        from triton.compiler import ASTSource  # type: ignore[import-not-found]
        from triton.runtime.driver import DriverBase, driver  # type: ignore[import-not-found]
    except ImportError as exc:
        if raise_on_missing:
            raise RuntimeError("triton_unavailable") from exc
        return analyze_kernel_artifacts(
            hardware,
            kernel_name=name,
            threads_per_block=threads_per_block,
            grid_size=grid_size,
            compile_error=f"triton_unavailable: {exc}",
            source_mode="triton_cpu",
        )

    class _CpuOnlyMockDriver(DriverBase):
        @staticmethod
        def is_active() -> bool:
            return True

        def get_current_target(self) -> Any:
            return GPUTarget("cuda", hardware.sm_arch, 32)

        def get_current_device(self) -> int:
            return 0

        def get_device_properties(self, device: int = 0) -> dict[str, Any]:
            return {
                "max_shared_mem": hardware.max_smem_per_block_bytes,
                "max_num_regs": hardware.max_regs_per_sm,
                "multiprocessor_count": hardware.num_sms,
                "warpSize": 32,
            }

        def map_python_to_cpp_type(self, ty: str) -> str:
            return ty

        def get_active_torch_device(self) -> Any:
            return None

        def get_benchmarker(self) -> Any:
            return None

        def get_empty_cache_for_benchmark(self) -> Any:
            return None

    prev_driver = None
    installed_mock = False
    try:
        try:
            prev_driver = driver.active
        except Exception:
            driver.set_active(_CpuOnlyMockDriver())
            installed_mock = True

        target = GPUTarget("cuda", hardware.sm_arch, 32)
        ast_sig = inspect.signature(ASTSource.__init__)
        src_kwargs: dict[str, Any] = {"fn": kernel_fn, "signature": signature}
        if "constexprs" in ast_sig.parameters:
            src_kwargs["constexprs"] = constants or {}
        elif "constants" in ast_sig.parameters:
            src_kwargs["constants"] = constants or {}
        src = ASTSource(**src_kwargs)

        compiled = triton.compile(
            src,
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        meta = getattr(compiled, "metadata", None)
        asm = getattr(compiled, "asm", {}) or {}
        ttgir_text = asm.get("ttgir", "")
        cubin_bytes = asm.get("cubin")

        cuobj_res: dict[str, int] = {}
        sass_res: dict[str, Any] = {}
        if isinstance(cubin_bytes, bytes | bytearray) and cubin_bytes:
            with tempfile.TemporaryDirectory(prefix="gpu_s1_triton_") as tmpdir:
                cubin_path = Path(tmpdir) / f"{name}.cubin"
                cubin_path.write_bytes(bytes(cubin_bytes))
                cuobj_res, sass_res = _extract_cubin_metrics(cubin_path)

        n_regs = int(getattr(meta, "n_regs", 0) or cuobj_res.get("n_regs", 0)) or None
        n_spills = int(getattr(meta, "n_spills", 0) or 0)
        shared_bytes = int(getattr(meta, "shared", 0) or cuobj_res.get("shared_bytes", 0))
        tmem_bytes = int(getattr(meta, "tmem_size", 0) or cuobj_res.get("tmem_bytes", 0))
        eff_warps = int(getattr(meta, "num_warps", num_warps) or num_warps)
        eff_threads = eff_warps * 32

        ttgir_feats = parse_ttgir_features(ttgir_text) if isinstance(ttgir_text, str) and ttgir_text else {}
        occ = compute_occupancy(
            hardware,
            regs_per_thread=n_regs,
            smem_bytes=shared_bytes,
            threads_per_block=eff_threads,
            grid_size=grid_size,
        )
        return KernelCompileMetrics(
            kernel_name=name,
            sm_arch=hardware.sm_arch,
            n_regs=n_regs,
            spill_stores_bytes=n_spills * 4,
            spill_loads_bytes=n_spills * 4,
            stack_frame_bytes=int(cuobj_res.get("stack_frame_bytes", 0)),
            shared_bytes=shared_bytes,
            tmem_bytes=tmem_bytes,
            threads_per_block=eff_threads,
            occupancy=occ,
            sass_total_insts=int(sass_res.get("sass_total_insts", 0)),
            sass_stl_ldl_count=int(sass_res.get("sass_stl_ldl_count", 0)),
            sass_ldg128_count=int(sass_res.get("sass_ldg128_count", 0)),
            sass_ldg_narrow_count=int(sass_res.get("sass_ldg_narrow_count", 0)),
            sass_tensor_core_count=int(sass_res.get("sass_tensor_core_count", 0)),
            sass_ffma_count=int(sass_res.get("sass_ffma_count", 0)),
            sass_barrier_count=int(sass_res.get("sass_barrier_count", 0)),
            sass_static_stall_proxy=float(sass_res.get("sass_static_stall_proxy", 0.0)),
            ttgir_convert_layout_count=int(ttgir_feats.get("ttgir_convert_layout_count", 0)),
            ttgir_async_tma_count=int(ttgir_feats.get("ttgir_async_total_count", 0)),
            compile_error=None,
            source_mode="triton_cpu",
            has_ttgir=bool(ttgir_text),
            has_spill_counts=getattr(meta, "n_spills", None) is not None,
        )
    except Exception as exc:
        # Driver, signature and metadata errors do not prove a kernel compilation failure.
        kind = "triton_compile_error" if type(exc).__name__ in (
            "CompilationError", "CompileTimeAssertionFailure", "OutOfResources",
        ) else "triton_unavailable"
        return analyze_kernel_artifacts(
            hardware,
            kernel_name=name,
            threads_per_block=threads_per_block,
            grid_size=grid_size,
            compile_error=f"{kind}: {type(exc).__name__}: {exc}",
            source_mode="triton_cpu",
        )
    finally:
        if installed_mock:
            driver.set_active(prev_driver)


def compile_cuda_cpu(
    source: str | Path,
    hardware: HardwareSpec,
    *,
    threads_per_block: int = 256,
    grid_size: int | None = None,
    kernel_name: str | None = None,
    extra_nvcc_flags: Sequence[str] = (),
    sm_suffix: str = "",
    raise_on_missing: bool = False,
) -> KernelCompileMetrics:
    """Compile a CUDA `.cu` source on CPU via `nvcc -cubin -Xptxas=-v` + optional `cuobjdump`/`nvdisasm`."""
    name = kernel_name or (source.stem if isinstance(source, Path) else "cuda_kernel")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        if raise_on_missing:
            raise RuntimeError("nvcc_unavailable")
        return analyze_kernel_artifacts(
            hardware,
            kernel_name=name,
            threads_per_block=threads_per_block,
            grid_size=grid_size,
            compile_error="nvcc_unavailable: nvcc not found on PATH",
            source_mode="cuda_cpu",
        )

    with tempfile.TemporaryDirectory(prefix="gpu_s1_cuda_") as tmpdir:
        tmp = Path(tmpdir)
        if isinstance(source, Path):
            cu_path = source
        else:
            cu_path = tmp / f"{name}.cu"
            cu_path.write_text(source, encoding="utf-8")
        cubin_path = tmp / f"{name}.cubin"

        arch_flag = f"-arch=sm_{hardware.sm_arch}{sm_suffix}"
        cmd = [nvcc, "-cubin", arch_flag, "-Xptxas=-v", *extra_nvcc_flags, str(cu_path), "-o", str(cubin_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined_out = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0 or not cubin_path.exists():
            return analyze_kernel_artifacts(
                hardware,
                kernel_name=name,
                threads_per_block=threads_per_block,
                grid_size=grid_size,
                compile_error=f"nvcc_compile_error: {combined_out[:500]}",
                source_mode="cuda_cpu",
            )

        ptxas_res = parse_ptxas_verbose(combined_out)
        cuobj_res, sass_res = _extract_cubin_metrics(cubin_path)
        n_regs = ptxas_res.get("n_regs") or cuobj_res.get("n_regs") or None
        shared_bytes = ptxas_res.get("shared_bytes") or cuobj_res.get("shared_bytes") or 0
        tmem_bytes = ptxas_res.get("tmem_bytes") or cuobj_res.get("tmem_bytes") or 0
        stack_bytes = ptxas_res.get("stack_frame_bytes") or cuobj_res.get("stack_frame_bytes") or 0
        spill_st = ptxas_res.get("spill_stores_bytes", 0)
        spill_ld = ptxas_res.get("spill_loads_bytes", 0)

        occ = compute_occupancy(
            hardware,
            regs_per_thread=n_regs,
            smem_bytes=shared_bytes,
            threads_per_block=threads_per_block,
            grid_size=grid_size,
        )
        return KernelCompileMetrics(
            kernel_name=name,
            sm_arch=hardware.sm_arch,
            n_regs=n_regs,
            spill_stores_bytes=spill_st,
            spill_loads_bytes=spill_ld,
            stack_frame_bytes=stack_bytes,
            shared_bytes=shared_bytes,
            tmem_bytes=tmem_bytes,
            threads_per_block=threads_per_block,
            occupancy=occ,
            sass_total_insts=int(sass_res.get("sass_total_insts", 0)),
            sass_stl_ldl_count=int(sass_res.get("sass_stl_ldl_count", 0)),
            sass_ldg128_count=int(sass_res.get("sass_ldg128_count", 0)),
            sass_ldg_narrow_count=int(sass_res.get("sass_ldg_narrow_count", 0)),
            sass_tensor_core_count=int(sass_res.get("sass_tensor_core_count", 0)),
            sass_ffma_count=int(sass_res.get("sass_ffma_count", 0)),
            sass_barrier_count=int(sass_res.get("sass_barrier_count", 0)),
            sass_static_stall_proxy=float(sass_res.get("sass_static_stall_proxy", 0.0)),
            compile_error=None,
            source_mode="cuda_cpu",
            has_spill_counts=bool(_RE_PTXAS_SPILL_ST.search(combined_out)),
        )


# ---------------------------------------------------------------------------
# Tier A/B/C kernel comparison & artifact audit
# ---------------------------------------------------------------------------


def _is_toolchain_unavailable(err: str | None) -> bool:
    if not err:
        return False
    return err.startswith("triton_unavailable") or err.startswith("nvcc_unavailable")


def compare_kernel_metrics(
    parent: KernelCompileMetrics,
    candidate: KernelCompileMetrics,
    *,
    hotspot_family: str = "other",
    hotspot_share: float | None = None,
) -> CompilerAuditReport:
    """Compare parent vs candidate `KernelCompileMetrics` with honest Tier A/B/C policy."""
    def terminal(reason: str, *, failed: bool = False) -> CompilerAuditReport:
        hard = (reason,) if failed else ()
        return CompilerAuditReport(
            parent=parent, candidate=candidate,
            overlay=OpDeltaOverlay(source="compiler_audit", hotspot_family=hotspot_family,
                                   hotspot_share=hotspot_share, cliff_reasons=hard),
            tier="tier_a_cliff" if failed else "unclassified",
            advice="regression" if failed else "unknown", reason=reason, cliff_reasons=hard,
        )

    if _is_toolchain_unavailable(parent.compile_error) or _is_toolchain_unavailable(candidate.compile_error):
        return terminal("compiler_toolchain_unavailable")
    if parent.compile_error or parent.occupancy.limiting_factor == "invalid":
        return terminal("invalid_parent_kernel")
    if parent.occupancy.limiting_factor in ("registers", "shared_memory", "warps") and not parent.occupancy.active_blocks_per_sm:
        return terminal("parent_out_of_resources")

    parent_built = (
        parent.n_regs is not None or parent.sass_total_insts > 0
        or parent.source_mode in ("cuda_cpu", "triton_cpu")
    )
    if candidate.compile_error:
        if not parent_built:
            return terminal("missing_parent_kernel_evidence")
        return terminal(f"compile_error:{candidate.compile_error}", failed=True)
    if candidate.occupancy.active_blocks_per_sm == 0 and candidate.occupancy.limiting_factor in (
        "registers", "shared_memory", "warps",
    ):
        if not parent_built:
            return terminal("missing_parent_kernel_evidence")
        return terminal(f"out_of_resources:{candidate.occupancy.limiting_factor}", failed=True)

    # Missing observations cannot be interpreted as zero registers, no spills, or lost TMA.
    def evidence(m: KernelCompileMetrics) -> tuple[bool, ...]:
        return (m.n_regs is not None, m.has_shared_bytes, m.has_spill_counts,
                m.sass_total_insts > 0, m.has_ttgir, m.occupancy.waves is not None)

    if evidence(parent) != evidence(candidate) or parent.sm_arch != candidate.sm_arch:
        return terminal("incomparable_kernel_artifacts")
    if not (parent.n_regs is not None or parent.has_spill_counts or parent.sass_total_insts or parent.has_ttgir):
        return terminal("missing_kernel_artifacts")
    if candidate.occupancy.limiting_factor == "invalid":
        return terminal("invalid_candidate_kernel")

    p_spill_bytes = parent.spill_stores_bytes + parent.spill_loads_bytes
    c_spill_bytes = candidate.spill_stores_bytes + candidate.spill_loads_bytes
    p_stl_ldl = parent.sass_stl_ldl_count
    c_stl_ldl = candidate.sass_stl_ldl_count
    p_occ = parent.occupancy.theoretical_occupancy
    c_occ = candidate.occupancy.theoretical_occupancy
    p_we = parent.occupancy.wave_efficiency
    c_we = candidate.occupancy.wave_efficiency

    p_ldg_total = parent.sass_ldg128_count + parent.sass_ldg_narrow_count
    c_ldg_total = candidate.sass_ldg128_count + candidate.sass_ldg_narrow_count
    p_vec_ratio = (parent.sass_ldg128_count / p_ldg_total) if p_ldg_total > 0 else None
    c_vec_ratio = (candidate.sass_ldg128_count / c_ldg_total) if c_ldg_total > 0 else None

    p_waves, c_waves = parent.occupancy.waves, candidate.occupancy.waves
    if p_waves and c_waves and p_we and c_we:
        # A grid smaller than one wave cannot exploit additional resident blocks.
        p_occ *= min(1.0, p_we * p_waves)
        c_occ *= min(1.0, c_we * c_waves)

    risks: list[str] = []
    runnable_penalties: list[float] = []

    # 2. New or >= 2x register spills (PTXAS bytes or SASS STL/LDL)
    new_or_2x_bytes = (p_spill_bytes == 0 and c_spill_bytes > 0) or (
        p_spill_bytes > 0 and c_spill_bytes >= 2 * p_spill_bytes and (c_spill_bytes - p_spill_bytes) >= 8
    )
    new_or_2x_sass = (p_stl_ldl == 0 and c_stl_ldl > 0) or (
        p_stl_ldl > 0 and c_stl_ldl >= 2 * p_stl_ldl
    )
    if new_or_2x_bytes or new_or_2x_sass:
        risks.append(
            f"register_spills:bytes={p_spill_bytes}->{c_spill_bytes},stl_ldl={p_stl_ldl}->{c_stl_ldl}"
        )
        spill_pen = 1.0 + min(
            1.5,
            0.20
            + 0.005 * max(0, c_spill_bytes - p_spill_bytes)
            + 0.04 * max(0, c_stl_ldl - p_stl_ldl),
        )
        runnable_penalties.append(spill_pen)

    # 3. Occupancy cliff (>= 25% relative drop)
    if p_occ > 0.0 and candidate.occupancy.active_blocks_per_sm > 0:
        occ_rel_drop = (p_occ - c_occ) / p_occ
        if occ_rel_drop >= 0.25 - 1e-9:
            risks.append(
                f"occupancy_cliff:{p_occ:.3f}->{c_occ:.3f} (-{occ_rel_drop * 100:.1f}%, limit={candidate.occupancy.limiting_factor})"
            )
            runnable_penalties.append(1.0 + min(1.0, 0.6 * occ_rel_drop))

    # 4. Severe wave-quantization cliff (>= 20% wave_efficiency loss)
    if p_waves and c_waves and c_waves > p_waves and p_we and c_we:
        wave_rel_drop = (p_we - c_we) / p_we
        if wave_rel_drop >= 0.20 - 1e-9:
            risks.append(
                f"wave_quantization_cliff:{p_we:.3f}->{c_we:.3f} (waves={parent.occupancy.waves}->{candidate.occupancy.waves})"
            )
            runnable_penalties.append(min(2.5, max(1.20, p_we / c_we)))

    # 5. Vectorization drop (LDG.E.128 ratio drops sharply while narrow LDG spikes)
    if p_vec_ratio is not None and c_vec_ratio is not None:
        if (
            p_vec_ratio >= 0.50
            and (p_vec_ratio - c_vec_ratio) >= 0.35
            and candidate.sass_ldg_narrow_count > parent.sass_ldg_narrow_count
        ):
            risks.append(
                f"vectorization_drop:ldg128_ratio={p_vec_ratio:.2f}->{c_vec_ratio:.2f},"
                f"narrow={parent.sass_ldg_narrow_count}->{candidate.sass_ldg_narrow_count}"
            )
            runnable_penalties.append(1.0 + min(1.5, 0.8 * (p_vec_ratio - c_vec_ratio)))

    # 6. Tensor Core fallback (HMMA/WGMMA/UTCMMA -> 0 while FFMA jumps)
    if (
        parent.sass_tensor_core_count > 0
        and candidate.sass_tensor_core_count == 0
        and candidate.sass_ffma_count > parent.sass_ffma_count
    ):
        risks.append(
            f"tensor_core_fallback:mma={parent.sass_tensor_core_count}->0,"
            f"ffma={parent.sass_ffma_count}->{candidate.sass_ffma_count}"
        )
        runnable_penalties.append(3.0)

    # 7. TTGIR async TMA drop (TMA/async_copy completely disappears)
    if parent.ttgir_async_tma_count > 0 and candidate.ttgir_async_tma_count == 0:
        risks.append(
            f"ttgir_async_tma_dropped:{parent.ttgir_async_tma_count}->0"
        )
        runnable_penalties.append(1.25)

    tier: Tier
    advice: Advice
    reason: str
    runtime_mult = 1.0

    if risks:
        tier = "tier_b_coarse"
        advice = "regression"
        reason = "; ".join(risks)
        dominant = max(runnable_penalties)
        secondary = sum(p - 1.0 for p in runnable_penalties) - (dominant - 1.0)
        runtime_mult = max(1.05, min(4.5, dominant + 0.25 * secondary))
    else:
        win_reasons: list[str] = []
        gain_mult = 1.0

        # Eliminated register spills
        if (p_spill_bytes > 0 and c_spill_bytes == 0) or (p_stl_ldl > 0 and c_stl_ldl == 0):
            win_reasons.append(
                f"eliminated_register_spills:bytes={p_spill_bytes}->0,stl_ldl={p_stl_ldl}->0"
            )
            gain_mult *= max(
                0.55,
                1.0 / (1.0 + 0.20 + 0.005 * p_spill_bytes + 0.04 * p_stl_ldl),
            )

        # Major occupancy improvement (>= 45% relative increase, e.g. doubling)
        if p_occ > 0.0:
            occ_rel_gain = (c_occ - p_occ) / p_occ
            if occ_rel_gain >= 0.45 - 1e-9:
                win_reasons.append(f"occupancy_gain:{p_occ:.3f}->{c_occ:.3f} (+{occ_rel_gain * 100:.1f}%)")
                gain_mult *= max(0.60, 1.0 / (1.0 + 0.5 * occ_rel_gain))

        # Wave-quantization improvement (>= 25% relative efficiency gain)
        if p_waves and c_waves and c_waves < p_waves and p_we and c_we:
            wave_rel_gain = (c_we - p_we) / p_we
            if wave_rel_gain >= 0.25 - 1e-9:
                win_reasons.append(f"wave_efficiency_gain:{p_we:.3f}->{c_we:.3f}")
                gain_mult *= max(0.55, p_we / c_we)

        # Vectorization upgrade (narrow LDG -> LDG.E.128)
        if p_vec_ratio is not None and c_vec_ratio is not None:
            if (
                c_vec_ratio >= 0.50
                and (c_vec_ratio - p_vec_ratio) >= 0.35
                and candidate.sass_ldg128_count > parent.sass_ldg128_count
            ):
                win_reasons.append(
                    f"vectorization_upgrade:ldg128_ratio={p_vec_ratio:.2f}->{c_vec_ratio:.2f}"
                )
                gain_mult *= max(0.55, 1.0 / (1.0 + 0.8 * (c_vec_ratio - p_vec_ratio)))

        # Tensor Core adoption (scalar FFMA -> HMMA/WGMMA/UTCMMA)
        if (
            parent.sass_tensor_core_count == 0
            and candidate.sass_tensor_core_count > 0
            and parent.sass_ffma_count > 0
        ):
            win_reasons.append(
                f"tensor_core_enabled:mma=0->{candidate.sass_tensor_core_count}"
            )
            gain_mult *= 0.35

        # TTGIR async TMA adoption
        if parent.ttgir_async_tma_count == 0 and candidate.ttgir_async_tma_count > 0:
            win_reasons.append(f"ttgir_async_tma_enabled:0->{candidate.ttgir_async_tma_count}")
            gain_mult *= 0.85

        if win_reasons:
            tier = "tier_b_coarse"
            advice = "improvement"
            reason = "; ".join(win_reasons)
            runtime_mult = max(0.25, min(0.95, gain_mult))
        else:
            tier = "tier_c_microarch"
            advice = "unknown"
            reason = "subtle_microarch_diff_requires_gpu_measurement"
            runtime_mult = 1.0

    op_multipliers: dict[str, float] = {}
    if abs(runtime_mult - 1.0) > 1e-6:
        op_multipliers[hotspot_family] = round(runtime_mult, 4)

    features: dict[str, float] = {
        "delta_spill_bytes": float(c_spill_bytes - p_spill_bytes),
        "delta_stl_ldl": float(c_stl_ldl - p_stl_ldl),
        "delta_shared_bytes": float(candidate.shared_bytes - parent.shared_bytes),
        "delta_tmem_bytes": float(candidate.tmem_bytes - parent.tmem_bytes),
        "delta_occupancy": round(c_occ - p_occ, 6),
        "delta_active_blocks": float(
            candidate.occupancy.active_blocks_per_sm - parent.occupancy.active_blocks_per_sm
        ),
        "delta_wave_efficiency": round((c_we - p_we), 6) if (p_we is not None and c_we is not None) else 0.0,
        "delta_sass_insts": float(candidate.sass_total_insts - parent.sass_total_insts),
        "delta_ldg128": float(candidate.sass_ldg128_count - parent.sass_ldg128_count),
        "delta_ldg_narrow": float(candidate.sass_ldg_narrow_count - parent.sass_ldg_narrow_count),
        "delta_tensor_core": float(candidate.sass_tensor_core_count - parent.sass_tensor_core_count),
        "delta_ffma": float(candidate.sass_ffma_count - parent.sass_ffma_count),
        "delta_barrier": float(candidate.sass_barrier_count - parent.sass_barrier_count),
        "delta_stall_proxy": round(candidate.sass_static_stall_proxy - parent.sass_static_stall_proxy, 4),
        "delta_ttgir_convert_layout": float(
            candidate.ttgir_convert_layout_count - parent.ttgir_convert_layout_count
        ),
        "delta_ttgir_async_tma": float(candidate.ttgir_async_tma_count - parent.ttgir_async_tma_count),
    }

    if parent.n_regs is not None and candidate.n_regs is not None:
        features["delta_regs"] = float(candidate.n_regs - parent.n_regs)

    overlay = OpDeltaOverlay(
        source="compiler_audit",
        op_runtime_multipliers=op_multipliers,
        hotspot_family=hotspot_family,
        hotspot_share=hotspot_share,
        features=features,
    )

    return CompilerAuditReport(
        parent=parent,
        candidate=candidate,
        overlay=overlay,
        tier=tier,
        advice=advice,
        reason=reason,
    )


def audit_kernel_artifacts(
    hardware: HardwareSpec,
    *,
    parent_ptxas: str | Path | None = None,
    candidate_ptxas: str | Path | None = None,
    parent_cuobjdump: str | Path | None = None,
    candidate_cuobjdump: str | Path | None = None,
    parent_sass: str | Path | None = None,
    candidate_sass: str | Path | None = None,
    parent_ttgir: str | Path | None = None,
    candidate_ttgir: str | Path | None = None,
    parent_overrides: dict[str, Any] | None = None,
    candidate_overrides: dict[str, Any] | None = None,
    threads_per_block: int = 256,
    parent_threads_per_block: int | None = None,
    candidate_threads_per_block: int | None = None,
    grid_size: int | None = None,
    parent_grid_size: int | None = None,
    candidate_grid_size: int | None = None,
    kernel_name: str = "kernel",
    hotspot_family: str = "other",
    hotspot_share: float | None = None,
) -> CompilerAuditReport:
    """Audit parent vs candidate kernel compiler artifacts (PTXAS/cuobjdump/SASS/TTGIR) on pure CPU."""
    p_kw = dict(parent_overrides or {})
    c_kw = dict(candidate_overrides or {})

    parent_metrics = analyze_kernel_artifacts(
        hardware,
        kernel_name=kernel_name,
        ptxas_text=parent_ptxas,
        cuobjdump_text=parent_cuobjdump,
        sass_text=parent_sass,
        ttgir_text=parent_ttgir,
        threads_per_block=parent_threads_per_block if parent_threads_per_block is not None else threads_per_block,
        grid_size=parent_grid_size if parent_grid_size is not None else grid_size,
        **p_kw,
    )
    candidate_metrics = analyze_kernel_artifacts(
        hardware,
        kernel_name=kernel_name,
        ptxas_text=candidate_ptxas,
        cuobjdump_text=candidate_cuobjdump,
        sass_text=candidate_sass,
        ttgir_text=candidate_ttgir,
        threads_per_block=(
            candidate_threads_per_block if candidate_threads_per_block is not None else threads_per_block
        ),
        grid_size=candidate_grid_size if candidate_grid_size is not None else grid_size,
        **c_kw,
    )
    return compare_kernel_metrics(
        parent_metrics,
        candidate_metrics,
        hotspot_family=hotspot_family,
        hotspot_share=hotspot_share,
    )
