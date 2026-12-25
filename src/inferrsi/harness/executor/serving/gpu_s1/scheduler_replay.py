"""S1-B: Version-decoupled CPU scheduler sandbox & virtual-clock request window replay.

Pure Python standard library only. Zero imports from vLLM, PyTorch, NumPy, or InferRSI.
Implements:
  1. InferRSI PR #1886-compatible `window_ms` virtual-clock replay.
  2. CPU-isolated candidate scheduler execution (`run_sandboxed_decisions`) using
     bubblewrap (`bwrap --unshare-all --die-with-parent --clearenv`) + POSIX `setrlimit`
     + process-group timeout reaping (`start_new_session=True` + `os.killpg`).
  3. Continuous-batching vLLM-V1-style discrete-event virtual-clock simulator
     (`SimRequest`, `ReplayMetrics`, `VirtualClockSimulator`) with PagedAttention KV block
     pool, prefix-cache LRU reuse, chunked prefill / mixed steps, preemption & recovery,
     built-in & pluggable scheduling policies, and measured host CPU scheduling overhead.
  4. Unified comparison entrypoints (`compare_scheduler_windows`,
     `compare_scheduler_policies`) and version-decoupled adapter prober
     (`probe_external_scheduler_adapter`).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .contracts import (
    CalibrationStatus,
    S1Report,
    StepCostRow,
    StepSpec,
    classify_advice,
    is_finite_number,
    is_nonnegative_finite,
    is_positive_finite,
)

PolicyFn = Callable[
    [Sequence["ScheduledRequestView"], Sequence["ScheduledRequestView"], int, int],
    tuple[list[str], list[str]],
]

BUILTIN_POLICIES = frozenset({"fcfs", "priority", "sjf", "prefill_first", "decode_first"})

_VALID_PHASES = frozenset({"prefill", "decode", "mix"})
_VALID_CALIBRATION_STATUSES = frozenset(
    {"uncalibrated_roofline", "baseline_anchored", "silicon_db", "hybrid"}
)

# Isolated runner script executed inside the sandboxed child process.
_SANDBOX_RUNNER_SCRIPT = r"""
import importlib.util
import json
import os
import resource
import sys
import time


def _apply_limit(res_id, soft, hard):
    try:
        cur_soft, cur_hard = resource.getrlimit(res_id)
    except (OSError, ValueError):
        return
    if cur_hard != resource.RLIM_INFINITY:
        hard = min(hard, cur_hard)
        soft = min(soft, hard)
    try:
        resource.setrlimit(res_id, (soft, hard))
    except (OSError, ValueError):
        pass


def main():
    if "--probe" in sys.argv:
        sys.stdout.write(json.dumps({"ready": True}, allow_nan=False))
        sys.stdout.flush()
        return

    # Save protocol output fd and redirect fd 1 -> fd 2 so candidate prints never corrupt JSON.
    result_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(payload):
        with os.fdopen(result_fd, "w", encoding="utf-8") as out:
            out.write(json.dumps(payload, allow_nan=False))
            out.flush()

    try:
        raw_input = sys.stdin.read()
        payload = json.loads(raw_input)
        candidate_path = payload["candidate_path"]
        requests = payload["requests"]
        table = payload["table"]
        cpu_limit = int(payload["cpu_limit_s"])
        mem_limit = int(payload["mem_limit_bytes"])
        fsize_limit = int(payload["fsize_limit_bytes"])
        nofile_limit = int(payload["nofile_limit"])
    except Exception as exc:
        emit({"ok": False, "reason": "runner_input_error", "error": f"{type(exc).__name__}: {exc}", "host_ms": 0.0})
        return

    _apply_limit(resource.RLIMIT_CPU, cpu_limit, cpu_limit)
    _apply_limit(resource.RLIMIT_AS, mem_limit, mem_limit)
    _apply_limit(resource.RLIMIT_FSIZE, fsize_limit, fsize_limit)
    _apply_limit(resource.RLIMIT_NOFILE, nofile_limit, nofile_limit)

    try:
        spec = importlib.util.spec_from_file_location("_s1_candidate", candidate_path)
        if spec is None or spec.loader is None:
            emit({"ok": False, "reason": "invalid_source", "error": "Unable to load candidate module", "host_ms": 0.0})
            return
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        emit({"ok": False, "reason": "candidate_error", "error": f"{type(exc).__name__}: {exc}", "host_ms": 0.0})
        return

    evaluate_fn = getattr(module, "evaluate", None)
    if not callable(evaluate_fn):
        emit({"ok": False, "reason": "missing_decisions", "error": "Candidate module lacks callable evaluate(requests, table)", "host_ms": 0.0})
        return

    t0_ns = time.perf_counter_ns()
    try:
        batches = evaluate_fn(requests, table)
    except Exception as exc:
        host_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        emit({"ok": False, "reason": "candidate_error", "error": f"{type(exc).__name__}: {exc}", "host_ms": host_ms})
        return
    host_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    try:
        # Validate JSON serializability before writing final envelope.
        encoded = json.dumps({"ok": True, "batches": batches, "host_ms": host_ms}, allow_nan=False)
    except Exception as exc:
        emit({"ok": False, "reason": "missing_decisions", "error": f"Non-JSON result: {type(exc).__name__}: {exc}", "host_ms": host_ms})
        return

    with os.fdopen(result_fd, "w", encoding="utf-8") as out:
        out.write(encoded)
        out.flush()


if __name__ == "__main__":
    main()
"""


def _is_exact_int(value: Any) -> bool:
    return type(value) is int


def _normalize_table_row(
    row: dict[str, Any] | StepCostRow,
) -> tuple[str, int, tuple[int, ...], float] | None:
    if isinstance(row, StepCostRow):
        row = row.to_inferrsi_row()
    if not isinstance(row, dict):
        return None
    # Flat windows cannot identify the prefill/decode split or per-request cached prefixes.
    if row.get("prefill_tokens") or row.get("decode_contexts"):
        return None
    phase = row.get("phase")
    lengths = row.get("lengths")
    prefix = row.get("prefix", 0)
    ms = row.get("ms")
    if not isinstance(phase, str) or not isinstance(lengths, (list, tuple)):
        return None
    if not _is_exact_int(prefix) or prefix < 0:
        return None
    if not all(_is_exact_int(x) and x > 0 for x in lengths):
        return None
    if not is_nonnegative_finite(ms):
        return None
    return (phase, prefix, tuple(lengths), float(ms))


def _serialize_table_for_sandbox(
    table: Sequence[dict[str, Any] | StepCostRow],
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for row in table:
        if isinstance(row, StepCostRow):
            serialized.append(row.to_inferrsi_row())
        elif isinstance(row, dict):
            serialized.append(dict(row))
        else:
            raise ValueError(f"Unsupported table row type: {type(row).__name__}")
    return serialized


def _infer_calibration_status(
    table: Sequence[dict[str, Any] | StepCostRow],
) -> CalibrationStatus:
    for row in table:
        raw = row.calibration if isinstance(row, StepCostRow) else (
            row.get("calibration") if isinstance(row, dict) else None
        )
        if isinstance(raw, str) and raw in _VALID_CALIBRATION_STATUSES:
            return raw  # type: ignore[return-value]
    return "uncalibrated_roofline"


def _validate_window(window: dict[str, Any]) -> tuple[str, int, list[dict[str, Any]]]:
    if not isinstance(window, dict):
        raise ValueError("Invalid request window: expected dict")
    phase = window.get("phase")
    if not isinstance(phase, str) or phase not in _VALID_PHASES:
        raise ValueError(f"Invalid request window phase: {phase!r}")
    default_prefix = window.get("prefix", 0)
    if not _is_exact_int(default_prefix) or default_prefix < 0:
        raise ValueError(f"Invalid request window prefix: {default_prefix!r}")
    requests = window.get("requests")
    if not isinstance(requests, (list, tuple)) or not requests:
        raise ValueError("Invalid request window: requests must be a non-empty list")

    validated_requests: list[dict[str, Any]] = []
    for req in requests:
        if not isinstance(req, dict):
            raise ValueError("Invalid request window: each request must be a dict")
        if "length" not in req:
            raise ValueError("Invalid request window: missing request length")
        length = req["length"]
        if not _is_exact_int(length) or length < 1:
            raise ValueError(f"Invalid request length: {length!r}")
        arrival = req.get("arrival_ms", 0.0)
        if not is_nonnegative_finite(arrival):
            raise ValueError(f"Invalid request arrival_ms: {arrival!r}")
        if "prefix" in req:
            req_prefix = req["prefix"]
            if not _is_exact_int(req_prefix) or req_prefix < 0:
                raise ValueError(f"Invalid request prefix: {req_prefix!r}")
        validated_requests.append(req)
    return phase, default_prefix, validated_requests


def window_ms(
    window: dict[str, Any],
    table: Sequence[dict[str, Any] | StepCostRow],
    batches: Sequence[Sequence[int]],
    *,
    order_invariant: bool = False,
) -> float | None:
    """Advance a single virtual device through one equal-work request window.

    Strictly compatible with InferRSI PR #1886 (`_mindie.py:_window_ms`), extended to
    support both `dict` rows and `StepCostRow` objects plus optional `order_invariant`
    matching. Raises `ValueError` on invalid window or invalid/incomplete batches, and
    returns `None` when a valid batch has no matching step cost row in `table`.
    """
    phase, default_prefix, requests = _validate_window(window)

    if not isinstance(batches, (list, tuple)) or not batches:
        raise ValueError("Invalid batches: expected non-empty sequence of batches")

    remaining = dict(enumerate(requests))
    resolved_batches: list[list[dict[str, Any]]] = []
    for batch in batches:
        if not isinstance(batch, (list, tuple)) or not batch:
            raise ValueError("Invalid batch: each batch must be a non-empty list of indices")
        rows: list[dict[str, Any]] = []
        for idx in batch:
            if not _is_exact_int(idx) or idx not in remaining:
                raise ValueError(f"Invalid batch index: {idx!r}")
            rows.append(remaining.pop(idx))
        resolved_batches.append(rows)

    if remaining:
        raise ValueError("Incomplete window: not all requests were scheduled")

    # Build lookup indices preserving first-match semantics (identical to PR #1886 `next(...)`).
    exact_lookup: dict[tuple[str, int, tuple[int, ...]], float] = {}
    sorted_lookup: dict[tuple[str, int, tuple[int, ...]], float] = {}
    for raw_row in table:
        parsed = _normalize_table_row(raw_row)
        if parsed is None:
            continue
        r_phase, r_prefix, r_lengths, r_ms = parsed
        exact_key = (r_phase, r_prefix, r_lengths)
        if exact_key not in exact_lookup:
            exact_lookup[exact_key] = r_ms
        if order_invariant:
            sorted_key = (r_phase, r_prefix, tuple(sorted(r_lengths)))
            if sorted_key not in sorted_lookup:
                sorted_lookup[sorted_key] = r_ms

    now = 0.0
    for rows in resolved_batches:
        lengths = tuple(int(r["length"]) for r in rows)
        prefixes = [int(r.get("prefix", default_prefix)) for r in rows]
        batch_prefix = prefixes[0] if len(set(prefixes)) == 1 else min(prefixes)
        start = max(now, max(float(r.get("arrival_ms", 0.0)) for r in rows))

        cost = exact_lookup.get((phase, batch_prefix, lengths))
        if cost is None and order_invariant:
            cost = sorted_lookup.get((phase, batch_prefix, tuple(sorted(lengths))))
        if cost is None:
            return None
        if not is_positive_finite(cost):
            raise ValueError(f"Invalid non-positive step cost in table: {cost!r}")
        now = start + cost

    if not is_positive_finite(now):
        raise ValueError("Incomplete window: total latency must be positive finite")
    return float(now)


def _clean_cpu_only_env() -> dict[str, str]:
    return {
        "CUDA_VISIBLE_DEVICES": "",
        "ASCEND_RT_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ONEAPI_DEVICE_SELECTOR": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": "/tmp",
        "HOME": "/tmp",
    }


def _collect_extra_python_ro_binds(python_exe: str) -> list[str]:
    """Return read-only bind prefixes needed if Python lives outside /usr."""
    standard_roots = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin")
    candidates: list[str] = []
    for raw in (
        python_exe,
        os.path.realpath(python_exe),
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
    ):
        if not raw:
            continue
        p = Path(raw)
        target = p.parent.parent if p.is_file() else p
        target_str = str(target)
        if any(target_str == root or target_str.startswith(root + "/") for root in standard_roots):
            continue
        if target.exists() and target_str not in candidates:
            candidates.append(target_str)
    return candidates


def _build_bwrap_command(
    bwrap_bin: str,
    work_dir: Path,
    python_exe: str,
    *,
    probe: bool = False,
) -> list[str]:
    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for opt_dir in (
        "/lib",
        "/lib64",
        "/lib32",
        "/bin",
        "/sbin",
        "/etc/alternatives",
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/ld.so.conf.d",
    ):
        if os.path.exists(opt_dir):
            cmd.extend(["--ro-bind-try", opt_dir, opt_dir])

    for extra_prefix in _collect_extra_python_ro_binds(python_exe):
        cmd.extend(["--ro-bind-try", extra_prefix, extra_prefix])

    cmd.extend(
        [
            "--ro-bind",
            str(work_dir),
            "/work",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--chdir",
            "/work",
        ]
    )
    for k, v in _clean_cpu_only_env().items():
        cmd.extend(["--setenv", k, v])

    cmd.extend([python_exe, "-I", "-B", "/work/_runner.py"])
    if probe:
        cmd.append("--probe")
    return cmd


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except OSError:
            pass


def _invoke_subprocess(
    cmd: list[str],
    *,
    stdin_bytes: bytes,
    timeout_s: float,
    env: dict[str, str] | None,
    cwd: Path | None,
    max_output_bytes: int,
) -> tuple[int | None, bytes, bytes, bool, float]:
    """Run command in its own process group with temp-file stdio capture."""
    t0 = time.perf_counter()
    with tempfile.TemporaryFile() as stdout_f, tempfile.TemporaryFile() as stderr_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=stdout_f,
            stderr=stderr_f,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.communicate(stdin_bytes, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc)
        except BaseException:
            _kill_process_group(proc)
            raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stdout_f.seek(0)
        stderr_f.seek(0)
        out_bytes = stdout_f.read(max_output_bytes + 1)
        err_bytes = stderr_f.read(65536)
        return (None if timed_out else proc.returncode, out_bytes, err_bytes, timed_out, elapsed_ms)


def run_sandboxed_decisions(
    source_path: Path | str,
    requests: list[dict[str, Any]],
    table: list[dict[str, Any]] | Sequence[dict[str, Any] | StepCostRow],
    *,
    timeout_s: float = 5.0,
    use_bwrap: bool = True,
    require_bwrap: bool | None = None,
    max_source_bytes: int = 262_144,
    memory_limit_mb: int = 512,
    max_output_bytes: int = 1_048_576,
    bwrap_path: str | None = None,
) -> dict[str, Any]:
    """Execute untrusted candidate `evaluate(requests, table)` in an isolated CPU-only sandbox.

    Isolation is mandatory by default. Trusted callers can explicitly opt out
    with use_bwrap=False or permit fallback with require_bwrap=False.
    Resource limits alone do not isolate host files or networking. Kill the
    entire process group (`os.killpg(..., SIGKILL)`) on timeout.
    """
    if not is_positive_finite(timeout_s):
        return {
            "status": "inconclusive",
            "batches": None,
            "host_ms": 0.0,
            "sandbox": "none",
            "reason": "deadline",
        }

    path = Path(source_path)
    try:
        st = path.stat()
    except OSError:
        return {
            "status": "inconclusive",
            "batches": None,
            "host_ms": 0.0,
            "sandbox": "none",
            "reason": "invalid_source",
        }
    if not stat.S_ISREG(st.st_mode) or st.st_size > max_source_bytes:
        return {
            "status": "inconclusive",
            "batches": None,
            "host_ms": 0.0,
            "sandbox": "none",
            "reason": "invalid_source",
        }
    try:
        source_bytes = path.read_bytes()
        serialized_table = _serialize_table_for_sandbox(table)
    except (OSError, ValueError):
        return {
            "status": "inconclusive",
            "batches": None,
            "host_ms": 0.0,
            "sandbox": "none",
            "reason": "invalid_source",
        }

    python_exe = sys.executable or "/usr/bin/python3"

    with tempfile.TemporaryDirectory(prefix="gpu_s1_sched_") as tmp_dir:
        work_dir = Path(tmp_dir)
        runner_path = work_dir / "_runner.py"
        candidate_host_path = work_dir / "candidate.py"
        runner_path.write_text(_SANDBOX_RUNNER_SCRIPT, encoding="utf-8")
        candidate_host_path.write_bytes(source_bytes)

        sandbox_kind = "rlimit_subprocess"
        resolved_bwrap = bwrap_path if bwrap_path is not None else shutil.which("bwrap")

        if use_bwrap or require_bwrap:
            bwrap_ok = False
            if resolved_bwrap and os.path.isfile(resolved_bwrap):
                probe_cmd = _build_bwrap_command(resolved_bwrap, work_dir, python_exe, probe=True)
                try:
                    rc, out_b, _err_b, timed_out, _ = _invoke_subprocess(
                        probe_cmd,
                        stdin_bytes=b"",
                        timeout_s=min(2.0, float(timeout_s)),
                        env=_clean_cpu_only_env(),
                        cwd=None,
                        max_output_bytes=4096,
                    )
                    if not timed_out and rc == 0:
                        probe_resp = json.loads(out_b.decode("utf-8"))
                        bwrap_ok = probe_resp == {"ready": True}
                except (OSError, ValueError, UnicodeDecodeError):
                    bwrap_ok = False

            if bwrap_ok:
                sandbox_kind = "bwrap"
            elif require_bwrap is not False:
                return {
                    "status": "inconclusive",
                    "batches": None,
                    "host_ms": 0.0,
                    "sandbox": "unavailable",
                    "reason": "cpu_isolation_unavailable",
                }
            else:
                sandbox_kind = "rlimit_subprocess"

        candidate_in_sandbox = "/work/candidate.py" if sandbox_kind == "bwrap" else str(candidate_host_path)
        payload_bytes = json.dumps(
            {
                "candidate_path": candidate_in_sandbox,
                "requests": list(requests),
                "table": serialized_table,
                "cpu_limit_s": max(1, math.ceil(timeout_s)),
                "mem_limit_bytes": max(64, int(memory_limit_mb)) * 1024 * 1024,
                "fsize_limit_bytes": max(65536, int(max_output_bytes)),
                "nofile_limit": 64,
            },
            allow_nan=False,
        ).encode("utf-8")

        if sandbox_kind == "bwrap":
            assert resolved_bwrap is not None
            cmd = _build_bwrap_command(resolved_bwrap, work_dir, python_exe, probe=False)
            cwd = None
        else:
            cmd = [python_exe, "-I", "-B", str(runner_path)]
            cwd = work_dir

        try:
            rc, out_b, _err_b, timed_out, elapsed_ms = _invoke_subprocess(
                cmd,
                stdin_bytes=payload_bytes,
                timeout_s=float(timeout_s),
                env=_clean_cpu_only_env(),
                cwd=cwd,
                max_output_bytes=max_output_bytes,
            )
        except OSError:
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": 0.0,
                "sandbox": sandbox_kind,
                "reason": "cpu_isolation_unavailable" if sandbox_kind == "bwrap" else "sandbox_launch_failed",
            }

        if timed_out:
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": float(elapsed_ms),
                "sandbox": sandbox_kind,
                "reason": "timeout",
            }

        if len(out_b) > max_output_bytes:
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": float(elapsed_ms),
                "sandbox": sandbox_kind,
                "reason": "output_limit_exceeded",
            }

        if rc != 0 or not out_b:
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": float(elapsed_ms),
                "sandbox": sandbox_kind,
                "reason": "candidate_crash",
            }

        try:
            envelope = json.loads(out_b.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": float(elapsed_ms),
                "sandbox": sandbox_kind,
                "reason": "malformed_output",
            }

        if not isinstance(envelope, dict):
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": float(elapsed_ms),
                "sandbox": sandbox_kind,
                "reason": "malformed_output",
            }

        host_ms = float(envelope.get("host_ms", 0.0))
        if not is_nonnegative_finite(host_ms):
            host_ms = 0.0

        if not envelope.get("ok"):
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": host_ms,
                "sandbox": sandbox_kind,
                "reason": str(envelope.get("reason", "candidate_error")),
            }

        batches = envelope.get("batches")
        if not isinstance(batches, list):
            return {
                "status": "inconclusive",
                "batches": None,
                "host_ms": host_ms,
                "sandbox": sandbox_kind,
                "reason": "missing_decisions",
            }

        return {
            "status": "completed",
            "batches": batches,
            "host_ms": host_ms,
            "sandbox": sandbox_kind,
            "reason": "ok",
        }


# ---------------------------------------------------------------------------
# Continuous-Batching Virtual-Clock Discrete-Event Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimRequest:
    """Single serving request for continuous-batching virtual-clock simulation.

    Higher integer `priority` indicates higher scheduling priority (default 0);
    lower-priority requests are preempted first under KV capacity pressure.
    """

    req_id: str
    prompt_len: int
    output_len: int
    arrival_ms: float = 0.0
    prefix_group: str = ""
    prefix_len: int = 0
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.req_id, str) or not self.req_id:
            raise ValueError(f"req_id must be a non-empty string, got {self.req_id!r}")
        if not _is_exact_int(self.prompt_len) or self.prompt_len < 1:
            raise ValueError(f"prompt_len must be a positive int, got {self.prompt_len!r}")
        if not _is_exact_int(self.output_len) or self.output_len < 1:
            raise ValueError(f"output_len must be a positive int, got {self.output_len!r}")
        if not is_nonnegative_finite(self.arrival_ms):
            raise ValueError(f"arrival_ms must be non-negative finite, got {self.arrival_ms!r}")
        if not isinstance(self.prefix_group, str):
            raise ValueError(f"prefix_group must be a string, got {self.prefix_group!r}")
        if not _is_exact_int(self.prefix_len) or self.prefix_len < 0 or self.prefix_len > self.prompt_len:
            raise ValueError(
                f"prefix_len must be int in [0, prompt_len={self.prompt_len}], got {self.prefix_len!r}"
            )
        if not _is_exact_int(self.priority):
            raise ValueError(f"priority must be an int, got {self.priority!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimRequest:
        return cls(
            req_id=str(data["req_id"]),
            prompt_len=int(data["prompt_len"]),
            output_len=int(data["output_len"]),
            arrival_ms=float(data.get("arrival_ms", 0.0)),
            prefix_group=str(data.get("prefix_group", "")),
            prefix_len=int(data.get("prefix_len", 0)),
            priority=int(data.get("priority", 0)),
        )


@dataclass(frozen=True)
class ReplayMetrics:
    """Aggregated virtual-clock replay metrics for one continuous-batching run."""

    window_ms: float
    total_gpu_ms: float
    total_host_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    throughput_tok_s: float
    completed_requests: int
    preemptions: int
    prefix_hit_rate: float
    steps: int
    uncovered_steps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScheduledRequestView:
    """Read-only request snapshot exposed to custom Python scheduling policies.

    Supports both attribute access (`r.prompt_len`) and mapping access (`r["prompt_len"]`).
    """

    req_id: str
    prompt_len: int
    output_len: int
    arrival_ms: float
    prefix_group: str
    prefix_len: int
    priority: int
    num_computed_tokens: int
    generated_tokens: int
    remaining_prefill_tokens: int
    remaining_output_tokens: int
    allocated_blocks: int
    preempted_count: int

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class _ReqState:
    __slots__ = (
        "req",
        "order_idx",
        "num_computed_tokens",
        "cached_prefix_tokens",
        "generated_tokens",
        "first_token_ms",
        "completion_ms",
        "allocated_blocks",
        "preempted_count",
        "admitted_step",
    )

    def __init__(self, req: SimRequest, order_idx: int) -> None:
        self.req = req
        self.order_idx = order_idx
        self.num_computed_tokens = 0
        self.cached_prefix_tokens = 0
        self.generated_tokens = 0
        self.first_token_ms: float | None = None
        self.completion_ms: float | None = None
        self.allocated_blocks: list[int] = []
        self.preempted_count = 0
        self.admitted_step = -1

    @property
    def target_tokens_for_next_emit(self) -> int:
        return self.req.prompt_len + self.generated_tokens

    @property
    def remaining_for_next_emit(self) -> int:
        return self.target_tokens_for_next_emit - self.num_computed_tokens

    @property
    def is_decode_ready(self) -> bool:
        return self.generated_tokens > 0 and self.remaining_for_next_emit == 1

    @property
    def effective_prefix_len(self) -> int:
        return self.req.prefix_len if self.req.prefix_group else 0

    def to_view(self) -> ScheduledRequestView:
        return ScheduledRequestView(
            req_id=self.req.req_id,
            prompt_len=self.req.prompt_len,
            output_len=self.req.output_len,
            arrival_ms=self.req.arrival_ms,
            prefix_group=self.req.prefix_group,
            prefix_len=self.req.prefix_len,
            priority=self.req.priority,
            num_computed_tokens=self.num_computed_tokens,
            generated_tokens=self.generated_tokens,
            remaining_prefill_tokens=max(0, self.remaining_for_next_emit),
            remaining_output_tokens=max(0, self.req.output_len - self.generated_tokens),
            allocated_blocks=len(self.allocated_blocks),
            preempted_count=self.preempted_count,
        )


class _KVBlockPool:
    """PagedAttention KV block pool with LRU prefix-cache reuse."""

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.ref_count: list[int] = [0] * num_blocks
        self.key_to_block: dict[tuple[str, int], int] = {}
        self.block_to_key: dict[int, tuple[str, int]] = {}
        # Maps cache key -> block_id in LRU order (oldest first) for unreferenced cached blocks.
        self.evictable_lru: OrderedDict[tuple[str, int], int] = OrderedDict()

    def available_blocks(self) -> int:
        return len(self.free_blocks) + len(self.evictable_lru)

    def probe_prefix_match(self, state: _ReqState) -> tuple[list[int], int]:
        """Return (matched_block_ids, evictable_blocks_that_would_be_pinned)."""
        if not self.enable_prefix_caching:
            return [], 0
        if not state.req.prefix_group or state.req.prefix_len < self.block_size:
            return [], 0
        if state.num_computed_tokens > 0 or state.allocated_blocks:
            return [], 0

        # Keep at least 1 token uncached so logits for the next output token are computed.
        max_cacheable_tokens = min(state.req.prefix_len, state.target_tokens_for_next_emit - 1)
        max_blocks = max_cacheable_tokens // self.block_size
        if max_blocks <= 0:
            return [], 0

        matched: list[int] = []
        evictable_pin_cost = 0
        group = state.req.prefix_group
        for block_idx in range(max_blocks):
            key = (group, block_idx)
            bid = self.key_to_block.get(key)
            if bid is None:
                break
            matched.append(bid)
            if self.ref_count[bid] == 0:
                evictable_pin_cost += 1
        return matched, evictable_pin_cost

    def pin_matched_blocks(self, state: _ReqState, matched_blocks: Sequence[int]) -> None:
        for bid in matched_blocks:
            if self.ref_count[bid] == 0:
                key = self.block_to_key.get(bid)
                if key is not None:
                    self.evictable_lru.pop(key, None)
            self.ref_count[bid] += 1
            state.allocated_blocks.append(bid)

    def allocate_new_blocks(self, state: _ReqState, count: int) -> bool:
        if count <= 0:
            return True
        if count > self.available_blocks():
            return False
        for _ in range(count):
            if self.free_blocks:
                bid = self.free_blocks.popleft()
            else:
                old_key, bid = self.evictable_lru.popitem(last=False)
                self.key_to_block.pop(old_key, None)
                self.block_to_key.pop(bid, None)
            self.ref_count[bid] = 1
            state.allocated_blocks.append(bid)
        return True

    def publish_prefix_blocks(self, state: _ReqState) -> None:
        if not self.enable_prefix_caching:
            return
        if not state.req.prefix_group or state.req.prefix_len < self.block_size:
            return
        full_prefix_blocks = min(state.num_computed_tokens, state.req.prefix_len) // self.block_size
        group = state.req.prefix_group
        for block_idx in range(min(full_prefix_blocks, len(state.allocated_blocks))):
            key = (group, block_idx)
            if key in self.key_to_block:
                continue
            bid = state.allocated_blocks[block_idx]
            if bid not in self.block_to_key:
                self.key_to_block[key] = bid
                self.block_to_key[bid] = key

    def release_request(self, state: _ReqState) -> None:
        for bid in state.allocated_blocks:
            self.ref_count[bid] -= 1
            if self.ref_count[bid] == 0:
                key = self.block_to_key.get(bid)
                if self.enable_prefix_caching and key is not None:
                    self.evictable_lru[key] = bid
                    self.evictable_lru.move_to_end(key, last=True)
                else:
                    if key is not None:
                        self.key_to_block.pop(key, None)
                        self.block_to_key.pop(bid, None)
                    self.free_blocks.append(bid)
        state.allocated_blocks.clear()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _extract_step_ms(result: Any) -> float | None:
    if result is None:
        return None
    if isinstance(result, StepCostRow):
        val = result.ms
    elif isinstance(result, dict):
        val = result.get("ms")
    elif isinstance(result, (int, float)) and not isinstance(result, bool):
        val = float(result)
    else:
        val = getattr(result, "ms", None)
    if not is_positive_finite(val):
        return None
    return float(val)


class VirtualClockSimulator:
    """vLLM-V1-style continuous-batching virtual-clock discrete-event simulator."""

    def __init__(
        self,
        oracle: Any,
        *,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 4096,
        block_size: int = 16,
        num_kv_blocks: int | None = None,
        enable_prefix_caching: bool = True,
        enable_chunked_prefill: bool = True,
        max_steps: int = 10000,
    ) -> None:
        if not callable(getattr(oracle, "predict_step", None)):
            raise ValueError("oracle must provide a callable predict_step(StepSpec) method")
        if not _is_exact_int(max_num_seqs) or max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be a positive int, got {max_num_seqs!r}")
        if not _is_exact_int(max_num_batched_tokens) or max_num_batched_tokens < 1:
            raise ValueError(
                f"max_num_batched_tokens must be a positive int, got {max_num_batched_tokens!r}"
            )
        if not _is_exact_int(block_size) or block_size < 1:
            raise ValueError(f"block_size must be a positive int, got {block_size!r}")
        if not _is_exact_int(max_steps) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive int, got {max_steps!r}")

        if num_kv_blocks is None:
            cap_fn = getattr(oracle, "kv_capacity_blocks", None)
            if callable(cap_fn):
                resolved_blocks = int(cap_fn())
            else:
                resolved_blocks = max(4096, max_num_seqs * 256)
        else:
            if not _is_exact_int(num_kv_blocks) or num_kv_blocks < 1:
                raise ValueError(f"num_kv_blocks must be a positive int, got {num_kv_blocks!r}")
            resolved_blocks = num_kv_blocks

        self.oracle = oracle
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.block_size = block_size
        self.num_kv_blocks = max(0, resolved_blocks)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.enable_chunked_prefill = bool(enable_chunked_prefill)
        self.max_steps = max_steps
        self.last_trace: list[dict[str, Any]] = []
        self.last_request_stats: dict[str, dict[str, Any]] = {}

        # Detect once whether oracle.predict_step accepts an `overlay` keyword argument.
        self._oracle_accepts_overlay = False
        try:
            sig = inspect.signature(oracle.predict_step)
            self._oracle_accepts_overlay = "overlay" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            self._oracle_accepts_overlay = False

    def _call_oracle(self, step: StepSpec, overlay: Any) -> float | None:
        try:
            if overlay is not None and self._oracle_accepts_overlay:
                res = self.oracle.predict_step(step, overlay=overlay)
            else:
                res = self.oracle.predict_step(step)
        except (KeyError, LookupError):
            return None
        return _extract_step_ms(res)

    @staticmethod
    def _builtin_policy_decision(
        policy_name: str,
        waiting: list[_ReqState],
        running: list[_ReqState],
        free_blocks: int,
        token_budget: int,
        max_num_seqs: int,
    ) -> tuple[list[str], list[str]]:
        if policy_name == "priority":
            ordered_waiting = sorted(
                waiting,
                key=lambda s: (-s.req.priority, s.req.arrival_ms, s.order_idx),
            )
            preempt_ids: list[str] = []
            if ordered_waiting and (len(running) >= max_num_seqs or free_blocks < 1):
                top_waiting = ordered_waiting[0]
                victims = sorted(
                    running,
                    key=lambda s: (s.req.priority, -s.req.arrival_ms, -s.order_idx),
                )
                if victims and top_waiting.req.priority > victims[0].req.priority:
                    preempt_ids.append(victims[0].req.req_id)
            return [s.req.req_id for s in ordered_waiting], preempt_ids

        if policy_name == "sjf":
            ordered_waiting = sorted(
                waiting,
                key=lambda s: (
                    s.remaining_for_next_emit + (s.req.output_len - s.generated_tokens),
                    s.req.arrival_ms,
                    s.order_idx,
                ),
            )
            return [s.req.req_id for s in ordered_waiting], []

        # "fcfs", "prefill_first", "decode_first" share FCFS admission order;
        # prefill_first vs decode_first differ in token-budget & KV priority below.
        ordered_waiting = sorted(
            waiting,
            key=lambda s: (s.req.arrival_ms, s.order_idx),
        )
        return [s.req.req_id for s in ordered_waiting], []

    @staticmethod
    def _pick_preemption_victim(
        candidates: Sequence[_ReqState],
        exclude_ids: set[str],
    ) -> _ReqState | None:
        eligible = [s for s in candidates if s.req.req_id not in exclude_ids]
        if not eligible:
            return None
        eligible.sort(
            key=lambda s: (
                s.req.priority,
                -s.admitted_step,
                -s.req.arrival_ms,
                -s.order_idx,
            )
        )
        return eligible[0]

    @staticmethod
    def _build_step_spec(
        step_prefills: list[tuple[_ReqState, int, int]],
        step_decodes: list[_ReqState],
    ) -> StepSpec:
        if step_prefills and step_decodes:
            return StepSpec(
                phase="mix",
                prefill_tokens=tuple(chunk for _, chunk, _ in step_prefills),
                prefill_prefixes=tuple(prev for _, _, prev in step_prefills),
                decode_contexts=tuple(s.num_computed_tokens + 1 for s in step_decodes),
            )
        if step_prefills:
            chunks = tuple(chunk for _, chunk, _ in step_prefills)
            prevs = tuple(prev for _, _, prev in step_prefills)
            avg_prefix = prevs[0] if len(set(prevs)) == 1 else (sum(prevs) // len(prevs))
            lengths = tuple(chunk + avg_prefix for chunk in chunks)
            return StepSpec(
                phase="prefill",
                lengths=lengths,
                prefix=avg_prefix,
                prefill_tokens=chunks,
                prefill_prefixes=prevs,
            )
        decode_contexts = tuple(s.num_computed_tokens + 1 for s in step_decodes)
        return StepSpec(phase="decode", lengths=decode_contexts, prefix=0)

    def run(
        self,
        requests: Sequence[SimRequest],
        *,
        policy: str | PolicyFn = "fcfs",
        overlay: Any = None,
        record_trace: bool = False,
    ) -> ReplayMetrics:
        """Simulate continuous-batching execution of `requests` and return `ReplayMetrics`."""
        is_custom_policy = callable(policy)
        policy_name = "custom"
        if not is_custom_policy:
            if not isinstance(policy, str) or policy not in BUILTIN_POLICIES:
                raise ValueError(
                    f"Unknown policy {policy!r}; expected one of {sorted(BUILTIN_POLICIES)} or callable"
                )
            policy_name = policy

        self.last_trace = []
        self.last_request_stats = {}

        if not requests:
            return ReplayMetrics(
                window_ms=0.0,
                total_gpu_ms=0.0,
                total_host_ms=0.0,
                ttft_p50_ms=0.0,
                ttft_p95_ms=0.0,
                tpot_p50_ms=0.0,
                tpot_p95_ms=0.0,
                e2e_p50_ms=0.0,
                e2e_p95_ms=0.0,
                throughput_tok_s=0.0,
                completed_requests=0,
                preemptions=0,
                prefix_hit_rate=0.0,
                steps=0,
                uncovered_steps=0,
            )

        seen_ids: set[str] = set()
        states: list[_ReqState] = []
        for idx, req in enumerate(requests):
            if not isinstance(req, SimRequest):
                raise ValueError(f"Expected SimRequest, got {type(req).__name__}")
            if req.req_id in seen_ids:
                raise ValueError(f"Duplicate req_id in simulation workload: {req.req_id!r}")
            seen_ids.add(req.req_id)
            states.append(_ReqState(req, idx))

        future: deque[_ReqState] = deque(
            sorted(states, key=lambda s: (s.req.arrival_ms, s.order_idx))
        )
        waiting: list[_ReqState] = []
        running: list[_ReqState] = []
        completed: list[_ReqState] = []
        kv_pool = _KVBlockPool(self.num_kv_blocks, self.block_size, self.enable_prefix_caching)

        now = 0.0
        total_gpu_ms = 0.0
        total_host_ms = 0.0
        preemptions = 0
        steps = 0
        uncovered_steps = 0
        total_prompt_tokens = 0
        prefix_hit_tokens = 0

        def _preempt_state(victim: _ReqState) -> None:
            nonlocal preemptions
            if victim in running:
                running.remove(victim)
            kv_pool.release_request(victim)
            victim.num_computed_tokens = 0
            victim.cached_prefix_tokens = 0
            victim.preempted_count += 1
            preemptions += 1
            waiting.append(victim)

        while (future or waiting or running) and steps < self.max_steps:
            while future and future[0].req.arrival_ms <= now:
                waiting.append(future.popleft())

            if not waiting and not running:
                if not future:
                    break
                now = future[0].req.arrival_ms
                while future and future[0].req.arrival_ms <= now:
                    waiting.append(future.popleft())

            # Measure actual host CPU scheduling overhead.
            waiting_map = {s.req.req_id: s for s in waiting}
            running_map = {s.req.req_id: s for s in running}
            t0_ns = time.perf_counter_ns()
            if is_custom_policy:
                w_views = [s.to_view() for s in waiting]
                r_views = [s.to_view() for s in running]
                raw_decision = policy(  # type: ignore[operator]
                    w_views, r_views, kv_pool.available_blocks(), self.max_num_batched_tokens
                )
                if not isinstance(raw_decision, (tuple, list)) or len(raw_decision) != 2:
                    raise ValueError(
                        "Custom policy must return (admit_req_ids, preempt_req_ids)"
                    )
                admit_ids_raw, preempt_ids_raw = raw_decision
                admit_order_ids = list(dict.fromkeys(str(x) for x in admit_ids_raw))
                preempt_ids = list(dict.fromkeys(str(x) for x in preempt_ids_raw))
            else:
                admit_order_ids, preempt_ids = self._builtin_policy_decision(
                    policy_name,
                    waiting,
                    running,
                    kv_pool.available_blocks(),
                    self.max_num_batched_tokens,
                    self.max_num_seqs,
                )
            host_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            total_host_ms += host_ms

            # Apply explicit preemptions requested by policy (e.g., priority or custom policy).
            explicit_preempted = False
            for pid in preempt_ids:
                victim = running_map.get(pid)
                if victim is not None and victim in running:
                    _preempt_state(victim)
                    explicit_preempted = True

            # Refresh maps after explicit preemptions.
            waiting_map = {s.req.req_id: s for s in waiting}
            ordered_waiting: list[_ReqState] = []
            seen_wait: set[str] = set()
            for req_id in admit_order_ids:
                st = waiting_map.get(req_id)
                if st is not None and req_id not in seen_wait:
                    ordered_waiting.append(st)
                    seen_wait.add(req_id)
            if not is_custom_policy:
                for st in waiting:
                    if st.req.req_id not in seen_wait:
                        ordered_waiting.append(st)
                        seen_wait.add(st.req.req_id)

            token_budget = self.max_num_batched_tokens
            step_prefills: list[tuple[_ReqState, int, int]] = []
            step_decodes: list[_ReqState] = []
            scheduled_ids: set[str] = set()
            kv_pressure_preempted = False

            def _schedule_running_decodes() -> None:
                nonlocal token_budget, kv_pressure_preempted
                decode_candidates = [s for s in list(running) if s.is_decode_ready]
                if policy_name == "priority":
                    decode_candidates.sort(key=lambda s: (-s.req.priority, s.req.arrival_ms, s.order_idx))
                elif policy_name == "sjf":
                    decode_candidates.sort(
                        key=lambda s: (s.req.output_len - s.generated_tokens, s.req.arrival_ms, s.order_idx)
                    )
                for st in decode_candidates:
                    if st not in running or token_budget < 1:
                        continue
                    needed_blocks = math.ceil((st.num_computed_tokens + 1) / self.block_size)
                    delta_blocks = max(0, needed_blocks - len(st.allocated_blocks))
                    while delta_blocks > kv_pool.available_blocks():
                        victim = self._pick_preemption_victim(running, scheduled_ids | {st.req.req_id})
                        if victim is None:
                            break
                        _preempt_state(victim)
                        kv_pressure_preempted = True
                    if delta_blocks > kv_pool.available_blocks():
                        continue
                    kv_pool.allocate_new_blocks(st, delta_blocks)
                    token_budget -= 1
                    step_decodes.append(st)
                    scheduled_ids.add(st.req.req_id)

            def _schedule_running_prefills() -> None:
                nonlocal token_budget, kv_pressure_preempted
                prefill_candidates = [
                    s for s in list(running) if not s.is_decode_ready and s.req.req_id not in scheduled_ids
                ]
                if policy_name == "priority":
                    prefill_candidates.sort(key=lambda s: (-s.req.priority, s.req.arrival_ms, s.order_idx))
                elif policy_name == "sjf":
                    prefill_candidates.sort(key=lambda s: (s.remaining_for_next_emit, s.req.arrival_ms, s.order_idx))
                for st in prefill_candidates:
                    if st not in running or token_budget < 1:
                        continue
                    rem = st.remaining_for_next_emit
                    if self.enable_chunked_prefill:
                        chunk = min(rem, token_budget)
                    else:
                        if rem <= token_budget:
                            chunk = rem
                        elif not step_prefills and not step_decodes and rem > self.max_num_batched_tokens:
                            chunk = rem
                        else:
                            continue
                    needed_blocks = math.ceil((st.num_computed_tokens + chunk) / self.block_size)
                    delta_blocks = max(0, needed_blocks - len(st.allocated_blocks))
                    while delta_blocks > kv_pool.available_blocks():
                        victim = self._pick_preemption_victim(running, scheduled_ids | {st.req.req_id})
                        if victim is None:
                            break
                        _preempt_state(victim)
                        kv_pressure_preempted = True
                    if delta_blocks > kv_pool.available_blocks() and self.enable_chunked_prefill:
                        max_tokens_by_kv = (
                            (len(st.allocated_blocks) + kv_pool.available_blocks()) * self.block_size
                            - st.num_computed_tokens
                        )
                        chunk = min(chunk, max_tokens_by_kv)
                        if chunk < 1:
                            continue
                        needed_blocks = math.ceil((st.num_computed_tokens + chunk) / self.block_size)
                        delta_blocks = max(0, needed_blocks - len(st.allocated_blocks))
                    if delta_blocks > kv_pool.available_blocks():
                        continue
                    kv_pool.allocate_new_blocks(st, delta_blocks)
                    token_budget = max(0, token_budget - chunk)
                    step_prefills.append((st, chunk, st.num_computed_tokens))
                    scheduled_ids.add(st.req.req_id)

            def _admit_waiting() -> None:
                nonlocal token_budget, total_prompt_tokens, prefix_hit_tokens
                if kv_pressure_preempted:
                    return
                # For decode_first, keep a 1-block reserve per unscheduled decode if running is active.
                decode_reserve = 0
                if policy_name == "decode_first":
                    decode_reserve = sum(
                        1 for s in running if s.is_decode_ready and s.req.req_id not in scheduled_ids
                    )

                for st in ordered_waiting:
                    if len(running) >= self.max_num_seqs or token_budget < 1:
                        break
                    if st not in waiting:
                        continue
                    matched_blocks, pin_cost = kv_pool.probe_prefix_match(st)
                    matched_tokens = len(matched_blocks) * self.block_size
                    rem = st.target_tokens_for_next_emit - matched_tokens
                    if rem < 1:
                        rem = 1

                    if self.enable_chunked_prefill:
                        chunk = min(rem, token_budget)
                    else:
                        if rem <= token_budget:
                            chunk = rem
                        elif not running and not step_prefills and not step_decodes and rem > self.max_num_batched_tokens:
                            chunk = rem
                        else:
                            continue

                    total_blocks_needed = math.ceil((matched_tokens + chunk) / self.block_size)
                    new_blocks_needed = max(0, total_blocks_needed - len(matched_blocks))
                    avail_for_admit = kv_pool.available_blocks() - decode_reserve

                    if pin_cost + new_blocks_needed > avail_for_admit:
                        # Under priority policy, preempt strictly lower-priority running work if needed.
                        if policy_name == "priority":
                            while pin_cost + new_blocks_needed > kv_pool.available_blocks():
                                victim = self._pick_preemption_victim(running, scheduled_ids)
                                if victim is None or victim.req.priority >= st.req.priority:
                                    break
                                _preempt_state(victim)
                            avail_for_admit = kv_pool.available_blocks()

                    if pin_cost + new_blocks_needed > avail_for_admit and self.enable_chunked_prefill:
                        usable_new = avail_for_admit - pin_cost
                        if usable_new >= 0:
                            max_total_tokens = (len(matched_blocks) + usable_new) * self.block_size
                            shrunk = min(chunk, max_total_tokens - matched_tokens)
                            if shrunk >= 1:
                                chunk = shrunk
                                total_blocks_needed = math.ceil((matched_tokens + chunk) / self.block_size)
                                new_blocks_needed = max(0, total_blocks_needed - len(matched_blocks))

                    if pin_cost + new_blocks_needed > avail_for_admit:
                        # Not enough KV blocks right now; wait for running requests to finish.
                        continue

                    waiting.remove(st)
                    running.append(st)
                    st.admitted_step = steps
                    if st.generated_tokens == 0:
                        total_prompt_tokens += st.req.prompt_len
                        prefix_hit_tokens += matched_tokens
                    if matched_blocks:
                        kv_pool.pin_matched_blocks(st, matched_blocks)
                    kv_pool.allocate_new_blocks(st, new_blocks_needed)
                    st.num_computed_tokens = matched_tokens
                    st.cached_prefix_tokens = matched_tokens
                    token_budget = max(0, token_budget - chunk)
                    step_prefills.append((st, chunk, matched_tokens))
                    scheduled_ids.add(st.req.req_id)

            if policy_name == "prefill_first":
                _schedule_running_prefills()
                _admit_waiting()
                _schedule_running_decodes()
            else:
                _schedule_running_decodes()
                _schedule_running_prefills()
                if not explicit_preempted or policy_name == "priority" or is_custom_policy:
                    _admit_waiting()

            if not step_prefills and not step_decodes:
                # Avoid deadlock if the remaining request cannot fit in total KV pool or custom policy selected none.
                if running or not future:
                    break
                now = future[0].req.arrival_ms
                continue

            step_spec = self._build_step_spec(step_prefills, step_decodes)
            step_ms = self._call_oracle(step_spec, overlay)
            if step_ms is None:
                uncovered_steps += 1
                break

            now += step_ms + host_ms
            total_gpu_ms += step_ms
            steps += 1

            if record_trace:
                self.last_trace.append(
                    {
                        "step": steps,
                        "now_ms": now,
                        "step_ms": step_ms,
                        "host_ms": host_ms,
                        "spec": step_spec.to_dict(),
                        "prefill_reqs": [s.req.req_id for s, _, _ in step_prefills],
                        "decode_reqs": [s.req.req_id for s in step_decodes],
                        "free_blocks": kv_pool.available_blocks(),
                    }
                )

            # Commit prefill progress.
            for st, chunk, _prev in step_prefills:
                st.num_computed_tokens += chunk
                kv_pool.publish_prefix_blocks(st)
                if st.num_computed_tokens >= st.target_tokens_for_next_emit:
                    st.generated_tokens += 1
                    if st.first_token_ms is None:
                        st.first_token_ms = now
                    if st.generated_tokens >= st.req.output_len:
                        st.completion_ms = now
                        kv_pool.release_request(st)
                        if st in running:
                            running.remove(st)
                        completed.append(st)

            # Commit decode progress.
            for st in step_decodes:
                st.num_computed_tokens += 1
                st.generated_tokens += 1
                if st.generated_tokens >= st.req.output_len:
                    st.completion_ms = now
                    kv_pool.release_request(st)
                    if st in running:
                        running.remove(st)
                    completed.append(st)

        ttfts: list[float] = []
        tpots: list[float] = []
        e2es: list[float] = []
        total_output_tokens = 0

        for st in completed:
            assert st.completion_ms is not None
            e2e = st.completion_ms - st.req.arrival_ms
            e2es.append(e2e)
            total_output_tokens += st.generated_tokens
            ttft = (st.first_token_ms - st.req.arrival_ms) if st.first_token_ms is not None else e2e
            ttfts.append(ttft)
            tpot: float | None = None
            if st.first_token_ms is not None and st.req.output_len > 1:
                tpot = (st.completion_ms - st.first_token_ms) / (st.req.output_len - 1)
                tpots.append(tpot)
            self.last_request_stats[st.req.req_id] = {
                "arrival_ms": st.req.arrival_ms,
                "first_token_ms": st.first_token_ms,
                "completion_ms": st.completion_ms,
                "ttft_ms": ttft,
                "tpot_ms": tpot,
                "e2e_ms": e2e,
                "cached_prefix_tokens": st.cached_prefix_tokens,
                "preempted_count": st.preempted_count,
            }

        window_total_ms = float(now)
        throughput_tok_s = (
            (total_output_tokens / (window_total_ms / 1000.0)) if window_total_ms > 0.0 else 0.0
        )
        prefix_hit_rate = (
            (prefix_hit_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
        )

        return ReplayMetrics(
            window_ms=window_total_ms,
            total_gpu_ms=float(total_gpu_ms),
            total_host_ms=float(total_host_ms),
            ttft_p50_ms=_percentile(ttfts, 50.0),
            ttft_p95_ms=_percentile(ttfts, 95.0),
            tpot_p50_ms=_percentile(tpots, 50.0),
            tpot_p95_ms=_percentile(tpots, 95.0),
            e2e_p50_ms=_percentile(e2es, 50.0),
            e2e_p95_ms=_percentile(e2es, 95.0),
            throughput_tok_s=float(throughput_tok_s),
            completed_requests=len(completed),
            preemptions=preemptions,
            prefix_hit_rate=float(prefix_hit_rate),
            steps=steps,
            uncovered_steps=uncovered_steps,
        )


# ---------------------------------------------------------------------------
# Comparison Entrypoints & vLLM-Version-Decoupled Adapter Prober
# ---------------------------------------------------------------------------


def compare_scheduler_windows(
    window: dict[str, Any],
    table: Sequence[dict[str, Any] | StepCostRow],
    candidate_source: Path | str,
    *,
    parent_source: Path | str | None = None,
    parent_batches: Sequence[Sequence[int]] | None = None,
    parent_ms: float | None = None,
    noise: float = 0.03,
    timeout_s: float = 5.0,
    use_bwrap: bool = True,
    require_bwrap: bool | None = None,
    candidate_table: Sequence[dict[str, Any] | StepCostRow] | None = None,
    order_invariant: bool = False,
    include_host_ms: bool = False,
) -> S1Report:
    """Evaluate a candidate scheduler script on a request window vs parent baseline."""
    t_start = time.perf_counter()
    cal_status = _infer_calibration_status(table)

    try:
        _validate_window(window)
    except ValueError as exc:
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="invalid_window",
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details={"error": str(exc)},
        )

    if candidate_table is None:
        candidate_table = table
    cand_decision = run_sandboxed_decisions(
        candidate_source,
        list(window["requests"]),
        list(candidate_table),
        timeout_s=timeout_s,
        use_bwrap=use_bwrap,
        require_bwrap=require_bwrap,
    )
    if cand_decision["status"] != "completed":
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason=str(cand_decision["reason"]),
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details={"candidate_decision": cand_decision},
        )

    try:
        cand_win_ms = window_ms(
            window, candidate_table, cand_decision["batches"], order_invariant=order_invariant
        )
    except ValueError as exc:
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="invalid_decisions",
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details={"candidate_decision": cand_decision, "error": str(exc)},
        )

    # Resolve baseline window latency.
    parent_decision: dict[str, Any] | None = None
    used_parent_batches: Any = None
    base_win_ms: float | None = None

    if parent_ms is not None:
        if not is_positive_finite(parent_ms):
            return S1Report(
                status="inconclusive",
                advice="unknown",
                tier="unclassified",
                track="scheduler",
                reason="invalid_baseline",
                candidate_ms=cand_win_ms,
                noise=noise,
                cpu_seconds=time.perf_counter() - t_start,
                calibration_status=cal_status,
                details={"candidate_decision": cand_decision},
            )
        base_win_ms = float(parent_ms)
    elif parent_source is not None:
        parent_decision = run_sandboxed_decisions(
            parent_source,
            list(window["requests"]),
            list(table),
            timeout_s=timeout_s,
            use_bwrap=use_bwrap,
            require_bwrap=require_bwrap,
        )
        if parent_decision["status"] != "completed":
            return S1Report(
                status="inconclusive",
                advice="unknown",
                tier="unclassified",
                track="scheduler",
                reason=f"parent_{parent_decision['reason']}",
                candidate_ms=cand_win_ms,
                noise=noise,
                cpu_seconds=time.perf_counter() - t_start,
                calibration_status=cal_status,
                details={
                    "candidate_decision": cand_decision,
                    "parent_decision": parent_decision,
                },
            )
        used_parent_batches = parent_decision["batches"]
        try:
            base_win_ms = window_ms(
                window, table, parent_decision["batches"], order_invariant=order_invariant
            )
        except ValueError as exc:
            return S1Report(
                status="inconclusive",
                advice="unknown",
                tier="unclassified",
                track="scheduler",
                reason="invalid_baseline",
                candidate_ms=cand_win_ms,
                noise=noise,
                cpu_seconds=time.perf_counter() - t_start,
                calibration_status=cal_status,
                details={
                    "candidate_decision": cand_decision,
                    "parent_decision": parent_decision,
                    "error": str(exc),
                },
            )
    elif parent_batches is not None:
        used_parent_batches = [list(b) for b in parent_batches]
        try:
            base_win_ms = window_ms(
                window, table, parent_batches, order_invariant=order_invariant
            )
        except ValueError as exc:
            return S1Report(
                status="inconclusive",
                advice="unknown",
                tier="unclassified",
                track="scheduler",
                reason="invalid_baseline",
                candidate_ms=cand_win_ms,
                noise=noise,
                cpu_seconds=time.perf_counter() - t_start,
                calibration_status=cal_status,
                details={"candidate_decision": cand_decision, "error": str(exc)},
            )
    elif window.get("parent_batches") is not None:
        used_parent_batches = [list(b) for b in window["parent_batches"]]
        try:
            base_win_ms = window_ms(
                window, table, window["parent_batches"], order_invariant=order_invariant
            )
        except ValueError as exc:
            return S1Report(
                status="inconclusive",
                advice="unknown",
                tier="unclassified",
                track="scheduler",
                reason="invalid_baseline",
                candidate_ms=cand_win_ms,
                noise=noise,
                cpu_seconds=time.perf_counter() - t_start,
                calibration_status=cal_status,
                details={"candidate_decision": cand_decision, "error": str(exc)},
            )
    else:
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="missing_baseline",
            candidate_ms=cand_win_ms,
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details={"candidate_decision": cand_decision},
        )

    if cand_win_ms is None or base_win_ms is None or not is_positive_finite(base_win_ms):
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="uncovered_window",
            parent_ms=base_win_ms,
            candidate_ms=cand_win_ms,
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details={
                "candidate_decision": cand_decision,
                "parent_decision": parent_decision,
                "window_ms": cand_win_ms,
            },
        )

    effective_cand_ms = cand_win_ms + (cand_decision["host_ms"] if include_host_ms else 0.0)
    parent_host_ms = parent_decision["host_ms"] if parent_decision is not None else 0.0
    effective_base_ms = base_win_ms + (parent_host_ms if include_host_ms else 0.0)
    rel_change = (effective_cand_ms - effective_base_ms) / effective_base_ms
    advice = classify_advice(rel_change, noise=noise)

    return S1Report(
        status="completed",
        advice=advice,
        tier="tier_b_coarse",
        track="scheduler",
        reason="ok",
        parent_ms=effective_base_ms,
        candidate_ms=effective_cand_ms,
        relative_change=rel_change,
        uncertainty=noise,
        noise=noise,
        cpu_seconds=time.perf_counter() - t_start,
        calibration_status=cal_status,
        details={
            "window_ms": cand_win_ms,
            "parent_window_ms": base_win_ms,
            "candidate_host_ms": cand_decision["host_ms"],
            "parent_host_ms": parent_host_ms,
            "sandbox": cand_decision["sandbox"],
            "candidate_batches": cand_decision["batches"],
            "parent_batches": used_parent_batches,
        },
    )


def _rel_delta(parent_val: float, cand_val: float) -> float | None:
    if not is_positive_finite(parent_val) or not is_finite_number(cand_val):
        return None
    return (cand_val - parent_val) / parent_val


def compare_scheduler_policies(
    oracle: Any,
    requests: Sequence[SimRequest],
    parent_policy: str | PolicyFn,
    candidate_policy: str | PolicyFn,
    *,
    noise: float = 0.03,
    sim_kwargs: dict[str, Any] | None = None,
    primary_metric: str = "window_ms",
    candidate_oracle: Any = None,
    candidate_overlay: Any = None,
) -> S1Report:
    """Compare two continuous-batching scheduling policies under `VirtualClockSimulator`."""
    t_start = time.perf_counter()
    valid_metrics = (
        "window_ms",
        "e2e_p50_ms",
        "e2e_p95_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
    )
    if primary_metric not in valid_metrics:
        raise ValueError(f"primary_metric must be one of {valid_metrics}, got {primary_metric!r}")

    raw_cal = getattr(getattr(oracle, "calibration", None), "status", "uncalibrated_roofline")
    cal_status: CalibrationStatus = (
        raw_cal if isinstance(raw_cal, str) and raw_cal in _VALID_CALIBRATION_STATUSES else "uncalibrated_roofline"
    )  # type: ignore[assignment]

    kwargs = dict(sim_kwargs or {})
    def simulator(cost: Any) -> VirtualClockSimulator:
        options = dict(kwargs)
        if hasattr(cost, "deployment"):
            options.setdefault("block_size", cost.deployment.block_size)
        return VirtualClockSimulator(cost, **options)

    parent_metrics = simulator(oracle).run(requests, policy=parent_policy)
    candidate = oracle if candidate_oracle is None else candidate_oracle
    cand_metrics = simulator(candidate).run(requests, policy=candidate_policy, overlay=candidate_overlay)

    details: dict[str, Any] = {
        "primary_metric": primary_metric,
        "parent_policy": parent_policy if isinstance(parent_policy, str) else getattr(parent_policy, "__name__", "callable"),
        "candidate_policy": candidate_policy if isinstance(candidate_policy, str) else getattr(candidate_policy, "__name__", "callable"),
        "parent_metrics": parent_metrics.to_dict(),
        "candidate_metrics": cand_metrics.to_dict(),
        "metric_deltas": {
            "window_ms_rel": _rel_delta(parent_metrics.window_ms, cand_metrics.window_ms),
            "ttft_p50_rel": _rel_delta(parent_metrics.ttft_p50_ms, cand_metrics.ttft_p50_ms),
            "ttft_p95_rel": _rel_delta(parent_metrics.ttft_p95_ms, cand_metrics.ttft_p95_ms),
            "tpot_p50_rel": _rel_delta(parent_metrics.tpot_p50_ms, cand_metrics.tpot_p50_ms),
            "tpot_p95_rel": _rel_delta(parent_metrics.tpot_p95_ms, cand_metrics.tpot_p95_ms),
            "e2e_p50_rel": _rel_delta(parent_metrics.e2e_p50_ms, cand_metrics.e2e_p50_ms),
            "e2e_p95_rel": _rel_delta(parent_metrics.e2e_p95_ms, cand_metrics.e2e_p95_ms),
            "host_ms_delta": cand_metrics.total_host_ms - parent_metrics.total_host_ms,
            "preemptions_delta": cand_metrics.preemptions - parent_metrics.preemptions,
            "prefix_hit_rate_delta": cand_metrics.prefix_hit_rate - parent_metrics.prefix_hit_rate,
        },
    }

    if parent_metrics.uncovered_steps > 0 or cand_metrics.uncovered_steps > 0:
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="uncovered_steps",
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details=details,
        )

    if parent_metrics.completed_requests < len(requests) or cand_metrics.completed_requests < len(requests):
        return S1Report(
            status="inconclusive",
            advice="unknown",
            tier="unclassified",
            track="scheduler",
            reason="incomplete_simulation",
            noise=noise,
            cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status,
            details=details,
        )

    base_val = float(getattr(parent_metrics, primary_metric))
    cand_val = float(getattr(cand_metrics, primary_metric))
    if not requests or not (is_positive_finite(base_val) and is_positive_finite(cand_val)):
        return S1Report(
            status="inconclusive", track="scheduler", reason="invalid_simulation_window",
            noise=noise, cpu_seconds=time.perf_counter() - t_start,
            calibration_status=cal_status, details=details,
        )
    rel_change = _rel_delta(base_val, cand_val)
    advice = classify_advice(rel_change, noise=noise)

    return S1Report(
        status="completed",
        advice=advice,
        tier="tier_b_coarse",
        track="scheduler",
        reason="ok",
        parent_ms=base_val,
        candidate_ms=cand_val,
        relative_change=rel_change,
        uncertainty=noise,
        noise=noise,
        cpu_seconds=time.perf_counter() - t_start,
        calibration_status=cal_status,
        details=details,
    )


def _needs_self_arg(target: Any, attr_name: str) -> bool:
    if not inspect.isclass(target):
        return False
    try:
        raw = inspect.getattr_static(target, attr_name)
    except AttributeError:
        return False
    return not isinstance(raw, (staticmethod, classmethod))


def _can_bind_args(sig: inspect.Signature, num_args: int, *, with_self: bool) -> bool:
    args = [object()] * (num_args + (1 if with_self else 0))
    try:
        sig.bind(*args)
        return True
    except TypeError:
        return False


def probe_external_scheduler_adapter(target: Any) -> dict[str, Any]:
    """Structurally inspect an external scheduler object/class/module via `inspect.signature`.

    Fails closed without hardcoding vLLM version strings: detects either the InferRSI
    `evaluate(requests, table)` window interface or vLLM-like scheduler hooks
    (`add_request`, `schedule`, `update_from_output`).
    """
    if target is None:
        return {
            "supported": False,
            "mode": "unsupported",
            "reason": "invalid_target",
            "missing": ["evaluate", "add_request", "schedule", "update_from_output"],
            "signatures": {},
        }

    signatures: dict[str, str] = {}
    eval_incompatible = False

    # 1. Check InferRSI `evaluate(requests, table)` window hook.
    eval_fn = getattr(target, "evaluate", None)
    if callable(eval_fn):
        try:
            sig = inspect.signature(eval_fn)
            signatures["evaluate"] = str(sig)
            with_self = _needs_self_arg(target, "evaluate")
            if _can_bind_args(sig, 2, with_self=with_self):
                return {
                    "supported": True,
                    "mode": "evaluate_window",
                    "reason": "ok",
                    "missing": [],
                    "signatures": signatures,
                }
            eval_incompatible = True
        except (TypeError, ValueError):
            eval_incompatible = True

    # 2. Check vLLM-like scheduler hooks (`add_request`, `schedule`, `update_from_output`).
    required_vllm_hooks = ("add_request", "schedule", "update_from_output")
    missing: list[str] = []
    incompatible_hooks: list[str] = []

    for hook in required_vllm_hooks:
        attr = getattr(target, hook, None)
        if not callable(attr):
            missing.append(hook)
            continue
        try:
            sig = inspect.signature(attr)
        except (TypeError, ValueError):
            incompatible_hooks.append(hook)
            continue
        signatures[hook] = str(sig)
        with_self = _needs_self_arg(target, hook)
        if hook == "add_request":
            ok = _can_bind_args(sig, 1, with_self=with_self)
        elif hook == "schedule":
            ok = _can_bind_args(sig, 0, with_self=with_self)
        else:  # update_from_output: supports (scheduler_output, model_runner_output) or single output
            ok = _can_bind_args(sig, 2, with_self=with_self) or _can_bind_args(
                sig, 1, with_self=with_self
            )
        if not ok:
            incompatible_hooks.append(hook)

    if not missing and not incompatible_hooks:
        return {
            "supported": True,
            "mode": "vllm_like",
            "reason": "ok",
            "missing": [],
            "signatures": signatures,
        }

    if incompatible_hooks:
        reason = f"incompatible_hook_signature:{','.join(incompatible_hooks)}"
    elif eval_incompatible:
        reason = "incompatible_evaluate_signature"
    else:
        reason = "missing_required_hooks"

    return {
        "supported": False,
        "mode": "unsupported",
        "reason": reason,
        "missing": missing,
        "signatures": signatures,
    }


__all__ = [
    "BUILTIN_POLICIES",
    "PolicyFn",
    "ReplayMetrics",
    "ScheduledRequestView",
    "SimRequest",
    "VirtualClockSimulator",
    "compare_scheduler_policies",
    "compare_scheduler_windows",
    "probe_external_scheduler_adapter",
    "run_sandboxed_decisions",
    "window_ms",
]
