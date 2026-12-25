"""S1-C: Code-aware Model & Graph Diff Analyzer (R3_model_graph).

Pure Python standard library core with optional isolated PyTorch instrumentation.
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import Advice, HardwareSpec, OpDeltaOverlay, Tier

# ---------------------------------------------------------------------------
# Public immutable data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphMetrics:
    """Static (AST) or traced (public PyTorch 2.x) graph-level metrics for a model/op."""

    backend: str  # "torch_public" | "ast_static"
    op_count: int
    estimated_flops: float
    estimated_bytes: float
    copy_bytes: float
    host_syncs: int
    cpu_transfers: int
    graph_breaks: int
    subgraph_count: int
    fused_op_count: int
    sync_locations: tuple[str, ...] = ()
    copy_locations: tuple[str, ...] = ()
    op_histogram: dict[str, int] = field(default_factory=dict)
    fixed_bytes: float = 0.0
    unresolved_branches: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sync_locations"] = list(self.sync_locations)
        data["copy_locations"] = list(self.copy_locations)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphMetrics:
        copied = dict(data)
        copied["sync_locations"] = tuple(copied.get("sync_locations", ()))
        copied["copy_locations"] = tuple(copied.get("copy_locations", ()))
        copied["op_histogram"] = dict(copied.get("op_histogram", {}))
        return cls(**copied)


@dataclass(frozen=True)
class GraphDiffReport:
    """Comparison report between parent and candidate model/graph implementations."""

    parent: GraphMetrics
    candidate: GraphMetrics
    overlay: OpDeltaOverlay
    tier: Tier
    advice: Advice
    reason: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent.to_dict(),
            "candidate": self.candidate.to_dict(),
            "overlay": self.overlay.to_dict(),
            "tier": self.tier,
            "advice": self.advice,
            "reason": self.reason,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Pure-stdlib Python AST static analyzer
# ---------------------------------------------------------------------------

_NON_HOT_METHODS: frozenset[str] = frozenset(
    {
        "__init__",
        "__repr__",
        "__str__",
        "__len__",
        "__hash__",
        "extra_repr",
        "reset_parameters",
        "load_weights",
        "process_weights_after_loading",
        "create_weights",
    }
)

_SYNC_METHODS: frozenset[str] = frozenset({"item", "tolist", "numpy", "synchronize"})
_COPY_METHODS: frozenset[str] = frozenset({"contiguous", "clone", "copy_"})
_CAST_METHODS: frozenset[str] = frozenset(
    {"float", "half", "bfloat16", "double", "int", "long", "short", "byte", "char", "type", "type_as"}
)
_VIEW_METHODS: frozenset[str] = frozenset(
    {
        "view",
        "reshape",
        "transpose",
        "permute",
        "unsqueeze",
        "squeeze",
        "expand",
        "expand_as",
        "chunk",
        "split",
        "tensor_split",
        "narrow",
        "detach",
        "select",
        "unbind",
        "flatten",
        "unflatten",
        "movedim",
        "swapdims",
        "swapaxes",
        "t",
    }
)
_METADATA_ATTRS: frozenset[str] = frozenset(
    {"shape", "size", "dtype", "device", "ndim", "dim", "numel", "stride", "is_contiguous", "layout"}
)
_LOGGER_METHODS: frozenset[str] = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_DYNAMIC_EXEC_FUNCS: frozenset[str] = frozenset({"eval", "exec", "__import__", "breakpoint"})

# Fused kernel patterns: (canonical_name, byte_factor_in_T, flop_factor_in_NH)
# T = num_tokens * hidden_size * dtype_bytes
# Unfused `add(x, res) + rms_norm(h)`: (3*T) + (2*T) = 5*T, 2 ops
# Fused `fused_add_rms_norm(x, res)`: 3*T, 1 op -> saves exactly 2*T and 1 op!
# Unfused `silu(gate) * up`: (2*T) + (3*T) = 5*T, 2 ops
# Fused `silu_and_mul(gate_up)`: 3*T, 1 op -> saves exactly 2*T and 1 op!
_FUSED_EXACT_PATTERNS: dict[str, tuple[str, float, float]] = {
    "fused_add_rms_norm": ("fused_add_rms_norm", 3.0, 5.0),
    "add_rms_norm": ("fused_add_rms_norm", 3.0, 5.0),
    "rmsnorm_add": ("fused_add_rms_norm", 3.0, 5.0),
    "fused_add_layernorm": ("fused_add_rms_norm", 3.0, 5.0),
    "fused_add_layer_norm": ("fused_add_rms_norm", 3.0, 5.0),
    "silu_and_mul": ("silu_and_mul", 3.0, 5.0),
    "fused_silu_and_mul": ("silu_and_mul", 3.0, 5.0),
    "swiglu": ("silu_and_mul", 3.0, 5.0),
    "fused_swiglu": ("silu_and_mul", 3.0, 5.0),
    "gelu_and_mul": ("gelu_and_mul", 3.0, 5.0),
    "geglu": ("gelu_and_mul", 3.0, 5.0),
    "fused_geglu": ("gelu_and_mul", 3.0, 5.0),
    "fused_moe": ("fused_moe", 4.0, 12.0),
    "fused_experts": ("fused_moe", 4.0, 12.0),
    "rotary_embedding": ("rotary_embedding", 2.0, 4.0),
    "apply_rotary_emb": ("rotary_embedding", 2.0, 4.0),
    "apply_rotary_pos_emb": ("rotary_embedding", 2.0, 4.0),
    "fused_rope": ("rotary_embedding", 2.0, 4.0),
    "batched_rotary_embedding": ("rotary_embedding", 2.0, 4.0),
    "flash_attn": ("flash_attn", 4.0, 0.0),  # FLOPs handled specially
    "flash_attn_func": ("flash_attn", 4.0, 0.0),
    "flash_attn_varlen_func": ("flash_attn", 4.0, 0.0),
    "flash_attn_with_kvcache": ("flash_attn", 4.0, 0.0),
    "scaled_dot_product_attention": ("flash_attn", 4.0, 0.0),
    "paged_attention": ("flash_attn", 4.0, 0.0),
    "paged_attention_v1": ("flash_attn", 4.0, 0.0),
    "paged_attention_v2": ("flash_attn", 4.0, 0.0),
    "rms_norm": ("rms_norm", 2.0, 4.0),
    "rmsnorm": ("rms_norm", 2.0, 4.0),
    "fused_rms_norm": ("rms_norm", 2.0, 4.0),
    "layer_norm": ("layer_norm", 2.0, 4.0),
    "fused_layer_norm": ("layer_norm", 2.0, 4.0),
    "fused_dropout_add": ("fused_dropout_add", 3.0, 2.0),
    "fused_bias_gelu": ("fused_bias_gelu", 2.0, 5.0),
    "fused_bias_silu": ("fused_bias_silu", 2.0, 5.0),
    "reshape_and_cache": ("reshape_and_cache", 2.0, 0.0),
    "reshape_and_cache_flash": ("reshape_and_cache", 2.0, 0.0),
}

_UNARY_TENSOR_OPS: frozenset[str] = frozenset(
    {
        "silu",
        "gelu",
        "relu",
        "relu2",
        "sigmoid",
        "tanh",
        "softmax",
        "log_softmax",
        "dropout",
        "exp",
        "log",
        "rsqrt",
        "sqrt",
        "sin",
        "cos",
        "neg",
        "abs",
        "pow",
        "mean",
        "sum",
        "var",
        "std",
        "max",
        "min",
        "amax",
        "amin",
        "clamp",
        "clip",
        "norm",
        "cumsum",
        "topk",
        "sort",
        "argsort",
        "argmax",
        "argmin",
        "triu",
        "tril",
        "where",
        "masked_fill",
        "masked_fill_",
        "embedding",
    }
)

_BINARY_TENSOR_OPS: frozenset[str] = frozenset(
    {"add", "add_", "sub", "sub_", "mul", "mul_", "div", "div_", "true_divide", "maximum", "minimum"}
)

_GEMM_OPS: frozenset[str] = frozenset({"linear", "matmul", "mm", "bmm", "addmm", "einsum"})

_DTYPE_TOKENS: frozenset[str] = frozenset(
    {
        "float",
        "float16",
        "float32",
        "float64",
        "bfloat16",
        "half",
        "double",
        "fp16",
        "bf16",
        "fp32",
        "fp8",
        "float8_e4m3fn",
        "float8_e5m2",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "long",
        "bool",
        "dtype",
    }
)


def _call_name(func: ast.expr) -> tuple[str, str]:
    """Return (leaf_name, dotted_prefix) for a Call.func node."""
    if isinstance(func, ast.Name):
        return func.id, ""
    if isinstance(func, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        parts.reverse()
        return func.attr, ".".join(parts)
    return "", ""


def _is_cpu_device_expr(expr: ast.expr) -> bool:
    """Return True if AST expression specifies a CPU device."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.strip().casefold().startswith("cpu")
    if isinstance(expr, ast.Call):
        leaf, _ = _call_name(expr.func)
        if leaf == "device" and expr.args:
            return _is_cpu_device_expr(expr.args[0])
    return False


def _is_dtype_expr(expr: ast.expr) -> bool:
    """Return True if AST expression looks like a dtype specification."""
    if isinstance(expr, ast.Name):
        return expr.id.casefold() in _DTYPE_TOKENS
    if isinstance(expr, ast.Attribute):
        return expr.attr.casefold() in _DTYPE_TOKENS
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.strip().casefold() in _DTYPE_TOKENS
    return False


def _is_pure_scalar_or_meta(expr: ast.expr) -> bool:
    """Heuristic check: True if expression is a pure literal or tensor shape/config metadata."""
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp):
        return _is_pure_scalar_or_meta(expr.operand)
    if isinstance(expr, ast.Tuple | ast.List):
        return all(_is_pure_scalar_or_meta(elt) for elt in expr.elts)
    if isinstance(expr, ast.Attribute):
        if expr.attr in _METADATA_ATTRS:
            return True
        # e.g. self.eps, self.hidden_size, self.scale, self.num_heads, cfg.eps
        if isinstance(expr.value, ast.Name) and expr.value.id in {"self", "cfg", "config", "math"}:
            lower = expr.attr.casefold()
            if any(
                tok in lower
                for tok in (
                    "eps",
                    "size",
                    "dim",
                    "num_head",
                    "n_head",
                    "head_dim",
                    "scale",
                    "num_",
                    "max_",
                    "min_",
                    "layer",
                    "tp_",
                    "pp_",
                    "rank",
                    "world",
                    "dropout",
                    "training",
                    "bias_flag",
                    "use_",
                    "enable_",
                    "is_",
                    "has_",
                )
            ):
                return True
    if isinstance(expr, ast.Subscript):
        return _is_pure_scalar_or_meta(expr.value)
    if isinstance(expr, ast.Call):
        leaf, prefix = _call_name(expr.func)
        if leaf in _METADATA_ATTRS or leaf in {"len", "range", "isinstance", "hasattr", "getattr", "type"}:
            return True
        if prefix == "math":
            return True
    if isinstance(expr, ast.Name):
        lower = expr.id.casefold()
        if lower in {
            "eps",
            "scale",
            "scaling",
            "dim",
            "axis",
            "keepdim",
            "dtype",
            "device",
            "none",
            "true",
            "false",
            "hidden_size",
            "head_dim",
            "num_heads",
            "seq_len",
            "batch_size",
            "i",
            "j",
            "k",
            "idx",
        }:
            return True
    if isinstance(expr, ast.BinOp):
        return _is_pure_scalar_or_meta(expr.left) and _is_pure_scalar_or_meta(expr.right)
    return False


def _contains_sync_call(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            leaf, _ = _call_name(child.func)
            if leaf in _SYNC_METHODS or leaf == "cpu":
                return True
    return False


def _is_data_dependent_if_test(test: ast.expr) -> bool:
    """Detect whether an `if` condition depends on tensor runtime values (Dynamo graph break)."""
    # Static None / identity / isinstance / config checks are NOT graph breaks
    if isinstance(test, ast.Compare):
        if all(isinstance(op, ast.Is | ast.IsNot) for op in test.ops):
            return False
        # Pure metadata / scalar comparison: e.g. x.ndim == 2, x.shape[0] > 0, self.tp_size > 1
        all_operands = [test.left, *test.comparators]
        if all(_is_pure_scalar_or_meta(op) for op in all_operands):
            return False
        # Otherwise compares a tensor expression (e.g. x.sum() > 0, x[0] == 1, x > 0)
        return True
    if isinstance(test, ast.BoolOp):
        return any(_is_data_dependent_if_test(v) for v in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_data_dependent_if_test(test.operand)
    if isinstance(test, ast.Call):
        leaf, _ = _call_name(test.func)
        if leaf in {"isinstance", "hasattr", "issubclass", "callable"}:
            return False
        if leaf in {"any", "all", "item", "bool", "isnan", "isinf", "isfinite", "equal"}:
            return True
        if not _is_pure_scalar_or_meta(test):
            return True
    if isinstance(test, ast.Subscript):
        if not _is_pure_scalar_or_meta(test):
            return True
    return False


def _is_main_guard(node: ast.If) -> bool:
    if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
        left = node.test.left
        right = node.test.comparators[0]
        if isinstance(left, ast.Name) and left.id == "__name__":
            if isinstance(right, ast.Constant) and right.value == "__main__":
                return True
    return False


class _AstGraphVisitor(ast.NodeVisitor):
    """AST visitor extracting ops, bytes, FLOPs, syncs, copies, and graph breaks."""

    def __init__(self, *, num_tokens: int, hidden_size: int, dtype_bytes: int) -> None:
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.dtype_bytes = dtype_bytes
        self.tensor_bytes = float(num_tokens * hidden_size * dtype_bytes)
        self.nh = float(num_tokens * hidden_size)
        self.gemm_flops = 2.0 * num_tokens * hidden_size * hidden_size
        self.weight_bytes = float(hidden_size * hidden_size * dtype_bytes)

        self.op_count = 0
        self.estimated_flops = 0.0
        self.estimated_bytes = 0.0
        self.fixed_bytes = 0.0
        self.copy_bytes = 0.0
        self.host_syncs = 0
        self.cpu_transfers = 0
        self.graph_breaks = 0
        self.fused_op_count = 0
        self.unresolved_branches = 0
        self.sync_locations: list[str] = []
        self.copy_locations: list[str] = []
        self.op_histogram: dict[str, int] = {}
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.owner = ""
        self.visited: set[str] = set()

    def _record_op(
        self, name: str, *, bytes_delta: float = 0.0, flops_delta: float = 0.0,
        fused: bool = False, weights: int = 0,
    ) -> None:
        self.op_count += 1
        self.fixed_bytes += weights * self.weight_bytes
        self.estimated_bytes += bytes_delta + weights * self.weight_bytes
        self.estimated_flops += flops_delta
        if fused:
            self.fused_op_count += 1
        self.op_histogram[name] = self.op_histogram.get(name, 0) + 1

    def _record_copy(self, name: str, lineno: int, *, bytes_delta: float | None = None) -> None:
        b = 2.0 * self.tensor_bytes if bytes_delta is None else bytes_delta
        self.copy_bytes += b
        self.copy_locations.append(f"L{lineno}:{name}")
        self._record_op(name, bytes_delta=b, flops_delta=0.0)

    def _record_sync(self, name: str, lineno: int) -> None:
        self.host_syncs += 1
        self.graph_breaks += 1
        self.sync_locations.append(f"L{lineno}:{name}")
        self.op_histogram[f"sync:{name}"] = self.op_histogram.get(f"sync:{name}", 0) + 1

    def _record_cpu_transfer(self, name: str, lineno: int) -> None:
        self.cpu_transfers += 1
        self.graph_breaks += 1
        b = 2.0 * self.tensor_bytes
        self.copy_bytes += b
        self.estimated_bytes += b
        self.copy_locations.append(f"L{lineno}:{name}")
        self.op_histogram["cpu_transfer"] = self.op_histogram.get("cpu_transfer", 0) + 1

    def analyze(self, tree: ast.Module, entrypoint: str | None) -> bool:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[node.name] = node
            elif isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.functions[f"{node.name}.{method.name}"] = method
        if not self.functions and entrypoint is None:
            self.visit(tree)
            return True
        target = entrypoint or "forward"
        if target not in self.functions:
            matches = [name for name in self.functions if name.endswith("." + target)]
            if not matches and entrypoint is None:
                matches = [name for name in self.functions if name.split(".")[-1] not in _NON_HOT_METHODS]
            if len(matches) != 1:
                return False
            target = matches[0]
        self._visit_body(target)
        return True

    def _visit_body(self, target: str) -> None:
        # Count each reachable body once to bound recursion and shared call paths.
        if target in self.visited:
            return
        self.visited.add(target)
        previous = self.owner
        self.owner = target.rpartition(".")[0]
        for stmt in self.functions[target].body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            self.visit(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
        self.owner = previous

    def visit_If(self, node: ast.If | ast.IfExp) -> None:
        if isinstance(node, ast.If) and _is_main_guard(node):
            return
        if isinstance(node.test, ast.Constant):
            branch = node.body if node.test.value else node.orelse
            if isinstance(branch, list):
                for stmt in branch:
                    self.visit(stmt)
                    if isinstance(stmt, (ast.Return, ast.Raise)):
                        break
            else:
                self.visit(branch)
            return
        # Only the predicate is guaranteed to execute. Summing both arms would
        # turn debug-only transfers into unconditional latency penalties.
        self.unresolved_branches += 1
        if _is_data_dependent_if_test(node.test) and not _contains_sync_call(node.test):
            self.graph_breaks += 1
        self.visit(node.test)

    visit_IfExp = visit_If

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        for value in node.values[:-1]:
            self.visit(value)
            if not isinstance(value, ast.Constant):
                self.unresolved_branches += 1
                return
            if bool(value.value) != isinstance(node.op, ast.And):
                return
        self.visit(node.values[-1])

    def visit_Try(self, node: ast.Try) -> None:
        self.graph_breaks += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        lineno = getattr(node, "lineno", 0)
        leaf, prefix = _call_name(node.func)
        target = f"{self.owner}.{leaf}" if prefix in ("self", "cls") else leaf
        if (isinstance(node.func, ast.Name) or prefix in ("self", "cls")) and target in self.functions:
            self.generic_visit(node)
            self._visit_body(target)
            return
        leaf_low = leaf.casefold()
        prefix_low = prefix.casefold()

        # 1. Explicit host syncs (.item, .tolist, .numpy, .synchronize)
        if leaf_low in _SYNC_METHODS:
            self._record_sync(leaf_low, lineno)
            self.generic_visit(node)
            return

        # 2. print(...) inside forward
        if leaf == "print" and prefix == "":
            has_tensor_arg = any(
                not _is_pure_scalar_or_meta(arg)
                for arg in node.args
            )
            # Also check f-strings containing non-metadata formatted values
            for arg in node.args:
                if isinstance(arg, ast.JoinedStr):
                    for part in arg.values:
                        if isinstance(part, ast.FormattedValue) and not _is_pure_scalar_or_meta(part.value):
                            has_tensor_arg = True
            if has_tensor_arg:
                self._record_sync("print", lineno)
            else:
                self.graph_breaks += 1
            self.generic_visit(node)
            return

        # 3. Logging calls in hot path
        if leaf_low in _LOGGER_METHODS and any(tok in prefix_low for tok in ("log", "logger", "logging")):
            self.graph_breaks += 1
            self.generic_visit(node)
            return

        # 4. Dynamic eval / exec / breakpoint
        if leaf_low in _DYNAMIC_EXEC_FUNCS and prefix == "":
            self.graph_breaks += 1
            self.generic_visit(node)
            return

        # 5. Host transfers: .cpu() or .to("cpu") / .to(device="cpu")
        if leaf_low == "cpu" and isinstance(node.func, ast.Attribute):
            self._record_cpu_transfer("cpu", lineno)
            self.generic_visit(node)
            return

        if leaf_low == "to" and isinstance(node.func, ast.Attribute):
            is_cpu = False
            is_dtype_cast = False
            for arg in node.args:
                if _is_cpu_device_expr(arg):
                    is_cpu = True
                elif _is_dtype_expr(arg):
                    is_dtype_cast = True
            for kw in node.keywords:
                if kw.arg == "device" and _is_cpu_device_expr(kw.value):
                    is_cpu = True
                elif kw.arg == "dtype":
                    is_dtype_cast = True
            if is_cpu:
                self._record_cpu_transfer("to_cpu", lineno)
            elif is_dtype_cast:
                self._record_copy("to_dtype", lineno)
            self.generic_visit(node)
            return

        # 6. Redundant HBM copy / layout / dtype cast ops
        if leaf_low in _COPY_METHODS:
            self._record_copy(leaf_low, lineno)
            self.generic_visit(node)
            return

        if leaf_low in _CAST_METHODS and isinstance(node.func, ast.Attribute):
            # Avoid misclassifying Python built-in or scalar module calls
            if not _is_pure_scalar_or_meta(node.func.value):
                self._record_copy(f"cast_{leaf_low}", lineno)
            self.generic_visit(node)
            return

        if leaf_low in {"cat", "concat", "concatenate", "stack"}:
            self._record_copy(leaf_low, lineno)
            self.generic_visit(node)
            return

        # 7. Zero-copy view / metadata methods
        if leaf_low in _VIEW_METHODS or leaf_low in _METADATA_ATTRS:
            self.generic_visit(node)
            return

        # 8. Exact fused kernel patterns
        if leaf_low in _FUSED_EXACT_PATTERNS:
            canon, byte_mult, flop_mult = _FUSED_EXACT_PATTERNS[leaf_low]
            flops = (
                4.0 * self.num_tokens * self.num_tokens * self.hidden_size
                if canon == "flash_attn"
                else flop_mult * self.nh
            )
            self._record_op(canon, bytes_delta=byte_mult * self.tensor_bytes, flops_delta=flops, fused=True)
            self.generic_visit(node)
            return

        # 9. Module attribute calls (e.g. self.input_layernorm(x, residual), self.qkv_proj(x), self.mlp(x))
        if prefix_low.startswith("self"):
            if "norm" in leaf_low:
                # vLLM-style fused residual add + norm: self.layernorm(x, residual)
                second_arg = node.args[1] if len(node.args) >= 2 else None
                second_is_weight_or_meta = False
                if second_arg is not None:
                    if _is_pure_scalar_or_meta(second_arg):
                        second_is_weight_or_meta = True
                    elif isinstance(second_arg, ast.Name) and "weight" in second_arg.id.casefold():
                        second_is_weight_or_meta = True
                    elif isinstance(second_arg, ast.Attribute) and "weight" in second_arg.attr.casefold():
                        second_is_weight_or_meta = True
                has_residual = (second_arg is not None and not second_is_weight_or_meta) or any(
                    kw.arg == "residual" for kw in node.keywords
                )
                if has_residual or "add" in leaf_low:
                    self._record_op(
                        "fused_add_rms_norm",
                        bytes_delta=3.0 * self.tensor_bytes,
                        flops_delta=5.0 * self.nh,
                        fused=True,
                    )
                else:
                    self._record_op(
                        "rms_norm",
                        bytes_delta=2.0 * self.tensor_bytes,
                        flops_delta=4.0 * self.nh,
                        fused=True,
                    )
                self.generic_visit(node)
                return

            if "qkv" in leaf_low:
                # Fused 3-way QKV projection: reads x once (1*T), reads 3*W, writes 3*T -> 4*T + 3*W
                self._record_op(
                    "fused_qkv_proj",
                    bytes_delta=4.0 * self.tensor_bytes, weights=3,
                    flops_delta=3.0 * self.gemm_flops,
                    fused=True,
                )
                self.generic_visit(node)
                return

            if "gate_up" in leaf_low or "w13" in leaf_low:
                # Fused 2-way gate+up projection: reads x once (1*T), reads 2*W, writes 2*T -> 3*T + 2*W
                self._record_op(
                    "fused_gate_up_proj",
                    bytes_delta=3.0 * self.tensor_bytes, weights=2,
                    flops_delta=2.0 * self.gemm_flops,
                    fused=True,
                )
                self.generic_visit(node)
                return

            if any(tok in leaf_low for tok in ("proj", "linear", "fc", "lm_head", "w1", "w2", "w3")):
                self._record_op(
                    "linear",
                    bytes_delta=2.0 * self.tensor_bytes, weights=1,
                    flops_delta=self.gemm_flops,
                )
                self.generic_visit(node)
                return

            if "rotary" in leaf_low or "rope" in leaf_low:
                self._record_op(
                    "rotary_embedding",
                    bytes_delta=2.0 * self.tensor_bytes,
                    flops_delta=4.0 * self.nh,
                    fused=True,
                )
                self.generic_visit(node)
                return

            if "act" in leaf_low and any(tok in leaf_low for tok in ("mul", "swiglu", "geglu", "silu")):
                self._record_op(
                    "silu_and_mul",
                    bytes_delta=3.0 * self.tensor_bytes,
                    flops_delta=5.0 * self.nh,
                    fused=True,
                )
                self.generic_visit(node)
                return

        # 10. Substring fused patterns (e.g. custom_fused_add_rms_norm, flashinfer_rmsnorm)
        if "fused" in leaf_low or "flash_attn" in leaf_low or "flashinfer" in leaf_low:
            if "add" in leaf_low and "norm" in leaf_low:
                self._record_op(
                    "fused_add_rms_norm",
                    bytes_delta=3.0 * self.tensor_bytes,
                    flops_delta=5.0 * self.nh,
                    fused=True,
                )
            elif "silu" in leaf_low or "gelu" in leaf_low or "swiglu" in leaf_low:
                self._record_op(
                    "silu_and_mul",
                    bytes_delta=3.0 * self.tensor_bytes,
                    flops_delta=5.0 * self.nh,
                    fused=True,
                )
            elif "moe" in leaf_low:
                self._record_op(
                    "fused_moe",
                    bytes_delta=4.0 * self.tensor_bytes,
                    flops_delta=12.0 * self.nh,
                    fused=True,
                )
            elif "attn" in leaf_low:
                self._record_op(
                    "flash_attn",
                    bytes_delta=4.0 * self.tensor_bytes,
                    flops_delta=4.0 * self.num_tokens * self.num_tokens * self.hidden_size,
                    fused=True,
                )
            else:
                self._record_op(
                    leaf_low,
                    bytes_delta=2.0 * self.tensor_bytes,
                    flops_delta=4.0 * self.nh,
                    fused=True,
                )
            self.generic_visit(node)
            return

        # 11. Standard GEMM / Linear functions
        if leaf_low in _GEMM_OPS:
            self._record_op(
                leaf_low,
                bytes_delta=2.0 * self.tensor_bytes, weights=1,
                flops_delta=self.gemm_flops,
            )
            self.generic_visit(node)
            return

        # 12. Standard unfused unary / binary tensor ops
        if leaf_low in _UNARY_TENSOR_OPS:
            flop_mult = 4.0 if leaf_low in {"silu", "gelu", "softmax", "log_softmax", "exp", "rsqrt", "sqrt", "sin", "cos"} else 2.0
            self._record_op(
                leaf_low,
                bytes_delta=2.0 * self.tensor_bytes,
                flops_delta=flop_mult * self.nh,
            )
            self.generic_visit(node)
            return

        if leaf_low in _BINARY_TENSOR_OPS:
            # Determine whether both inputs are tensor-like or one is scalar
            non_scalar_args = sum(1 for a in node.args if not _is_pure_scalar_or_meta(a))
            if isinstance(node.func, ast.Attribute) and not _is_pure_scalar_or_meta(node.func.value):
                non_scalar_args += 1
            byte_mult = 3.0 if non_scalar_args >= 2 else 2.0
            self._record_op(
                leaf_low.rstrip("_"),
                bytes_delta=byte_mult * self.tensor_bytes,
                flops_delta=1.0 * self.nh,
            )
            self.generic_visit(node)
            return

        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.MatMult):
            self._record_op(
                "matmul",
                bytes_delta=2.0 * self.tensor_bytes, weights=1,
                flops_delta=self.gemm_flops,
            )
            self.generic_visit(node)
            return

        if isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.Pow):
            left_scalar = _is_pure_scalar_or_meta(node.left)
            right_scalar = _is_pure_scalar_or_meta(node.right)
            if not (left_scalar and right_scalar):
                op_name = type(node.op).__name__.casefold()
                byte_mult = 2.0 if (left_scalar or right_scalar) else 3.0
                self._record_op(
                    op_name,
                    bytes_delta=byte_mult * self.tensor_bytes,
                    flops_delta=1.0 * self.nh,
                )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
            target_scalar = _is_pure_scalar_or_meta(node.target)
            val_scalar = _is_pure_scalar_or_meta(node.value)
            if not (target_scalar and val_scalar):
                op_name = type(node.op).__name__.casefold()
                byte_mult = 2.0 if val_scalar else 3.0
                self._record_op(
                    op_name,
                    bytes_delta=byte_mult * self.tensor_bytes,
                    flops_delta=1.0 * self.nh,
                )
        self.generic_visit(node)


def analyze_python_source_ast(
    source: str,
    *,
    num_tokens: int = 1024,
    hidden_size: int = 4096,
    dtype_bytes: int = 2,
    entrypoint: str | None = None,
) -> GraphMetrics:
    """Analyze Python model/layer source statically using pure stdlib AST.

    Detects host-device syncs, CPU transfers, redundant HBM copies/casts,
    Dynamo/CUDA-Graph break triggers, and fused vs unfused operator chains.
    """
    if num_tokens <= 0 or hidden_size <= 0 or dtype_bytes <= 0:
        raise ValueError(
            f"num_tokens ({num_tokens}), hidden_size ({hidden_size}), and dtype_bytes ({dtype_bytes}) must be > 0"
        )
    tree = ast.parse(source)
    visitor = _AstGraphVisitor(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        dtype_bytes=dtype_bytes,
    )
    resolved = visitor.analyze(tree, entrypoint)
    subgraph_count = 1 + visitor.graph_breaks
    return GraphMetrics(
        backend="ast_static" if resolved else "ast_unresolved",
        op_count=visitor.op_count,
        estimated_flops=visitor.estimated_flops,
        estimated_bytes=visitor.estimated_bytes,
        fixed_bytes=visitor.fixed_bytes,
        copy_bytes=visitor.copy_bytes,
        host_syncs=visitor.host_syncs,
        cpu_transfers=visitor.cpu_transfers,
        graph_breaks=visitor.graph_breaks,
        subgraph_count=subgraph_count,
        fused_op_count=visitor.fused_op_count,
        sync_locations=tuple(visitor.sync_locations),
        copy_locations=tuple(visitor.copy_locations),
        op_histogram=dict(visitor.op_histogram),
        unresolved_branches=visitor.unresolved_branches,
    )


# ---------------------------------------------------------------------------
# TORCH_LOGS="fusion,output_code" public log parser
# ---------------------------------------------------------------------------

_RE_TRITON_KERNEL = re.compile(r"\b(triton_(poi|red|per|tem)_fused_[A-Za-z0-9_]+)\b")
_RE_TRITON_JIT = re.compile(r"@triton\.jit\b")
_RE_EXTERN_KERNEL = re.compile(r"\bextern_kernels\.[A-Za-z0-9_]+\b")
_RE_COMPILED_CALL = re.compile(r"^\s*def\s+call\s*\(", re.MULTILINE)
_RE_FUSION_EVENT = re.compile(
    r"\b(?:fuse_nodes|fusing|fused\s+\d+\s+nodes|can_fuse\s*[:=]\s*true|score_fusion)\b",
    re.IGNORECASE,
)
_RE_FUSION_REJECT = re.compile(
    r"\b(?:cannot\s+fuse|can_fuse\s*[:=]\s*false|skip(?:ping)?\s+fusion|not\s+fusible)\b",
    re.IGNORECASE,
)
_RE_GRAPH_BREAK_LOG = re.compile(r"\bgraph\s+break\b", re.IGNORECASE)


def parse_torch_logs_fusion(log_text: str) -> dict[str, int]:
    """Parse public `TORCH_LOGS="fusion,output_code"` text into structured fusion counts."""
    unique_kernels: dict[str, str] = {}
    for match in _RE_TRITON_KERNEL.finditer(log_text):
        unique_kernels[match.group(1)] = match.group(2)

    poi = sum(1 for kind in unique_kernels.values() if kind == "poi")
    red = sum(1 for kind in unique_kernels.values() if kind in ("red", "per"))
    tem = sum(1 for kind in unique_kernels.values() if kind == "tem")
    jit_count = len(_RE_TRITON_JIT.findall(log_text))
    fused_kernels = max(len(unique_kernels), jit_count)

    fusion_events = 0
    fusion_rejections = 0
    graph_breaks = 0
    for line in log_text.splitlines():
        if _RE_FUSION_REJECT.search(line):
            fusion_rejections += 1
        elif _RE_FUSION_EVENT.search(line):
            fusion_events += 1
        if _RE_GRAPH_BREAK_LOG.search(line):
            graph_breaks += 1

    return {
        "fused_kernels": fused_kernels,
        "pointwise_fused": poi,
        "reduction_fused": red,
        "template_fused": tem,
        "fusion_events": fusion_events,
        "fusion_rejections": fusion_rejections,
        "extern_kernel_calls": len(_RE_EXTERN_KERNEL.findall(log_text)),
        "compiled_graphs": len(_RE_COMPILED_CALL.findall(log_text)),
        "graph_breaks": graph_breaks,
    }


# ---------------------------------------------------------------------------
# Optional public PyTorch 2.x instrumentation (100% public APIs only!)
# ---------------------------------------------------------------------------

_TORCH_VIEW_OP_SUBSTRINGS: tuple[str, ...] = (
    "aten.view",
    "aten._unsafe_view",
    "aten.reshape",
    "aten.transpose",
    "aten.permute",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.slice",
    "aten.select",
    "aten.expand",
    "aten.t.",
    "aten.detach",
    "aten.alias",
    "aten.as_strided",
    "aten.split",
    "aten.chunk",
)

_TORCH_FUSED_NODE_TOKENS: tuple[str, ...] = (
    "fused",
    "rms_norm",
    "layer_norm",
    "scaled_dot_product_attention",
    "silu_and_mul",
    "rotary",
    "flash_attn",
)


def _iter_tensors(obj: Any, torch_mod: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(obj, torch_mod.Tensor):
        out.append(obj)
    elif isinstance(obj, tuple | list):
        for item in obj:
            out.extend(_iter_tensors(item, torch_mod))
    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(_iter_tensors(item, torch_mod))
    return out


def _map_tensors_to_device(obj: Any, torch_mod: Any, device: str) -> Any:
    if isinstance(obj, torch_mod.Tensor):
        if obj.device.type != device:
            return obj.to(device=device)
        return obj
    if isinstance(obj, tuple):
        return tuple(_map_tensors_to_device(x, torch_mod, device) for x in obj)
    if isinstance(obj, list):
        return [_map_tensors_to_device(x, torch_mod, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _map_tensors_to_device(v, torch_mod, device) for k, v in obj.items()}
    return obj


def _tensor_nbytes(t: Any) -> float:
    return float(t.numel() * t.element_size())


def analyze_torch_callable(
    fn: Callable[..., Any],
    example_args: tuple[Any, ...],
    *,
    example_kwargs: dict[str, Any] | None = None,
    custom_flop_formulas: dict[Any, Callable[..., Any]] | None = None,
) -> GraphMetrics:
    """Trace a trusted in-process callable on CPU or the meta device.

    Uses:
    - `device='meta'` tensors (avoiding CPU-only `device='cuda'` crash, PyTorch #122109),
    - `TorchDispatchMode` for op/byte/sync/copy counting,
    - `torch.utils.flop_counter.FlopCounterMode` (+ optional `custom_flop_formulas`),
    - `torch.compile(fn, backend=custom_fx_inspector)` for subgraph & graph-break counts.

    Raises `RuntimeError("torch_unavailable")` cleanly if PyTorch is not installed.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("torch_unavailable") from exc
    try:
        from torch.overrides import TorchDispatchMode
    except ImportError:
        from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    kwargs = dict(example_kwargs or {})

    # Determine safe target device: prefer "meta" to avoid PyTorch #122109 CPU-only CUDA crash,
    # unless fn is an nn.Module with live CPU parameters (prevent device mismatch).
    target_device = "meta"
    if isinstance(fn, torch.nn.Module):
        params = list(fn.parameters())
        if params and all(p.device.type == "cpu" for p in params):
            target_device = "cpu"
        elif params and any(p.device.type == "cuda" for p in params) and not torch.cuda.is_available():
            target_device = "meta"

    safe_args = _map_tensors_to_device(example_args, torch, target_device)
    safe_kwargs = _map_tensors_to_device(kwargs, torch, target_device)

    state: dict[str, Any] = {
        "op_count": 0,
        "estimated_bytes": 0.0,
        "copy_bytes": 0.0,
        "host_syncs": 0,
        "cpu_transfers": 0,
        "fused_op_count": 0,
        "sync_locations": [],
        "copy_locations": [],
        "op_histogram": {},
    }

    class _PublicAuditDispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kw: dict[str, Any] | None = None) -> Any:
            kw = kw or {}
            op_name = str(func)
            in_tensors = _iter_tensors((args, kw), torch)
            is_view = any(tok in op_name for tok in _TORCH_VIEW_OP_SUBSTRINGS)

            if "_local_scalar_dense" in op_name:
                state["host_syncs"] += 1
                state["sync_locations"].append(op_name)
                state["op_histogram"][op_name] = state["op_histogram"].get(op_name, 0) + 1
                if in_tensors and in_tensors[0].device.type == "meta":
                    return 0.0 if in_tensors[0].is_floating_point() else 0
                return func(*args, **kw)

            out = func(*args, **kw)
            out_tensors = _iter_tensors(out, torch)

            if not is_view:
                state["op_count"] += 1
                state["op_histogram"][op_name] = state["op_histogram"].get(op_name, 0) + 1
                io_bytes = sum(_tensor_nbytes(t) for t in in_tensors) + sum(_tensor_nbytes(t) for t in out_tensors)
                state["estimated_bytes"] += io_bytes
                if any(tok in op_name.casefold() for tok in _TORCH_FUSED_NODE_TOKENS):
                    state["fused_op_count"] += 1

            if "_to_copy" in op_name and in_tensors:
                src = in_tensors[0]
                dst_dev = kw.get("device")
                dst_dtype = kw.get("dtype")
                nbytes = 2.0 * _tensor_nbytes(src)
                if dst_dev is not None and str(dst_dev).startswith("cpu") and src.device.type != "cpu":
                    state["cpu_transfers"] += 1
                    state["copy_bytes"] += nbytes
                    state["copy_locations"].append(f"{op_name}:cpu")
                elif dst_dtype is not None and dst_dtype != src.dtype:
                    state["copy_bytes"] += nbytes
                    state["copy_locations"].append(f"{op_name}:dtype")
            elif ("aten.clone" in op_name or "aten.copy_" in op_name) and in_tensors:
                nbytes = 2.0 * _tensor_nbytes(in_tensors[0])
                state["copy_bytes"] += nbytes
                state["copy_locations"].append(op_name)

            return out

    # Pass 1: Dispatch mode + FlopCounterMode
    flop_kwargs: dict[str, Any] = {"display": False}
    if custom_flop_formulas:
        flop_kwargs["custom_mapping"] = dict(custom_flop_formulas)

    with torch.no_grad():
        with FlopCounterMode(**flop_kwargs) as flop_counter:
            with _PublicAuditDispatchMode():
                fn(*safe_args, **safe_kwargs)
        total_flops = float(flop_counter.get_total_flops())

    # Pass 2: Public torch.compile(fn, backend=custom_fx_inspector) for subgraph / graph-break counting
    subgraph_count = 0
    fx_fused_count = 0

    def _custom_fx_inspector(gm: Any, example_inputs: Any) -> Any:
        nonlocal subgraph_count, fx_fused_count
        subgraph_count += 1
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                target_str = str(node.target).casefold()
                if any(tok in target_str for tok in _TORCH_FUSED_NODE_TOKENS):
                    fx_fused_count += 1
        return gm.forward

    try:
        torch.compiler.reset()
        compiled_fn = torch.compile(fn, backend=_custom_fx_inspector)
        with torch.no_grad():
            compiled_fn(*safe_args, **safe_kwargs)
    except Exception:
        # If Dynamo fails to compile a construct containing syncs/breaks, infer breaks conservatively.
        if subgraph_count == 0:
            subgraph_count = 1 + state["host_syncs"] + state["cpu_transfers"]

    subgraph_count = max(1, subgraph_count)
    graph_breaks = max(0, subgraph_count - 1)
    # Include explicit sync/cpu-transfer breaks if Dynamo could not split them on meta tensors.
    graph_breaks = max(graph_breaks, state["host_syncs"] + state["cpu_transfers"])
    subgraph_count = max(subgraph_count, 1 + graph_breaks)

    return GraphMetrics(
        backend="torch_public",
        op_count=state["op_count"],
        estimated_flops=total_flops,
        estimated_bytes=state["estimated_bytes"],
        copy_bytes=state["copy_bytes"],
        host_syncs=state["host_syncs"],
        cpu_transfers=state["cpu_transfers"],
        graph_breaks=graph_breaks,
        subgraph_count=subgraph_count,
        fused_op_count=max(state["fused_op_count"], fx_fused_count),
        sync_locations=tuple(state["sync_locations"]),
        copy_locations=tuple(state["copy_locations"]),
        op_histogram=dict(state["op_histogram"]),
    )


# ---------------------------------------------------------------------------
# Diff & Tier A/B/C classification
# ---------------------------------------------------------------------------


def _try_torch_analyze_source(
    source: str,
    entrypoint: str,
    *,
    num_tokens: int,
    hidden_size: int,
    dtype_bytes: int,
    example_shapes: dict[str, tuple[int, ...]] | None,
) -> GraphMetrics | None:
    """Trace each source in a separate namespace, with no unsandboxed fallback."""
    from .scheduler_replay import _build_bwrap_command, _clean_cpu_only_env, _invoke_subprocess

    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("cpu_isolation_unavailable")
    payload = json.dumps({
        "source": source, "entrypoint": entrypoint, "num_tokens": num_tokens,
        "hidden_size": hidden_size, "dtype_bytes": dtype_bytes, "example_shapes": example_shapes,
    }, allow_nan=False).encode()
    with tempfile.TemporaryDirectory(prefix="gpu_s1_graph_") as directory:
        work = Path(directory)
        package = work / "trace_lib"
        package.mkdir()
        (package / "__init__.py").touch()
        for module in ("contracts.py", "graph_diff.py"):
            shutil.copyfile(Path(__file__).with_name(module), package / module)
        shutil.copyfile(Path(__file__).with_name("_graph_worker.py"), work / "_runner.py")
        rc, out, _, timed_out, _ = _invoke_subprocess(
            _build_bwrap_command(bwrap, work, sys.executable), stdin_bytes=payload,
            timeout_s=20.0, env=_clean_cpu_only_env(), cwd=None, max_output_bytes=1_048_576,
        )
    if timed_out or rc or len(out) > 1_048_576:
        raise RuntimeError("isolated_graph_trace_failed")
    data = json.loads(out)
    if "error" in data:
        raise RuntimeError(data["error"])
    result = GraphMetrics.from_dict(data)
    for key, value in data.items():
        if key not in {"backend", "op_histogram", "sync_locations", "copy_locations"}:
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid graph metrics")
    return result


def _layer_edits(
    parent: GraphMetrics, candidate: GraphMetrics, contiguous_is_noop: bool,
) -> dict[str, int]:
    """Recognize complete operation changes whose net cost can replace the analytic delta."""
    if parent.backend != "ast_static" or candidate.backend != "ast_static":
        return {}
    ops = Counter(candidate.op_histogram)
    ops.subtract(parent.op_histogram)
    # A transpose or a different memory format can force actual materialization.
    # Layout evidence must be provided by the caller for the measured no-op case.
    if ops["contiguous"] and contiguous_is_noop is not True:
        return {}
    if candidate.graph_breaks - parent.graph_breaks != ops["sync:item"] + ops["sync:synchronize"]:
        return {}
    edits = {}
    # Removing a fused op incurs the cost of its entire unfused equivalent.
    ops["mul"] += ops.pop("mult", 0)
    for fused, first, second, name in (
        ("silu_and_mul", "silu", "mul", "split_silu"),
        ("fused_add_rms_norm", "add", "rms_norm", "split_norm"),
    ):
        n = -ops.pop(fused, 0)
        if n:
            edits[name] = n
            ops[first] -= n
            ops[second] -= n
    for op, name in (("sync:item", "item"), ("sync:synchronize", "synchronize"),
                     ("clone", "clone"), ("copy_", "copy_into"), ("contiguous", "contiguous")):
        if count := ops.pop(op, 0):
            edits[name] = count
    return {} if any(ops.values()) else edits


def diff_graph_sources(
    parent_source: str,
    candidate_source: str,
    *,
    hidden_size: int = 4096,
    num_tokens: int = 1024,
    dtype_bytes: int = 2,
    hardware: HardwareSpec | None = None,
    try_torch: bool = True,
    entrypoint: str | None = None,
    example_shapes: dict[str, tuple[int, ...]] | None = None,
    contiguous_is_noop: bool = False,
) -> GraphDiffReport:
    """Compare parent vs candidate Python model/op sources and emit an `OpDeltaOverlay` + advice."""
    if min(num_tokens, hidden_size, dtype_bytes) <= 0:
        raise ValueError("Graph dimensions and dtype size must be positive")
    warnings: list[str] = []
    parent_metrics: GraphMetrics | None = None
    candidate_metrics: GraphMetrics | None = None

    if try_torch and entrypoint:
        try:
            parent_metrics = _try_torch_analyze_source(
                parent_source,
                entrypoint,
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                dtype_bytes=dtype_bytes,
                example_shapes=example_shapes,
            )
            if parent_metrics is not None:
                candidate_metrics = _try_torch_analyze_source(
                    candidate_source,
                    entrypoint,
                    num_tokens=num_tokens,
                    hidden_size=hidden_size,
                    dtype_bytes=dtype_bytes,
                    example_shapes=example_shapes,
                )
        except Exception as exc:
            warnings.append(f"torch_public_fallback_to_ast: {type(exc).__name__}: {exc}")
            parent_metrics = None
            candidate_metrics = None

    if parent_metrics is None or candidate_metrics is None:
        parent_metrics = analyze_python_source_ast(
            parent_source,
            entrypoint=entrypoint,
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            dtype_bytes=dtype_bytes,
        )
        try:
            candidate_metrics = analyze_python_source_ast(
                candidate_source,
                entrypoint=entrypoint,
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                dtype_bytes=dtype_bytes,
            )
        except SyntaxError as exc:
            empty = GraphMetrics(
                backend="ast_static",
                op_count=0,
                estimated_flops=0.0,
                estimated_bytes=0.0,
                copy_bytes=0.0,
                host_syncs=0,
                cpu_transfers=0,
                graph_breaks=1,
                subgraph_count=2,
                fused_op_count=0,
            )
            reason = f"candidate_syntax_error:{exc.msg}"
            overlay = OpDeltaOverlay(
                source="graph_diff",
                delta_graph_breaks_per_step=1,
                cliff_reasons=(reason,),
            )
            return GraphDiffReport(
                parent=parent_metrics,
                candidate=empty,
                overlay=overlay,
                tier="tier_a_cliff",
                advice="regression",
                reason=reason,
                warnings=tuple(warnings),
            )

    if parent_metrics.unresolved_branches or candidate_metrics.unresolved_branches:
        warnings.append("ast_skipped_conditional_paths")
    if "ast_unresolved" in (parent_metrics.backend, candidate_metrics.backend):
        return GraphDiffReport(
            parent=parent_metrics, candidate=candidate_metrics,
            overlay=OpDeltaOverlay(source="graph_diff"), tier="unclassified",
            advice="unknown", reason="unresolved_graph_entrypoint", warnings=tuple(warnings),
        )

    delta_ops = candidate_metrics.op_count - parent_metrics.op_count
    delta_flops = candidate_metrics.estimated_flops - parent_metrics.estimated_flops
    delta_bytes = candidate_metrics.estimated_bytes - parent_metrics.estimated_bytes
    delta_copy_bytes = candidate_metrics.copy_bytes - parent_metrics.copy_bytes
    delta_host_syncs = candidate_metrics.host_syncs - parent_metrics.host_syncs
    delta_cpu_transfers = candidate_metrics.cpu_transfers - parent_metrics.cpu_transfers
    delta_graph_breaks = candidate_metrics.graph_breaks - parent_metrics.graph_breaks
    delta_fused_ops = candidate_metrics.fused_op_count - parent_metrics.fused_op_count

    cliff_reasons: list[str] = []
    if delta_host_syncs > 0:
        cliff_reasons.append(f"added_host_syncs:+{delta_host_syncs}")
    if delta_cpu_transfers > 0:
        cliff_reasons.append(f"added_cpu_transfers:+{delta_cpu_transfers}")
    if delta_graph_breaks > 0:
        cliff_reasons.append(f"added_graph_breaks:+{delta_graph_breaks}")

    # Apply Tier A / B / C decision policy
    tier: Tier
    advice: Advice
    reason: str

    if cliff_reasons:
        tier = "tier_a_cliff"
        advice = "regression"
        reason = "; ".join(cliff_reasons)
    elif delta_host_syncs < 0 or delta_cpu_transfers < 0 or delta_graph_breaks < 0:
        tier = "tier_a_cliff"
        advice = "improvement"
        eliminated: list[str] = []
        if delta_host_syncs < 0:
            eliminated.append(f"host_syncs:{delta_host_syncs}")
        if delta_cpu_transfers < 0:
            eliminated.append(f"cpu_transfers:{delta_cpu_transfers}")
        if delta_graph_breaks < 0:
            eliminated.append(f"graph_breaks:{delta_graph_breaks}")
        reason = "eliminated_" + "_".join(eliminated)
    elif delta_copy_bytes > 0 and delta_bytes > 0:
        tier = "tier_b_coarse"
        advice = "regression"
        reason = f"added_redundant_copies:+{int(delta_copy_bytes)}_bytes"
    elif delta_copy_bytes < 0 and delta_bytes < 0 and delta_ops <= 0:
        tier = "tier_b_coarse"
        advice = "improvement"
        reason = f"eliminated_redundant_copies:{int(delta_copy_bytes)}_bytes"
    elif delta_bytes < 0 and delta_ops < 0:
        tier = "tier_b_coarse"
        advice = "improvement"
        reason = f"fused_ops_reduced_bytes_and_launches:ops={delta_ops},bytes={int(delta_bytes)}"
    elif delta_bytes > 0 and delta_ops > 0:
        tier = "tier_b_coarse"
        advice = "regression"
        reason = f"unfused_ops_increased_bytes_and_launches:ops=+{delta_ops},bytes=+{int(delta_bytes)}"
    elif delta_bytes < 0 and delta_ops <= 0 and delta_flops <= 0:
        tier = "tier_b_coarse"
        advice = "improvement"
        reason = f"reduced_hbm_bytes:{int(delta_bytes)}"
    elif delta_bytes > 0 and delta_ops >= 0 and delta_flops >= 0:
        tier = "tier_b_coarse"
        advice = "regression"
        reason = f"increased_hbm_bytes:+{int(delta_bytes)}"
    elif delta_ops == 0 and delta_bytes == 0 and delta_copy_bytes == 0 and delta_flops == 0:
        tier = "tier_c_microarch"
        advice = "unknown"
        reason = "no_measurable_graph_delta"
    else:
        tier = "tier_c_microarch"
        advice = "unknown"
        reason = "subtle_or_mixed_graph_tradeoff"

    features: dict[str, float] = {
        "delta_op_count": float(delta_ops),
        "delta_flops": float(delta_flops),
        "delta_bytes": float(delta_bytes),
        "delta_copy_bytes": float(delta_copy_bytes),
        "delta_host_syncs": float(delta_host_syncs),
        "delta_cpu_transfers": float(delta_cpu_transfers),
        "delta_graph_breaks": float(delta_graph_breaks),
        "delta_fused_ops": float(delta_fused_ops),
        "parent_op_count": float(parent_metrics.op_count),
        "candidate_op_count": float(candidate_metrics.op_count),
    }

    if hardware is not None and hardware.hbm_bw_gb_s > 0.0:
        # Rough per-layer analytical delta in microseconds for residual calibration features
        mem_us = (delta_bytes / (hardware.hbm_bw_gb_s * hardware.default_memory_eff * 1e9)) * 1e6
        launch_us = delta_ops * hardware.launch_overhead_eager_us
        sync_us = (delta_host_syncs + delta_cpu_transfers) * hardware.host_sync_penalty_us
        break_us = delta_graph_breaks * hardware.graph_break_penalty_us
        features["estimated_delta_us_per_layer"] = round(mem_us + launch_us + sync_us + break_us, 4)

    overlay = OpDeltaOverlay(
        source="graph_diff",
        layer_edits=_layer_edits(parent_metrics, candidate_metrics, contiguous_is_noop),
        reference_tokens=num_tokens,
        delta_bytes_per_token=(delta_bytes - candidate_metrics.fixed_bytes + parent_metrics.fixed_bytes) / num_tokens,
        delta_flops_per_token=delta_flops / num_tokens,
        delta_bytes_per_layer=float(delta_bytes),
        delta_flops_per_layer=float(delta_flops),
        delta_kernel_launches_per_layer=int(delta_ops),
        delta_host_syncs_per_step=int(delta_host_syncs + delta_cpu_transfers),
        delta_graph_breaks_per_step=int(delta_graph_breaks),
        cliff_reasons=tuple(cliff_reasons),
        features=features,
    )

    return GraphDiffReport(
        parent=parent_metrics,
        candidate=candidate_metrics,
        overlay=overlay,
        tier=tier,
        advice=advice,
        reason=reason,
        warnings=tuple(warnings),
    )


def diff_graph_files(
    parent_path: Path | str,
    candidate_path: Path | str,
    **kwargs: Any,
) -> GraphDiffReport:
    """Read two Python files and compare them via `diff_graph_sources`."""
    p_path = Path(parent_path)
    c_path = Path(candidate_path)
    return diff_graph_sources(
        p_path.read_text(encoding="utf-8"),
        c_path.read_text(encoding="utf-8"),
        **kwargs,
    )
