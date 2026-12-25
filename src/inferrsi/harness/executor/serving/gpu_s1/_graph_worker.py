"""Count operations without importing or executing either model source."""

import ast
import json
import sys
from collections import Counter


def _functions(source, entrypoint):
    functions = {}

    def collect(body, prefix=""):
        for node in body:
            if isinstance(node, ast.ClassDef):
                collect(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if entrypoint is None or entrypoint in (name, node.name):
                    functions[name] = node

    collect(ast.parse(source).body)
    return functions


# Coefficients per hidden element. Traffic counts both inputs and outputs.
_COSTS = {
    "clone": (2, 0),
    "contiguous": (2, 0),
    "copy_": (2, 0),
    "add": (3, 1),
    "mul": (3, 1),
    "rms_norm": (2, 5),
    "fused_add_rms_norm": (4, 6),
    "silu": (2, 4),
    "silu_and_mul": (3, 5),
    "gelu": (2, 8),
    "relu": (2, 1),
    "layer_norm": (2, 8),
    "softmax": (2, 5),
    "rotary_embedding": (2, 4),
}


class _Operations(ast.NodeVisitor):
    def __init__(self, contiguous_is_noop):
        self.ops = Counter()
        self.contiguous_is_noop = contiguous_is_noop
        self.tensors = set()

    def _tensor_call(self, call):
        func = call.func
        name = getattr(func, "attr", getattr(func, "id", ""))
        if name not in ("add", "mul"):
            return name in _COSTS
        # Collections and other Python objects also implement add().
        if isinstance(func, ast.Attribute):
            receiver = func.value
        elif call.args:
            receiver = call.args[0]
        else:
            return False
        if isinstance(receiver, ast.Name):
            return receiver.id == "torch" or receiver.id in self.tensors
        return isinstance(receiver, ast.Call) and self._tensor_call(receiver)

    def visit_FunctionDef(self, node):
        self.tensors = {
            a.arg for a in node.args.args if a.annotation and "Tensor" in ast.unparse(a.annotation)
        }
        # The input to a known tensor operator also establishes tensor data flow.
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and self._tensor_call(child):
                receiver = getattr(child.func, "value", None)
                if isinstance(receiver, ast.Name) and receiver.id != "torch":
                    self.tensors.add(receiver.id)
                elif child.args and isinstance(child.args[0], ast.Name):
                    self.tensors.add(child.args[0].id)
        for stmt in node.body:
            self.visit(stmt)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        if isinstance(node.test, ast.Constant):
            for stmt in node.body if node.test.value else node.orelse:
                self.visit(stmt)
        else:
            # shortcut: count both branches until verified branch frequencies are available.
            self.generic_visit(node)

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and self._tensor_call(node.value):
            self.tensors.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if any(isinstance(t, ast.Name) and t.id in self.tensors for t in node.targets):
            if isinstance(node.value, ast.BinOp):
                node.value.tensor_result = True
        self.visit(node.value)

    def visit_BinOp(self, node):
        if getattr(node, "tensor_result", False) or any(
            (isinstance(operand, ast.Name) and operand.id in self.tensors)
            or (isinstance(operand, ast.Call) and self._tensor_call(operand))
            for operand in (node.left, node.right)
        ):
            if isinstance(node.op, ast.Add):
                self.ops["add"] += 1
            elif isinstance(node.op, ast.Mult):
                self.ops["mul"] += 1
        self.generic_visit(node)

    def visit_Call(self, node):
        method = isinstance(node.func, ast.Attribute)
        name = node.func.attr if method else getattr(node.func, "id", "")
        if self._tensor_call(node):
            if name != "contiguous" or not self.contiguous_is_noop:
                self.ops[name] += 1
        elif method and name in ("item", "synchronize", "cpu", "numpy", "tolist", "graph_break"):
            self.ops[name] += 1
        elif method and name == "to":
            args = list(node.args[:1]) + [kw.value for kw in node.keywords if kw.arg == "device"]
            if any(isinstance(a, ast.Constant) and a.value == "cpu" for a in args):
                self.ops["cpu"] += 1
        self.generic_visit(node)


def changed_ops(parent_source, candidate_source, entrypoint, contiguous_is_noop):
    try:
        label = "parent"
        old = _functions(parent_source, entrypoint)
        label = "candidate"
        new = _functions(candidate_source, entrypoint)
    except (SyntaxError, ValueError, RecursionError):
        return label + "_syntax_error"
    delta = Counter()
    for name in sorted(old.keys() | new.keys()):
        if name in old and name in new and ast.dump(old[name]) == ast.dump(new[name]):
            continue
        for functions, sign in ((old, -1), (new, 1)):
            if name in functions:
                visitor = _Operations(contiguous_is_noop)
                visitor.visit(functions[name])
                for op, count in visitor.ops.items():
                    delta[op] += sign * count
    return delta


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or soft > 512 << 20:
            resource.setrlimit(resource.RLIMIT_AS, (512 << 20, hard))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    json.dump(changed_ops(*json.load(sys.stdin.buffer)), sys.stdout)
