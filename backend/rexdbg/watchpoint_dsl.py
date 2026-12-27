"""Safe AST-compiled conditional watchpoint DSL for live tensor breakpoints (zero eval())."""
from __future__ import annotations

import ast
import operator
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_ALLOWED_NAMES = {
    "l2",
    "norm",
    "mean",
    "std",
    "min",
    "max",
    "max_abs",
    "sparsity",
    "kurtosis",
    "entropy",
    "refusal",
    "compliance",
    "delta_l2",
    "cos",
    "top1",
    "nan_or_inf",
}
_ALLOWED_FUNCS = {"abs", "min", "max"}


def compile_watchpoint(expr: str) -> ast.Expression:
    """Parse and strictly validate a conditional watchpoint expression (no arbitrary Python execution)."""
    src = str(expr or "").strip()
    if not src or len(src) > 256:
        raise ValueError("watchpoint expression must be 1..256 chars")
    tree = ast.parse(src, mode="eval")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.BinOp, ast.Constant)):
            continue
        if isinstance(node, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Add, ast.Sub, ast.Mult, ast.Div)):
            continue
        if isinstance(node, ast.Name):
            if node.id not in _ALLOWED_NAMES and node.id not in _ALLOWED_FUNCS:
                raise ValueError(f"unsupported watchpoint symbol: {node.id}")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise ValueError("only abs(), min(), max() calls are allowed in watchpoints")
            continue
        raise ValueError(f"disallowed syntax in watchpoint DSL: {type(node).__name__}")
    return tree


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, 0.0)
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not bool(v)
        if isinstance(node.op, ast.USub):
            return -float(v)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(val, env)) for val in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(val, env)) for val in node.values)
    if isinstance(node, ast.BinOp):
        fn = _BIN_OPS[type(node.op)]
        return fn(float(_eval_node(node.left, env)), float(_eval_node(node.right, env)))
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env)
            if not _CMP_OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call):
        fname = node.func.id  # type: ignore[attr-defined]
        args = [_eval_node(a, env) for a in node.args]
        if fname == "abs":
            return abs(float(args[0]))
        if fname == "min":
            return min(float(a) for a in args)
        if fname == "max":
            return max(float(a) for a in args)
    raise ValueError("invalid watchpoint node")


def eval_watchpoint(expr: str, stats: dict[str, Any]) -> bool:
    """Safely evaluate compiled watchpoint expression against live boundary tensor stats."""
    tree = compile_watchpoint(expr)
    env = {
        "l2": float(stats.get("l2") or 0.0),
        "norm": float(stats.get("l2") or 0.0),
        "mean": float(stats.get("mean") or 0.0),
        "std": float(stats.get("std") or 0.0),
        "min": float(stats.get("min") or 0.0),
        "max": float(stats.get("max") or 0.0),
        "max_abs": max(abs(float(stats.get("min") or 0.0)), abs(float(stats.get("max") or 0.0))),
        "sparsity": float(stats.get("sparsity") or 0.0),
        "kurtosis": float(stats.get("kurtosis") or 0.0),
        "entropy": float(stats.get("entropy") or 0.0),
        "refusal": float(stats.get("refusal") or 0.0),
        "compliance": float(stats.get("compliance") or 0.0),
        "delta_l2": float(stats.get("delta_l2") or 0.0),
        "cos": float(stats.get("cos") if stats.get("cos") is not None else 1.0),
        "top1": str(stats.get("top1") or ""),
        "nan_or_inf": bool(stats.get("nan_or_inf") or False),
    }
    return bool(_eval_node(tree, env))
