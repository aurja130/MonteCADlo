"""Safe arithmetic expressions over named model parameters.

Numeric model fields hold an ``Expr``: a number or a string such as ``"pitch/2"``.
Strings are evaluated with a whitelisted AST walker (no attribute access, no
arbitrary calls), against the model's parameters and a few math constants.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping
from typing import Any

Expr = float | int | str

_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY: dict[type, Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., Any]] = {
    name: getattr(math, name)
    for name in ("sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log",
                 "log10", "radians", "degrees", "hypot", "floor", "ceil")
} | {"abs": abs, "min": min, "max": max}
_CONSTANTS = {"pi": math.pi, "e": math.e}


class ExprError(ValueError):
    pass


def _check(node: ast.AST, names: set[str]) -> None:
    """Reject anything outside the whitelist; collect referenced names."""
    match node:
        case ast.Expression(body=body):
            _check(body, names)
        case ast.Constant(value=v) if isinstance(v, (int, float)) and not isinstance(v, bool):
            pass
        case ast.Name(id=name):
            if name not in _CONSTANTS:
                names.add(name)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINOPS:
            _check(left, names)
            _check(right, names)
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            _check(operand, names)
        case ast.Call(func=ast.Name(id=fname), args=args, keywords=[]) if fname in _FUNCS:
            for arg in args:
                _check(arg, names)
        case _:
            raise ExprError(f"unsupported syntax: {ast.dump(node)[:60]}")


def parse(text: str) -> tuple[ast.Expression, set[str]]:
    """Parse and validate an expression; return its AST and referenced parameter names."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"invalid expression {text!r}: {exc.msg}") from None
    names: set[str] = set()
    _check(tree, names)
    return tree, names


def _eval(node: ast.AST, env: Mapping[str, float]) -> float:
    match node:
        case ast.Expression(body=body):
            return _eval(body, env)
        case ast.Constant(value=float() | int() as v):
            return float(v)
        case ast.Name(id=name):
            if name in _CONSTANTS:
                return _CONSTANTS[name]
            try:
                return env[name]
            except KeyError:
                raise ExprError(f"unknown parameter {name!r}") from None
        case ast.BinOp(left=left, op=op, right=right):
            return _BINOPS[type(op)](_eval(left, env), _eval(right, env))
        case ast.UnaryOp(op=op, operand=operand):
            return _UNARY[type(op)](_eval(operand, env))
        case ast.Call(func=ast.Name(id=fname), args=args):
            return _FUNCS[fname](*(_eval(a, env) for a in args))
    raise ExprError("unsupported syntax")  # unreachable after _check


def resolve_parameters(params: Mapping[str, Expr]) -> dict[str, float]:
    """Evaluate parameters that may reference each other. Raises on cycles/unknown names."""
    exprs: dict[str, tuple[ast.Expression, set[str]]] = {}
    values: dict[str, float] = {}
    for name, value in params.items():
        if not name.isidentifier() or name in _CONSTANTS or name in _FUNCS:
            raise ExprError(f"invalid parameter name {name!r}")
        if isinstance(value, str):
            exprs[name] = parse(value)
        else:
            values[name] = float(value)

    visiting: list[str] = []

    def visit(name: str) -> float:
        if name in values:
            return values[name]
        if name in visiting:
            cycle = " -> ".join(visiting[visiting.index(name):] + [name])
            raise ExprError(f"parameter cycle: {cycle}")
        entry = exprs.get(name)
        if entry is None:
            raise ExprError(f"unknown parameter {name!r}")
        visiting.append(name)
        tree, deps = entry
        env = {dep: visit(dep) for dep in deps}
        visiting.pop()
        values[name] = float(_eval(tree, env))
        return values[name]

    for name in exprs:
        visit(name)
    return values


class Resolver:
    """Evaluates ``Expr`` values against resolved parameters, caching parsed strings."""

    def __init__(self, params: Mapping[str, Expr]):
        self.values = resolve_parameters(params)
        self._cache: dict[str, float] = {}

    def __call__(self, value: Expr) -> float:
        if not isinstance(value, str):
            return float(value)
        cached = self._cache.get(value)
        if cached is None:
            tree, _ = parse(value)
            cached = self._cache[value] = float(_eval(tree, self.values))
        return cached


def validate(value: Expr) -> Expr:
    """Normalize user input: numeric strings become floats, other strings must parse."""
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            parse(text)
            return text
    return float(value)
