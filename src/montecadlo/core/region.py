"""CSG regions: half-spaces combined with intersection, union and complement.

Text syntax (OpenMC-like), used both in the GUI and (with uids) in project files::

    -fuel_or                     negative half-space of surface "fuel_or"
    +clad_ir & -clad_or          intersection ("&" may be omitted: juxtaposition = &)
    -a | -b                      union
    ~(-a & +b)                   complement

Precedence: ``~`` > ``&`` > ``|``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Halfspace:
    surface: str  # surface uid
    positive: bool


@dataclass(frozen=True, slots=True)
class Intersection:
    nodes: tuple[Region, ...]


@dataclass(frozen=True, slots=True)
class Union:
    nodes: tuple[Region, ...]


@dataclass(frozen=True, slots=True)
class Complement:
    node: Region


Region = Halfspace | Intersection | Union | Complement


class RegionError(ValueError):
    pass


_TOKEN = re.compile(r"\s*(?:(?P<op>[&|~()])|(?P<hs>[+-][A-Za-z0-9_.]+)|(?P<bad>\S))")


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for m in _TOKEN.finditer(text):
        if m.group("bad"):
            raise RegionError(f"unexpected {m.group('bad')!r} at column {m.start('bad') + 1}; "
                              "half-spaces need a sign, e.g. -s1 or +s1")
        tok = m.group("op") or m.group("hs")
        if tok:
            out.append(tok)
    return out


def parse_region(text: str, resolve: Callable[[str], str]) -> Region | None:
    """Parse ``text``; ``resolve`` maps a surface name (or uid) to a uid or raises KeyError."""
    tokens = _tokens(text)
    if not tokens:
        return None
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def take() -> str:
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def union() -> Region:
        nodes = [intersection()]
        while peek() == "|":
            take()
            nodes.append(intersection())
        return nodes[0] if len(nodes) == 1 else Union(tuple(nodes))

    def intersection() -> Region:
        nodes = [factor()]
        while (tok := peek()) is not None and tok not in ("|", ")"):
            if tok == "&":
                take()
            nodes.append(factor())
        return nodes[0] if len(nodes) == 1 else Intersection(tuple(nodes))

    def factor() -> Region:
        tok = peek()
        if tok is None:
            raise RegionError("unexpected end of region expression")
        take()
        if tok == "~":
            return Complement(factor())
        if tok == "(":
            node = union()
            if peek() != ")":
                raise RegionError("missing ')'")
            take()
            return node
        if tok[0] in "+-":
            name = tok[1:]
            try:
                uid = resolve(name)
            except KeyError:
                raise RegionError(f"unknown surface {name!r}") from None
            return Halfspace(uid, tok[0] == "+")
        raise RegionError(f"unexpected {tok!r}")

    node = union()
    if pos != len(tokens):
        raise RegionError(f"unexpected {tokens[pos]!r}")
    return node


def format_region(node: Region | None, name_of: Callable[[str], str]) -> str:
    """Inverse of :func:`parse_region` with minimal parentheses."""
    if node is None:
        return ""

    def fmt(n: Region, parent: type | None) -> str:
        match n:
            case Halfspace(surface=s, positive=p):
                return ("+" if p else "-") + name_of(s)
            case Complement(node=inner):
                return "~" + fmt(inner, Complement)
            case Intersection(nodes=nodes):
                text = " & ".join(fmt(c, Intersection) for c in nodes)
                return f"({text})" if parent is Complement else text
            case Union(nodes=nodes):
                text = " | ".join(fmt(c, Union) for c in nodes)
                return f"({text})" if parent in (Intersection, Complement) else text
        raise TypeError(n)

    return fmt(node, None)


def surfaces_in(node: Region | None) -> Iterator[str]:
    """Surface uids referenced by ``node`` (may repeat)."""
    match node:
        case None:
            return
        case Halfspace(surface=s):
            yield s
        case Complement(node=inner):
            yield from surfaces_in(inner)
        case Intersection(nodes=nodes) | Union(nodes=nodes):
            for c in nodes:
                yield from surfaces_in(c)


def without_complements(node: Region, negate: bool = False) -> Region:
    """Push complements down to half-spaces (De Morgan) for codes without a general ``~``."""
    match node:
        case Halfspace(surface=s, positive=p):
            return Halfspace(s, p != negate)
        case Complement(node=inner):
            return without_complements(inner, not negate)
        case Intersection(nodes=nodes):
            kids = tuple(without_complements(c, negate) for c in nodes)
            return Union(kids) if negate else Intersection(kids)
        case Union(nodes=nodes):
            kids = tuple(without_complements(c, negate) for c in nodes)
            return Intersection(kids) if negate else Union(kids)
    raise TypeError(node)


def evaluate(node: Region, values: Callable[[str], np.ndarray]) -> np.ndarray:
    """Boolean mask of points inside ``node``; ``values(uid)`` gives f at the points.

    Points with f < 0 are on the negative side, f >= 0 on the positive side,
    so a half-space and its complement partition space exactly.
    """
    match node:
        case Halfspace(surface=s, positive=p):
            f = values(s)
            return f >= 0.0 if p else f < 0.0
        case Complement(node=inner):
            return ~evaluate(inner, values)
        case Intersection(nodes=nodes):
            mask = evaluate(nodes[0], values)
            for c in nodes[1:]:
                mask &= evaluate(c, values)
            return mask
        case Union(nodes=nodes):
            mask = evaluate(nodes[0], values)
            for c in nodes[1:]:
                mask |= evaluate(c, values)
            return mask
    raise TypeError(node)
