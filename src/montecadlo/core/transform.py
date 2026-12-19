"""Rotations and translations of fills and surfaces.

Convention (identical to OpenMC's cell ``rotation``/``translation``): angles (φ, θ, ψ) in
degrees about x, y, z; a point p in the containing cell maps to the filled universe as
``u = M (p - t)`` with ``M = Rz(-ψ) Ry(-θ) Rx(-φ)`` (OpenMC stores exactly this matrix).
The same mapping moves a surface: the moved surface is ``S'(p) = S(M (p - t))``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .expr import Expr
from .surfaces import QUADRIC_PARAMS, as_quadric


def rotation_matrix(angles: Sequence[float]) -> np.ndarray:
    phi, theta, psi = (-math.radians(a) for a in angles)
    cf, sf = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(psi), math.sin(psi)
    m = np.array([[ct * cp, -cf * sp + sf * st * cp, sf * sp + cf * st * cp],
                  [ct * sp, cf * cp + sf * st * sp, -sf * cp + cf * st * sp],
                  [-st, sf * ct, cf * ct]])
    m[np.abs(m) < 1e-15] = 0.0
    return m


class Transform:
    """``u = M (p - t)``; ``M`` is None for a pure translation."""

    def __init__(self, translation: Sequence[float] | None, angles: Sequence[float] | None):
        self.t = np.asarray(translation if translation is not None else (0.0, 0.0, 0.0), float)
        self.m = rotation_matrix(angles) if angles is not None and any(angles) else None

    def to_local(self, x: np.ndarray, y: np.ndarray, z: np.ndarray):
        x, y, z = x - self.t[0], y - self.t[1], z - self.t[2]
        if self.m is None:
            return x, y, z
        m = self.m
        return (m[0, 0] * x + m[0, 1] * y + m[0, 2] * z,
                m[1, 0] * x + m[1, 1] * y + m[1, 2] * z,
                m[2, 0] * x + m[2, 1] * y + m[2, 2] * z)


_CENTERS = ("x0", "y0", "z0")


def _shift(value: Expr, delta: float) -> Expr:
    """Add ``delta`` keeping parameter expressions symbolic."""
    if delta == 0:
        return value
    if isinstance(value, str):
        return f"({value}) + {delta!r}" if delta > 0 else f"({value}) - {-delta!r}"
    return float(value) + delta


def move_surface(kind: str, coeffs: dict[str, Expr], values: dict[str, float],
                 translation: Sequence[float], angles: Sequence[float]
                 ) -> tuple[str, dict[str, Expr]]:
    """New (kind, coefficients) of a surface rotated by ``angles`` then translated.

    ``values`` are the resolved numbers of ``coeffs``. Translations keep the kind and keep
    parameter expressions symbolic; rotations produce a ``plane`` or ``quadric`` with numeric
    coefficients. Tori can only be translated.
    """
    tx, ty, tz = (float(v) for v in translation)
    if not any(angles):
        new = dict(coeffs)
        if kind == "plane":
            new["d"] = _shift(coeffs["d"], values["a"] * tx + values["b"] * ty + values["c"] * tz)
        elif kind in ("x-plane", "y-plane", "z-plane"):
            key = kind[0] + "0"
            new[key] = _shift(coeffs[key], (tx, ty, tz)["xyz".index(kind[0])])
        elif kind == "quadric":
            return _quadric_moved(kind, values, (tx, ty, tz), np.eye(3))
        else:
            for key, d in zip(_CENTERS, (tx, ty, tz)):
                if key in new:
                    new[key] = _shift(coeffs[key], d)
        return kind, new
    if kind.endswith("-torus"):
        raise ValueError("tori can only be translated (no general quadric form)")
    return _quadric_moved(kind, values, (tx, ty, tz), rotation_matrix(angles))


def _quadric_moved(kind: str, values: dict[str, float], t: Sequence[float],
                   m: np.ndarray) -> tuple[str, dict[str, Expr]]:
    q = as_quadric(kind, values)
    assert q is not None  # tori are rejected by the caller
    a, b, c, d, e, f, g, h, j, k = q
    sym = np.array([[a, d / 2, f / 2], [d / 2, b, e / 2], [f / 2, e / 2, c]])
    lin = np.array([g, h, j])
    tv = np.asarray(t, float)
    a2 = m.T @ sym @ m
    lin2 = m.T @ lin - 2 * a2 @ tv
    k2 = float(tv @ a2 @ tv - lin @ m @ tv + k)
    coeffs = [a2[0, 0], a2[1, 1], a2[2, 2], 2 * a2[0, 1], 2 * a2[1, 2], 2 * a2[0, 2],
              *lin2, k2]
    coeffs = [0.0 if abs(v) < 1e-12 else float(v) for v in coeffs]
    if not any(coeffs[:6]):
        return "plane", {"a": coeffs[6], "b": coeffs[7], "c": coeffs[8], "d": -coeffs[9]}
    return "quadric", dict(zip(QUADRIC_PARAMS, coeffs))
