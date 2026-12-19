"""Surface kinds: coefficient schema and vectorized evaluation.

Every surface is ``f(x, y, z) = 0``; the negative half-space is ``f < 0``
(the inside of spheres/cylinders, the low side of planes), matching OpenMC,
Serpent and MCNP sense conventions for these types.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Coeffs = dict[str, float]
Evaluator = Callable[[np.ndarray, np.ndarray, np.ndarray, Coeffs], np.ndarray]


@dataclass(frozen=True)
class SurfaceKind:
    key: str
    label: str
    params: tuple[str, ...]
    defaults: tuple[float, ...]
    evaluate: Evaluator
    # Rough extent (max |coordinate| the surface "anchors"), used to frame views.
    extent: Callable[[Coeffs], float]


QUADRIC_PARAMS = ("a", "b", "c", "d", "e", "f", "g", "h", "j", "k")


def _plane(c: Coeffs) -> float:
    return abs(c["d"]) / max(np.sqrt(c["a"] ** 2 + c["b"] ** 2 + c["c"] ** 2), 1e-300)


def _center(c: Coeffs) -> float:
    return max(abs(c["x0"]), abs(c["y0"]), abs(c["z0"]))


def _axes(axis: int, x, y, z, c: Coeffs):
    """(axial offset, squared radial offset) relative to (x0, y0, z0) for an axis 0/1/2."""
    d = (x - c["x0"], y - c["y0"], z - c["z0"])
    others = [d[i] for i in range(3) if i != axis]
    return d[axis], others[0] ** 2 + others[1] ** 2


def _cone(axis: int) -> Evaluator:
    def f(x, y, z, c):
        along, rho2 = _axes(axis, x, y, z, c)
        return rho2 - c["r2"] * along ** 2
    return f


def _torus(axis: int) -> Evaluator:
    """(along/b)² + ((ρ - a)/c)² - 1: major radius a, axial semi-axis b, radial semi-axis c."""
    def f(x, y, z, c):
        along, rho2 = _axes(axis, x, y, z, c)
        return (along / c["b"]) ** 2 + ((np.sqrt(rho2) - c["a"]) / c["c"]) ** 2 - 1.0
    return f


def _quadric(x, y, z, c: Coeffs):
    return (c["a"] * x * x + c["b"] * y * y + c["c"] * z * z + c["d"] * x * y + c["e"] * y * z
            + c["f"] * x * z + c["g"] * x + c["h"] * y + c["j"] * z + c["k"])


KINDS: dict[str, SurfaceKind] = {
    k.key: k
    for k in (
        SurfaceKind("x-plane", "X plane", ("x0",), (0.0,),
                    lambda x, y, z, c: x - c["x0"], lambda c: abs(c["x0"])),
        SurfaceKind("y-plane", "Y plane", ("y0",), (0.0,),
                    lambda x, y, z, c: y - c["y0"], lambda c: abs(c["y0"])),
        SurfaceKind("z-plane", "Z plane", ("z0",), (0.0,),
                    lambda x, y, z, c: z - c["z0"], lambda c: abs(c["z0"])),
        SurfaceKind("plane", "Plane ax+by+cz=d", ("a", "b", "c", "d"), (1.0, 0.0, 0.0, 0.0),
                    lambda x, y, z, c: c["a"] * x + c["b"] * y + c["c"] * z - c["d"], _plane),
        SurfaceKind("x-cylinder", "X cylinder", ("y0", "z0", "r"), (0.0, 0.0, 1.0),
                    lambda x, y, z, c: (y - c["y0"]) ** 2 + (z - c["z0"]) ** 2 - c["r"] ** 2,
                    lambda c: max(abs(c["y0"]), abs(c["z0"])) + c["r"]),
        SurfaceKind("y-cylinder", "Y cylinder", ("x0", "z0", "r"), (0.0, 0.0, 1.0),
                    lambda x, y, z, c: (x - c["x0"]) ** 2 + (z - c["z0"]) ** 2 - c["r"] ** 2,
                    lambda c: max(abs(c["x0"]), abs(c["z0"])) + c["r"]),
        SurfaceKind("z-cylinder", "Z cylinder", ("x0", "y0", "r"), (0.0, 0.0, 1.0),
                    lambda x, y, z, c: (x - c["x0"]) ** 2 + (y - c["y0"]) ** 2 - c["r"] ** 2,
                    lambda c: max(abs(c["x0"]), abs(c["y0"])) + c["r"]),
        SurfaceKind("sphere", "Sphere", ("x0", "y0", "z0", "r"), (0.0, 0.0, 0.0, 1.0),
                    lambda x, y, z, c: (x - c["x0"]) ** 2 + (y - c["y0"]) ** 2
                    + (z - c["z0"]) ** 2 - c["r"] ** 2,
                    lambda c: max(abs(c["x0"]), abs(c["y0"]), abs(c["z0"])) + c["r"]),
        *(SurfaceKind(f"{a}-cone", f"{a.upper()} cone (double)", ("x0", "y0", "z0", "r2"),
                      (0.0, 0.0, 0.0, 1.0), _cone(i), _center) for i, a in enumerate("xyz")),
        SurfaceKind("quadric", "General quadric", QUADRIC_PARAMS,
                    (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0), _quadric, lambda c: 0.0),
        *(SurfaceKind(f"{a}-torus", f"{a.upper()} torus", ("x0", "y0", "z0", "a", "b", "c"),
                      (0.0, 0.0, 0.0, 2.0, 0.5, 0.5), _torus(i),
                      lambda c: _center(c) + c["a"] + c["c"]) for i, a in enumerate("xyz")),
    )
}

BOUNDARY_TYPES = ("transmission", "vacuum", "reflective", "white")


def as_quadric(kind: str, c: Coeffs) -> tuple[float, ...] | None:
    """Coefficients (a, b, c, d, e, f, g, h, j, k) of the equivalent general quadric
    a x² + b y² + c z² + d xy + e yz + f xz + g x + h y + j z + k = 0, or None (tori)."""
    q = dict.fromkeys(QUADRIC_PARAMS, 0.0)
    sq, lin = ("a", "b", "c"), ("g", "h", "j")
    center = [c.get(k, 0.0) for k in ("x0", "y0", "z0")]
    if kind in ("x-plane", "y-plane", "z-plane"):
        i = "xyz".index(kind[0])
        q[lin[i]], q["k"] = 1.0, -c[f"{kind[0]}0"]
    elif kind == "plane":
        q["g"], q["h"], q["j"], q["k"] = c["a"], c["b"], c["c"], -c["d"]
    elif kind == "quadric":
        return tuple(c[k] for k in QUADRIC_PARAMS)
    elif kind.endswith("-torus"):
        return None
    else:
        axis = "xyz".index(kind[0]) if kind != "sphere" else -1
        weight = [1.0, 1.0, 1.0]
        if kind.endswith("-cylinder"):
            weight[axis] = 0.0
        elif kind.endswith("-cone"):
            weight[axis] = -c["r2"]
        for i in range(3):
            q[sq[i]] = weight[i]
            q[lin[i]] = -2.0 * weight[i] * center[i]
        q["k"] = sum(w * x * x for w, x in zip(weight, center))
        if not kind.endswith("-cone"):
            q["k"] -= c["r"] ** 2
    return tuple(q[k] for k in QUADRIC_PARAMS)
