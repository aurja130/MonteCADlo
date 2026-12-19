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


def _plane(c: Coeffs) -> float:
    return abs(c["d"]) / max(np.sqrt(c["a"] ** 2 + c["b"] ** 2 + c["c"] ** 2), 1e-300)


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
    )
}

BOUNDARY_TYPES = ("transmission", "vacuum", "reflective", "white")
