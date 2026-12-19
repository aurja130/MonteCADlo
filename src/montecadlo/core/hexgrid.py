"""Hexagonal lattice indexing shared by the geometry engine and the exporters.

Element centres are ``center + a*e1 + b*e2`` for integer axial coordinates (a, b), with

- orientation "y" (two faces perpendicular to y): e1 = p*u(90°), e2 = p*u(30°)
- orientation "x" (two faces perpendicular to x): e1 = p*u(0°),  e2 = p*u(-60°)

where u(θ) is the unit vector at angle θ. Rings follow OpenMC's layout: ring lists are
ordered outermost first; each ring starts at the "top" element (orientation "y") or the
"right" element (orientation "x") and proceeds clockwise.
"""

from __future__ import annotations

import math

import numpy as np

# Axial coordinates of the unit steps u(θ0 - 60°·j), j = 0..5 (clockwise from e1).
STEPS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def basis(orientation: str, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    theta0 = math.pi / 2 if orientation == "y" else 0.0
    e1 = pitch * np.array([math.cos(theta0), math.sin(theta0)])
    e2 = pitch * np.array([math.cos(theta0 - math.pi / 3), math.sin(theta0 - math.pi / 3)])
    return e1, e2


def ring_size(k: int) -> int:
    """Elements in ring ``k`` counted from the centre (k = 0 is the centre element)."""
    return 6 * k if k else 1


def ring_positions(num_rings: int) -> list[list[tuple[int, int]]]:
    """Axial coordinates of every element, in ring order (outermost ring first)."""
    rings = []
    for k in range(num_rings - 1, -1, -1):
        if k == 0:
            rings.append([(0, 0)])
            continue
        a, b = k * STEPS[0][0], k * STEPS[0][1]
        ring = []
        for side in range(6):
            da, db = STEPS[(side + 2) % 6]
            for _ in range(k):
                ring.append((a, b))
                a, b = a + da, b + db
        rings.append(ring)
    return rings


def distance(a, b):
    """Hex (ring) distance of axial coordinates from the centre; works on arrays."""
    return np.maximum(np.maximum(np.abs(a), np.abs(b)), np.abs(np.asarray(a) + b))


def nearest(x: np.ndarray, y: np.ndarray, e1: np.ndarray,
            e2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Axial coordinates of the element containing each (x, y) relative to the lattice centre.

    The point lies in the rhombus spanned by four lattice points; hexagonal cells are the
    Voronoi cells of the centres, so the nearest of those four is the containing element.
    """
    inv = np.linalg.inv(np.column_stack([e1, e2]))
    fa = inv[0, 0] * x + inv[0, 1] * y
    fb = inv[1, 0] * x + inv[1, 1] * y
    a0, b0 = np.floor(fa).astype(np.intp), np.floor(fb).astype(np.intp)
    best_a, best_b = a0.copy(), b0.copy()
    best_d = np.full(x.shape, np.inf)
    for da in (0, 1):
        for db in (0, 1):
            a, b = a0 + da, b0 + db
            cx = a * e1[0] + b * e2[0]
            cy = a * e1[1] + b * e2[1]
            d = (x - cx) ** 2 + (y - cy) ** 2
            better = d < best_d
            best_a[better], best_b[better], best_d[better] = a[better], b[better], d[better]
    return best_a, best_b
