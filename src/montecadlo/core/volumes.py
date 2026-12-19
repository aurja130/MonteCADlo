"""Stochastic volume (and mass) estimation by uniform point sampling in a box."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .expr import Resolver
from .geometry import Geometry
from .model import Material, Model
from .nuclides import atomic_mass, element_mass, parse_name

AVOGADRO = 6.02214076e23


@dataclass(frozen=True)
class Estimate:
    volume: float  # cm³
    std: float  # one standard deviation, cm³


@dataclass
class VolumeResult:
    samples: int
    box_volume: float
    cells: dict[str, Estimate]  # cell uid -> volume of all its instances inside the box
    materials: dict[str, Estimate]  # material uid -> volume of all cells it fills
    undefined: Estimate  # sampled volume no cell claims


def _estimate(hits: int, n: int, box: float) -> Estimate:
    p = hits / n
    return Estimate(p * box, box * math.sqrt(max(p * (1 - p), 0.0) / n))


def estimate_volumes(model: Model, lower: Sequence[float], upper: Sequence[float],
                     samples: int = 1_000_000, seed: int = 1, batch: int = 200_000) -> VolumeResult:
    """Volumes inside the box [lower, upper]. Uncertainties are binomial (1σ)."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(hi <= lo):
        raise ValueError("the sampling box needs upper > lower on every axis")
    geo = Geometry(model)
    rng = np.random.default_rng(seed)
    cell_hits = np.zeros(len(geo.cell_uids) + 1, np.int64)  # last bin: undefined
    mat_hits = np.zeros(len(geo.material_uids) + 1, np.int64)  # last bin: void/undefined
    done = 0
    while done < samples:
        n = min(batch, samples - done)
        cls = geo.classify(rng.uniform(lo, hi, size=(n, 3)))
        cell_hits += np.bincount(np.where(cls.cell < 0, len(cell_hits) - 1, cls.cell),
                                 minlength=len(cell_hits))
        mat_hits += np.bincount(np.where(cls.material < 0, len(mat_hits) - 1, cls.material),
                                minlength=len(mat_hits))
        done += n
    box = float(np.prod(hi - lo))
    return VolumeResult(
        samples, box,
        {u: _estimate(int(cell_hits[i]), samples, box) for i, u in enumerate(geo.cell_uids)},
        {u: _estimate(int(mat_hits[i]), samples, box) for i, u in enumerate(geo.material_uids)},
        _estimate(int(cell_hits[-1]), samples, box))


def mass_density(material: Material, r: Resolver) -> float:
    """Mass density in g/cm³ (converted from atom/b-cm using the composition if needed)."""
    rho = r(material.density)
    if material.density_units == "g/cm3":
        return rho
    fractions = [(c.name, r(c.fraction)) for c in material.components]
    masses = [element_mass(n) if parse_name(n).is_element else atomic_mass(n)
              for n, _ in fractions]
    total = sum(f for _, f in fractions)
    if material.fraction_type == "ao":
        mean_mass = sum(f * m for (_, f), m in zip(fractions, masses)) / total
    else:
        mean_mass = total / sum(f / m for (_, f), m in zip(fractions, masses))
    return rho * 1e24 * mean_mass / AVOGADRO
