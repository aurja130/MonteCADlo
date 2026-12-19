"""Vectorized point classification: which cell / material is at each point.

This is the engine behind slice views, the probe tool and the overlap check.
It walks the universe hierarchy the same way transport codes do: in each
universe, the first cell (in list order) containing the point wins; cells
filled with universes or lattices recurse with transformed coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import hexgrid
from .model import Cell, HexLattice, Model
from .region import evaluate
from .surfaces import KINDS
from .transform import Transform

MAX_DEPTH = 32


class GeometryError(ValueError):
    pass


@dataclass
class Classification:
    cell: np.ndarray  # index into Geometry.cell_uids, -1 = undefined (no cell)
    material: np.ndarray  # index into Geometry.material_uids, -1 = void or undefined
    overlap: np.ndarray  # bool: more than one cell claims the point at some level
    # requested universe index -> (point indices, local x, y, z) for every point whose
    # walk passed through that universe (see ``classify(record=...)``)
    levels: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict)
    _record: frozenset[int] = frozenset()
    _parts: dict[int, list[tuple[np.ndarray, ...]]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeStep:
    universe: str
    cell: str | None  # None: no cell of the universe contains the point
    # (lattice uid, i, j) entered from this cell: (ix, iy) for rectangular lattices,
    # (ring, position) in ring layout for hexagonal ones; (-1, -1) = outside / outer universe
    lattice: tuple[str, int, int] | None = None
    local: tuple[float, float, float] = (0.0, 0.0, 0.0)  # coordinates in this universe


@dataclass(frozen=True)
class _Rect:
    llx: float
    lly: float
    px: float
    py: float
    grid: np.ndarray  # [iy, ix] -> universe index into Geometry.universe_uids
    outer: int  # universe index beyond the array, -1 = undefined

    def locate(self, x: np.ndarray, y: np.ndarray):
        """(universe index or -1, local x, local y, i, j) per point; i = j = -1 outside."""
        ny, nx = self.grid.shape
        ix = np.floor((x - self.llx) / self.px).astype(np.intp)
        iy = np.floor((y - self.lly) / self.py).astype(np.intp)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        uni = np.full(len(x), self.outer, np.intp)
        uni[ok] = self.grid[iy[ok], ix[ok]]
        xl = x - (self.llx + (ix + 0.5) * self.px)
        yl = y - (self.lly + (iy + 0.5) * self.py)
        ix[~ok], iy[~ok] = -1, -1
        return uni, xl, yl, ix, iy


@dataclass(frozen=True)
class _Hex:
    cx: float
    cy: float
    e1: np.ndarray
    e2: np.ndarray
    n: int  # rings
    grid: np.ndarray  # [a + n - 1, b + n - 1] -> universe index (-1 outside the rings)
    ring: np.ndarray  # same layout -> ring index (outermost = 0)
    pos: np.ndarray  # same layout -> position within the ring
    outer: int  # universe index beyond the rings, -1 = undefined

    def locate(self, x: np.ndarray, y: np.ndarray):
        a, b = hexgrid.nearest(x - self.cx, y - self.cy, self.e1, self.e2)
        inside = hexgrid.distance(a, b) <= self.n - 1
        uni = np.full(len(x), self.outer, np.intp)
        ia, ib = a[inside] + self.n - 1, b[inside] + self.n - 1
        uni[inside] = self.grid[ia, ib]
        i = np.full(len(x), -1, np.intp)
        j = np.full(len(x), -1, np.intp)
        i[inside], j[inside] = self.ring[ia, ib], self.pos[ia, ib]
        xl = x - self.cx - (a * self.e1[0] + b * self.e2[0])
        yl = y - self.cy - (a * self.e1[1] + b * self.e2[1])
        return uni, xl, yl, i, j


class Geometry:
    """A resolved, read-only snapshot of a model for fast queries."""

    def __init__(self, model: Model):
        errors = model.validate()
        if errors:
            raise GeometryError("; ".join(errors))
        r = model.resolver()
        self.model = model
        self.cell_uids = list(model.cells)
        self.material_uids = list(model.materials)
        self._cell_index = {u: i for i, u in enumerate(self.cell_uids)}
        self._mat_index = {u: i for i, u in enumerate(self.material_uids)}
        self._surf = {uid: (KINDS[s.kind].evaluate, {k: r(v) for k, v in s.coeffs.items()})
                      for uid, s in model.surfaces.items()}
        self._transforms = {
            uid: Transform([r(v) for v in c.translation] if c.translation else None,
                           [r(v) for v in c.rotation] if c.rotation else None)
            for uid, c in model.cells.items() if c.translation or c.rotation}
        self.universe_uids = list(model.universes)
        self._uindex = uindex = {u: i for i, u in enumerate(self.universe_uids)}
        self._lattices: dict[str, _Rect | _Hex] = {}
        for uid, lat in model.lattices.items():
            if isinstance(lat, HexLattice):
                p = r(lat.pitch)
                if p <= 0:
                    raise GeometryError(f"lattice {lat.name!r}: pitch must be positive")
                n = lat.num_rings
                grid = np.full((2 * n - 1, 2 * n - 1), -1, np.intp)
                ring, pos = grid.copy(), grid.copy()
                for i, (cells, uids) in enumerate(zip(hexgrid.ring_positions(n), lat.rings)):
                    for j, ((a, b), u) in enumerate(zip(cells, uids)):
                        grid[a + n - 1, b + n - 1] = uindex[u]
                        ring[a + n - 1, b + n - 1], pos[a + n - 1, b + n - 1] = i, j
                e1, e2 = hexgrid.basis(lat.orientation, p)
                outer = uindex[lat.outer] if lat.outer else -1
                self._lattices[uid] = _Hex(r(lat.center[0]), r(lat.center[1]), e1, e2, n, grid,
                                           ring, pos, outer)
                continue
            px, py = (r(v) for v in lat.pitch)
            if px <= 0 or py <= 0:
                raise GeometryError(f"lattice {lat.name!r}: pitch must be positive")
            grid = np.array([[uindex[u] for u in row] for row in lat.universes], dtype=np.intp)
            llx, lly = (r(v) for v in lat.lower_left)
            outer = uindex[lat.outer] if lat.outer else -1
            self._lattices[uid] = _Rect(llx, lly, px, py, grid, outer)

    def surface_values(self, uid: str, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        fn, c = self._surf[uid]
        return fn(x, y, z, c)

    # -- classification -------------------------------------------------------

    def classify(self, points: np.ndarray, check_overlaps: bool = False,
                 record: frozenset[str] = frozenset()) -> Classification:
        """Classify an (N, 3) array of points in the root universe.

        ``record``: universe uids whose local coordinates are kept in ``levels``.
        """
        pts = np.asarray(points, dtype=float)
        n = len(pts)
        out = Classification(np.full(n, -1, np.intp), np.full(n, -1, np.intp), np.zeros(n, bool),
                             _record=frozenset(self._uindex[u] for u in record))
        self._universe(self.model.root, pts[:, 0], pts[:, 1], pts[:, 2], np.arange(n), out,
                       check_overlaps, 0)
        for u, parts in out._parts.items():
            idx, x, y, z = (np.concatenate(a) for a in zip(*parts))
            out.levels[u] = (idx, x, y, z)
        out._parts.clear()
        return out

    def _universe(self, u_uid: str, x: np.ndarray, y: np.ndarray, z: np.ndarray,
                  idx: np.ndarray, out: Classification, check: bool, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise GeometryError("universe nesting too deep")
        u_index = self._uindex[u_uid]
        if u_index in out._record:
            out._parts.setdefault(u_index, []).append((idx, x, y, z))
        cache: dict[str, np.ndarray] = {}

        def values(s: str) -> np.ndarray:
            v = cache.get(s)
            if v is None:
                v = cache[s] = self.surface_values(s, x, y, z)
            return v

        n = len(idx)
        assigned = np.zeros(n, bool)
        overlap = np.zeros(n, bool) if check else None
        for c_uid in self.model.universes[u_uid].cells:
            cell = self.model.cells[c_uid]
            inside = evaluate(cell.region, values) if cell.region is not None else np.ones(n, bool)
            new = inside & ~assigned
            if overlap is not None:
                overlap |= inside & assigned
            assigned |= inside
            if new.any():
                sel = np.flatnonzero(new)
                self._fill(cell, x[sel], y[sel], z[sel], idx[sel], out, check, depth)
            if overlap is None and assigned.all():
                break
        if overlap is not None and overlap.any():
            out.overlap[idx[overlap]] = True

    def _fill(self, cell: Cell, x: np.ndarray, y: np.ndarray, z: np.ndarray,
              idx: np.ndarray, out: Classification, check: bool, depth: int) -> None:
        target = cell.fill or ""  # validated: present for non-void fills
        if cell.fill_kind in ("void", "material"):
            out.cell[idx] = self._cell_index[cell.uid]
            if cell.fill_kind == "material":
                out.material[idx] = self._mat_index[target]
            return
        transform = self._transforms.get(cell.uid)
        if transform is not None:
            x, y, z = transform.to_local(x, y, z)
        match cell.fill_kind:
            case "universe":
                self._universe(target, x, y, z, idx, out, check, depth + 1)
            case "lattice":
                uni, xl, yl, _, _ = self._lattices[target].locate(x, y)
                for u in np.unique(uni[uni >= 0]):
                    m = uni == u
                    self._universe(self.universe_uids[u], xl[m], yl[m], z[m], idx[m], out, check,
                                   depth + 1)

    # -- probe ----------------------------------------------------------------

    def _containing_cell(self, u_uid: str, x: np.ndarray, y: np.ndarray,
                         z: np.ndarray) -> Cell | None:
        cache: dict[str, np.ndarray] = {}

        def values(s: str) -> np.ndarray:
            if s not in cache:
                cache[s] = self.surface_values(s, x, y, z)
            return cache[s]

        for c in self.model.universes[u_uid].cells:
            cell = self.model.cells[c]
            if cell.region is None or evaluate(cell.region, values)[0]:
                return cell
        return None

    def probe(self, point: tuple[float, float, float]) -> list[ProbeStep]:
        """Path from the root universe down to the cell containing ``point``."""
        x, y, z = (np.array([v], float) for v in point)
        steps: list[ProbeStep] = []
        u_uid = self.model.root
        for _ in range(MAX_DEPTH):
            local = (float(x[0]), float(y[0]), float(z[0]))
            cell = self._containing_cell(u_uid, x, y, z)
            if cell is None:
                steps.append(ProbeStep(u_uid, None, local=local))
                return steps
            target = cell.fill or ""
            transform = self._transforms.get(cell.uid)
            if transform is not None and cell.fill_kind in ("universe", "lattice"):
                x, y, z = transform.to_local(x, y, z)
            if cell.fill_kind == "universe":
                steps.append(ProbeStep(u_uid, cell.uid, local=local))
                u_uid = target
            elif cell.fill_kind == "lattice":
                uni, xl, yl, i, j = self._lattices[target].locate(x, y)
                steps.append(ProbeStep(u_uid, cell.uid, (target, int(i[0]), int(j[0])), local))
                if uni[0] < 0:
                    return steps
                x, y = xl, yl
                u_uid = self.universe_uids[uni[0]]
            else:
                steps.append(ProbeStep(u_uid, cell.uid, local=local))
                return steps
        raise GeometryError("universe nesting too deep")


# -- helpers ------------------------------------------------------------------------

AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}  # (u axis, v axis, normal axis)


def slice_points(plane: str, center: tuple[float, float], depth: float, width: float,
                 height: float, nu: int, nv: int) -> np.ndarray:
    """Pixel-centre points of a ``nu`` x ``nv`` raster; row 0 is the top (max v)."""
    a_u, a_v, a_n = AXES[plane]
    du, dv = width / nu, height / nv
    u = center[0] - width / 2 + (np.arange(nu) + 0.5) * du
    v = center[1] + height / 2 - (np.arange(nv) + 0.5) * dv
    uu, vv = np.meshgrid(u, v)
    pts = np.empty((nv * nu, 3))
    pts[:, a_u] = uu.ravel()
    pts[:, a_v] = vv.ravel()
    pts[:, a_n] = depth
    return pts


@dataclass
class CheckResult:
    samples: int
    undefined: int
    overlaps: int
    undefined_points: np.ndarray  # up to 10 examples
    overlap_points: np.ndarray


def check_geometry(model: Model, lower: tuple[float, float, float],
                   upper: tuple[float, float, float], samples: int = 200_000,
                   seed: int = 0) -> CheckResult:
    """Sample random points in a box; report undefined regions and overlapping cells."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lower, upper, size=(samples, 3))
    cls = Geometry(model).classify(pts, check_overlaps=True)
    undefined = cls.cell < 0
    return CheckResult(samples, int(undefined.sum()), int(cls.overlap.sum()),
                       pts[undefined][:10], pts[cls.overlap][:10])


def model_extent(model: Model) -> float:
    """Rough half-size of the model, for framing views."""
    r = model.resolver()
    sizes = [KINDS[s.kind].extent({k: r(v) for k, v in s.coeffs.items()})
             for s in model.surfaces.values()]
    return max([v for v in sizes if v > 0] or [10.0])
