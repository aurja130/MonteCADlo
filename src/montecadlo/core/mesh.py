"""Bounded, watertight CSG meshing of the resolved point-classification geometry.

The classifier is sampled once on a regular grid, including all universe and lattice
transforms. A padded marching-cubes surface closes each labeled volume at the
requested bounding box. The finite grid places an explicit work limit on large models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .geometry import Geometry, model_extent
from .model import Model


@dataclass(frozen=True)
class Mesh:
    uid: str
    vertices: np.ndarray  # (N, 3), cm
    triangles: np.ndarray  # (M, 3), indices into vertices

    @property
    def volume(self) -> float:
        """Signed tetrahedral volume (positive for an outward-oriented surface)."""
        v = self.vertices[self.triangles]
        return float(np.einsum("ij,ij->", v[:, 0], np.cross(v[:, 1], v[:, 2])) / 6)




@dataclass(frozen=True)
class MeshOptions:
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    resolution: float | None = None  # maximum spacing between classification samples, cm
    max_samples: int = 200_000
    max_work: int = 4_000_000  # samples * requested distinct meshes
    by: Literal["material", "cell"] = "material"
    visible_only: bool = False

DEFAULT_MESH_OPTIONS = MeshOptions()


def generate_meshes(model: Model, options: MeshOptions = DEFAULT_MESH_OPTIONS) -> dict[str, Mesh]:
    """Generate closed meshes keyed by material or terminal cell uid.

    Material meshes merge all instances of that material, while cell meshes merge
    instances of the same terminal cell. Void cells are included in cell mode. A
    finite world box clips inherently unbounded regions (e.g. pin cells).
    ``max_samples`` and ``max_work`` fail before expensive meshing, never silently
    coarsen an explicitly requested resolution. scikit-image is imported on demand.
    """
    from skimage.measure import marching_cubes

    if options.by not in ("cell", "material"):
        raise ValueError("by must be 'cell' or 'material'")
    if options.max_samples < 8 or options.max_work < 8:
        raise ValueError("mesh work budgets must be positive")
    if options.bounds is None:
        extent = model_extent(model)
        lower, upper = (-extent, -extent, -extent), (extent, extent, extent)
    else:
        lower, upper = options.bounds
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    width = hi - lo
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (width > 0).all()):
        raise ValueError("mesh bounds must be finite and strictly increasing")
    resolution = options.resolution
    if resolution is None:
        resolution = float(np.cbrt(np.prod(width) / min(options.max_samples, 100_000)))
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be positive and finite")
    shape = np.maximum(2, np.ceil(width / resolution).astype(np.int64))
    count = int(np.prod(shape, dtype=object))
    if count > options.max_samples:
        raise ValueError(f"mesh needs {count} samples; budget is {options.max_samples}; "
                         "increase resolution or bounding-box limits")
    step = width / shape
    geo = Geometry(model)
    # Sample voxel centers. Classification is performed in chunks to bound temporary
    # arrays even for regions with many surfaces and nested lattice fills.
    labels = np.empty(count, dtype=np.intp)
    hidden, _ = model.hidden_closure() if options.visible_only else (set(), set())
    hidden_index = np.array([geo._cell_index[uid] for uid in hidden], dtype=np.intp)
    for start in range(0, count, 16_384):
        stop = min(start + 16_384, count)
        idx = np.arange(start, stop)
        ijk = np.column_stack(np.unravel_index(idx, tuple(shape)))
        points = lo + (ijk + 0.5) * step
        cls = geo.classify(points)
        labels[start:stop] = cls.material if options.by == "material" else cls.cell
        if len(hidden_index):
            labels[start:stop][np.isin(cls.cell, hidden_index)] = -1
    labels = labels.reshape(tuple(shape))
    present = [int(i) for i in np.unique(labels) if i >= 0]
    if count * len(present) > options.max_work:
        raise ValueError(f"mesh work estimate {count * len(present)} exceeds "
                         f"budget {options.max_work}; use material mode, coarser "
                         "resolution or tighter bounds")
    uids = geo.material_uids if options.by == "material" else geo.cell_uids
    meshes: dict[str, Mesh] = {}
    for index in present:
        # A zero-valued exterior shell seals all six sides, including full-box
        # regions. Voxel-center coordinates become exact world-box face coordinates
        # at the midpoints between the interior and padding samples.
        occupancy = np.pad(labels == index, 1)
        vertices, triangles, _, _ = marching_cubes(occupancy, 0.5, spacing=tuple(step))
        vertices += lo - step / 2
        uid = uids[index]
        mesh = Mesh(uid, vertices, triangles)
        if mesh.volume < 0:
            mesh = Mesh(uid, vertices, triangles[:, ::-1])
        meshes[uid] = mesh
    return meshes
