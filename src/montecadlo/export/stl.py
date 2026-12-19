"""Binary STL output for bounded cell or material meshes."""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

from ..core.mesh import DEFAULT_MESH_OPTIONS, Mesh, MeshOptions, generate_meshes
from ..core.model import Model
from .base import ExportResult, Issue
from .profiles import DEFAULT_PROFILE, DataProfile


def binary_stl(mesh: Mesh, name: str = "") -> bytes:
    """Encode actual outward-facing triangles as a standard binary STL stream (cm)."""
    faces = np.asarray(mesh.vertices[mesh.triangles], dtype=np.float32)
    if len(faces) > 0xFFFFFFFF:
        raise ValueError("STL facet count exceeds the binary format limit")
    edges = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    normals = np.cross(*edges)
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, lengths[:, None], out=normals, where=lengths[:, None] > 0)
    facets = np.zeros(len(faces), dtype=np.dtype([("normal", "<f4", (3,)),
                                                  ("points", "<f4", (3, 3)),
                                                  ("attribute", "<u2")]))
    facets["normal"], facets["points"] = normals, faces
    header = ("MonteCADlo " + name).encode("ascii", errors="replace")[:80].ljust(80, b"\0")
    return header + struct.pack("<I", len(faces)) + facets.tobytes()


def export_stl(model: Model, *, options: MeshOptions = DEFAULT_MESH_OPTIONS) -> dict[str, bytes]:
    """Return one binary STL file per terminal cell or material.

    Keys are stable, filesystem-safe ``name-uid.stl`` filenames. Visibility is
    ignored unless ``options.visible_only`` is explicitly set.
    """
    source = model.materials if options.by == "material" else model.cells
    files = {}
    for uid, mesh in generate_meshes(model, options).items():
        name = source[uid].name
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "mesh"
        files[f"{stem}-{uid}.stl"] = binary_stl(mesh, name)
    return files


def write_stl(model: Model, directory: str | Path, *,
              options: MeshOptions = DEFAULT_MESH_OPTIONS) -> list[Path]:
    """Write per-cell or per-material binary STL files into ``directory``."""
    target = Path(directory)
    files = export_stl(model, options=options)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in files.items():
        path = target / name
        path.write_bytes(content)
        paths.append(path)
    return paths


class STLExporter:
    key = "stl"
    label = "STL (binary, cm)"

    def export(self, model: Model, profile: DataProfile = DEFAULT_PROFILE, *,
               options: MeshOptions = DEFAULT_MESH_OPTIONS) -> ExportResult:
        result = ExportResult()
        try:
            result.files = export_stl(model, options=options)
        except (ImportError, ValueError) as exc:
            result.issues.append(Issue("error", f"STL export: {exc}"))
        if not result.files and result.ok:
            result.issues.append(Issue("error", "STL export: no cells/materials inside the "
                                       "mesh bounds at this resolution"))
        return result
