"""Bounded meshing, instanced CSG, and binary STL interoperability."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from geometry_models import transformed_universe

from montecadlo.core.mesh import MeshOptions, generate_meshes
from montecadlo.core.model import Cell, Universe
from montecadlo.export.stl import STLExporter, export_stl
from montecadlo.templates import assembly_3x3, godiva, hex_core, pin_cell

pytest.importorskip("skimage", reason="install montecadlo[3d] for meshing tests")


def _watertight(mesh) -> bool:
    edges = np.sort(mesh.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == 2).all())


def test_sphere_volume_bounds_and_watertightness():
    m = godiva()
    r = float(m.parameters["radius"])
    meshes = generate_meshes(m, MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)),
                                           resolution=0.55))
    mesh = next(iter(meshes.values()))
    assert _watertight(mesh)
    assert mesh.volume == pytest.approx(4 * math.pi * r**3 / 3, rel=0.08)
    assert (np.abs(mesh.vertices) <= r + 0.6).all()


def test_pin_and_assembly_fill_instances():
    options = MeshOptions(bounds=((-2, -2, -0.5), (2, 2, 0.5)), resolution=0.2)
    pin = generate_meshes(pin_cell(), options)
    assembly = generate_meshes(assembly_3x3(), options)
    assert len(pin) == 3
    assert len(assembly) == 3
    assert all(_watertight(mesh) and mesh.volume > 0 for mesh in assembly.values())
    assert sum(mesh.volume for mesh in assembly.values()) < 4 * 4 * 1.01  # gaps/voids
    assert sum(mesh.volume for mesh in assembly.values()) > sum(mesh.volume for mesh in pin.values())


@pytest.mark.parametrize("model", [transformed_universe, lambda: hex_core("x"),
                                   lambda: hex_core("y")])
def test_transformed_and_hex_lattice_meshes(model):
    meshes = generate_meshes(model(), MeshOptions(bounds=((-2, -2, -0.5), (2, 2, 0.5)),
                                                  resolution=0.3))
    assert meshes
    assert all(_watertight(mesh) and mesh.volume > 0 for mesh in meshes.values())


def test_nested_fill_transform_in_world_coordinates():
    model = transformed_universe()
    root = model.root
    wrapper = model.add(Universe(name="wrapper"))
    wrapper.cells = model.universes[root].cells
    model.universes[root].cells = []
    model.add(Cell(name="shifted wrapper", fill_kind="universe", fill=wrapper.uid,
                   translation=(0.8, 0.0, 0.0)))
    bounds = ((-1, -2, -1), (2, 2, 1))
    meshes = generate_meshes(model, MeshOptions(bounds=bounds, resolution=0.25))
    assert meshes
    assert all(_watertight(mesh) for mesh in meshes.values())
    shifted = np.concatenate([mesh.vertices for mesh in meshes.values()])
    assert shifted[:, 0].max() > 1.8
    assert shifted[:, 0].min() >= bounds[0][0]


def test_visibility_and_work_budget():
    model = godiva()
    model.cells[next(iter(model.cells))].visible = False
    opts = MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)), resolution=1,
                       visible_only=True)
    assert generate_meshes(model, opts) == {}
    with pytest.raises(ValueError, match="budget"):
        generate_meshes(model, MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)),
                                                resolution=0.1, max_samples=10_000))


def test_binary_stl_contains_actual_triangle_geometry():
    model = godiva()
    files = export_stl(model, options=MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)),
                                                  resolution=0.8, by="cell"))
    assert len(files) == 1
    blob = next(iter(files.values()))
    count = struct.unpack_from("<I", blob, 80)[0]
    assert count > 100
    assert len(blob) == 84 + 50 * count
    facets = np.frombuffer(blob, dtype=np.dtype([("normal", "<f4", 3),
                                                  ("points", "<f4", (3, 3)),
                                                  ("attribute", "<u2")]), offset=84)
    assert facets["points"].min() < -8
    assert facets["points"].max() > 8
    assert np.linalg.norm(facets["normal"], axis=1).min() > 0.99


def test_exporter_returns_binary_files():
    result = STLExporter().export(godiva(), options=MeshOptions(
        bounds=((-10, -10, -10), (10, 10, 10)), resolution=1.0))
    assert result.ok
    assert len(result.files) == 1
    assert next(iter(result.files.values()))[80:84] != b"\0\0\0\0"


def test_stl_exporter_reports_exceeded_mesh_budget():
    result = STLExporter().export(godiva(), options=MeshOptions(
        bounds=((-10, -10, -10), (10, 10, 10)), resolution=0.1, max_samples=1000))
    assert not result.ok
    assert not result.files
    assert "budget" in result.issues[0].message


def test_cli_writes_binary_stl(tmp_path):
    from montecadlo.cli import main
    from montecadlo.core import io

    project = tmp_path / "sphere.mcad.json"
    io.save(godiva(), project)
    target = tmp_path / "stl"
    assert main(["export", str(project), "--to", "stl", "--stl-by", "cell",
                 "--mesh-box", "-10", "-10", "-10", "10", "10", "10",
                 "--mesh-resolution", "1.0", "-o", str(target)]) == 0
    path, = target.glob("*.stl")
    data = path.read_bytes()
    assert data.startswith(b"MonteCADlo ")
    assert len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]
