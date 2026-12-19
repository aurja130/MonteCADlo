"""CAD viewport geometry must preserve materials, thin gaps, and true curved faces."""

import numpy as np
import pytest
from geometry_models import rotated_lattice, shapes, transformed_universe

pytest.importorskip("OCP", reason="install montecadlo[3d] for CAD viewport tests")

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_IN, TopAbs_ON

from montecadlo.core.cad_mesh import _CADGeometry, generate_cad_meshes
from montecadlo.core.cad_options import CADViewOptions
from montecadlo.core.geometry import Geometry, model_extent
from montecadlo.templates import assembly_3x3, godiva, hex_core, pin_cell


def _material_at(parts, point):
    found = [uid for uid, solids in parts.items() for solid in solids
             if BRepClass3d_SolidClassifier(solid, gp_Pnt(*point), 1e-8).State()
             in (TopAbs_IN, TopAbs_ON)]
    assert len(set(found)) <= 1, f"overlapping materials at {point}: {found}"
    return found[0] if found else None


@pytest.mark.parametrize("factory", [godiva, pin_cell, assembly_3x3, transformed_universe,
                                    rotated_lattice, lambda: hex_core("x"),
                                    lambda: hex_core("y"), shapes])
def test_cad_solids_agree_with_model(factory):
    model = factory()
    poc = _CADGeometry(model, CADViewOptions())
    parts = poc.build()
    assert parts
    assert all(BRepCheck_Analyzer(solid).IsValid()
               for solids in parts.values() for solid in solids)
    geo = Geometry(model)
    rng = np.random.default_rng(42)
    points = rng.uniform(-poc.extent / 2, poc.extent / 2, (250, 3))
    classification = geo.classify(points)
    for i, point in enumerate(points):
        expected = geo.material_uids[classification.material[i]] if classification.material[i] >= 0 else None
        assert _material_at(parts, point) == expected, f"wrong CAD material at {point}"


def test_special_surface_display_meshes():
    model = shapes()
    meshes = generate_cad_meshes(model)
    assert set(meshes) == set(model.materials)
    assert all(len(mesh.triangles) > 0 for mesh in meshes.values())


def test_pin_gap_remains_open():
    model = pin_cell()
    parts = _CADGeometry(model, CADViewOptions()).build()
    colors = {m.name: uid for uid, m in model.materials.items()}
    for x, name in [(0.4, "UO2"), (0.4138, None), (0.445, "Zircaloy"), (0.5, "Water")]:
        assert _material_at(parts, (x, 0, 0)) == (colors[name] if name else None)


def test_display_mesh_has_small_chord_error():
    model = godiva()
    mesh = next(iter(generate_cad_meshes(model).values()))
    radius = float(model.parameters["radius"])
    assert np.max(np.abs(np.linalg.norm(mesh.vertices, axis=1) - radius)) < 1e-7
    midpoints = (mesh.vertices[mesh.triangles[:, 0]] +
                 mesh.vertices[mesh.triangles[:, 1]]) / 2
    assert np.max(radius - np.linalg.norm(midpoints, axis=1)) < .005


def test_hex_material_mesh_has_no_internal_tile_faces():
    model = hex_core("y")
    water = next(uid for uid, m in model.materials.items() if m.name == "Water")
    mesh = generate_cad_meshes(model)[water]
    faces = mesh.vertices[mesh.triangles]
    chosen = np.random.default_rng(42).choice(len(faces), min(len(faces), 1500), replace=False)
    triangles = faces[chosen]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    geo = Geometry(model)
    inside = geo.classify(centers + .0005 * normals).material
    outside = geo.classify(centers - .0005 * normals).material
    water_index = geo.material_uids.index(water)
    # World-box caps are real display faces even when the unbounded model continues.
    interior = (np.abs(centers) < 1.05 * model_extent(model) - .005).all(axis=1)
    assert interior.sum() > 100
    assert not np.any((inside == water_index) & (outside == water_index) & interior)


def test_visible_only_and_cell_coloring():
    model = godiva()
    mesh = generate_cad_meshes(model, CADViewOptions(by="cell"))
    assert list(mesh) == list(model.cells)
    model.cells[next(iter(model.cells))].visible = False
    assert generate_cad_meshes(model) == {}
    assert generate_cad_meshes(model, CADViewOptions(visible_only=False))
