"""Independent MCNP-card import and deterministic material geometry roundtrips."""

from __future__ import annotations

import numpy as np
import pytest
from geometry_models import MODELS

from montecadlo.core.geometry import Geometry
from montecadlo.core.model import Cell, Component, HexLattice, Material, Model, Surface
from montecadlo.core.region import Halfspace
from montecadlo.export.mcnp import MCNPExporter
from montecadlo.importers.mcnp import MCNPImportError, import_mcnp
from montecadlo.templates import assembly_3x3, godiva, hex_core, pin_cell


@pytest.mark.parametrize("factory,extent", [
    (pin_cell, 0.6), (godiva, 12.0), (assembly_3x3, 2.0),
    (lambda: hex_core("x"), 5.0), (lambda: hex_core("y"), 5.0),
    *[(make, extent) for make, extent in MODELS.values()],
])
def test_export_import_material_geometry(factory, extent, tmp_path):
    original = factory()
    result = MCNPExporter().export(original)
    assert result.ok, result.issues
    path = tmp_path / "input.mcnp"
    path.write_text(result.files["input.mcnp"])
    loaded, warnings = import_mcnp(path)
    used = {c.fill for c in original.cells.values() if c.fill_kind == "material"}
    expected_warnings = sum(m.uid not in used for m in original.materials.values())
    if any(isinstance(lat, HexLattice) and lat.outer for lat in original.lattices.values()):
        expected_warnings += 1
        assert any("finite MCNP fill ranges" in warning for warning in warnings)
        assert next(lat for lat in loaded.lattices.values() if isinstance(lat, HexLattice)).outer
    assert len(warnings) == expected_warnings
    assert len(loaded.cells) == len(original.cells)
    assert len(loaded.surfaces) == len(original.surfaces)
    assert {s.name: s.boundary for s in loaded.surfaces.values()} == {
        s.name: s.boundary for s in original.surfaces.values()
    }
    assert loaded.settings.particles == original.settings.particles
    assert loaded.settings.batches == original.settings.batches
    assert loaded.settings.inactive == original.settings.inactive
    for imported in loaded.materials.values():
        source = original.find("material", imported.name)
        if source.uid in used:
            assert imported.density == pytest.approx(source.density)
            assert imported.density_units == source.density_units
        else:
            assert any(f"material {source.name!r}" in warning for warning in warnings)
        assert imported.thermal == source.thermal
    rng = np.random.default_rng(20261219)
    points = rng.uniform(-extent, extent, size=(2500, 3))
    # Grid offsets also exercise predictable lattice centre and boundary-adjacent points.
    points = np.vstack((points, [[0, 0, 0], [.1, -.2, .3], [-.3, .7, -.1],
                                 [1.01, .02, 0], [-1.4, .9, .2]]))
    first, second = Geometry(original), Geometry(loaded)
    got1 = first.classify(points).material
    got2 = second.classify(points).material
    original_names = [original.materials[first.material_uids[i]].name if i >= 0 else None
                      for i in got1]
    loaded_names = [loaded.materials[second.material_uids[i]].name if i >= 0 else None
                    for i in got2]
    assert loaded_names == original_names


def test_manual_complement_like_and_rpp():
    deck = """Hand-built critical box
1 1 -10 -11 imp:n=1 $ fuel
2 like 1 but mat=2 rho=-2 imp:n=1 $ replacement
3 0 #1 -10 imp:n=1 $ hole
4 0 10 imp:n=1 $ outside

10 rpp -2 2 -2 2 -2 2
11 so 1

m1 92235.80c 1
m2 1001.80c 1
kcode 500 1.0 10 40
ksrc 0 0 0
"""
    model, warnings = import_mcnp(deck)
    assert not warnings
    assert len(model.cells) == 4
    assert model.settings.source_point == (0, 0, 0)
    assert model.materials[next(m.uid for m in model.materials.values() if m.id == 1)].components[0].name == "U235"
    geometry = Geometry(model)
    ids = geometry.classify(np.array([[0, 0, 0], [1.5, 0, 0], [3, 0, 0]])).material
    assert ids[0] >= 0 and ids[1] == ids[2] == -1


@pytest.mark.parametrize("replace,fragment", [
    ("10 weird 1", "unsupported type"),
    ("10 px 1 2", "needs 1 coefficients"),
    ("bad px 1", "invalid card"),
    ("10 px 1", None),
])
def test_reject_unsupported_surfaces(replace, fragment):
    deck = f"""bad input
1 0 -10 imp:n=1

{replace}

mode n
kcode 1000 1 5 20
"""
    if fragment is None:
        assert import_mcnp(deck)[0].surfaces
    else:
        with pytest.raises(MCNPImportError, match=fragment):
            import_mcnp(deck)


def test_reject_unsupported_data_and_unresolved_region():
    deck = """bad input
1 0 #12 -1 imp:n=1

1 so 10

mode n
kcode 1000 1 5 20
f4:n 1
"""
    with pytest.raises(MCNPImportError, match="unsupported card"):
        import_mcnp(deck)
    with pytest.raises(MCNPImportError, match="undefined or cyclic #cell"):
        import_mcnp(deck.replace("f4:n 1\n", ""))
    with pytest.raises(MCNPImportError, match="KCODE is required"):
        import_mcnp(deck.replace("f4:n 1\n", "").replace("kcode 1000 1 5 20\n", ""))


def test_continuation_materials_thermal_and_box_source():
    deck = """thermal material
c absorber
1 1 -1 -2 tmp=2.530e-8 imp:n=1 $ core

1 so 3
2 px 2

c Material 'moderator'
m1 1001.80c -0.3 &
      8016.80c -0.7
mt1 lwtr.20t
mode n
kcode 1500 1.0 3 24
sdef x=d1 y=d2 z=d3
si1 -1 1
sp1 0 1
si2 -2 2
sp2 0 1
si3 -3 3
sp3 0 1
"""
    model, warnings = import_mcnp(deck)
    assert not warnings
    material = next(iter(model.materials.values()))
    assert material.name == "moderator"
    assert material.fraction_type == "wo"
    assert [(c.name, c.fraction) for c in material.components] == [("H1", .3), ("O16", .7)]
    assert material.thermal == ["H_in_H2O"]
    assert material.density == 1
    assert model.settings.source_box == (-1, -2, -3, 1, 2, 3)
    assert next(iter(model.cells.values())).temperature == pytest.approx(2.530e-8 / 8.617333262e-11)


def test_conflicting_density_and_non_graveyard_importance_rejected():
    deck = """conflicting density
1 1 -1 -1 imp:n=1
2 1 -2 1 imp:n=1

1 px 0

m1 1001.80c 1
kcode 1000 1 5 20
"""
    with pytest.raises(MCNPImportError, match="conflicting densities"):
        import_mcnp(deck)
    with pytest.raises(MCNPImportError, match="IMP:N=0"):
        import_mcnp(deck.replace("2 1 -2 1 imp:n=1", "2 1 -1 1 imp:n=0"))


def test_rect_lattice_signed_fill_indices():
    deck = """lattice with signed indices
1 0 -1 fill=1 imp:n=1
2 0 -3 4 -5 6 lat=1 u=1 imp:n=1 fill=-1:0 -1:0 0:0 2 3 3 2
3 1 -1 -7:7 u=2 imp:n=1
4 2 -2 -7:7 u=3 imp:n=1

1 so 3
3 px 0.5
4 px -0.5
5 py 0.5
6 py -0.5
7 so 1e10

m1 1001.80c 1
m2 8016.80c 1
kcode 1000 1 5 20
"""
    model, warnings = import_mcnp(deck)
    assert not warnings
    geometry = Geometry(model)
    cls = geometry.classify(np.array([[-1, -1, 0], [0, -1, 0], [-1, 0, 0],
                                       [0, 0, 0], [1, 0, 0]]))
    mids = [model.materials[geometry.material_uids[i]].id if i >= 0 else None
            for i in cls.material]
    assert mids == [1, 2, 2, 1, None]


@pytest.mark.parametrize("kind,coeffs", [
    ("x-plane", {"x0": .2}), ("y-plane", {"y0": -.3}), ("z-plane", {"z0": .4}),
    ("plane", {"a": .8, "b": -.3, "c": .5, "d": .2}),
    ("x-cylinder", {"y0": .3, "z0": -.2, "r": .8}),
    ("y-cylinder", {"x0": .3, "z0": -.2, "r": .8}),
    ("z-cylinder", {"x0": .3, "y0": -.2, "r": .8}),
    ("sphere", {"x0": .3, "y0": -.2, "z0": .1, "r": .8}),
    *[(f"{axis}-cone", {"x0": .3, "y0": -.2, "z0": .1, "r2": .4})
      for axis in "xyz"],
    ("quadric", {"a": 1.0, "b": 2.0, "c": 3.0, "g": .2, "k": -.7}),
    *[(f"{axis}-torus", {"x0": .3, "y0": -.2, "z0": .1,
                          "a": 1.2, "b": .4, "c": .35}) for axis in "xyz"],
])
def test_surface_kind_roundtrip_at_points(kind, coeffs):
    source = Model(name=f"surface {kind}")
    material = source.add(Material(name="hydrogen", density=.1,
                                   components=[Component(name="H1", fraction=1)]))
    surface = source.add(Surface(name=kind, kind=kind, coeffs=coeffs))
    source.add(Cell(name="interior", region=Halfspace(surface.uid, False),
                    fill_kind="material", fill=material.uid))
    exported = MCNPExporter().export(source)
    assert exported.ok, exported.issues
    loaded, warnings = import_mcnp(exported.files["input.mcnp"])
    assert not warnings
    assert next(iter(loaded.surfaces.values())).kind == kind
    points = np.random.default_rng(3125).uniform(-2, 2, size=(400, 3))
    original_geo, loaded_geo = Geometry(source), Geometry(loaded)
    assert np.array_equal(original_geo.classify(points).material >= 0,
                          loaded_geo.classify(points).material >= 0)


def test_isomer_zaid_convention_is_not_guessed():
    deck = """isomer material
1 1 -1 -1 imp:n=1

1 so 3

m1 95642.80c 1 95742.80c 1
kcode 1000 1 5 20
"""
    model, warnings = import_mcnp(deck)
    assert not warnings
    names = [c.name for c in next(iter(model.materials.values())).components]
    assert names == ["Am242_m1", "Am242_m2"]
    with pytest.raises(MCNPImportError, match="non-MCNP6 isomer convention"):
        import_mcnp(deck.replace("95642.80c", "95342.80c"))
