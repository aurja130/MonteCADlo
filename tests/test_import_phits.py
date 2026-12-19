"""PHITS sectioned input import: model geometry and fixed-source caveats."""

from __future__ import annotations

import numpy as np
import pytest
from geometry_models import rotated_lattice, shapes, transformed_universe

from montecadlo.core.geometry import Geometry
from montecadlo.core.model import Cell, Component, Material, Model, Surface
from montecadlo.core.region import parse_region
from montecadlo.export import EXPORTERS
from montecadlo.importers.phits import PHITSImportError, import_phits
from montecadlo.templates import TEMPLATES, hex_core


@pytest.mark.parametrize("name, factory, bound", [
    ("pincell", TEMPLATES["pincell"][1], 2.0),
    ("godiva", TEMPLATES["godiva"][1], 10.0),
    ("assembly3x3", TEMPLATES["assembly3x3"][1], 2.0),
    ("hex-y", lambda: hex_core(orientation="y"), 2.5),
    ("hex-x", lambda: hex_core(orientation="x"), 2.5),
    ("shapes", shapes, 4.0),
    ("transformed", transformed_universe, 3.0),
    ("rotated-lattice", rotated_lattice, 2.0),
])
def test_exported_phits_input_preserves_geometry(name, factory, bound):
    original = factory()
    exported = EXPORTERS["phits"].export(original)
    assert exported.ok, exported.issues
    data = exported.files["input.phits"]
    assert isinstance(data, str)
    imported, warnings = import_phits(data)
    assert warnings and "fixed-source" in " ".join(warnings)
    rng = np.random.default_rng(42)
    points = rng.uniform(-bound, bound, (1200, 3))

    def materials(model):
        geo = Geometry(model)
        classified = geo.classify(points)
        return [model.materials[geo.material_uids[index]].name if index >= 0 else None
                for index in classified.material]

    assert materials(imported) == materials(original), name
    assert imported.settings.particles == original.settings.particles
    assert imported.settings.batches == original.settings.batches


def test_phits_metastable_zaid_and_source_point():
    model = Model(name="isomer")
    mat = model.add(Material(name="Am", density=1.0,
                             components=[Component(name="Am242_m1", fraction=1.0)]))
    model.add(Surface(name="boundary", kind="sphere", coeffs={"r": 2.0}, boundary="vacuum"))
    model.add(Cell(name="ball", fill_kind="material", fill=mat.uid,
                   region=parse_region("-boundary", model.surface_uid)))
    model.settings.source_point = (0.25, 0.5, 0.75)
    text = EXPORTERS["phits"].export(model).files["input.phits"]
    assert isinstance(text, str)
    assert "95292" in text  # PHITS A+50 convention
    imported, warnings = import_phits(text)
    material = next(iter(imported.materials.values()))
    assert material.components[0].name == "Am242_m1"
    assert imported.settings.source_point == (0.25, 0.5, 0.75)
    assert any("energy" in warning for warning in warnings)


def test_handwritten_phits_material_and_sphere():
    text = """[ Title ]
manual PHITS case
[ Parameters ]
maxcas = 100
maxbch = 10
[ Source ]
s-type = 2
proj = neutron
x0 = 0
x1 = 0
y0 = 0
y1 = 0
z0 = 0
z1 = 0
[ Material ]
mat[1] nlib=80c
1001 2
8016 1
[ Surface ]
1 so 3
[ Cell ]
1 1 -1 -1
[ End ]
"""
    model, warnings = import_phits(text)
    cls = Geometry(model).classify(np.array([[0, 0, 0], [4, 0, 0]]))
    assert cls.material.tolist() == [0, -1]
    assert model.settings.particles == 100
    assert model.settings.source_point == (0, 0, 0)
    assert any("fixed-source" in warning for warning in warnings)


def test_unrepresentable_phits_source_is_reported():
    text = """[ Title ]
model
[ Material ]
mat[1] nlib=80c
 1001 1
[ Surface ]
1 so 1
[ Cell ]
1 1 -1 -1
[ Source ]
s-type = 1
[ End ]
"""
    with pytest.raises(PHITSImportError, match="s-type=2"):
        import_phits(text)
