"""GDML 3.2 analytic solids, materials, transforms, nesting and exporter round trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from geometry_models import rotated_lattice, shapes, transformed_universe

from montecadlo.core.geometry import Geometry
from montecadlo.core.model import Material
from montecadlo.export.gdml import GDMLExporter
from montecadlo.importers.gdml import GDMLImportError, import_gdml
from montecadlo.templates import assembly_3x3, godiva, hex_core, pin_cell


def _composition(model, geometry, index):
    if index < 0:
        return None
    mat = model.materials[geometry.material_uids[index]]
    parts = {c.name: float(c.fraction) for c in mat.components}
    total = sum(parts.values())
    return {name: fraction / total for name, fraction in parts.items()}


def _supported_shapes():
    model = shapes()
    torus = model.find("surface", "T")
    torus.coeffs["c"] = torus.coeffs["b"]  # GDML cannot encode an elliptical minor torus radius.
    return model


@pytest.mark.parametrize("factory,extent", [
    (godiva, 9.5), (pin_cell, 0.6), (assembly_3x3, 1.8),
    (transformed_universe, 2.8), (rotated_lattice, 1.7),
    (_supported_shapes, 3.8), (lambda: hex_core("x"), 3.5),
    (lambda: hex_core("y"), 3.5),
])
def test_export_import_random_geometry(factory, extent):
    original = factory()
    result = GDMLExporter().export(original)
    assert result.ok, result.issues
    xml = result.files["model.gdml"]
    assert isinstance(xml, str)
    imported, warnings = import_gdml(xml)
    assert imported.validate() == []
    assert warnings == []
    rng = np.random.default_rng(20261219)
    points = rng.uniform(-extent, extent, (120, 3))
    # The exporter clips to a finite world, so test within the original model's extent.
    source_geo, imported_geo = Geometry(original), Geometry(imported)
    first, second = source_geo.classify(points), imported_geo.classify(points)
    for i, j in zip(first.material, second.material):
        expected = _composition(original, source_geo, i)
        actual = _composition(imported, imported_geo, j)
        assert (expected is None) == (actual is None)
        if expected is not None:
            assert actual is not None
            assert actual.keys() == expected.keys()
            for species, share in expected.items():
                assert actual[species] == pytest.approx(share, rel=2e-4)


def test_file_and_nested_handwritten_gdml(tmp_path: Path):
    text = '''<gdml>
      <define><constant name="size" value="20"/>
        <position name="shift" x="2" unit="cm"/>
        <rotation name="turn" z="90" unit="deg"/></define>
      <materials>
        <isotope name="oxygen18" Z="8" N="18"><atom value="18"/></isotope>
        <element name="Oxygen"><fraction n="1" ref="oxygen18"/></element>
        <element name="Hydrogen" Z="1"><atom value="1"/></element>
        <material name="Mixture"><T value="26.85" unit="degC"/>
          <D value="1000" unit="kg/m3"/>
          <composite n="2" ref="Hydrogen"/><composite n="1" ref="Oxygen"/>
        </material>
        <material name="air" Z="7"><D value="1.2" unit="mg/cm3"/>
          <atom value="14"/></material>
      </materials>
      <solids>
        <box name="world_box" lunit="cm" x="size" y="size" z="size"/>
        <box name="vessel" lunit="cm" x="6" y="6" z="6"/>
        <tube name="tube" lunit="cm" aunit="deg" rmin="0.5" rmax="1"
          z="6" deltaphi="360"/>
        <orb name="ball" r="10" lunit="mm"/>
        <subtraction name="drilled"><first ref="vessel"/><second ref="tube"/>
          <position x="1" unit="cm"/></subtraction>
        <union name="joined"><first ref="drilled"/><second ref="ball"/>
          <positionref ref="shift"/></union>
      </solids>
      <structure>
        <volume name="grandchild"><materialref ref="Mixture"/><solidref ref="joined"/></volume>
        <volume name="parent"><materialref ref="air"/><solidref ref="vessel"/>
          <physvol name="grandchild-placement"><volumeref ref="grandchild"/>
          <rotationref ref="turn"/></physvol></volume>
        <volume name="world"><materialref ref="air"/><solidref ref="world_box"/>
          <physvol><volumeref ref="parent"/><positionref ref="shift"/></physvol>
        </volume>
      </structure><setup name="default" version="1.0"><world ref="world"/></setup>
    </gdml>'''
    path = tmp_path / "sample.gdml"
    path.write_text(text)
    imported, warnings = import_gdml(path)
    assert warnings == []
    mixture = imported.find("material", "Mixture")
    assert isinstance(mixture, Material)
    assert mixture.density == pytest.approx(1.0)
    assert mixture.temperature == pytest.approx(300.0)
    assert {c.name: c.fraction for c in mixture.components} == pytest.approx(
        {"H": 2 / 3, "O18": 1 / 3})
    geometry = Geometry(imported)
    points = np.array([[0, 0, 0], [2, 0, 0], [2, 1.5, 0], [3, 0, 0],
                       [2.8, 1, 0], [2, 0, 4], [9, 0, 0]])
    classes = geometry.classify(points)
    names = [imported.materials[geometry.material_uids[i]].name if i >= 0 else None
             for i in classes.material]
    assert names == ["Mixture", "Mixture", "Mixture", "Mixture", "air", "air", "air"]


def test_primitive_solids_and_csg_with_units():
    text = '''<gdml><materials><material name="iron" Z="26">
       <D value="7.8"/><atom value="55.845"/></material></materials>
       <solids><box name="world_box" x="100" y="100" z="100" lunit="cm"/>
       <sphere name="shell" rmin="10" rmax="20" lunit="mm" aunit="deg"
         deltaphi="360" deltatheta="180"/>
       <torus name="ring" rmin="0" rmax="0.5" rtor="2" lunit="cm" aunit="deg"
         startphi="0" deltaphi="360"/>
       <ellipsoid name="cap" ax="2" by="1" cz="1" zcut1="0" zcut2="1" lunit="cm"/>
       <cone name="cone" rmax1="0" rmax2="1" z="2" lunit="cm" aunit="deg"
         deltaphi="360"/>
       <union name="joined"><first ref="shell"/><second ref="ring"/></union>
       <union name="joined2"><first ref="joined"/><second ref="cap"/></union>
       <union name="joined3"><first ref="joined2"/><second ref="cone"/>
         <position x="3" unit="cm"/></union></solids>
       <structure><volume name="world"><materialref ref="iron"/>
         <solidref ref="world_box"/></volume>
         <volume name="solid"><materialref ref="iron"/><solidref ref="joined3"/></volume>
       </structure><setup name="main"><world ref="solid"/></setup></gdml>'''
    model, warnings = import_gdml(text)
    assert not warnings
    geo = Geometry(model)
    cls = geo.classify(np.array([[0, 0, -0.2], [1.5, 0, 0], [0, 2, 0],
                                 [0, 0, 0.5], [3, 0, 0.9], [0, 0, 2.1]]))
    assert (cls.material >= 0).tolist() == [False, True, True, True, True, False]


@pytest.mark.parametrize("solid,expected", [
    ('<tessellated name="bad"/>', "tessellated"),
    ('<polycone name="bad" startphi="0" deltaphi="360"/>', "polycone"),
    ('<tube name="bad" rmax="1" z="2" deltaphi="180"/>', "partial azimuth"),
    ('<torus name="bad" rmin="0" rmax="1" rtor="3" deltaphi="90"/>', "partial azimuth"),
])
def test_unsupported_solid_fails_with_location(solid, expected):
    text = f'''<gdml><materials><material name="m" Z="1"><D value="1"/>
      <atom value="1"/></material></materials><solids>{solid}</solids>
      <structure><volume name="v"><materialref ref="m"/>
      <solidref ref="bad"/></volume></structure>
      <setup name="main"><world ref="v"/></setup></gdml>'''
    with pytest.raises(GDMLImportError, match=expected) as exc:
        import_gdml(text)
    assert "bad" in str(exc.value)


def test_unused_tessellated_solid_is_not_silently_ignored():
    text = '''<gdml><materials><material name="m" Z="1"><D value="1"/>
      <atom value="1"/></material></materials><solids>
      <box name="box" x="10" y="10" z="10"/>
      <tessellated name="unused"/></solids>
      <structure><volume name="world"><materialref ref="m"/>
      <solidref ref="box"/></volume></structure>
      <setup name="main"><world ref="world"/></setup></gdml>'''
    with pytest.raises(GDMLImportError, match="tessellated.*unused|unused.*tessellated"):
        import_gdml(text)


def test_mass_fractions_convert_to_atomic_composition():
    text = '''<gdml><materials>
      <element name="H" Z="1"><atom value="1"/></element>
      <element name="O" Z="8"><atom value="16"/></element>
      <material name="water"><D value="1"/>
        <fraction ref="H" n="0.111111111111"/>
        <fraction ref="O" n="0.888888888889"/></material>
      </materials><solids><box name="w" x="2" y="2" z="2"/></solids>
      <structure><volume name="world"><materialref ref="water"/>
        <solidref ref="w"/></volume></structure>
      <setup name="main"><world ref="world"/></setup></gdml>'''
    model, warnings = import_gdml(text)
    assert warnings == []
    material = model.find("material", "water")
    assert isinstance(material, Material)
    assert {c.name: c.fraction for c in material.components} == pytest.approx(
        {"H": 2 / 3, "O": 1 / 3})
