"""Schema and independent GDML CSG/navigation comparisons with the core classifier."""

from __future__ import annotations

import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from geometry_models import rotated_lattice, transformed_universe

from montecadlo.core.geometry import Geometry
from montecadlo.core.model import (
    Cell,
    Component,
    HexLattice,
    Material,
    Model,
    RectLattice,
    Surface,
    Universe,
)
from montecadlo.core.region import parse_region
from montecadlo.core.transform import rotation_matrix
from montecadlo.export.gdml import GDMLExporter
from montecadlo.templates import godiva

SCHEMA = (Path(__file__).resolve().parents[1] / "reference" / "gdml" /
          "GDML_3_2_0" / "schema" / "gdml.xsd")

def _child(parent: ET.Element, path: str) -> ET.Element:
    elem = parent.find(path)
    assert elem is not None, path
    return elem


def _attr(elem: ET.Element, key: str) -> str:
    value = elem.get(key)
    assert value is not None, (elem.tag, key)
    return value


def _hex_model(orientation: str) -> Model:
    m = Model(name="hexagonal instances")
    mats = [m.add(Material(name=f"material-{i}", density=1. + i,
                           components=[Component(name="Al", fraction=1.)])) for i in range(7)]
    universes = []
    for i, material in enumerate(mats):
        u = m.add(Universe(name=f"tile-{i}"))
        m.add(Cell(name=f"material-{i}", fill_kind="material", fill=material.uid), universe=u.uid)
        universes.append(u.uid)
    lattice = m.add(HexLattice(name="hex", pitch=1.2, orientation=orientation,
                               rings=[universes[1:], [universes[0]]]))
    m.add(Surface(name="boundary", kind="sphere", coeffs={"r": 2.4}, boundary="vacuum"))
    m.add(Cell(name="hex fill", region=parse_region("-boundary", m.surface_uid),
               fill_kind="lattice", fill=lattice.uid, translation=(0.17, -0.1, 0.)))
    return m

def _outer_lattice() -> Model:
    m = Model(name="rectangular lattice with outer")
    materials = [m.add(Material(name=f"mat-{i}", density=i + 1.,
                                components=[Component(name="Al", fraction=1.)]))
                 for i in range(2)]
    universes = []
    for i, material in enumerate(materials):
        u = m.add(Universe(name=f"universe-{i}"))
        m.add(Cell(name=f"fill-{i}", fill_kind="material", fill=material.uid), universe=u.uid)
        universes.append(u.uid)
    lattice = m.add(RectLattice(name="rect", lower_left=(-0.5, -0.5), pitch=(1., 1.),
                                universes=[[universes[0]]], outer=universes[1]))
    m.add(Surface(name="bound", kind="sphere", coeffs={"r": 2.}, boundary="vacuum"))
    m.add(Cell(name="rect fill", region=parse_region("-bound", m.surface_uid),
               fill_kind="lattice", fill=lattice.uid,
               translation=(0.2, 0.1, 0.), rotation=(0., 0., 30.)))
    return m

def _analytic_solids() -> Model:
    m = Model(name="ellipsoid and double cone")
    a = m.add(Material(name="ellipsoid", density=2.,
                       components=[Component(name="Fe", fraction=1.)]))
    b = m.add(Material(name="cone", density=3.,
                       components=[Component(name="Al", fraction=1.)]))
    m.add(Surface(name="bound", kind="sphere", coeffs={"r": 3.}, boundary="vacuum"))
    m.add(Surface(name="ellipsoid", kind="quadric",
                  coeffs={"a": 4., "b": 1., "c": 1., "g": -4., "k": 0.}))
    m.add(Surface(name="cone", kind="y-cone",
                  coeffs={"x0": -1.5, "r2": 0.25}))
    m.add(Cell(name="ellipsoid", region=parse_region("-ellipsoid", m.surface_uid),
               fill_kind="material", fill=a.uid))
    m.add(Cell(name="cone", region=parse_region("-cone -bound", m.surface_uid),
               fill_kind="material", fill=b.uid))
    return m

def _circular_torus() -> Model:
    m = Model(name="circular torus")
    mat = m.add(Material(name="torus", density=4.,
                         components=[Component(name="Fe", fraction=1.)]))
    m.add(Surface(name="bound", kind="sphere", coeffs={"r": 3.}, boundary="vacuum"))
    m.add(Surface(name="ring", kind="x-torus",
                  coeffs={"y0": 0.3, "a": 1.2, "b": 0.25, "c": 0.25}))
    m.add(Cell(name="ring", region=parse_region("-ring -bound", m.surface_uid),
               fill_kind="material", fill=mat.uid))
    return m


class _GDMLNavigator:
    """Independent evaluation of GDML solid coordinates and physical-volume hierarchy."""

    def __init__(self, text: str):
        doc = ET.fromstring(text)
        self.solids = {s.attrib["name"]: s for s in _child(doc, "solids")}
        self.volumes = {v.attrib["name"]: v for v in _child(doc, "structure")}
        self.world = _child(doc, "setup/world").attrib["ref"]

    @staticmethod
    def _position(elem: ET.Element | None) -> np.ndarray:
        return np.array([float(elem.get(k, 0.)) if elem is not None else 0. for k in "xyz"])

    @staticmethod
    def _rotation(elem: ET.Element | None) -> np.ndarray:
        return (rotation_matrix([float(elem.get(k, 0.)) for k in "xyz"])
                if elem is not None else np.eye(3))

    def _solid(self, name: str, point: np.ndarray, cache: dict[str, bool]) -> bool:
        if name in cache:
            return cache[name]
        e = self.solids[name]
        a = {k: float(v) for k, v in e.attrib.items()
             if k not in ("name", "lunit", "aunit")}
        tag = e.tag
        if tag == "box":
            value = all(abs(point[i]) < a[dim] / 2 for i, dim in enumerate("xyz"))
        elif tag == "orb":
            value = bool(point @ point < a["r"] ** 2)
        elif tag == "tube":
            value = (point[0] ** 2 + point[1] ** 2 < a["rmax"] ** 2
                     and abs(point[2]) < a["z"] / 2)
        elif tag == "torus":
            value = bool((math.hypot(point[0], point[1]) - a["rtor"]) ** 2 + point[2] ** 2 < a["rmax"] ** 2)
        elif tag == "ellipsoid":
            value = bool(sum((point[i] / a[dim]) ** 2 for i, dim in enumerate(("ax", "by", "cz"))) < 1)
        elif tag == "cone":
            radius = a["rmax1"] + (point[2] / a["z"] + 0.5) * (a["rmax2"] - a["rmax1"])
            value = bool(abs(point[2]) < a["z"] / 2 and point[0] ** 2 + point[1] ** 2 < radius ** 2)
        else:
            first = _attr(_child(e, "first"), "ref")
            second = _attr(_child(e, "second"), "ref")
            p = self._rotation(e.find("rotation")) @ (point - self._position(e.find("position")))
            f = self._solid(first, point, cache)
            s = self._solid(second, p, {})
            value = {"intersection": f and s, "union": f or s, "subtraction": f and not s}[tag]
        cache[name] = value
        return value

    def material(self, point: np.ndarray) -> str | None:
        def locate(name: str) -> str | None:
            v = self.volumes[name]
            if not self._solid(_attr(_child(v, "solidref"), "ref"), point, {}):
                return None
            for child in v.findall("physvol"):
                target = _attr(_child(child, "volumeref"), "ref")
                found = locate(target)
                if found is not None:
                    return found
            return _attr(_child(v, "materialref"), "ref")

        return locate(self.world)


def _export(model: Model) -> str:
    result = GDMLExporter().export(model)
    assert result.ok, result.issues
    return result.files["model.gdml"]


@pytest.mark.parametrize("model", [godiva, transformed_universe, rotated_lattice,
                                    _analytic_solids, _circular_torus, _outer_lattice,
                                    lambda: _hex_model("x"), lambda: _hex_model("y")])
def test_gdml_validates_against_reference_schema(model, tmp_path):
    output = _export(model())
    validator = shutil.which("xmllint")
    if validator:
        path = tmp_path / "model.gdml"
        path.write_text(output)
        proc = subprocess.run([validator, "--noout", "--schema", str(SCHEMA), str(path)],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
    else:
        etree = pytest.importorskip("lxml.etree")
        etree.XMLSchema(etree.parse(str(SCHEMA))).assertValid(etree.fromstring(output.encode()))
    defined: set[str] = set()
    for volume in _child(ET.fromstring(output), "structure"):
        assert all(_attr(_child(placement, "volumeref"), "ref") in defined
                   for placement in volume.findall("physvol"))
        defined.add(volume.attrib["name"])


@pytest.mark.parametrize("model,points", [
    (godiva, [[0, 0, 0], [8, 0, 0], [9, 0, 0], [0, -4, 3]]),
    (transformed_universe, [[0, 0, 0], [0.5, 0.2, 0], [1, 0.4, 0],
                            [-0.5, 1, 0.5], [2, 2, 2], [3.3, 0, 0]]),
    (rotated_lattice, [[0, 0, 0], [0.8, 0, 0], [-1, -1, 0],
                       [1.4, 1.4, 0], [2, 0, 0]]),
    (_analytic_solids, [[0.5, 0, 0], [0.2, 0.5, 0.1],
                        [-1.5, 1.1, 0], [-1.5, -1.1, 0],
                        [-1, 0.5, 0], [2, 0, 0], [4, 0, 0]]),
    (_circular_torus, [[0, 1.5, 0], [0.1, 1.5, 0], [0, -0.9, 0],
                       [0, 0.3, 0], [0.5, 1.5, 0], [4, 0, 0]]),
    (_outer_lattice, [[0.2, 0.1, 0], [1.5, 0.1, 0], [-1.4, -0.2, 0],
                      [0.2, 0.1, 1.5], [2.4, 0, 0]]),
    (lambda: _hex_model("x"), [[0.17, -0.1, 0], [1.37, -0.1, 0],
                               [0.8, 0.9, 0], [-1, 0.7, 0], [2.6, 0, 0]]),
    (lambda: _hex_model("y"), [[0.17, -0.1, 0], [0.17, 1.1, 0],
                               [1, 0.5, 0], [-1.1, 0, 0], [2.6, 0, 0]]),
])
def test_gdml_material_at_points_matches_core(model, points):
    m = model()
    reader = _GDMLNavigator(_export(m))
    points = np.array(points, dtype=float)
    core = Geometry(m)
    expected = core.classify(points)
    for p, index in zip(points, expected.material):
        got = reader.material(p)
        want = "mcad_m_" + core.material_uids[index] if index >= 0 else None
        assert (got if got != "mcad_vacuum" else None) == want, (p, got, want)


@pytest.mark.parametrize("model, span", [(godiva, 12.), (transformed_universe, 3.),
                                         (rotated_lattice, 2.), (_analytic_solids, 3.)])
def test_gdml_random_points_match_core(model, span):
    source = model()
    navigator = _GDMLNavigator(_export(source))
    geometry = Geometry(source)
    points = np.random.default_rng(20261219).uniform(-span, span, (500, 3))
    expected = geometry.classify(points)
    for point, index in zip(points, expected.material):
        target = "mcad_m_" + geometry.material_uids[index] if index >= 0 else None
        actual = navigator.material(point)
        assert (actual if actual != "mcad_vacuum" else None) == target


def test_gdml_world_contains_offset_ellipsoid():
    m = Model()
    material = m.add(Material(name="distant", density=2.,
                              components=[Component(name="Al", fraction=1.)]))
    m.add(Surface(name="ellipsoid", kind="quadric", coeffs={"g": -100., "k": 2499.}))
    m.add(Cell(name="distant", region=parse_region("-ellipsoid", m.surface_uid),
               fill_kind="material", fill=material.uid))
    navigation = _GDMLNavigator(_export(m))
    assert navigation.material(np.array([50., 0., 0.])) == "mcad_m_" + material.uid
    assert navigation.material(np.array([52., 0., 0.])) == "mcad_vacuum"


def test_gdml_material_mass_fractions_and_atomic_density():
    m = Model()
    mixture = m.add(Material(name="HEU with oxygen", density=0.04, density_units="atom/b-cm",
                             components=[Component(name="U235", fraction=1.),
                                         Component(name="O", fraction=2.)]))
    m.add(Surface(name="edge", kind="sphere", coeffs={"r": 1.}))
    m.add(Cell(name="material", region=parse_region("-edge", m.surface_uid),
               fill_kind="material", fill=mixture.uid))
    doc = ET.fromstring(_export(m))
    mat = doc.find(f"materials/material[@name='mcad_m_{mixture.uid}']")
    fractions = {f.get("ref"): float(f.get("n")) for f in mat.findall("fraction")}
    assert set(fractions) == {"mcad_el_U235", "mcad_e_O"}
    assert sum(fractions.values()) == pytest.approx(1.)
    assert fractions["mcad_el_U235"] == pytest.approx(235.0439299 / (235.0439299 + 2 * 15.999), rel=1e-3)
    assert float(mat.find("D").get("value")) == pytest.approx(
        0.04 * (235.0439299 + 2 * 15.999) / 3 * 1.66053906660, rel=1e-3)


def test_gdml_reports_unsupported_quadrics_without_partial_output():
    m = Model()
    m.add(Surface(name="Q", kind="quadric", coeffs={"a": 1., "b": -1., "c": 1.}))
    m.add(Cell(name="inside", region=parse_region("-Q", m.surface_uid)))
    result = GDMLExporter().export(m)
    assert not result.ok
    assert not result.files
    assert any("non-ellipsoidal general quadric" in issue.message for issue in result.issues)
