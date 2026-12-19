import numpy as np
import pytest

from montecadlo.core import io
from montecadlo.core.expr import ExprError, Resolver, resolve_parameters
from montecadlo.core.geometry import Geometry, check_geometry
from montecadlo.core.model import Cell, Model, Surface
from montecadlo.core.region import (RegionError, evaluate, format_region, parse_region,
                                    without_complements)
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES


def test_parameters_resolve_in_dependency_order():
    assert resolve_parameters({"r": "pitch * 0.4", "pitch": 1.25})["r"] == pytest.approx(0.5)
    assert Resolver({"a": 2})("sqrt(a) ** 2 + pi") == pytest.approx(2 + np.pi)


@pytest.mark.parametrize("params", [{"a": "b", "b": "a"}, {"a": "missing + 1"},
                                    {"a": "__import__('os')"}, {"a": "(1).real"}])
def test_bad_parameters_are_rejected(params):
    with pytest.raises(ExprError):
        resolve_parameters(params)


def _surfaces(model: Model, *names: str) -> None:
    for i, n in enumerate(names):
        model.add(Surface(name=n, kind="x-plane", coeffs={"x0": float(i)}))


def test_region_precedence_and_round_trip():
    m = Model()
    _surfaces(m, "a", "b", "c")
    node = parse_region("-a +b | ~(-c | +a)", m.surface_uid)
    name = {s.uid: s.name for s in m.surfaces.values()}.__getitem__
    text = format_region(node, name)
    assert text == "-a & +b | ~(-c | +a)"
    assert parse_region(text, m.surface_uid) == node


@pytest.mark.parametrize("text", ["-a &", "(-a", "a", "-nope", "-a )"])
def test_region_syntax_errors(text):
    m = Model()
    _surfaces(m, "a")
    with pytest.raises(RegionError):
        parse_region(text, m.surface_uid)


def test_without_complements_preserves_the_region():
    m = Model()
    _surfaces(m, "a", "b", "c")
    node = parse_region("~(-a & ~(+b | -c)) | -b", m.surface_uid)
    rng = np.random.default_rng(1)
    vals = {uid: rng.normal(size=1000) for uid in m.surfaces}
    assert np.array_equal(evaluate(node, vals.__getitem__),
                          evaluate(without_complements(node), vals.__getitem__))


def test_pin_cell_classification():
    model = TEMPLATES["pincell"][1]()
    geo = Geometry(model)
    pts = np.array([[0, 0, 0], [0.414, 0, 0], [0.45, 0, 0], [0.6, 0.6, 0], [0.7, 0, 0]])
    cls = geo.classify(pts)
    names = [model.cells[geo.cell_uids[i]].name if i >= 0 else None for i in cls.cell]
    assert names == ["fuel", "gap", "clad", "moderator", None]
    assert cls.material[1] == -1  # void gap


def test_lattice_probe_reports_element_and_local_coordinates():
    model = TEMPLATES["assembly3x3"][1]()
    path = Geometry(model).probe((1.26 + 0.1, 1.26 - 0.05, 3.0))  # top-right element
    _, ix, iy = path[0].lattice
    assert (ix, iy) == (2, 2)
    assert model.universes[path[1].universe].name == "guide tube"
    assert path[1].local == pytest.approx((0.1, -0.05, 3.0))
    assert model.cells[path[1].cell].name == "gt inner water"


def test_check_geometry_finds_overlaps_and_gaps():
    model = TEMPLATES["godiva"][1]()
    clean = check_geometry(model, (-5, -5, -5), (5, 5, 5), samples=5000)  # inside the sphere
    assert clean.undefined == 0 and clean.overlaps == 0
    model.add(Cell(name="dup", region=parse_region("-sphere", model.surface_uid)))
    dirty = check_geometry(model, (-5, -5, -5), (5, 5, 5), samples=5000)
    assert dirty.overlaps > 0
    outside = check_geometry(model, (9, 9, 9), (10, 10, 10), samples=100)
    assert outside.undefined == 100


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_project_round_trip(tmp_path, name):
    model = TEMPLATES[name][1]()
    io.save(model, tmp_path / "m.json")
    again = io.load(tmp_path / "m.json")
    assert io.to_dict(again) == io.to_dict(model)
    for code in EXPORTERS:
        assert EXPORTERS[code].export(again).files == EXPORTERS[code].export(model).files


def test_serpent_reports_unsupported_features():
    model = TEMPLATES["assembly3x3"][1]()
    next(iter(model.lattices.values())).pitch = (1.26, 1.3)
    next(s for s in model.surfaces.values() if s.name == "top").boundary = "white"
    messages = " ".join(i.message for i in EXPORTERS["serpent"].export(model).issues)
    assert "equal x and y pitch" in messages
    assert "'white'" in messages
    assert EXPORTERS["openmc"].export(model).ok


def test_removing_a_used_surface_is_refused():
    model = TEMPLATES["godiva"][1]()
    with pytest.raises(ValueError, match="used by core"):
        model.remove(model.surface_uid("sphere"))


def test_hiding_a_universe_hides_every_instance():
    model = TEMPLATES["assembly3x3"][1]()
    pin = next(u for u in model.universes.values() if u.name == "fuel pin")
    pin.visible = False
    hidden, _ = model.hidden_closure()
    assert hidden == set(pin.cells)
