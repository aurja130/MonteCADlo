import math

import numpy as np
import pytest

from montecadlo.cli import main
from montecadlo.core import io
from montecadlo.core.geometry import Geometry
from montecadlo.core.surfaces import KINDS, as_quadric
from montecadlo.core.transform import move_surface
from montecadlo.core.volumes import estimate_volumes, mass_density
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES

RNG = np.random.default_rng(7)


@pytest.mark.parametrize("kind", [k for k in KINDS if not k.endswith("-torus")])
def test_quadric_form_matches_every_quadric_kind(kind):
    coeffs = {p: float(RNG.uniform(0.2, 2.0)) for p in KINDS[kind].params}
    x, y, z = RNG.uniform(-3, 3, size=(3, 500))
    a, b, c, d, e, f, g, h, j, k = as_quadric(kind, coeffs)
    q = a * x * x + b * y * y + c * z * z + d * x * y + e * y * z + f * x * z + g * x + h * y \
        + j * z + k
    assert np.allclose(q, KINDS[kind].evaluate(x, y, z, coeffs))


def _sign(kind, coeffs, pts):
    return np.sign(KINDS[kind].evaluate(*pts.T, coeffs))


def test_rotating_a_z_cylinder_about_x_gives_a_y_cylinder():
    coeffs = {"x0": 0.5, "y0": 0.0, "r": 1.0}
    kind, moved = move_surface("z-cylinder", coeffs, coeffs, (0, 0, 2.0), (90, 0, 0))
    assert kind == "quadric"
    pts = RNG.uniform(-3, 3, size=(500, 3))
    expected = _sign("y-cylinder", {"x0": 0.5, "z0": 2.0, "r": 1.0}, pts)
    assert np.array_equal(_sign(kind, moved, pts), expected)


def test_translation_keeps_parameter_expressions():
    kind, moved = move_surface("sphere", {"x0": "a", "y0": 0.0, "z0": 0.0, "r": "r"},
                               {"x0": 1.0, "y0": 0.0, "z0": 0.0, "r": 2.0}, (1.5, -2.0, 0), (0, 0, 0))
    assert kind == "sphere"
    assert moved["x0"] == "(a) + 1.5" and moved["y0"] == -2.0 and moved["r"] == "r"


def test_rotated_plane_stays_a_plane_and_tori_cannot_rotate():
    kind, moved = move_surface("x-plane", {"x0": 1.0}, {"x0": 1.0}, (0, 0, 0), (0, 0, 90))
    assert kind == "plane"
    assert (moved["a"], moved["b"], moved["c"], moved["d"]) == pytest.approx((0, 1, 0, 1))
    torus = {"x0": 0, "y0": 0, "z0": 0, "a": 2, "b": 0.5, "c": 0.5}
    with pytest.raises(ValueError):
        move_surface("z-torus", torus, torus, (0, 0, 0), (10, 0, 0))


def test_godiva_volume_and_mass():
    model = TEMPLATES["godiva"][1]()
    r = 8.7407
    res = estimate_volumes(model, (-r, -r, -r), (r, r, r), samples=400_000)
    (heu,) = model.materials.values()
    est = res.materials[heu.uid]
    assert abs(est.volume - 4 / 3 * math.pi * r ** 3) < 4 * est.std
    # ICSBEP HEU-MET-FAST-001: 52.42 kg of uranium at 18.74 g/cm3
    assert mass_density(heu, model.resolver()) == pytest.approx(18.74, rel=2e-3)


def test_rect_lattice_outer_fills_beyond_the_array():
    model = TEMPLATES["assembly3x3"][1]()
    lat = next(iter(model.lattices.values()))
    hole = next(u for u in model.universes.values() if u.name == "water hole")
    point = (1.89 + 0.6, 0.0, 0.0)  # one element right of the array
    cell = next(c for c in model.cells.values() if c.fill == lat.uid)
    cell.region = None  # let the lattice extend everywhere
    assert Geometry(model).classify(np.array([point])).cell[0] == -1
    lat.outer = hole.uid
    path = Geometry(model).probe(point)
    assert path[0].lattice[1:] == (-1, -1)
    assert path[1].universe == hole.uid


def test_serpent_burn_needs_a_volume():
    model = TEMPLATES["pincell"][1]()
    fuel = model.find("material", "UO2")
    result = EXPORTERS["serpent"].export(model)
    assert "burn 1" not in result.files["input"]
    assert any("depletable" in i.message for i in result.issues)
    fuel.volume = 0.527
    text = EXPORTERS["serpent"].export(model).files["input"]
    assert "vol 0.527 burn 1" in text


def test_cli_volumes_store(tmp_path):
    path = tmp_path / "pin.json"
    io.save(TEMPLATES["pincell"][1](), path)
    assert main(["volumes", str(path), "--samples", "200000", "--store",
                 "--box", "-0.63", "-0.63", "-0.5", "0.63", "0.63", "0.5"]) == 0
    fuel = io.load(path).find("material", "UO2")
    assert fuel.volume == pytest.approx(math.pi * 0.4096 ** 2, rel=0.03)
