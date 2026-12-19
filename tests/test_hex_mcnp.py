import math
import re

import numpy as np
import pytest

from montecadlo.core import hexgrid
from montecadlo.core.geometry import Geometry
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES, hex_core

S3 = math.sqrt(3)


@pytest.mark.parametrize("orientation, expected", [
    # OpenMC HexLattice.show_indices(3): outer ring starts at the top ('y') or right ('x')
    # and runs clockwise
    ("y", {0: (0, 2), 2: (S3, 1), 3: (S3, 0), 6: (0, -2), 9: (-S3, 0)}),
    ("x", {0: (2, 0), 2: (1, -S3), 3: (0, -S3), 6: (-2, 0), 9: (0, S3)}),
])
def test_ring_layout_follows_openmc_convention(orientation, expected):
    e1, e2 = hexgrid.basis(orientation, 1.0)
    outer = hexgrid.ring_positions(3)[0]
    for pos, xy in expected.items():
        a, b = outer[pos]
        assert a * e1 + b * e2 == pytest.approx(xy)


@pytest.mark.parametrize("orientation", ["x", "y"])
def test_points_near_hex_faces_stay_in_their_element(orientation):
    """Nearest-centre lookup: just inside each face of an element stays in that element."""
    e1, e2 = hexgrid.basis(orientation, 2.0)
    center = 3 * e1 - 2 * e2
    for d in (e1, -e1, e2, -e2, e2 - e1, e1 - e2):
        inside = center + 0.4999 * d
        a, b = hexgrid.nearest(np.array([inside[0]]), np.array([inside[1]]), e1, e2)
        assert (a[0], b[0]) == (3, -2)


def test_hex_probe_reports_ring_and_position():
    model = hex_core("y")
    path = Geometry(model).probe((0.0, 2 * 1.4, 0.0))  # top element of ring 1
    _, ring, pos = path[0].lattice
    assert (ring, pos) == (1, 0)
    assert model.universes[path[1].universe].name == "guide tube"


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_mcnp_cards_fit_80_columns(name):
    text = EXPORTERS["mcnp"].export(TEMPLATES[name][1]()).files["input.mcnp"]
    assert max(len(line) for line in text.splitlines()) <= 80


@pytest.mark.parametrize("orientation", ["x", "y"])
def test_mcnp_hex_fill_follows_mcnp_element_convention(orientation):
    """Element [i,j] sits at i*d1 + j*d2 where d1 / d2 cross the 1st / 3rd lattice surface
    (MCNP manual 5.5.5.2); its fill must be the universe our geometry has there."""
    model = hex_core(orientation)
    result = EXPORTERS["mcnp"].export(model)
    deck = result.files["input.mcnp"]
    cards = re.sub(r"\n {5}", " ", deck)  # join continuation lines
    lat_card = next(line for line in cards.splitlines() if "lat=2" in line)
    tokens = lat_card.split()
    s1, s3 = int(tokens[2][1:]), int(tokens[4][1:])
    planes = {int(m[1]): (float(m[2]), float(m[3]), float(m[4]))
              for m in re.finditer(r"^(\d+) p (\S+) (\S+) 0 (\S+)", cards, re.MULTILINE)}
    d1, d3 = (2 * planes[s][2] * np.array(planes[s][:2]) for s in (s1, s3))
    i0, i1 = map(int, tokens[tokens.index("fill=-3:3")][5:].split(":"))
    fill = list(map(int, tokens[tokens.index("0:0") + 1:]))
    translation = re.search(r"fill=\d+ \((\S+) (\S+) (\S+)\)", cards)  # absent = no shift
    origin = np.array([float(translation[1]), float(translation[2])]) if translation \
        else np.zeros(2)

    uid_of = {v: k for k, v in result.ids.items() if k in model.universes}
    geo = Geometry(model)
    k = 0
    for j in range(i0, i1 + 1):
        for i in range(i0, i1 + 1):
            x, y = origin + i * d1 + j * d3
            if math.hypot(x, y) < 4.0:  # inside the vessel
                ours = geo.probe((x, y, 0.0))[1].universe
                assert uid_of[fill[k]] == ours, (i, j)
            k += 1
