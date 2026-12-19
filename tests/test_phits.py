"""PHITS decks: geometry identical to the (adapter-verified) MCNP decks, PHITS syntax rules."""

import re

import pytest
from geometry_models import rotated_lattice, shapes, transformed_universe

from montecadlo.core.model import Cell, Component, Material, Model, Surface
from montecadlo.core.region import parse_region
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES

MODELS = {**{k: v[1] for k, v in TEMPLATES.items()}, "shapes": shapes,
          "transformed": transformed_universe, "rotated_lattice": rotated_lattice}


def _sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = re.fullmatch(r"\[ (\w+) \]", line)
        if m:
            current = out.setdefault(m.group(1), [])
        elif current is not None and line.strip():
            current.append(line)
    return out


def _mcnp_blocks(text: str) -> tuple[list[str], list[str]]:
    blocks = text.split("\n\n")
    return blocks[0].splitlines()[1:], blocks[1].splitlines()


def _cards(lines: list[str]) -> list[str]:
    """Join continuation lines, drop comments."""
    cards: list[str] = []
    for line in lines:
        if line.startswith("c "):
            continue
        body = line.split("$")[0].strip()
        if line.startswith("     ") and cards:
            cards[-1] += " " + body
        elif body:
            cards.append(body)
    return [" ".join(c.split()) for c in cards]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_geometry_matches_mcnp(name):
    model = MODELS[name]()
    mcnp = EXPORTERS["mcnp"].export(model)
    phits = EXPORTERS["phits"].export(model)
    assert phits.ok, phits.issues
    text = phits.files["input.phits"]
    assert all(len(line) <= 200 for line in text.splitlines())
    sections = _sections(text)
    assert list(sections) == ["Title", "Parameters", "Source", "Material", "Surface", "Cell", "End"]
    m_cells, m_surfaces = _mcnp_blocks(mcnp.files["input.mcnp"])
    assert _cards(sections["Surface"]) == _cards(m_surfaces)

    expected = []
    for card in _cards(m_cells):
        card = card.replace(" imp:n=1", "")
        if card.endswith(" imp:n=0"):  # graveyard -> PHITS outer void
            cid, _, region = card.removesuffix(" imp:n=0").split(" ", 2)
            card = f"{cid} -1 {region}"
        # fill=U (a b c) -> fill=U(a b c)
        card = re.sub(r"fill=(\d+) \(", r"fill=\1(", card)
        expected.append(card)
    assert _cards(sections["Cell"]) == expected
    # PHITS allows only '$' comments in [ Material ]
    assert not any(line.startswith("c ") for line in sections["Material"])


def test_materials_isomers_and_source():
    m = Model(name="iso")
    mat = m.add(Material(name="mix", density=1.0, thermal=["H_in_H2O"],
                         components=[Component(name="H1", fraction=2.0),
                                     Component(name="Am242_m1", fraction=1.0)]))
    m.add(Surface(name="s", kind="sphere", coeffs={"r": 5.0}, boundary="vacuum"))
    m.add(Cell(name="ball", region=parse_region("-s", m.surface_uid), fill_kind="material",
               fill=mat.uid))
    m.settings.source_point = (1.0, 2.0, 3.0)
    result = EXPORTERS["phits"].export(m)
    sections = _sections(result.files["input.phits"])
    assert sections["Material"][1:] == ["mat[1] nlib=80c", "     1001 2.0", "     95292 1.0",
                                        "mt1 lwtr.20t"]
    source = dict(line.split(" = ") for line in (s.strip() for s in sections["Source"]))
    assert (source["x0"], source["x1"], source["y0"], source["z1"]) == ("1.0", "1.0", "2.0", "3.0")
    assert source["proj"] == "neutron"
    assert any("criticality" in i.message for i in result.issues)
