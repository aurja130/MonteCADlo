import pytest

from montecadlo.core import io
from montecadlo.core.library import library, to_material, uo2, uranium_weight_fractions
from montecadlo.core.model import Model
from montecadlo.core.nuclides import atomic_mass, natural_isotopes, parse_name


def test_library_size_and_required_entries():
    lib = library()
    assert len(lib) >= 45
    for key in ("water", "heavy_water", "air", "ss304", "ss316", "zircaloy4", "graphite", "b4c", "uo2"):
        assert key in lib
    assert lib["water"].thermal == ("H_in_H2O",)
    assert lib["graphite"].thermal == ("C_in_graphite",)
    assert lib["ss304"].thermal == ()


@pytest.mark.parametrize("entry", list(library().values()), ids=lambda e: e.key)
def test_entry_data_valid(entry):
    assert entry.density > 0
    assert abs(sum(entry.weight_fractions.values()) - 1.0) < 1e-3
    for name, w in entry.weight_fractions.items():
        assert w > 0
        parsed = parse_name(name)
        if parsed.is_element:
            assert natural_isotopes(name)
        else:
            assert atomic_mass(name) > 0


def test_uranium_weight_fractions():
    w = uranium_weight_fractions(4.95)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["U235"] == pytest.approx(0.0495)
    assert w["U234"] == pytest.approx(0.007731 * 4.95**1.0837 / 100)
    assert w["U236"] == pytest.approx(0.0046 * 4.95 / 100)


@pytest.mark.parametrize("e", [0, -1, 100.5, 99.9])
def test_bad_enrichment(e):
    with pytest.raises(ValueError):
        uranium_weight_fractions(e)


def test_uo2_natural_uranium_fraction():
    m = uo2(0.711)
    fr = {c.name: c.fraction for c in m.components}
    assert sum(fr.values()) == pytest.approx(1.0)
    u = sum(v for k, v in fr.items() if k.startswith("U"))
    assert u == pytest.approx(238.029 / 270.03, abs=2e-4)
    assert m.fraction_type == "wo" and m.density == 10.4


def test_to_material_roundtrip():
    model = Model()
    mat = to_material(library()["water"], name="coolant")
    model.add(mat)
    back = io.from_dict(io.to_dict(model)).materials[mat.uid]
    assert back.name == "coolant"
    assert back.fraction_type == "wo"
    assert back.density == pytest.approx(0.997)
    assert {c.name: c.fraction for c in back.components} == library()["water"].weight_fractions
    assert back.thermal == ["H_in_H2O"]
