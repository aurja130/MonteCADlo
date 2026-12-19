import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from montecadlo.export import EXPORTERS
from montecadlo.export import profiles as profiles_mod
from montecadlo.export.profiles import (
    DEFAULT_PROFILE,
    all_profiles,
    openmc_library,
    serpent_library,
    thermal_tables,
)
from montecadlo.templates import TEMPLATES


@pytest.fixture(autouse=True)
def _fresh_profiles():
    all_profiles.cache_clear()
    yield
    all_profiles.cache_clear()


def test_user_profile_file_adds_a_profile(tmp_path, monkeypatch):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"lab": {"description": "site library",
                                        "serpent": {"suffix": ".06c"},
                                        "mcnp": {"suffix": ".00c"}}}))
    monkeypatch.setenv("MONTECADLO_PROFILES", str(path))
    lab = all_profiles()["lab"]
    model = TEMPLATES["godiva"][1]()
    assert "92235.06c" in EXPORTERS["serpent"].export(model, lab).files["input"]
    assert "92235.00c" in EXPORTERS["mcnp"].export(model, lab).files["input.mcnp"]
    assert "endfb71" in all_profiles()  # built-ins stay available


def test_broken_user_profile_file_is_reported(tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    monkeypatch.setenv("MONTECADLO_PROFILES", str(path))
    with pytest.raises(ValueError, match="bad.json"):
        all_profiles()


def test_serpent_warns_about_tables_missing_from_the_acelib(tmp_path, monkeypatch):
    acelib = tmp_path / "lib.xsdata"
    acelib.write_text("92235.03c 92235.03c 1 92235 0 235.0 300 0 x\n"
                      "92238.03c 92238.03c 1 92238 0 238.0 300 0 x\n")
    monkeypatch.setenv("SERPENT_ACELIB", str(acelib))
    issues = EXPORTERS["serpent"].export(TEMPLATES["godiva"][1]()).issues
    assert [i.message for i in issues] == ["material 'HEU': 92234.03c not in lib.xsdata"]


def test_openmc_warns_about_nuclides_missing_from_cross_sections(tmp_path, monkeypatch):
    xml = tmp_path / "cross_sections.xml"
    xml.write_text('<cross_sections><library materials="U235" path="a.h5" type="neutron"/>'
                   '<library materials="U238 U234" path="b.h5" type="neutron"/>'
                   '<library materials="O16" path="c.h5" type="neutron"/></cross_sections>')
    monkeypatch.setenv("OPENMC_CROSS_SECTIONS", str(xml))
    issues = EXPORTERS["openmc"].export(TEMPLATES["pincell"][1]()).issues
    missing = sorted(i.message for i in issues if "not in" in i.message)
    # O has O16, so the element is fine; Zr, H and the water S(a,b) table are missing
    assert missing == ["material 'Water': H is not in cross_sections.xml",
                       "material 'Water': c_H_in_H2O is not in cross_sections.xml",
                       "material 'Zircaloy': Zr is not in cross_sections.xml"]


def test_thermal_tables_bracket_and_clamp():
    tables = {"water.01t": 300.0, "water.02t": 500.0, "water.03t": 600.0}
    assert thermal_tables(tables, 500.0) == (["water.02t"], True)
    assert thermal_tables(tables, 566.0) == (["water.02t", "water.03t"], True)
    assert thermal_tables(tables, 950.0) == (["water.03t"], False)


def test_serpent_thermal_tables_follow_material_temperature():
    model = TEMPLATES["pincell"][1]()
    for mat in model.materials.values():
        if mat.thermal:
            mat.temperature = 566.0
    result = EXPORTERS["serpent"].export(model)
    assert result.ok, result.issues
    assert "therm lwj3_566p0K 566.0 lwj3.09t lwj3.11t" in result.files["input"]


@pytest.mark.integration
def test_default_profile_tables_exist_in_installed_data():
    """Every S(a,b) name the default profile maps to exists in the installed libraries."""
    if not os.environ.get("SERPENT_ACELIB") or not os.environ.get("OPENMC_CROSS_SECTIONS"):
        pytest.skip("needs SERPENT_ACELIB and OPENMC_CROSS_SECTIONS")
    _, serpent = serpent_library(DEFAULT_PROFILE)
    _, openmc = openmc_library()
    assert {lib for lib, _ in DEFAULT_PROFILE.serpent_thermal.values()} <= serpent
    assert set(DEFAULT_PROFILE.openmc_thermal.values()) <= openmc


def test_config_dir_is_per_platform(monkeypatch):
    monkeypatch.setattr(profiles_mod.platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/cfg")
    assert str(profiles_mod.config_dir()) == "/cfg/montecadlo"


# Libraries in a Serpent data tree laid out like ~/Nuclear_Software/serpent-data:
# profile -> (Serpent directory file, MCNP xsdir), relative to MONTECADLO_DATA_ROOT
LIBRARIES = {
    "endfb71": ("endf71/s2v0_endfb71+Xe135m.xsdata", "endf71x/endfb71x.xsdir"),
    "endfb71x": ("endf71x/endfb71x.xsdata", "endf71x/endfb71x.xsdir"),
    "endfb81": ("endf81/endfb81.xsdata", "endf81/endfb81.xsdir"),
    "jeff40": ("jeff40/jeff4.xsdata", "jeff40/jeff4.xsdir"),
}


def _data_root() -> Path:
    root = os.environ.get("MONTECADLO_DATA_ROOT")
    if not root or not Path(root).is_dir():
        pytest.skip("set MONTECADLO_DATA_ROOT to a directory holding the libraries")
    return Path(root)


def _materials_model(profile):
    """Water, heavy water, graphite (with S(a,b) where the profile has it), UO2, Zircaloy,
    and two isomers whose ZAIDs differ between the 'mcnp6' and 'mod100' conventions."""
    from montecadlo.core.library import library, to_material, uo2
    from montecadlo.core.model import Cell, Component, Material, Model, Surface
    from montecadlo.core.region import parse_region

    m = Model(name="materials")
    mats = [to_material(library()[k]) for k in ("water", "heavy_water", "graphite", "zircaloy4")]
    mats += [uo2(4.95), Material(name="isomers", density=1.0,
                                 components=[Component(name="Am242_m1", fraction=0.5),
                                             Component(name="Ag110_m1", fraction=0.5)])]
    for mat in mats:
        mat.thermal = [t for t in mat.thermal if t in profile.serpent_thermal]
        m.add(mat)
    for i in range(len(mats)):
        m.add(Surface(name=f"s{i}", kind="sphere", coeffs={"r": float(i + 1)},
                      boundary="vacuum" if i == len(mats) - 1 else "transmission"))
    for i, mat in enumerate(mats):
        region = f"-s{i}" if i == 0 else f"+s{i - 1} -s{i}"
        m.add(Cell(name=mat.name, region=parse_region(region, m.surface_uid),
                   fill_kind="material", fill=mat.uid))
    return m


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_profile_tables_exist_in_their_libraries(name):
    """Every ZAID / S(a,b) name each profile writes exists in the matching library files."""
    import dataclasses

    root = _data_root()
    acelib, xsdir = LIBRARIES[name]
    profile = dataclasses.replace(all_profiles()[name], serpent_acelib=str(root / acelib),
                                  mcnp_xsdir=str(root / xsdir))
    model = _materials_model(profile)
    for code in ("serpent", "mcnp"):
        result = EXPORTERS[code].export(model, profile)
        assert result.ok, result.issues
        assert not [i.message for i in result.issues if "not in" in i.message], code


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_serpent_runs_pin_cell_with_each_profile(name, tmp_path):
    root = _data_root()
    if not shutil.which("sss2"):
        pytest.skip("sss2 not on PATH")
    model = TEMPLATES["pincell"][1]()
    model.settings.particles, model.settings.batches, model.settings.inactive = 2000, 25, 5
    profile = all_profiles()[name]
    if not profile.serpent_thermal:  # e.g. JEFF-4.0 ACE: free-gas water
        for mat in model.materials.values():
            mat.thermal = []
    acelib = root / LIBRARIES[name][0]
    env = dict(os.environ, SERPENT_ACELIB=str(acelib), SERPENT_DATA=str(acelib.parent))
    (tmp_path / "input").write_text(EXPORTERS["serpent"].export(model, profile).files["input"])
    proc = subprocess.run(["sss2", "-omp", "8", "input"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout[-2000:]
    res = (tmp_path / "input_res.m").read_text()
    k = float(re.search(r"ANA_KEFF\s+\(idx, \[1:\s+\d+\]\)\s+=\s+\[\s*([\d.E+-]+)", res).group(1))
    assert 1.2 < k < 1.5
