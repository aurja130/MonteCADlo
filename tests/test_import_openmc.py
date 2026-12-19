"""OpenMC XML conversion, including the BEAVRS end-to-end Serpent run."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from geometry_models import rotated_lattice

from montecadlo.cli import main
from montecadlo.core import io
from montecadlo.core.geometry import Geometry
from montecadlo.export import EXPORTERS
from montecadlo.importers import import_openmc
from montecadlo.templates import hex_core

BEAVRS = Path("/home/aurja/Programming/OpenMC_inputs/BEAVRS_minimal/")


def test_split_xml_import_and_json_roundtrip(tmp_path):
    (tmp_path / "materials.xml").write_text('''<materials>
    <material id="1" name="water" temperature="566"><density value="1" units="g/cm3"/>
      <nuclide name="H1" ao="2"/><nuclide name="O16" ao="1"/>
      <sab name="c_H_in_H2O"/>
    </material></materials>''')
    (tmp_path / "geometry.xml").write_text('''<geometry>
    <surface id="1" name="outer" type="sphere" coeffs="0 0 0 10" boundary="vacuum"/>
    <cell id="2" universe="0" name="water" region="-1" material="1"/>
    </geometry>''')
    (tmp_path / "settings.xml").write_text('''<settings><particles>1500</particles>
      <batches>40</batches><inactive>10</inactive><source><space type="point">
      <parameters>1 2 3</parameters></space></source></settings>''')
    out = tmp_path / "model.mcad.json"
    assert main(["import", str(tmp_path), "--from", "openmc", "-o", str(out)]) == 0
    model = io.load(out)
    assert model.settings.source_point == (1, 2, 3)
    assert model.settings.particles == 1500
    assert model.materials[next(iter(model.materials))].thermal == ["H_in_H2O"]
    geo = Geometry(model)
    cls = geo.classify(np.array([[0, 0, 0], [20, 0, 0]]))
    assert cls.material[0] >= 0 and cls.material[1] == -1


def test_empty_filled_universe_is_preserved(tmp_path):
    (tmp_path / "materials.xml").write_text("<materials/>")
    (tmp_path / "geometry.xml").write_text(
        '<geometry><surface id="1" type="sphere" coeffs="0 0 0 2"/>'
        '<cell id="1" universe="0" region="-1" fill="2"/></geometry>')
    model, warnings = import_openmc(tmp_path)
    assert not warnings
    assert len(model.universes) == 2
    assert len(model.cells) == 1
    assert model.cells[next(iter(model.cells))].fill_kind == "universe"




def _reference_ids(points: np.ndarray, model_xml: Path, python: str) -> np.ndarray:
    script = '''import json, sys, openmc
m = openmc.Model.from_model_xml(sys.argv[1])
for p in json.load(sys.stdin):
    path = m.geometry.find(p)
    cells = [x for x in path if isinstance(x, openmc.Cell)]
    material = cells[-1].fill if cells else None
    print(material.id if isinstance(material, openmc.Material) else -1)
'''
    proc = subprocess.run([python, "-c", script, str(model_xml)], input=json.dumps(points.tolist()),
                          capture_output=True, text=True, check=True)
    return np.array([int(line) for line in proc.stdout.splitlines() if re.fullmatch(r"-?\d+", line)])


@pytest.mark.integration
@pytest.mark.parametrize("name", ["hex-x", "hex-y", "rotated-rect"])
def test_openmc_export_xml_import_preserves_lattice_geometry(tmp_path, name):
    python = os.environ.get("MONTECADLO_OPENMC_PYTHON")
    if not python:
        pytest.skip("MONTECADLO_OPENMC_PYTHON required")
    original = (rotated_lattice() if name == "rotated-rect" else
                hex_core(orientation=name[-1]))
    script = EXPORTERS["openmc"].export(original)
    assert script.ok, script.issues
    (tmp_path / "model.py").write_text(script.files["model.py"])
    subprocess.run([python, "model.py"], cwd=tmp_path, check=True,
                   capture_output=True, text=True)
    imported, warnings = import_openmc(tmp_path / "model.xml")
    assert not warnings
    rng = np.random.default_rng(42)
    points = rng.uniform((-3, -3, -3), (3, 3, 3), size=(1200, 3))

    def names(model):
        geometry = Geometry(model)
        cls = geometry.classify(points)
        return [model.materials[geometry.material_uids[i]].name if i >= 0 else None
                for i in cls.material]
    assert names(imported) == names(original)


@pytest.mark.integration
def test_beavrs_import_geometry_matches_openmc(tmp_path):
    path = BEAVRS / "aurora_point_kinetics_params" / "model.xml"
    python = os.environ.get("MONTECADLO_OPENMC_PYTHON")
    if not path.exists() or not python:
        pytest.skip("BEAVRS model.xml and MONTECADLO_OPENMC_PYTHON required")
    project = tmp_path / "beavrs.mcad.json"
    assert main(["import", str(path), "--from", "openmc", "-o", str(project)]) == 0
    model = io.load(project)
    assert (len(model.surfaces), len(model.cells), len(model.materials),
            len(model.lattices)) == (143, 386, 18, 42)
    rng = np.random.default_rng(832)
    points = rng.uniform((-220, -220, -190), (220, 220, 190), size=(2000, 3))
    geo = Geometry(model)
    cls = geo.classify(points)
    ids = np.array([model.materials[geo.material_uids[i]].id if i >= 0 else -1
                    for i in cls.material])
    assert np.array_equal(ids, _reference_ids(points, path, python))


@pytest.mark.integration
def test_beavrs_xml_to_json_to_serpent_runs(tmp_path):
    path = BEAVRS / "aurora_point_kinetics_params" / "model.xml"
    if not path.exists() or not shutil.which("sss2"):
        pytest.skip("BEAVRS XML and Serpent 2 required")
    project = tmp_path / "beavrs.mcad.json"
    assert main(["import", str(path), "--from", "openmc", "-o", str(project)]) == 0
    model = io.load(project)
    model.settings.particles, model.settings.batches, model.settings.inactive = 3000, 25, 5
    io.save(model, project)
    assert main(["export", str(project), "--to", "serpent", "-o", str(tmp_path)]) == 0
    root = Path(os.environ.get("MONTECADLO_DATA_ROOT", "/home/aurja/Nuclear_Software/serpent-data"))
    acelib = root / "endf71" / "s2v0_endfb71+Xe135m.xsdata"
    if not acelib.exists():
        pytest.skip(f"Serpent ACE library not installed: {acelib}")
    env = dict(os.environ, SERPENT_DATA=str(acelib.parent), SERPENT_ACELIB=str(acelib))
    run = subprocess.run(["sss2", "-omp", "8", "input"], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=False, timeout=180)
    assert run.returncode == 0, run.stdout[-3000:]
    result = (tmp_path / "input_res.m").read_text()
    match = re.search(r"ANA_KEFF\s+\(idx, \[1:\s+\d+\]\)\s+=\s+\[\s*([\d.E+-]+)", result)
    assert match, "Serpent output must include k-eff"
    assert 0.9 < float(match.group(1)) < 1.1
