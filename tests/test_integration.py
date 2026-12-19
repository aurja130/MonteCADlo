"""Cross-checks against real transport codes (skipped when the codes are unavailable).

MCNP itself is not run; its decks are read back with the independent openmc_mcnp_adapter
(github.com/openmc-dev/openmc_mcnp_adapter) and run in OpenMC. The adapter does not
support hexagonal (LAT=2) lattices, so those MCNP decks are not cross-checked here.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from geometry_models import MODELS

from montecadlo.core.geometry import Geometry, slice_points
from montecadlo.core.model import Model
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES, hex_core

pytestmark = pytest.mark.integration
THREADS = str(min(8, os.cpu_count() or 1))


def _model(name: str, particles: int = 4000, batches: int = 30, inactive: int = 10) -> Model:
    if name in MODELS:
        m = MODELS[name][0]()
    elif name.startswith("hexcore-"):
        m = hex_core(name[-1])
    else:
        m = TEMPLATES[name][1]()
    m.settings.particles, m.settings.batches, m.settings.inactive = particles, batches, inactive
    return m


def _write(model: Model, code: str, directory: Path):
    result = EXPORTERS[code].export(model)
    assert result.ok, result.issues
    for name, text in result.files.items():
        (directory / name).write_text(text)
    return result


def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"{cmd} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc.stdout


def _openmc_run(tmp: Path) -> float:
    out = _run(["openmc", "-s", THREADS], tmp)
    return float(re.search(r"Combined k-effective\s*=\s*([\d.]+)", out).group(1))


# Python snippets that leave an openmc.Model in ``model`` (run inside the openmc interpreter)
_FROM_SCRIPT = """
import importlib.util
spec = importlib.util.spec_from_file_location("exported", "model.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
model = mod.build_model()
"""
_FROM_MCNP = """
import openmc
from openmc_mcnp_adapter import mcnp_to_model
model = mcnp_to_model("input.mcnp")
s = json.load(open("settings.json"))
model.settings.particles, model.settings.batches, model.settings.inactive = s["run"]
model.settings.source = openmc.IndependentSource(space=openmc.stats.Point(s["point"]))
"""
_EXPORT = "import json\n{build}\nmodel.export_to_model_xml()\n"
_FIND = """
import openmc.lib
pts = json.load(open("points.json"))
openmc.lib.init(args=["-s", "1"], output=False)
out = []
for p in pts:
    m = openmc.lib.find_material(p)
    out.append(-1 if m is None else m.id)
openmc.lib.finalize()
json.dump(out, open("materials.json", "w"))
"""


def _openmc_keff(model: Model, py: str, tmp: Path) -> float:
    _write(model, "openmc", tmp)
    _run([py, "model.py"], tmp)
    return _openmc_run(tmp)


def _mcnp_keff(model: Model, py: str, env: dict[str, str], tmp: Path) -> float:
    """Export MCNP, convert with the adapter, run OpenMC with the model's run settings."""
    _write(model, "mcnp", tmp)
    st = model.settings
    r = model.resolver()
    point = [r(v) for v in st.source_point] if st.source_box is None else \
        [(r(a) + r(b)) / 2 for a, b in zip(st.source_box[:3], st.source_box[3:])]
    (tmp / "settings.json").write_text(json.dumps(
        {"run": [st.particles, st.batches, st.inactive], "point": point}))
    (tmp / "convert.py").write_text(_EXPORT.format(build=_FROM_MCNP))
    _run([py, "convert.py"], tmp, env)
    return _openmc_run(tmp)


def _serpent_keff(model: Model, exe: str, tmp: Path) -> float:
    _write(model, "serpent", tmp)
    _run([exe, "-omp", THREADS, "input"], tmp)
    res = (tmp / "input_res.m").read_text()
    return float(re.search(r"ANA_KEFF\s+\(idx, \[1:\s+\d+\]\)\s+=\s+\[\s*([\d.E+-]+)", res).group(1))


# -- criticality -------------------------------------------------------------------------

def test_openmc_godiva_is_critical(openmc_python, tmp_path):
    assert _openmc_keff(_model("godiva"), openmc_python, tmp_path) == pytest.approx(1.0, abs=0.01)


def test_serpent_godiva_is_critical(sss2, tmp_path):
    assert _serpent_keff(_model("godiva"), sss2, tmp_path) == pytest.approx(1.0, abs=0.01)


def test_mcnp_godiva_is_critical(openmc_python, mcnp_adapter_env, tmp_path):
    k = _mcnp_keff(_model("godiva"), openmc_python, mcnp_adapter_env, tmp_path)
    assert k == pytest.approx(1.0, abs=0.01)


def test_pincell_kinf_agrees_between_codes(openmc_python, sss2, tmp_path):
    (tmp_path / "omc").mkdir()
    (tmp_path / "sss").mkdir()
    k_omc = _openmc_keff(_model("pincell"), openmc_python, tmp_path / "omc")
    k_sss = _serpent_keff(_model("pincell"), sss2, tmp_path / "sss")
    assert k_omc > 1.2  # reflected fresh-fuel pin: k-inf well above 1
    assert k_omc == pytest.approx(k_sss, abs=0.012)  # different libraries + statistics


def test_mcnp_pincell_matches_openmc_export(openmc_python, mcnp_adapter_env, tmp_path):
    """Same code and data, so only statistics separate the two routes (S(a,b), BCs, materials)."""
    (tmp_path / "omc").mkdir()
    (tmp_path / "mcnp").mkdir()
    k_omc = _openmc_keff(_model("pincell"), openmc_python, tmp_path / "omc")
    k_mcnp = _mcnp_keff(_model("pincell"), openmc_python, mcnp_adapter_env, tmp_path / "mcnp")
    assert k_mcnp == pytest.approx(k_omc, abs=0.01)


# -- point-by-point geometry agreement ------------------------------------------------------

def _stable_points(model: Model, extent: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid points inside some material with the same material everywhere within 3 pixels.

    Keeps the comparison clear of boundary lines in plots and of features thinner than a
    pixel (probes every pixel step out to the margin, so thin walls are not skipped).
    """
    pts = slice_points("xy", (0.0, 0.0), 0.0, 2 * extent, 2 * extent, n, n)
    geo = Geometry(model)
    mat = geo.classify(pts).material
    step = 2 * extent / n
    stable = mat >= 0
    for k in (1, 2, 3):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            stable &= geo.classify(pts + [k * step * dx, k * step * dy, 0.0]).material == mat
    return pts[stable], mat[stable]


def _check_find_material(model: Model, ids: dict[str, int], extent: float, build: str,
                         py: str, tmp: Path, env: dict[str, str] | None = None) -> None:
    pts, mats = _stable_points(model, extent, 60)
    geo = Geometry(model)
    expected = [ids[geo.material_uids[i]] for i in mats]
    (tmp / "points.json").write_text(json.dumps(pts.tolist()))
    (tmp / "find.py").write_text(_EXPORT.format(build=build) + _FIND)
    _run([py, "find.py"], tmp, env)
    got = json.loads((tmp / "materials.json").read_text())
    assert got == expected, f"{sum(g != e for g, e in zip(got, expected))} of {len(got)} differ"


EXTENTS = {"pincell": 0.629, "assembly3x3": 1.889, "hexcore-y": 4.1, "hexcore-x": 4.1,
           **{name: extent for name, (_, extent) in MODELS.items()}}
GEOMETRY_CASES = [*MODELS]


@pytest.mark.parametrize("name", ["pincell", "assembly3x3", "hexcore-y", "hexcore-x",
                                  *GEOMETRY_CASES])
def test_openmc_material_map_matches_classifier(openmc_python, tmp_path, name):
    model = _model(name)
    result = _write(model, "openmc", tmp_path)
    _check_find_material(model, result.ids, EXTENTS[name], _FROM_SCRIPT, openmc_python, tmp_path)


@pytest.mark.parametrize("name", ["pincell", "assembly3x3", *GEOMETRY_CASES])
def test_mcnp_material_map_matches_classifier(openmc_python, mcnp_adapter_env, tmp_path, name):
    model = _model(name)
    result = _write(model, "mcnp", tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"run": [100, 10, 5],
                                                        "point": [0, 0, 0]}))
    _check_find_material(model, result.ids, EXTENTS[name], _FROM_MCNP, openmc_python, tmp_path,
                         mcnp_adapter_env)


@pytest.mark.parametrize("name", ["assembly3x3", "hexcore-y", "hexcore-x", *GEOMETRY_CASES])
def test_serpent_plot_matches_classifier(sss2, tmp_path, qapp, name):
    from PySide6.QtGui import QImage

    model = _model(name)
    _write(model, "serpent", tmp_path)
    n, e = 300, EXTENTS[name]
    with (tmp_path / "input").open("a") as f:
        f.write(f"plot 3 {n} {n} 0.0 {-e} {e} {-e} {e}\n")
    _run([sss2, "-plot", "input"], tmp_path)
    img = QImage(str(tmp_path / "input_geom1.png"))
    assert img.width() == n

    geo = Geometry(model)
    pts, mats = _stable_points(model, e, n)
    colors = np.array([model.materials[u].display_color for u in geo.material_uids], float)
    px = ((pts[:, 0] + e) / (2 * e) * n).astype(int)
    py = ((e - pts[:, 1]) / (2 * e) * n).astype(int)  # image row 0 = top
    rgb = np.array([[(c := img.pixelColor(int(i), int(j))).red(), c.green(), c.blue()]
                    for i, j in zip(px, py)], float)
    nearest = np.argmin(((rgb[:, None, :] - colors[None, :, :]) ** 2).sum(-1), axis=1)
    assert np.array_equal(nearest, mats), f"{(nearest != mats).sum()} pixels differ"
