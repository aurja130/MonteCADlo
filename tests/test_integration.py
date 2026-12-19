"""Cross-checks against real transport codes (skipped when the codes are unavailable)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from montecadlo.core.geometry import Geometry, slice_points
from montecadlo.core.model import Model
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES

pytestmark = pytest.mark.integration
THREADS = str(min(8, os.cpu_count() or 1))


def _model(name: str, particles: int = 4000, batches: int = 30, inactive: int = 10) -> Model:
    m = TEMPLATES[name][1]()
    m.settings.particles, m.settings.batches, m.settings.inactive = particles, batches, inactive
    return m


def _write(model: Model, code: str, directory: Path):
    result = EXPORTERS[code].export(model)
    assert result.ok, result.issues
    for name, text in result.files.items():
        (directory / name).write_text(text)
    return result


def _run(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    assert proc.returncode == 0, f"{cmd} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc.stdout


def _openmc_keff(model: Model, py: str, tmp: Path) -> float:
    _write(model, "openmc", tmp)
    _run([py, "model.py"], tmp)
    out = _run(["openmc", "-s", THREADS], tmp)
    return float(re.search(r"Combined k-effective\s*=\s*([\d.]+)", out).group(1))


def _serpent_keff(model: Model, exe: str, tmp: Path) -> float:
    _write(model, "serpent", tmp)
    _run([exe, "-omp", THREADS, "input"], tmp)
    res = (tmp / "input_res.m").read_text()
    return float(re.search(r"ANA_KEFF\s+\(idx, \[1:\s+\d+\]\)\s+=\s+\[\s*([\d.E+-]+)", res).group(1))


def test_openmc_godiva_is_critical(openmc_python, tmp_path):
    assert _openmc_keff(_model("godiva"), openmc_python, tmp_path) == pytest.approx(1.0, abs=0.01)


def test_serpent_godiva_is_critical(sss2, tmp_path):
    assert _serpent_keff(_model("godiva"), sss2, tmp_path) == pytest.approx(1.0, abs=0.01)


def test_pincell_kinf_agrees_between_codes(openmc_python, sss2, tmp_path):
    (tmp_path / "omc").mkdir()
    (tmp_path / "sss").mkdir()
    k_omc = _openmc_keff(_model("pincell"), openmc_python, tmp_path / "omc")
    k_sss = _serpent_keff(_model("pincell"), sss2, tmp_path / "sss")
    assert k_omc > 1.2  # reflected fresh-fuel pin: k-inf well above 1
    assert k_omc == pytest.approx(k_sss, abs=0.012)  # different libraries + statistics


def _stable_points(model: Model, extent: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid points whose material does not change within a small neighbourhood."""
    pts = slice_points("xy", (0.0, 0.0), 0.0, 2 * extent, 2 * extent, n, n)
    geo = Geometry(model)
    mat = geo.classify(pts).material
    d = 2.5 * (2 * extent / n)
    stable = np.ones(len(pts), bool)
    for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
        stable &= geo.classify(pts + [dx, dy, 0.0]).material == mat
    return pts[stable], mat[stable]


_FIND_MATERIALS = """
import importlib.util, json, sys
import openmc.lib
spec = importlib.util.spec_from_file_location("model", "model.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.build_model().export_to_model_xml()
pts = json.load(open("points.json"))
openmc.lib.init(args=["-s", "1"], output=False)
out = []
for p in pts:
    m = openmc.lib.find_material(p)
    out.append(-1 if m is None else m.id)
openmc.lib.finalize()
json.dump(out, open("materials.json", "w"))
"""


@pytest.mark.parametrize("name, extent", [("pincell", 0.63), ("assembly3x3", 1.89)])
def test_openmc_material_map_matches_classifier(openmc_python, tmp_path, name, extent):
    model = _model(name)
    result = _write(model, "openmc", tmp_path)
    pts, mats = _stable_points(model, extent * 0.999, 60)
    geo = Geometry(model)
    expected = [-1 if i < 0 else result.ids[geo.material_uids[i]] for i in mats]
    (tmp_path / "points.json").write_text(json.dumps(pts.tolist()))
    (tmp_path / "find.py").write_text(_FIND_MATERIALS)
    subprocess.run([openmc_python, "find.py"], cwd=tmp_path, check=True, capture_output=True)
    got = json.loads((tmp_path / "materials.json").read_text())
    assert got == expected


def test_serpent_plot_matches_classifier(sss2, tmp_path, qapp):
    from PySide6.QtGui import QImage

    model = _model("assembly3x3")
    _write(model, "serpent", tmp_path)
    n, e = 300, 1.889
    with (tmp_path / "input").open("a") as f:
        f.write(f"plot 3 {n} {n} 0.0 {-e} {e} {-e} {e}\n")
    subprocess.run([sss2, "-plot", "input"], cwd=tmp_path, check=True, capture_output=True)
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
