"""Each supported transport format reaches the JSON project through the CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from montecadlo.cli import main
from montecadlo.core.geometry import Geometry
from montecadlo.core.io import load
from montecadlo.export import EXPORTERS
from montecadlo.templates import TEMPLATES


@pytest.mark.parametrize("format_, filename", [
    ("serpent", "input"),
    ("mcnp", "input.mcnp"),
    ("phits", "input.phits"),
    ("gdml", "model.gdml"),
])
def test_cli_imports_transport_decks_to_json(format_: str, filename: str, tmp_path: Path):
    original = TEMPLATES["godiva"][1]()
    result = EXPORTERS[format_].export(original)
    assert result.ok, result.issues
    data = result.files[filename]
    assert isinstance(data, str)
    input_path = tmp_path / filename
    input_path.write_text(data, encoding="utf-8")
    project = tmp_path / "roundtrip.mcad.json"
    assert main(["import", str(input_path), "--from", format_, "-o", str(project)]) == 0
    model = load(project)
    points = np.array([[0, 0, 0], [1, 0, 0], [20, 0, 0]], dtype=float)
    actual = Geometry(model).classify(points).material >= 0
    expected = Geometry(original).classify(points).material >= 0
    assert actual.tolist() == expected.tolist()
