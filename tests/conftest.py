import os
import shutil
from pathlib import Path

import pytest


@pytest.fixture
def openmc_python() -> str:
    """Interpreter with ``import openmc`` (MONTECADLO_OPENMC_PYTHON) and the openmc executable."""
    exe = os.environ.get("MONTECADLO_OPENMC_PYTHON")
    if not exe or not Path(exe).exists() or not shutil.which("openmc"):
        pytest.skip("set MONTECADLO_OPENMC_PYTHON and put openmc on PATH")
    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        pytest.skip("OPENMC_CROSS_SECTIONS not set")
    return exe


@pytest.fixture
def sss2() -> str:
    exe = shutil.which("sss2")
    if not exe or not os.environ.get("SERPENT_ACELIB"):
        pytest.skip("sss2 not on PATH or SERPENT_ACELIB not set")
    return exe
