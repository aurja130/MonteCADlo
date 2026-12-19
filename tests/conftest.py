import os
import shutil
import subprocess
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


@pytest.fixture
def mcnp_adapter_env(openmc_python) -> dict[str, str]:
    """Environment in which ``openmc_python`` can import openmc_mcnp_adapter.

    Install the adapter into that interpreter, or point MONTECADLO_MCNP_ADAPTER at its
    ``src`` directory (a checkout of github.com/openmc-dev/openmc_mcnp_adapter).
    """
    env = dict(os.environ)
    extra = os.environ.get("MONTECADLO_MCNP_ADAPTER")
    if extra:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [extra, env.get("PYTHONPATH")]))
    probe = subprocess.run([openmc_python, "-c", "import openmc_mcnp_adapter"], env=env,
                           capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("openmc_mcnp_adapter not importable (set MONTECADLO_MCNP_ADAPTER)")
    return env
