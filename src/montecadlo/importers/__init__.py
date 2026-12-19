"""Import transport-code models into MonteCADlo projects."""

from collections.abc import Callable
from pathlib import Path

from ..core.model import Model
from .gdml import GDMLImportError, import_gdml
from .mcnp import MCNPImportError, import_mcnp
from .openmc import OpenMCImportError, import_openmc
from .phits import PHITSImportError, import_phits
from .serpent import SerpentImportError, import_serpent

IMPORTERS: dict[str, Callable[[str | Path], tuple[Model, list[str]]]] = {
    "openmc": import_openmc,
    "serpent": import_serpent,
    "mcnp": import_mcnp,
    "phits": import_phits,
    "gdml": import_gdml,
}

__all__ = [
    "IMPORTERS",
    "GDMLImportError",
    "MCNPImportError",
    "OpenMCImportError",
    "PHITSImportError",
    "SerpentImportError",
    "import_gdml",
    "import_mcnp",
    "import_openmc",
    "import_phits",
    "import_serpent",
]
