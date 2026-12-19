"""Nuclear data profiles (library naming per code) and data-availability lookups.

Built-in profiles live in ``data/profiles.json``. Users add or override profiles with the
same JSON layout in ``<config dir>/profiles.json`` or in files listed in the
``MONTECADLO_PROFILES`` environment variable (``os.pathsep``-separated).
"""

from __future__ import annotations

import json
import os
import platform
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from ..core.nuclides import expand_element


@dataclass(frozen=True)
class DataProfile:
    """Code-specific nuclear data naming, chosen at export time.

    ``*_isomers`` selects the metastable ZAID convention of a library:
    "mcnp6" = 1000·Z + A + 300 + 100·I (LANL Lib81, ENDF71x; Am-242m = 95642),
    "mod100" = 1000·Z + (A mod 100) + 300 + 100·(I - 1) (JEFF-4.0 and the Serpent
    ENDF/B-VII.1 distribution; Am-242m = 95342, Co-58m = 27358).
    """

    name: str
    description: str = ""
    # generic S(a,b) name (e.g. "H_in_H2O") -> OpenMC thermal table name
    openmc_thermal: dict[str, str] = field(default_factory=dict)
    serpent_suffix: str = ".03c"
    # generic S(a,b) name -> (Serpent library, ZA of the bound nuclide in "moder")
    serpent_thermal: dict[str, tuple[str, str]] = field(default_factory=dict)
    # elements written as natural ZA (Z*1000) instead of being expanded into isotopes
    serpent_natural: frozenset[str] = frozenset()
    serpent_isomers: str = "mod100"
    # natural isotopes the library lacks -> isotope that takes their fraction (e.g. O18 -> O16)
    serpent_merge: dict[str, str] = field(default_factory=dict)
    # generic S(a,b) name -> {table: temperature [K]}; used for materials with a temperature
    serpent_thermal_temperatures: dict[str, dict[str, float]] = field(default_factory=dict)
    serpent_acelib: str | None = None  # None: SERPENT_ACELIB from the environment
    mcnp_suffix: str = ".80c"
    mcnp_thermal: dict[str, str] = field(default_factory=dict)
    mcnp_natural: frozenset[str] = frozenset()
    mcnp_isomers: str = "mcnp6"
    mcnp_merge: dict[str, str] = field(default_factory=dict)
    mcnp_thermal_temperatures: dict[str, dict[str, float]] = field(default_factory=dict)
    mcnp_xsdir: str | None = None  # None: $DATAPATH/xsdir


def zaid(z: int, a: int | None, m: int, style: str) -> int:
    """ZA number of a nuclide (a None: natural element) in a library's isomer convention."""
    if a is None:
        return z * 1000
    if not m:
        return z * 1000 + a
    if style == "mcnp6":
        return z * 1000 + a + 300 + 100 * m
    if style == "phits":  # PHITS manual: mass number + 50 for a metastable state
        return z * 1000 + a + 50
    return z * 1000 + a % 100 + 300 + 100 * (m - 1)


def expand(element: str, fraction: float, fraction_type: str,
           merge: dict[str, str]) -> list[tuple[str, float]]:
    """Natural isotopes of ``element``; isotopes in ``merge`` add to their target instead."""
    out: dict[str, float] = {}
    for nuclide, f in expand_element(element, fraction, fraction_type):
        target = merge.get(nuclide, nuclide)
        out[target] = out.get(target, 0.0) + f
    return list(out.items())


def thermal_tables(tables: dict[str, float], temperature: float,
                   tolerance: float = 1.0) -> tuple[list[str], bool]:
    """Tables bracketing ``temperature``: one table when a table is within ``tolerance`` K
    (or the temperature is outside the tabulated range: nearest table), else the two
    neighbours for interpolation. The flag is False when the range had to be clamped."""
    ordered = sorted(tables.items(), key=lambda kv: kv[1])
    nearest = min(ordered, key=lambda kv: abs(kv[1] - temperature))
    if abs(nearest[1] - temperature) <= tolerance:
        return [nearest[0]], True
    if temperature < ordered[0][1] or temperature > ordered[-1][1]:
        return [nearest[0]], False
    hi = next(i for i, (_, t) in enumerate(ordered) if t > temperature)
    return [ordered[hi - 1][0], ordered[hi][0]], True


def _profile(name: str, d: dict[str, Any]) -> DataProfile:
    omc, sss, mcnp = d.get("openmc", {}), d.get("serpent", {}), d.get("mcnp", {})
    for code, isomers in (("serpent", sss.get("isomers", "mod100")),
                          ("mcnp", mcnp.get("isomers", "mcnp6"))):
        if isomers not in ("mcnp6", "mod100"):
            raise ValueError(f"profile {name!r}: {code} isomers must be 'mcnp6' or 'mod100'")
    return DataProfile(
        name=name, description=d.get("description", ""),
        openmc_thermal=dict(omc.get("thermal", {})),
        serpent_suffix=sss.get("suffix", ".03c"),
        serpent_thermal={k: (v[0], v[1]) for k, v in sss.get("thermal", {}).items()},
        serpent_natural=frozenset(sss.get("natural", ())),
        serpent_isomers=sss.get("isomers", "mod100"),
        serpent_merge=dict(sss.get("merge", {})),
        serpent_thermal_temperatures={k: dict(v) for k, v in
                                      sss.get("thermal_temperatures", {}).items()},
        serpent_acelib=sss.get("acelib"),
        mcnp_suffix=mcnp.get("suffix", ".80c"),
        mcnp_thermal=dict(mcnp.get("thermal", {})),
        mcnp_natural=frozenset(mcnp.get("natural", ())),
        mcnp_isomers=mcnp.get("isomers", "mcnp6"),
        mcnp_merge=dict(mcnp.get("merge", {})),
        mcnp_thermal_temperatures={k: dict(v) for k, v in
                                   mcnp.get("thermal_temperatures", {}).items()},
        mcnp_xsdir=mcnp.get("xsdir"),
    )


def config_dir() -> Path:
    system = platform.system()
    if system == "Windows":
        return Path(os.environ.get("APPDATA", Path.home())) / "MonteCADlo"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "MonteCADlo"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "montecadlo"


def user_profile_files() -> list[Path]:
    paths = [config_dir() / "profiles.json"]
    paths += [Path(p) for p in os.environ.get("MONTECADLO_PROFILES", "").split(os.pathsep) if p]
    return [p for p in paths if p.is_file()]


def builtin_profiles() -> dict[str, DataProfile]:
    data = json.loads(files("montecadlo").joinpath("data/profiles.json").read_text("utf-8"))
    return {name: _profile(name, d) for name, d in data.items()}


@cache
def all_profiles() -> dict[str, DataProfile]:
    """Built-in profiles overridden/extended by user profile files (later files win)."""
    result = builtin_profiles()
    for path in user_profile_files():
        try:
            data = json.loads(path.read_text("utf-8"))
            result.update({name: _profile(name, d) for name, d in data.items()})
        except (OSError, ValueError, KeyError, IndexError, AttributeError) as exc:
            raise ValueError(f"invalid data profile file {path}: {exc}") from None
    return result


DEFAULT_PROFILE = builtin_profiles()["endfb71"]


# -- what the installed nuclear data actually contains ---------------------------------------

@cache
def _serpent_names(path: str, mtime: float) -> frozenset[str]:  # mtime: cache key
    names = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            words = line.split()
            if len(words) >= 2:
                names.update(words[:2])  # alias and table name
    return frozenset(names)


def serpent_library(profile: DataProfile) -> tuple[Path, frozenset[str]] | None:
    """The Serpent ACE directory file (profile or SERPENT_ACELIB) and its table names."""
    name = profile.serpent_acelib or os.environ.get("SERPENT_ACELIB")
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute() and not path.exists() and os.environ.get("SERPENT_DATA"):
        path = Path(os.environ["SERPENT_DATA"]) / path
    if not path.is_file():
        return None
    return path, _serpent_names(str(path), path.stat().st_mtime)


@cache
def _openmc_names(path: str, mtime: float) -> frozenset[str]:  # mtime: cache key
    root = ET.parse(path).getroot()
    return frozenset(m for lib in root.iter("library")
                     for m in (lib.get("materials") or "").split())


def openmc_library() -> tuple[Path, frozenset[str]] | None:
    """OPENMC_CROSS_SECTIONS and the nuclide / thermal table names it lists."""
    name = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not name or not Path(name).is_file():
        return None
    path = Path(name)
    return path, _openmc_names(str(path), path.stat().st_mtime)


@cache
def _xsdir_names(path: str, mtime: float) -> frozenset[str]:  # mtime: cache key
    names = set()
    in_directory = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not in_directory:
                in_directory = line.strip().lower() == "directory"
            elif line.split():
                names.add(line.split()[0])
    return frozenset(names)


def mcnp_library(profile: DataProfile) -> tuple[Path, frozenset[str]] | None:
    """The MCNP xsdir (profile or $DATAPATH/xsdir) and the table names it lists."""
    if profile.mcnp_xsdir:
        path = Path(profile.mcnp_xsdir)
    elif os.environ.get("DATAPATH"):
        path = Path(os.environ["DATAPATH"]) / "xsdir"
    else:
        return None
    if not path.is_file():
        return None
    return path, _xsdir_names(str(path), path.stat().st_mtime)
