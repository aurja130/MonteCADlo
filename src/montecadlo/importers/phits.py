"""Import the MCNP-style geometry subset of sectioned PHITS input decks.

PHITS is a fixed-source transport code; MonteCADlo's run settings describe eigenvalue
problems. Source position and population transfer, but energy/distributions and tallies
cannot be represented and are reported as warnings. Unsupported geometry cards fail.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.model import Model
from ..core.nuclides import _data
from ..export.mcnp import _card
from .mcnp import import_mcnp


class PHITSImportError(ValueError):
    """The PHITS input contains syntax the importer cannot represent."""


_SECTION = re.compile(r"^\[\s*([^\]]+?)\s*\]\s*(?:\$.*)?$", re.IGNORECASE)
_MATERIAL = re.compile(r"^mat\s*\[\s*(\d+)\s*\](.*)$", re.IGNORECASE)
_ZAID = re.compile(r"^(\d+)(?:\.([A-Za-z0-9]+))?$")
_PARAM = re.compile(r"^([\w()-]+)\s*=\s*(.*)$")


def _sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    active: str | None = None
    for number, line in enumerate(text.splitlines(), 1):
        section = _SECTION.fullmatch(line.strip())
        if section:
            name = section[1].strip().lower()
            if name in sections:
                raise PHITSImportError(f"line {number}: duplicate [{name}] section")
            sections[name] = []
            active = name
            continue
        if active is None:
            if line.strip() and not line.lstrip().startswith("$"):
                raise PHITSImportError(f"line {number}: input must start with a [Title] section")
            continue
        if active == "end":
            if line.strip() and not line.lstrip().startswith("$"):
                raise PHITSImportError(f"line {number}: content after [End]")
            continue
        if line.strip():
            sections[active].append(line.rstrip())
    for key in ("title", "material", "surface", "cell"):
        if key not in sections:
            raise PHITSImportError(f"missing [{key.capitalize()}] section")
    return sections


def _values(lines: list[str], section: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.partition("$")[0].strip()
        if not stripped or (stripped[0].lower() == "c" and stripped[1:2].isspace()):
            continue
        match = _PARAM.fullmatch(stripped)
        if not match:
            raise PHITSImportError(f"[{section}]: unsupported line {line!r}")
        key = match[1].lower()
        if key in values:
            raise PHITSImportError(f"[{section}]: duplicate {key}")
        values[key] = match[2].strip()
    return values


def _phits_zaid(raw: str, suffix: str) -> str:
    """Normalize PHITS A+50 metastables into MCNP6 ZAIDs before decoding names."""
    match = _ZAID.fullmatch(raw)
    if match is None:
        raise PHITSImportError(f"[Material]: unsupported nuclide {raw!r}")
    za = int(match[1])
    z, a = divmod(za, 1000)
    symbol = next((name for name, number in _data()["atomic_number"].items()
                   if number == z), None)
    if symbol is None:
        raise PHITSImportError(f"[Material]: unknown element Z={z}")
    masses = _data()["atomic_mass"]
    normal = f"{symbol}{a}".lower() in masses
    isomer = a >= 50 and f"{symbol}{a - 50}".lower() in masses
    if not normal and isomer:
        za = z * 1000 + (a - 50) + 400
    elif normal and isomer:
        raise PHITSImportError(f"[Material]: ZAID {raw!r} is ambiguous between "
                               "a ground state and an A+50 metastable")
    # PHITS uses nlib= to select xsdir suffixes; retain a nuclide's explicit suffix.
    return f"{za}.{match[2] or suffix}"


def import_phits(path_or_text: str | Path) -> tuple[Model, list[str]]:
    """Import a PHITS input path or text into ``(Model, warnings)``.

    Supports PHITS's sectioned MCNP-compatible cell/surface cards, ``mat[n] nlib=...``,
    ``MTn``, ``s-type=2`` point/box sources, and the settings written by MonteCADlo.
    Unknown geometry cards and unrepresentable source shapes raise ``PHITSImportError``.
    """
    if isinstance(path_or_text, Path):
        text = path_or_text.read_text(encoding="utf-8")
    elif "\n" in path_or_text or "\r" in path_or_text:
        text = path_or_text
    else:
        text = Path(path_or_text).read_text(encoding="utf-8")
    sections = _sections(text)
    unknown = set(sections) - {"title", "parameters", "source", "material", "surface",
                               "cell", "end"}
    if unknown:
        raise PHITSImportError(f"unsupported PHITS sections: {', '.join(sorted(unknown))}")
    title = next((line.strip() for line in sections["title"] if line.strip()), None)
    if title is None:
        raise PHITSImportError("[Title] must contain a model name")
    parameters = _values(sections.get("parameters", []), "Parameters")
    source = _values(sections.get("source", []), "Source")
    warnings: list[str] = []
    for key in parameters.keys() - {"maxcas", "maxbch", "icntl", "file(7)"}:
        warnings.append(f"[Parameters] {key} cannot be represented and was ignored")
    if parameters.get("icntl", "0") != "0":
        warnings.append("PHITS calculation mode is not represented by MonteCADlo run settings")
    if source and source.get("s-type") != "2":
        raise PHITSImportError("[Source] only s-type=2 (box/point) can be represented")
    if source and source.get("proj", "neutron").lower() not in ("neutron", "n"):
        raise PHITSImportError("[Source] only neutron sources can be represented")
    for key in source.keys() - {"s-type", "proj", "e0", "x0", "x1", "y0", "y1", "z0", "z1"}:
        warnings.append(f"[Source] {key} cannot be represented and was ignored")
    if "e0" in source:
        warnings.append("PHITS fixed-source energy is not represented in MonteCADlo settings")
    warnings.append("PHITS fixed-source transport cannot be represented as criticality run settings")

    materials: list[str] = []
    mat_id: int | None = None
    lib = "80c"
    tokens: list[str] = []
    label = ""
    pending_label = ""

    def finish_material() -> None:
        nonlocal mat_id, tokens, label
        if mat_id is None:
            return
        if not tokens:
            raise PHITSImportError(f"[Material] mat[{mat_id}] has no nuclides")
        if len(tokens) % 2:
            raise PHITSImportError(f"[Material] mat[{mat_id}] needs nuclide/fraction pairs")
        if label:
            materials.append(f"c Material {label}")
        words = [f"m{mat_id}", *[word for pair in zip(tokens[::2], tokens[1::2])
                                 for word in (_phits_zaid(pair[0], lib), pair[1])]]
        materials.extend(_card(words))
        mat_id, tokens, label = None, [], ""

    for raw in sections["material"]:
        line = raw.partition("$")[0].strip()
        if not line:
            if raw.lstrip().lower().startswith("$ material"):
                pending_label = raw.lstrip()[len("$ Material"):].strip()
            continue
        match = _MATERIAL.fullmatch(line)
        if match:
            finish_material()
            mat_id = int(match[1])
            label, pending_label = pending_label, ""
            rest = match[2].strip()
            nlib = re.search(r"(?i)\bnlib\s*=\s*([\w.]+)", rest)
            if nlib:
                lib = nlib[1].lstrip(".")
                rest = (rest[:nlib.start()] + rest[nlib.end():]).strip()
            else:
                lib = "80c"
                warnings.append(f"[Material] mat[{mat_id}] lacks nlib; assuming {lib}")
            tokens = rest.split()
            continue
        if re.fullmatch(r"mt\d+\b.*", line, flags=re.IGNORECASE):
            finish_material()
            materials.append(line)
            continue
        if mat_id is None:
            raise PHITSImportError(f"[Material]: nuclide line without preceding mat[n]: {line!r}")
        tokens.extend(line.split())
    finish_material()

    cells: list[str] = []
    for raw in sections["cell"]:
        line = raw.partition("$")[0].strip()
        if not line:
            continue
        match = re.match(r"^([1-9]\d*)\s+-1(?:\s|$)", line)
        if match:
            cells.append("c Graveyard: beyond the boundary surfaces")
            line = line[:match.end()].replace("-1", "0", 1) + line[match.end():]
            line += " imp:n=0"
        if raw.lstrip().lower().startswith("c ") or raw.startswith("     "):
            cells.append(raw)
        else:
            cells.append(line + (" $" + raw.partition("$")[2] if "$" in raw else ""))
    deck = "\n".join([title, *cells, "", *sections["surface"], "", "mode n", *materials,
                       "kcode 1000 1.0 0 20", "ksrc 0 0 0", ""])
    model, mcnp_warnings = import_mcnp(deck)
    warnings.extend(mcnp_warnings)
    if "maxcas" in parameters:
        model.settings.particles = int(float(parameters["maxcas"]))
    if "maxbch" in parameters:
        model.settings.batches = int(float(parameters["maxbch"]))
    model.settings.inactive = 0
    if source:
        try:
            box = [float(source[key]) for key in ("x0", "x1", "y0", "y1", "z0", "z1")]
        except KeyError as exc:
            raise PHITSImportError(f"[Source] missing coordinate {exc.args[0]}") from None
        (x0, x1, y0, y1, z0, z1) = box
        if x1 < x0 or y1 < y0 or z1 < z0:
            raise PHITSImportError("[Source] bounds must be increasing")
        if x0 == x1 and y0 == y1 and z0 == z1:
            model.settings.source_point = (x0, y0, z0)
            model.settings.source_box = None
        else:
            model.settings.source_box = (x0, y0, z0, x1, y1, z1)
    return model, warnings
