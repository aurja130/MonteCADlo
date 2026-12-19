"""Import Serpent 2 CSG, universes, lattices, materials and run settings.

Input cards may appear in any order. Composite surfaces are expanded into half-spaces
at each reference; their outside is the complement of the entire prism, not a
union of unrelated surface complements.
"""

from __future__ import annotations

import math
import re
import shlex
from pathlib import Path

import numpy as np

from ..core import hexgrid
from ..core.expr import Expr
from ..core.model import (
    Cell,
    Component,
    HexLattice,
    Material,
    Model,
    RectLattice,
    Surface,
    Universe,
)
from ..core.nuclides import _data
from ..core.region import (
    Complement,
    Halfspace,
    Intersection,
    Region,
    Union,
    surfaces_in,
)
from ..core.surfaces import QUADRIC_PARAMS
from ..core.transform import rotation_matrix
from ..export.profiles import all_profiles


class SerpentImportError(ValueError):
    """Malformed or unrepresentable Serpent input, with source line/card context."""


_IGNORED = {"src", "det", "plot", "gplot", "mplot", "ene", "mesh", "hisv"}
_CARDS = {"surf", "cell", "lat", "trans", "mat", "therm", "set", "pin", "nest", "include",
          *_IGNORED}
_UNSUPPORTED_GEOMETRY = {"particle", "mix", "solid", "pbed", "strans", "utrans",
                         "ftrans", "transv", "dtrans", "branch", "dep", "rep", "umsh", "voro"}
_SINGLE = {"px": ("x-plane", ("x0",)), "py": ("y-plane", ("y0",)),
           "pz": ("z-plane", ("z0",)), "plane": ("plane", ("a", "b", "c", "d")),
           "cylx": ("x-cylinder", ("y0", "z0", "r")),
           "cyly": ("y-cylinder", ("x0", "z0", "r")),
           "cylz": ("z-cylinder", ("x0", "y0", "r")),
           "cyl": ("z-cylinder", ("x0", "y0", "r")),
           "sph": ("sphere", ("x0", "y0", "z0", "r")),
           "quadratic": ("quadric", QUADRIC_PARAMS),
           **{f"tor{axis}": (f"{axis}-torus", ("x0", "y0", "z0", "a", "b", "c"))
              for axis in "xyz"}}
_TOKEN = re.compile(r"\s*([():#~]|[+-]?[A-Za-z0-9_.]+)")


def _error(line: int, card: str, message: str) -> SerpentImportError:
    return SerpentImportError(f"line {line} ({card}): {message}")


def _number(word: str, line: int, card: str) -> float:
    try:
        value = float(word.replace("D", "e").replace("d", "e"))
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    raise _error(line, card, f"invalid finite number {word!r}")


def _numbers(words: list[str], line: int, card: str, count: int) -> list[float]:
    if len(words) != count:
        raise _error(line, card, f"expected {count} numeric parameters, got {len(words)}")
    return [_number(word, line, card) for word in words]


def _integer(word: str, line: int, card: str) -> int:
    value = _number(word, line, card)
    if value != int(value):
        raise _error(line, card, f"expected integer, got {word!r}")
    return int(value)


def _read_text(path_or_text: str | Path) -> tuple[str, str, Path | None]:
    if isinstance(path_or_text, Path):
        return path_or_text.read_text(encoding="utf-8"), path_or_text.stem, path_or_text.resolve()
    if "\n" not in path_or_text and "\r" not in path_or_text:
        path = Path(path_or_text)
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8"), path.stem, path.resolve()
        except OSError:
            pass  # A single long input card is text, not an operating-system path.
    return path_or_text, "Serpent input", None


def _cards(text: str, source: Path | None = None, root_dir: Path | None = None,
           chain: tuple[Path, ...] = ()) -> list[tuple[int, str, list[str]]]:
    cards: list[tuple[int, str, list[str]]] = []
    last_card: tuple[int, str, list[str]] | None = None
    # Preserve line numbers when removing C-style comment sections.
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.DOTALL)
    if "/*" in text or "*/" in text:
        start = min(text.find(marker) for marker in ("/*", "*/") if marker in text)
        raise _error(text.count("\n", 0, start) + 1, "input",
                     "unterminated or unmatched /* */ comment section")
    for number, line in enumerate(text.splitlines(), 1):
        lexer = shlex.shlex(line, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = "%"
        try:
            words = list(lexer)
        except ValueError as exc:
            raise _error(number, "input", str(exc)) from exc
        if not words:
            continue
        keyword = words[0].lower()
        if keyword == "include":
            if len(words) != 2:
                raise _error(number, "include", "expected one quoted file path")
            included = Path(words[1])
            if not included.is_absolute():
                if root_dir is None:
                    raise _error(number, "include", "relative include requires a deck file path")
                path = root_dir / included
                if not path.is_file() and source is not None:
                    path = source.parent / included
                included = path
            included = included.resolve()
            if included in chain:
                raise _error(number, "include", f"recursive include cycle at {included}")
            try:
                content = included.read_text(encoding="utf-8")
            except OSError as exc:
                raise _error(number, "include", f"cannot read {included}: {exc}") from exc
            cards.extend(_cards(content, included, root_dir, (*chain, included)))
            last_card = None
        elif keyword in _CARDS:
            last_card = (number, keyword, words[1:])
            cards.append(last_card)
        elif keyword in _UNSUPPORTED_GEOMETRY:
            raise _error(number, keyword, "unsupported geometry/physics input card")
        elif last_card is not None and last_card[1] in {"mat", "lat", "pin", "nest", *_IGNORED}:
            last_card[2].extend(words)
        else:
            raise _error(number, keyword, "unrecognized input card")
    return cards


def _add_surface(model: Model, name: str, kind: str, coeffs: dict[str, float]) -> Region:
    surf = model.add(Surface(name=name, kind=kind, coeffs=dict[str, Expr](coeffs)))
    return Halfspace(surf.uid, False)


def _surface(model: Model, words: list[str], line: int, names: dict[str, Region]) -> None:
    if len(words) < 2:
        raise _error(line, "surf", "expected name and surface type")
    name, shape, *params = words
    if name in names:
        raise _error(line, "surf", f"duplicate surface {name!r}")
    values = [_number(v, line, f"surf {name}") for v in params]
    if shape in _SINGLE:
        kind, keys = _SINGLE[shape]
        if len(values) != len(keys):
            raise _error(line, f"surf {name}", f"{shape} needs {len(keys)} parameters")
        if kind.endswith(("cylinder", "torus")) or kind == "sphere":
            radius = values[-1]
            if radius <= 0 or (kind.endswith("torus") and (values[-2] <= 0 or values[-3] <= 0)):
                raise _error(line, f"surf {name}", "radii must be positive")
        names[name] = _add_surface(model, name, kind, dict(zip(keys, values)))
        return
    bounds: list[tuple[str, float, float]] = []
    if shape in {"rect", "cuboid"}:
        required = 4 if shape == "rect" else 6
        if len(values) != required:
            raise _error(line, f"surf {name}", f"{shape} needs {required} parameters")
        bounds = [(axis, values[2 * i], values[2 * i + 1])
                  for i, axis in enumerate("xyz"[:required // 2])]
    elif shape in {"sqc", "cube"}:
        required = 3 if shape == "sqc" else 4
        if len(values) != required:
            raise _error(line, f"surf {name}", f"{shape} needs {required} parameters")
        if values[-1] <= 0:
            raise _error(line, f"surf {name}", "half-width must be positive")
        bounds = [(axis, centre - values[-1], centre + values[-1])
                  for axis, centre in zip("xy" if shape == "sqc" else "xyz", values)]
    elif shape in {"hexxc", "hexyc", "hexxprism", "hexyprism"}:
        truncated = shape.endswith("prism")
        if len(values) != (5 if truncated else 3):
            raise _error(line, f"surf {name}", f"{shape} needs {5 if truncated else 3} parameters")
        x, y, d = values[:3]
        if d <= 0:
            raise _error(line, f"surf {name}", "hexagonal half-width must be positive")
        direction = "x" if shape.startswith("hexx") else "y"
        # Six outward normals, each at perpendicular distance d from the centre.
        start = 0 if direction == "x" else 90
        limits: list[Region] = []
        for k in range(6):
            angle = math.radians(start + k * 60)
            a, b = math.cos(angle), math.sin(angle)
            limits.append(_add_surface(model, f"{name}_{k + 1}", "plane",
                                       {"a": a, "b": b, "c": 0, "d": a * x + b * y + d}))
        if truncated:
            bounds = [("z", values[3], values[4])]
        if bounds:
            limits.extend(_bounds(model, name, bounds, names, line))
        names[name] = Intersection(tuple(limits))
        return
    else:
        raise _error(line, f"surf {name}", f"unsupported surface type {shape!r}")
    names[name] = Intersection(tuple(_bounds(model, name, bounds, names, line)))


def _bounds(model: Model, name: str, bounds: list[tuple[str, float, float]],
            names: dict[str, Region], line: int) -> list[Region]:
    out: list[Region] = []
    for axis, low, high in bounds:
        if high <= low:
            raise _error(line, f"surf {name}", f"{axis} upper bound must exceed lower bound")
        out.append(Complement(_add_surface(model, f"{name}_{axis}lo", f"{axis}-plane",
                                           {f"{axis}0": low})))
        out.append(_add_surface(model, f"{name}_{axis}hi", f"{axis}-plane",
                                {f"{axis}0": high}))
    return out


def _region(text: str, names: dict[str, Region], line: int, card: str) -> Region | None:
    if not text.strip():
        return None
    tokens: list[str] = []
    offset = 0
    while offset < len(text):
        match = _TOKEN.match(text, offset)
        if match is None:
            if not text[offset:].strip():
                break
            raise _error(line, card, f"unexpected region text {text[offset:]!r}")
        tokens.append(match.group(1))
        offset = match.end()
    position = 0

    def atom() -> Region:
        nonlocal position
        if position == len(tokens):
            raise _error(line, card, "incomplete region expression")
        word = tokens[position]
        position += 1
        if word in {"#", "~"}:
            return Complement(atom())
        if word == "(":
            inner = union()
            if position >= len(tokens) or tokens[position] != ")":
                raise _error(line, card, "unclosed region parenthesis")
            position += 1
            return inner
        if word == ")" or word == ":":
            raise _error(line, card, f"unexpected region token {word!r}")
        name = word.lstrip("+-")
        if name not in names:
            raise _error(line, card, f"undefined surface {name!r}")
        inside = names[name]
        return inside if word.startswith("-") else Complement(inside)

    def intersection() -> Region:
        nodes = [atom()]
        while position < len(tokens) and tokens[position] not in {":", ")"}:
            nodes.append(atom())
        return nodes[0] if len(nodes) == 1 else Intersection(tuple(nodes))

    def union() -> Region:
        nonlocal position
        nodes = [intersection()]
        while position < len(tokens) and tokens[position] == ":":
            position += 1
            nodes.append(intersection())
        return nodes[0] if len(nodes) == 1 else Union(tuple(nodes))

    result = union()
    if position != len(tokens):
        raise _error(line, card, f"unexpected region token {tokens[position]!r}")
    return result


def _nuclide(word: str, line: int, card: str, style: str) -> str:
    match = re.fullmatch(r"(\d{4,6})(?:\.[A-Za-z0-9]+)?", word)
    if not match:
        raise _error(line, card, f"unsupported nuclide identifier {word!r}")
    number = int(match.group(1))
    z, mass = divmod(number, 1000)
    reverse = {value: key for key, value in _data()["atomic_number"].items()}
    if z not in reverse:
        raise _error(line, card, f"unknown ZAID {word!r}")
    if mass == 0:
        return reverse[z]
    if mass > 300:
        symbol = reverse[z]
        known = _data()["atomic_mass"]
        candidates: list[tuple[int, int]] = []
        for a in range(1, 301):
            if f"{symbol.lower()}{a}" not in known:
                continue
            if style == "mod100":
                m = (mass - 300 - a % 100) // 100 + 1
                valid = mass == a % 100 + 300 + 100 * (m - 1)
            else:
                m = (mass - 300 - a) // 100
                valid = mass == a + 300 + 100 * m
            if valid and 1 <= m <= 9:
                candidates.append((a, m))
        if len(candidates) != 1:
            raise _error(line, card, f"ambiguous metastable ZAID {word!r}: {candidates}")
        a, metastable = candidates[0]
        return f"{symbol}{a}_m{metastable}"
    return f"{reverse[z]}{mass}"


def _matrix_angles(matrix: list[float], line: int, card: str) -> tuple[float, float, float]:
    m = np.array(matrix).reshape(3, 3)
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(m), 1):
        raise _error(line, card, "fill matrix is not a proper orthogonal rotation")
    theta = math.asin(max(-1.0, min(1.0, float(m[2, 0]))))
    if abs(math.cos(theta)) < 1e-8:
        phi, psi = 0.0, -math.atan2(-float(m[0, 1]), float(m[1, 1]))
    else:
        phi, psi = -math.atan2(float(m[2, 1]), float(m[2, 2])), -math.atan2(
            float(m[1, 0]), float(m[0, 0]))
    angles = tuple(math.degrees(v) for v in (phi, theta, psi))
    if not np.allclose(rotation_matrix(angles), m, atol=1e-8):
        raise _error(line, card, "fill matrix cannot be represented by three rotation angles")
    return angles[0], angles[1], angles[2]


_NEST_SIMPLE = {"cyl": "cylz", "cylz": "cylz", "sph": "sph", "sqc": "sqc",
                "hexxc": "hexxc", "hexyc": "hexyc", "cube": "cube"}
_NEST_PARAMS = {key: len(params) for key, (_, params) in _SINGLE.items()}
_NEST_PARAMS.update({"sqc": 3, "cube": 4, "rect": 4, "cuboid": 6,
                     "hexxc": 3, "hexyc": 3, "hexxprism": 5, "hexyprism": 5})


def _layer_name(words: list[str], position: int, line: int,
                card: str) -> tuple[str, int]:
    if position >= len(words):
        raise _error(line, card, "missing layer fill")
    if words[position] != "fill":
        return words[position], position + 1
    if position + 1 >= len(words):
        raise _error(line, card, "fill requires a universe name")
    return f"fill {words[position + 1]}", position + 2


def _layer_fill(target: str, materials: dict[str, Material], universes: dict[str, str],
                lattices: dict[str, tuple[int, list[str]]], model: Model, line: int,
                card: str) -> tuple[str, str | None]:
    if target == "void":
        return "void", None
    if target.startswith("fill "):
        name = target[5:]
        if name in lattices:
            return "lattice", model.find("lattice", name).uid
        if name not in universes:
            raise _error(line, card, f"undefined filled universe {name!r}")
        return "universe", universes[name]
    if target not in materials:
        raise _error(line, card, f"undefined layer material {target!r}")
    return "material", materials[target].uid


def _define_nest(model: Model, words: list[str], line: int, card: str,
                 surfaces: dict[str, Region], materials: dict[str, Material],
                 universes: dict[str, str], lattices: dict[str, tuple[int, list[str]]]) -> None:
    if len(words) < 2:
        raise _error(line, card, "expected universe and at least one layer")
    universe = words[0]
    previous: Region | None = None
    layers: list[tuple[str, Region | None]] = []
    position = 1
    simple = card == "pin" or words[1] in _NEST_SIMPLE
    shape = "cylz" if card == "pin" else _NEST_SIMPLE.get(words[1], "")
    completed = False
    if card == "nest" and simple:
        position += 1
    last_radius = 0.0
    while position < len(words):
        target, position = _layer_name(words, position, line, card)
        if position == len(words):
            layers.append((target, Complement(previous) if previous is not None else None))
            completed = True
            break
        if simple:
            radius = _number(words[position], line, f"{card} {universe}")
            if radius <= last_radius:
                raise _error(line, f"{card} {universe}", "layer radii must be positive and increasing")
            position += 1
            last_radius = radius
            params = {"cylz": [0.0, 0.0], "sph": [0.0, 0.0, 0.0],
                      "sqc": [0.0, 0.0], "hexxc": [0.0, 0.0],
                      "hexyc": [0.0, 0.0], "cube": [0.0, 0.0, 0.0]}[shape] + [radius]
        else:
            shape = words[position]
            if shape not in _NEST_PARAMS:
                raise _error(line, f"nest {universe}", f"unsupported nested surface type {shape!r}")
            count = _NEST_PARAMS[shape]
            params = _numbers(words[position + 1:position + 1 + count],
                              line, f"nest {universe}", count)
            position += count + 1
        surf_name = f"mcad_{card}_{universe}_{len(layers) + 1}"
        while surf_name in surfaces:
            surf_name += "_"
        _surface(model, [surf_name, shape, *(str(v) for v in params)], line, surfaces)
        inside = surfaces[surf_name]
        region = inside if previous is None else Intersection((Complement(previous), inside))
        layers.append((target, region))
        previous = inside
    if not completed:
        raise _error(line, card, f"universe {universe!r} is missing the unbounded outer layer")
    for index, (target, region) in enumerate(layers, 1):
        fill_kind, fill_uid = _layer_fill(target, materials, universes, lattices, model,
                                         line, f"{card} {universe}")
        model.add(Cell(name=f"{universe}_layer_{index}", region=region, fill_kind=fill_kind,
                       fill=fill_uid), universe=universes[universe])


def import_serpent(path_or_text: str | Path) -> tuple[Model, list[str]]:
    """Read a Serpent 2 input path or deck text; return a valid model and warnings."""
    text, title, source = _read_text(path_or_text)
    model = Model(name=title)
    warnings: list[str] = []
    cards = _cards(text, source, source.parent if source else None, (source,) if source else ())
    for line, kind, _ in cards:
        if kind in _IGNORED:
            warnings.append(f"line {line} ({kind}): non-geometry card ignored")
    surfaces: dict[str, Region] = {}
    for line, kind, words in cards:
        if kind == "surf":
            _surface(model, words, line, surfaces)

    materials: dict[str, Material] = {}
    therm: dict[str, list[str]] = {}
    reverse_thermal = {table: generic for profile in all_profiles().values()
                       for generic, (table, _) in profile.serpent_thermal.items()}
    for profile in all_profiles().values():
        for generic, tables in profile.serpent_thermal_temperatures.items():
            reverse_thermal.update({table: generic for table in tables})
    suffixes = {profile.serpent_suffix: profile.serpent_isomers for profile in all_profiles().values()}
    for line, kind, words in cards:
        if kind == "therm":
            if len(words) < 2 or words[0] in therm:
                raise _error(line, "therm", "expected unique alias and one or more table names")
            start = 1
            if len(words) > 2:
                _number(words[1], line, "therm")
                start = 2
            therm[words[0]] = words[start:]
    for line, kind, words in cards:
        if kind != "mat":
            continue
        if len(words) < 4:
            raise _error(line, "mat", "expected name, density, and nuclide/fraction pairs")
        name, density_word, *parts = words
        if name in materials:
            raise _error(line, "mat", f"duplicate material {name!r}")
        signed_density = _number(density_word, line, f"mat {name}")
        if signed_density == 0:
            raise _error(line, f"mat {name}", "zero density cannot identify mass or atomic units")
        m = Material(name=name, density=abs(signed_density), density_units=(
            "g/cm3" if signed_density < 0 else "atom/b-cm"))
        index = 0
        moderators: list[str] = []
        while index < len(parts) and parts[index] in {"moder", "tmp", "rgb", "vol", "burn"}:
            option = parts[index]
            n = {"moder": 2, "tmp": 1, "rgb": 3, "vol": 1, "burn": 1}[option]
            args = parts[index + 1:index + 1 + n]
            if len(args) != n:
                raise _error(line, f"mat {name}", f"incomplete {option} option")
            if option == "moder":
                _integer(args[1], line, f"mat {name} moder")
                moderators.append(args[0])
            elif option == "tmp":
                m.temperature = _number(args[0], line, f"mat {name} tmp")
            elif option == "rgb":
                colors = tuple(_integer(v, line, f"mat {name} rgb") for v in args)
                if any(c < 0 or c > 255 for c in colors):
                    raise _error(line, f"mat {name}", "RGB values must be 0..255")
                m.color = colors[0], colors[1], colors[2]
            elif option == "vol":
                m.volume = _number(args[0], line, f"mat {name} vol")
            else:
                flag = _integer(args[0], line, f"mat {name} burn")
                if flag not in (0, 1):
                    raise _error(line, f"mat {name}", f"unsupported burn mode {flag}")
                m.depletable = flag == 1
            index += n + 1
        components = parts[index:]
        if len(components) % 2 or not components:
            raise _error(line, f"mat {name}", "expected nuclide/fraction pairs")
        fractions = [_number(v, line, f"mat {name}") for v in components[1::2]]
        if not all(v > 0 for v in fractions) and not all(v < 0 for v in fractions):
            raise _error(line, f"mat {name}", "nuclide fractions must have one nonzero sign (ao or wo)")
        m.fraction_type = "wo" if fractions[0] < 0 else "ao"
        for nuclide, fraction in zip(components[::2], fractions):
            suffix = "." + nuclide.split(".", 1)[1] if "." in nuclide else ""
            style = suffixes.get(suffix, "mcnp6")
            m.components.append(Component(name=_nuclide(nuclide, line, f"mat {name}", style),
                                          fraction=abs(fraction)))
        for alias in moderators:
            if alias not in therm:
                raise _error(line, f"mat {name}", f"moder alias {alias!r} has no therm card")
            targets = {reverse_thermal.get(table) for table in therm[alias]}
            if None in targets or len(targets) != 1:
                raise _error(line, f"mat {name}", f"unknown or mixed thermal tables for {alias!r}: {therm[alias]}")
            m.thermal.append(targets.pop())  # type: ignore[arg-type]
        materials[name] = model.add(m)

    universes: dict[str, str] = {"0": model.root}
    lattice_cards: dict[str, tuple[int, list[str]]] = {}
    cell_cards: list[tuple[int, list[str]]] = []
    nest_cards: dict[str, tuple[int, str, list[str]]] = {}
    for line, kind, words in cards:
        if kind == "cell":
            if len(words) < 3:
                raise _error(line, "cell", "expected name, universe and fill")
            cell_cards.append((line, words))
            universe = words[1]
            if universe not in universes:
                universes[universe] = model.add(Universe(name=universe)).uid
        elif kind in {"pin", "nest"}:
            if not words:
                raise _error(line, kind, "missing universe name")
            universe = words[0]
            if universe in nest_cards or universe in lattice_cards:
                raise _error(line, kind, f"duplicate universe {universe!r}")
            nest_cards[universe] = (line, kind, words)
            if universe not in universes:
                universes[universe] = model.add(Universe(name=universe)).uid
        elif kind == "lat":
            if len(words) < 8:
                raise _error(line, "lat", "expected name, type, centre, dimensions, pitch and array")
            if words[0] in lattice_cards or words[0] in universes:
                raise _error(line, "lat", f"duplicate universe/lattice {words[0]!r}")
            lattice_cards[words[0]] = (line, words)
    if any(words[1] in nest_cards for _, words in cell_cards):
        line, words = next((line, words) for line, words in cell_cards if words[1] in nest_cards)
        raise _error(line, "cell", f"universe {words[1]!r} is already defined by pin/nest")
    for line, words in cell_cards:
        if words[2] == "fill":
            if len(words) < 4:
                raise _error(line, "cell", f"cell {words[0]!r} has no fill target")
            name = words[3]
            if name not in lattice_cards and name not in universes:
                raise _error(line, f"cell {words[0]}", f"undefined filled universe {name!r}")
    for line, words in lattice_cards.values():
        name, type_word, x_word, y_word, nx_word, ny_word, pitch_word, *array = words
        lattice_type = _integer(type_word, line, f"lat {name}")
        if lattice_type not in (1, 2, 3):
            raise _error(line, f"lat {name}", f"unsupported lattice type {lattice_type}")
        x, y, pitch = (_number(v, line, f"lat {name}") for v in (x_word, y_word, pitch_word))
        nx, ny = (_integer(v, line, f"lat {name}") for v in (nx_word, ny_word))
        if nx < 1 or ny < 1 or pitch <= 0 or len(array) != nx * ny:
            raise _error(line, f"lat {name}", f"expected positive pitch and {nx * ny} universe entries, got {len(array)}")
        for entry in array:
            if entry not in universes:
                raise _error(line, f"lat {name}", f"undefined universe {entry!r}")
        rows = [[universes[u] for u in array[j * nx:(j + 1) * nx]] for j in range(ny)]
        if lattice_type == 1:
            lat = RectLattice(name=name, lower_left=(x - nx * pitch / 2, y - ny * pitch / 2),
                              pitch=(pitch, pitch), universes=rows)
        else:
            if nx != ny or nx % 2 != 1:
                raise _error(line, f"lat {name}", "hex lattice needs odd, equal x/y dimensions")
            rings_count = (nx + 1) // 2
            c = rings_count - 1
            grid: dict[tuple[int, int], str] = {}
            for j, row in enumerate(rows):
                for i, uid in enumerate(row):
                    di, dj = i - c, j - c
                    grid[(di + dj, -dj) if lattice_type == 2 else (di, dj)] = uid
            rings = [[grid[point] for point in ring] for ring in hexgrid.ring_positions(rings_count)]
            used = {((a + b, -b) if lattice_type == 2 else (a, b))
                    for ring in hexgrid.ring_positions(rings_count) for a, b in ring}
            extras = {rows[j][i] for j in range(ny) for i in range(nx) if (i - c, j - c) not in used}
            outer = None
            if extras:
                if len(extras) != 1:
                    raise _error(line, f"lat {name}", "hex array outside its rings has inconsistent fillers")
                candidate = extras.pop()
                if model.universes[candidate].name != "mcad_void":
                    outer = candidate
            lat = HexLattice(name=name, center=(x, y), pitch=pitch,
                             orientation="x" if lattice_type == 2 else "y", rings=rings, outer=outer)
        model.add(lat)
    for line, kind, words in nest_cards.values():
        _define_nest(model, words, line, kind, surfaces, materials, universes, lattice_cards)

    cells: dict[str, Cell] = {}
    outside_surfaces: set[str] = set()
    for line, words in cell_cards:
        name, universe, fill, *rest = words
        if name in cells:
            raise _error(line, "cell", f"duplicate cell {name!r}")
        if fill == "fill":
            target, *rest = rest
            if target in lattice_cards:
                fill_kind, fill_uid = "lattice", model.find("lattice", target).uid
            else:
                fill_kind, fill_uid = "universe", universes[target]
        elif fill == "void" or fill == "outside":
            fill_kind, fill_uid = "void", None
        elif fill in materials:
            fill_kind, fill_uid = "material", materials[fill].uid
        else:
            raise _error(line, f"cell {name}", f"undefined material {fill!r}")
        region = _region(" ".join(rest), surfaces, line, f"cell {name}")
        if fill == "outside":
            if universe != "0":
                raise _error(line, f"cell {name}", "outside cell must be in universe 0")
            outside_surfaces.update(word.lstrip("+-") for word in rest if word.lstrip("+-") in surfaces)
        cells[name] = model.add(Cell(name=name, region=region, fill_kind=fill_kind, fill=fill_uid),
                                universe=universes[universe])


    bc_modes: list[int] | None = None
    bc_line = 0
    for line, kind, words in cards:
        if kind == "trans":
            if len(words) < 5 or words[0] != "f":
                raise _error(line, "trans", "only 'trans f CELL x y z [nine matrix values 1]' is supported")
            name = words[1]
            if name not in cells or cells[name].fill_kind not in ("universe", "lattice"):
                raise _error(line, "trans f", f"undefined or non-fill cell {name!r}")
            if cells[name].translation or cells[name].rotation:
                raise _error(line, "trans f", f"duplicate transform for cell {name!r}")
            if len(words) not in (5, 15) or (len(words) == 15 and words[-1] != "1"):
                raise _error(line, "trans f", "expected three translations or three translations, nine matrix entries, ORD=1")
            t = _numbers(words[2:5], line, "trans f", 3)
            cells[name].translation = t[0], t[1], t[2]
            if len(words) == 15:
                cells[name].rotation = _matrix_angles(_numbers(words[5:14], line, "trans f", 9), line, "trans f")
        elif kind == "set":
            if not words:
                raise _error(line, "set", "missing setting name")
            option, *args = words
            if option == "bc":
                bc_line = line
                if len(args) not in (1, 3):
                    raise _error(line, "set bc", "expected one mode or x/y/z modes")
                bc_modes = [_integer(v, line, "set bc") for v in args]
                if any(mode not in (1, 2) for mode in bc_modes):
                    raise _error(line, "set bc", "only vacuum (1) and reflective (2) are representable")
            elif option == "pop":
                if len(args) < 3:
                    raise _error(line, "set pop", "expected particles batches inactive")
                model.settings.particles, model.settings.batches, model.settings.inactive = (
                    _integer(v, line, "set pop") for v in args[:3])
                if len(args) > 3:
                    warnings.append(f"line {line} (set pop): additional simulation controls ignored")
            elif option in {"gcu", "acelib", "seed", "title", "printm", "outp", "nps",
                            "power", "powdens", "srcrate", "savesrc"}:
                warnings.append(f"line {line} (set {option}): transport-only option ignored")
            else:
                raise _error(line, "set", f"unsupported setting {option!r}")
    if bc_modes and not outside_surfaces:
        raise _error(bc_line, "set bc", "no outside cell identifies the boundary surfaces")
    if outside_surfaces:
        boundary_uids = {s for name in outside_surfaces for s in surfaces_in(surfaces[name])}
        for uid in boundary_uids:
            surface = model.surfaces[uid]
            modes = bc_modes or [1]
            mode = modes["xyz".index(surface.kind[0])] if len(modes) == 3 else modes[0]
            surface.boundary = "reflective" if mode == 2 else "vacuum"
    errors = model.validate()
    if errors:
        line = cell_cards[-1][0] if cell_cards else 1
        raise _error(line, "cell", "invalid Serpent geometry: " + "; ".join(errors))
    return model, warnings
