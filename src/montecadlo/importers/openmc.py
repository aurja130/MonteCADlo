"""Import OpenMC XML models: ``model.xml``, or ``geometry.xml`` + ``materials.xml`` (+
``settings.xml``) in one directory.

OpenMC IDs become pinned IDs, so re-exported inputs keep the original numbering. Rectangular
lattice rows are stored top row first in XML (bottom row first in our model); hexagonal
lattices are read in OpenMC's visual order and stored as rings (same layout as OpenMC).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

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
from ..core.nuclides import parse_name
from ..core.region import Region, parse_region
from ..core.surfaces import BOUNDARY_TYPES, KINDS

# OpenMC S(a,b) names -> generic thermal names used by the profiles
THERMAL = {"c_H_in_H2O": "H_in_H2O", "c_D_in_D2O": "D_in_D2O", "c_Graphite": "C_in_graphite"}


class OpenMCImportError(ValueError):
    """The input cannot be represented (unsupported feature or malformed file)."""


def _get(elem: ET.Element, key: str, default: str | None = None) -> str | None:
    """OpenMC writes values either as attributes or as child elements."""
    value = elem.get(key)
    if value is None:
        child = elem.find(key)
        if child is not None and child.text is not None:
            value = child.text
    return value.strip() if value is not None else default


def _floats(text: str | None) -> list[float]:
    return [float(v) for v in text.split()] if text else []


def _ints(text: str | None) -> list[int]:
    return [int(v) for v in text.split()] if text else []


def _identifier(name: str | None, fallback: str, taken: set[str]) -> str:
    """A region-text-safe, unique name."""
    base = re.sub(r"[^A-Za-z0-9_.]+", "_", name or "").strip("_") or fallback
    out, n = base, 2
    while out in taken:
        out, n = f"{base}_{n}", n + 1
    taken.add(out)
    return out


def _find_files(path: Path) -> tuple[ET.Element, ET.Element, ET.Element | None]:
    """(materials, geometry, settings) elements."""
    if path.is_dir():
        path = path / "model.xml" if (path / "model.xml").exists() else path / "geometry.xml"
    root = ET.parse(path).getroot()
    if root.tag == "model":
        materials, geometry = root.find("materials"), root.find("geometry")
        settings = root.find("settings")
    elif root.tag == "geometry":
        geometry = root
        mat_file, set_file = path.with_name("materials.xml"), path.with_name("settings.xml")
        materials = ET.parse(mat_file).getroot() if mat_file.exists() else None
        settings = ET.parse(set_file).getroot() if set_file.exists() else None
    else:
        raise OpenMCImportError(f"{path}: expected <model> or <geometry>, found <{root.tag}>")
    if geometry is None or materials is None:
        raise OpenMCImportError(f"{path}: geometry and materials are both required")
    return materials, geometry, settings


def import_openmc(path: str | Path) -> tuple[Model, list[str]]:
    """Read an OpenMC XML model. Returns the model and warnings about approximations."""
    path = Path(path)
    materials_el, geometry_el, settings_el = _find_files(path)
    warnings: list[str] = []
    generic = path.is_file() and path.stem in ("model", "geometry")
    model = Model(name=path.resolve().parent.name if generic else path.stem)

    materials = _materials(model, materials_el, warnings)
    surfaces = _surfaces(model, geometry_el, warnings)
    _geometry(model, geometry_el, materials, surfaces, warnings)
    if settings_el is not None:
        _settings(model, settings_el, warnings)
    errors = model.validate()
    if errors:
        raise OpenMCImportError("; ".join(errors))
    return model, warnings


# -- materials ------------------------------------------------------------------------


def _materials(model: Model, root: ET.Element, warnings: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for el in root.findall("material"):
        mid = int(_get(el, "id") or 0)
        name = _get(el, "name") or f"material {mid}"
        mat = Material(name=name, id=mid, density=0.0)
        nuclides = [(n.get("name", ""), n) for n in el.findall("nuclide")]
        nuclides += [(e.get("name", ""), e) for e in el.findall("element")]
        kinds = {"ao" if n.get("ao") is not None else "wo" for _, n in nuclides}
        if len(kinds) > 1:
            raise OpenMCImportError(f"material {name!r} mixes atom and weight fractions")
        mat.fraction_type = kinds.pop() if kinds else "ao"
        for nuc, n in nuclides:
            if n.tag == "element" and n.get("enrichment") is not None:
                warnings.append(f"material {name!r}: element {nuc} enrichment ignored "
                                "(natural composition used)")
            parsed = parse_name(nuc)
            if parsed.a == 0:  # OpenMC natural-element nuclide, e.g. C0
                nuc = parsed.symbol
            mat.components.append(Component(name=nuc, fraction=float(n.get(mat.fraction_type, 0.0))))
        density = el.find("density")
        value = float(density.get("value", 0.0)) if density is not None else 0.0
        units = density.get("units", "g/cm3") if density is not None else "g/cm3"
        if units in ("g/cm3", "g/cc"):
            mat.density, mat.density_units = value, "g/cm3"
        elif units == "kg/m3":
            mat.density, mat.density_units = value / 1000.0, "g/cm3"
        elif units == "atom/b-cm":
            mat.density, mat.density_units = value, "atom/b-cm"
        elif units == "atom/cm3":
            mat.density, mat.density_units = value * 1e-24, "atom/b-cm"
        elif units == "sum":
            if mat.fraction_type != "ao":
                raise OpenMCImportError(f"material {name!r}: density 'sum' needs atom fractions")
            mat.density = sum(float(c.fraction) for c in mat.components)
            mat.density_units = "atom/b-cm"
        else:
            raise OpenMCImportError(f"material {name!r}: density units {units!r} not supported")
        temperature = _get(el, "temperature")
        if temperature:
            mat.temperature = float(temperature)
        mat.depletable = (_get(el, "depletable") or "false").lower() == "true"
        volume = _get(el, "volume")
        if volume:
            mat.volume = float(volume)
        for sab in el.findall("sab"):
            sab_name = sab.get("name", "")
            if float(sab.get("fraction", 1.0)) != 1.0:
                warnings.append(f"material {name!r}: S(a,b) fraction for {sab_name} ignored")
            generic = THERMAL.get(sab_name)
            if generic is None:
                warnings.append(f"material {name!r}: S(a,b) {sab_name!r} has no generic name; "
                                "kept as is (exporters will ask for a profile mapping)")
            mat.thermal.append(generic or sab_name)
        if el.find("macroscopic") is not None:
            raise OpenMCImportError(f"material {name!r}: macroscopic (multigroup) data not supported")
        model.add(mat)
        out[mid] = mat.uid
    return out


# -- geometry -------------------------------------------------------------------------


def _surfaces(model: Model, root: ET.Element, warnings: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    taken: set[str] = set()
    for el in root.findall("surface"):
        sid = int(_get(el, "id") or 0)
        kind = _get(el, "type") or ""
        if kind not in KINDS:
            raise OpenMCImportError(f"surface {sid}: type {kind!r} not supported")
        values = _floats(_get(el, "coeffs"))
        params = KINDS[kind].params
        if len(values) != len(params):
            raise OpenMCImportError(f"surface {sid}: {kind} needs {len(params)} coefficients")
        boundary = _get(el, "boundary") or "transmission"
        if boundary == "periodic":
            warnings.append(f"surface {sid}: periodic boundary imported as reflective")
            boundary = "reflective"
        if boundary not in BOUNDARY_TYPES:
            raise OpenMCImportError(f"surface {sid}: boundary {boundary!r} not supported")
        if _get(el, "albedo"):
            warnings.append(f"surface {sid}: albedo ignored")
        name = _identifier(_get(el, "name"), f"s{sid}", taken)
        s = Surface(name=name, id=sid, kind=kind, coeffs=dict(zip(params, values, strict=True)),
                    boundary=boundary)
        model.add(s)
        out[sid] = s.uid
    return out


_REGION_TOKEN = re.compile(r"\s*(?:([()|~])|([+-]?\d+)|(\S))")


def _region(text: str, surfaces: dict[int, str], cell: str) -> Region | None:
    """OpenMC region text (``-1 2 | ~(3 -4)``) -> region with surface uids."""
    parts: list[str] = []
    for m in _REGION_TOKEN.finditer(text):
        op, number, bad = m.groups()
        if bad:
            raise OpenMCImportError(f"cell {cell}: unexpected {bad!r} in region {text!r}")
        if op:
            parts.append(op)
        elif number:
            sid = abs(int(number))
            if sid not in surfaces:
                raise OpenMCImportError(f"cell {cell}: region uses missing surface {sid}")
            parts.append(("-" if number.startswith("-") else "+") + surfaces[sid])
    return parse_region(" ".join(parts), lambda uid: uid)


def _geometry(model: Model, root: ET.Element, materials: dict[int, str],
              surfaces: dict[int, str], warnings: list[str]) -> None:
    cell_els = root.findall("cell")
    lattice_els = [*root.findall("lattice"), *root.findall("hex_lattice")]
    lattice_ids = {int(_get(el, "id") or 0) for el in lattice_els}
    universe_ids = {int(_get(c, "universe") or 0) for c in cell_els}
    for cell in cell_els:
        fill = _get(cell, "fill")
        if fill and int(fill) not in lattice_ids:
            universe_ids.add(int(fill))  # empty universes have no <cell> element
    for lattice in lattice_els:
        universe_ids.update(_ints(_get(lattice, "universes")))
        outer = _get(lattice, "outer")
        if outer is not None:
            universe_ids.add(int(outer))
    universe_ids = sorted(universe_ids)
    auto_root = model.root
    universes: dict[int, str] = {}
    for u in universe_ids:
        uni = Universe(name=f"universe {u}", id=u)
        model.universes[uni.uid] = uni
        universes[u] = uni.uid

    lattices: dict[int, str] = {}
    for el in root.findall("lattice"):
        lat = _rect_lattice(el, universes)
        model.lattices[lat.uid] = lat
        lattices[lat.id] = lat.uid  # type: ignore[index]
    for el in root.findall("hex_lattice"):
        lat = _hex_lattice(el, universes)
        model.lattices[lat.uid] = lat
        lattices[lat.id] = lat.uid  # type: ignore[index]

    filled: set[int] = set()
    for el in cell_els:
        cid = int(_get(el, "id") or 0)
        cell = Cell(name=_get(el, "name") or f"cell {cid}", id=cid)
        region = _get(el, "region")
        cell.region = _region(region, surfaces, str(cid)) if region else None
        fill, material = _get(el, "fill"), _get(el, "material")
        if fill is not None:
            fid = int(fill)
            if fid in lattices:
                cell.fill_kind, cell.fill = "lattice", lattices[fid]
            elif fid in universes:
                cell.fill_kind, cell.fill = "universe", universes[fid]
                filled.add(fid)
            else:
                raise OpenMCImportError(f"cell {cid}: fill {fid} is neither a universe nor a lattice")
            translation = _floats(_get(el, "translation"))
            if translation:
                cell.translation = (translation[0], translation[1], translation[2])
            rotation = _floats(_get(el, "rotation"))
            if len(rotation) == 9:
                raise OpenMCImportError(f"cell {cid}: rotation matrices are not supported "
                                   "(use three angles)")
            if rotation:
                cell.rotation = (rotation[0], rotation[1], rotation[2])
        elif material is not None and material != "void":
            ids = material.split()
            if len(ids) > 1:
                warnings.append(f"cell {cid}: distributed materials reduced to the first "
                                f"({ids[0]})")
            if ids[0] != "void":
                cell.fill_kind, cell.fill = "material", materials[int(ids[0])]
        temperature = _floats(_get(el, "temperature"))
        if temperature:
            if len(temperature) > 1:
                warnings.append(f"cell {cid}: distributed temperatures reduced to the first")
            cell.temperature = temperature[0]
        model.add(cell, universe=universes[int(_get(el, "universe") or 0)])

    for lat in model.lattices.values():
        for u in lat.all_universes():
            filled.add(model.universes[u].id)  # type: ignore[arg-type]
    roots = [u for u in universe_ids if u not in filled]
    if not roots:
        raise OpenMCImportError("no root universe (every universe is used as a fill)")
    if len(roots) > 1:
        root_id = 0 if 0 in roots else roots[0]
        warnings.append(f"several unreferenced universes {roots}; universe {root_id} is the root")
    else:
        root_id = roots[0]
    del model.universes[auto_root]
    model.root = universes[root_id]
    model.universes[model.root].name = "root"
    for u in roots:  # unreachable universes are dropped
        if u != root_id:
            _drop_universe(model, universes[u])


def _drop_universe(model: Model, uid: str) -> None:
    for c in model.universes.pop(uid).cells:
        del model.cells[c]


def _rect_lattice(el: ET.Element, universes: dict[int, str]) -> RectLattice:
    lid = int(_get(el, "id") or 0)
    dimension = _ints(_get(el, "dimension"))
    if len(dimension) != 2:
        raise OpenMCImportError(f"lattice {lid}: only 2D rectangular lattices are supported")
    nx, ny = dimension
    ids = _ints(_get(el, "universes"))
    if len(ids) != nx * ny:
        raise OpenMCImportError(f"lattice {lid}: expected {nx * ny} universes, found {len(ids)}")
    rows = [[universes[u] for u in ids[r * nx:(r + 1) * nx]] for r in range(ny)]
    lower_left, pitch = _floats(_get(el, "lower_left")), _floats(_get(el, "pitch"))
    outer = _get(el, "outer")
    return RectLattice(name=_get(el, "name") or f"lattice {lid}", id=lid,
                       lower_left=(lower_left[0], lower_left[1]), pitch=(pitch[0], pitch[1]),
                       universes=rows[::-1],  # XML: top row first; ours: bottom row first
                       outer=universes[int(outer)] if outer is not None else None)


def _hex_lattice(el: ET.Element, universes: dict[int, str]) -> HexLattice:
    """Port of ``openmc.HexLattice.from_xml_element`` for one axial level."""
    lid = int(_get(el, "id") or 0)
    n_rings = int(_get(el, "n_rings") or 0)
    if int(_get(el, "n_axial") or 1) != 1:
        raise OpenMCImportError(f"hex lattice {lid}: axial hex lattices are not supported")
    orientation = _get(el, "orientation") or "y"
    ids = _ints(_get(el, "universes"))
    rings: list[list[str]] = [[""] * max(6 * (n_rings - 1 - r), 1) for r in range(n_rings)]

    def place(a: int, b: int, uid: str) -> None:
        c = -a - b
        g = max(abs(a), abs(b), abs(c))
        if a >= 0:
            within = a if b >= 0 else 2 * g + c
        else:
            within = 3 * g - a if b <= 0 else 5 * g - c
        if orientation == "x" and g > 0:
            within = (within + 5 * g) % (6 * g)
        rings[n_rings - 1 - g][within] = uid

    def valid(a: int, b: int) -> bool:
        return max(abs(a), abs(b), abs(a + b)) < n_rings

    order: list[tuple[int, int]] = []
    if orientation == "y":
        x, alpha = 0, n_rings - 1
        while True:
            order.append((x, alpha))
            x, alpha = x + 2, alpha - 1
            if not valid(x, alpha):
                alpha += x - 1
                x = 1 - x
                if not valid(x, alpha):
                    x, alpha = x + 2, alpha - 1
                    if not valid(x, alpha):
                        break
    else:
        alpha, y = 1 - n_rings, n_rings - 1
        while True:
            order.append((alpha, y))
            alpha += 1
            if not valid(alpha, y):
                alpha, y = 1 - n_rings, y - 1
                if y == -n_rings:
                    break
                while not valid(alpha, y):
                    alpha += 1
    if len(order) != len(ids):
        raise OpenMCImportError(f"hex lattice {lid}: expected {len(order)} universes, "
                           f"found {len(ids)}")
    for (a, b), u in zip(order, ids, strict=True):
        place(a, b, universes[u])
    center, pitch = _floats(_get(el, "center")), _floats(_get(el, "pitch"))
    outer = _get(el, "outer")
    return HexLattice(name=_get(el, "name") or f"lattice {lid}", id=lid,
                      center=(center[0], center[1]), pitch=pitch[0], orientation=orientation,
                      rings=rings, outer=universes[int(outer)] if outer is not None else None)


# -- settings -------------------------------------------------------------------------


def _settings(model: Model, root: ET.Element, warnings: list[str]) -> None:
    st = model.settings
    mode = _get(root, "run_mode")
    if mode and mode != "eigenvalue":
        warnings.append(f"run mode {mode!r} imported as eigenvalue")
    for key in ("particles", "batches", "inactive"):
        value = _get(root, key)
        if value:
            setattr(st, key, int(value))
    sources = root.findall("source")
    if len(sources) > 1:
        warnings.append("several sources; only the first one's spatial box/point is used")
    space = sources[0].find("space") if sources else None
    if space is not None:
        kind = space.get("type")
        params = _floats(_get(space, "parameters"))
        if kind in ("box", "fission") and len(params) == 6:
            st.source_box = (params[0], params[1], params[2], params[3], params[4], params[5])
        elif kind == "point" and len(params) == 3:
            st.source_point = (params[0], params[1], params[2])
            st.source_box = None
        else:
            warnings.append(f"source space {kind!r} not supported; default source used")
    for key in ("temperature_default", "temperature_method"):
        if root.find(key) is not None:
            warnings.append(f"settings <{key}> ignored")
