"""MCNP exporter (MCNP6 input deck, 80-column cards)."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from ..core import hexgrid
from ..core.expr import Resolver
from ..core.model import Cell, HexLattice, Lattice, Material, Model, RectLattice
from ..core.nuclides import expand_element, parse_name
from ..core.region import Complement, Halfspace, Union, without_complements
from ..core.surfaces import QUADRIC_PARAMS
from ..core.transform import rotation_matrix
from .base import (DEFAULT_PROFILE, DataProfile, ExportResult, Issue, assign_ids,
                   boundary_halfspaces, csg_text, definition_order, hex_layout, num, prepare,
                   unreachable_issues)

BOLTZMANN_MEV_PER_K = 8.617333262e-11
LINE = 80
INDENT = "     "  # continuation lines start with five blanks


def _card(tokens: Iterable[str]) -> list[str]:
    """Wrap tokens into lines of at most 80 columns using blank-prefixed continuation."""
    lines: list[str] = []
    current = ""
    for tok in tokens:
        candidate = f"{current} {tok}" if current.strip() else current + tok
        if len(candidate) > LINE and current.strip():
            lines.append(current)
            current = INDENT + tok
        else:
            current = candidate
    lines.append(current)
    return lines


def _surface(kind: str, c: dict[str, float]) -> list[str]:
    match kind:
        case "x-plane":
            return ["px", num(c["x0"])]
        case "y-plane":
            return ["py", num(c["y0"])]
        case "z-plane":
            return ["pz", num(c["z0"])]
        case "plane":
            return ["p", *(num(c[k]) for k in "abcd")]
        case "x-cylinder" | "y-cylinder" | "z-cylinder":
            axis = kind[0]
            u, v = [k for k in ("x0", "y0", "z0") if k[0] != axis]
            if c[u] == 0 and c[v] == 0:
                return [f"c{axis}", num(c["r"])]
            return [f"c/{axis}", num(c[u]), num(c[v]), num(c["r"])]
        case "sphere":
            if c["x0"] == c["y0"] == c["z0"] == 0:
                return ["so", num(c["r"])]
            return ["s", num(c["x0"]), num(c["y0"]), num(c["z0"]), num(c["r"])]
        case "x-cone" | "y-cone" | "z-cone":
            axis = kind[0]
            others = [k for k in ("x0", "y0", "z0") if k[0] != axis]
            if all(c[k] == 0 for k in others):
                return [f"k{axis}", num(c[f"{axis}0"]), num(c["r2"])]
            return [f"k/{axis}", num(c["x0"]), num(c["y0"]), num(c["z0"]), num(c["r2"])]
        case "quadric":
            return ["gq", *(num(c[k]) for k in QUADRIC_PARAMS)]
        case "x-torus" | "y-torus" | "z-torus":
            return [f"t{kind[0]}", *(num(c[k]) for k in ("x0", "y0", "z0", "a", "b", "c"))]
    raise ValueError(kind)


def _zaid(nuclide: str, suffix: str) -> str:
    n = parse_name(nuclide)
    za = n.z * 1000 + (n.a or 0) + (300 + 100 * n.m if n.m else 0)
    return f"{za}{suffix}"


class MCNPExporter:
    key = "mcnp"
    label = "MCNP6"
    filename = "input.mcnp"

    def export(self, model: Model, profile: DataProfile = DEFAULT_PROFILE) -> ExportResult:
        result = ExportResult()
        r = prepare(model, result)
        if r is None:
            return result
        issues = result.issues
        order = definition_order(model)
        issues += unreachable_issues(model, order)

        mat_ids = assign_ids(model.materials.values(), result)
        surf_ids = assign_ids(model.surfaces.values(), result)
        cell_ids = assign_ids(model.cells.values(), result)
        uni_ids = assign_ids([model.universes[u] if k == "universe" else model.lattices[u]
                              for k, u in order if u != model.root], result)
        uni_ids[model.root] = 0
        names = {u: str(i) for u, i in surf_ids.items()}
        next_cell = max(cell_ids.values(), default=0) + 1
        next_surf = max(surf_ids.values(), default=0) + 1

        surface_cards: list[list[str]] = []
        for uid, s in model.surfaces.items():
            prefix = {"reflective": "*", "white": "+"}.get(s.boundary, "")
            coeffs = {k: r(v) for k, v in s.coeffs.items()}
            surface_cards.append(_card([f"{prefix}{surf_ids[uid]}", *_surface(s.kind, coeffs)]
                                       + [f"$ {s.name}"]))

        def new_surface(tokens: list[str], comment: str) -> str:
            nonlocal next_surf
            sid = str(next_surf)
            next_surf += 1
            surface_cards.append(_card([sid, *tokens, f"$ {comment}"]))
            return sid

        everywhere_text = ""

        def everywhere() -> str:
            """Region text covering all space (MCNP cells need at least one surface)."""
            nonlocal everywhere_text
            if not everywhere_text:
                sid = new_surface(["so", "1e10"], "helper: both sides = everywhere")
                everywhere_text = f"-{sid} : {sid}"
            return everywhere_text

        cell_cards: list[list[str]] = [["c " + "-" * 40]]
        root_regions = []
        root_everywhere = False
        for kind, uid in order:
            if kind == "lattice":
                lat = model.lattices[uid]
                if isinstance(lat, RectLattice) and lat.outer:
                    issues.append(Issue("warning", f"lattice {lat.name!r}: MCNP fills only the "
                                        "array; positions beyond it are undefined", uid))
                cell_cards.append([f"c Lattice {lat.name!r} (u={uni_ids[uid]})"])
                cell_cards.append(self._lattice(lat, next_cell, uni_ids, r, new_surface))
                next_cell += 1
                continue
            u = model.universes[uid]
            cell_cards.append([f"c Universe {u.name!r} (u={uni_ids[uid]})"])
            for c_uid in u.cells:
                c = model.cells[c_uid]
                if uid == model.root:
                    if c.region is None:
                        root_everywhere = True
                    else:
                        root_regions.append(c.region)
                region = (csg_text(without_complements(c.region), names) if c.region is not None
                          else everywhere())
                tokens = [str(cell_ids[c_uid]), *self._fill_material(c, model, mat_ids, r),
                          region]
                if uid != model.root:
                    tokens.append(f"u={uni_ids[uid]}")
                tokens += self._fill(c, model, uni_ids, r)
                temperature = c.temperature
                if temperature is None and c.fill_kind == "material" and c.fill:
                    temperature = model.materials[c.fill].temperature
                if temperature is not None:
                    tokens.append(f"tmp={BOLTZMANN_MEV_PER_K * r(temperature):.6e}")
                tokens += ["imp:n=1", f"$ {c.name}"]
                cell_cards.append(_card(tokens))
        if not root_everywhere:
            inner = boundary_halfspaces(model, "MCNP", issues)
            if inner:  # the usual case: beyond the boundary-condition surfaces
                outside = Union(tuple(Halfspace(h.surface, not h.positive) for h in inner))
                comment = "c Graveyard: beyond the boundary surfaces"
            else:
                outside = without_complements(Complement(Union(tuple(root_regions))))
                comment = "c Graveyard: everything outside the root cells"
            cell_cards.append([comment])
            cell_cards.append(_card([str(next_cell), "0", csg_text(outside, names), "imp:n=0"]))

        data: list[str] = ["mode n"]
        for uid, m in model.materials.items():
            data += self._material(m, mat_ids[uid], profile, r, result)
        st = model.settings
        data += _card(["kcode", str(st.particles), "1.0", str(st.inactive), str(st.batches)])
        if st.source_box is not None:
            b = [r(v) for v in st.source_box]
            data += ["sdef x=d1 y=d2 z=d3"]
            for i in range(3):
                data += [f"si{i + 1} {num(b[i])} {num(b[i + 3])}", f"sp{i + 1} 0 1"]
        else:
            data += _card(["ksrc", *(num(r(v)) for v in st.source_point)])

        title = f"{model.name} -- generated by MonteCADlo"[:LINE]
        lines = [title]
        for card in cell_cards:
            lines += card
        lines.append("")
        for card in surface_cards:
            lines += card
        lines.append("")
        lines += data
        result.files[self.filename] = "\n".join(lines) + "\n"
        return result

    # -- helpers ------------------------------------------------------------------

    @staticmethod
    def _fill_material(c: Cell, model: Model, mat_ids: dict[str, int], r: Resolver) -> list[str]:
        if c.fill_kind != "material" or not c.fill:
            return ["0"]
        m = model.materials[c.fill]
        sign = -1.0 if m.density_units == "g/cm3" else 1.0
        return [str(mat_ids[c.fill]), num(sign * r(m.density))]

    @staticmethod
    def _fill(c: Cell, model: Model, uni_ids: dict[str, int], r: Resolver) -> list[str]:
        """``fill=U`` plus a transformation in parentheses when needed.

        Our fill mapping is ``u = M (p - t)``; MCNP's is ``p = O + B u`` with the nine
        cosines listed column by column of B (xx' yx' zx' xy' ...). Hence B = Mᵀ, the cosines
        are M row by row, and O = t. Lattice universes are additionally offset so that
        element [0,0,0] sits at their origin (see :meth:`_lattice`): O = t + Mᵀ·offset.
        """
        if c.fill_kind not in ("universe", "lattice") or not c.fill:
            return []
        t = np.array([r(v) for v in c.translation] if c.translation else [0.0, 0.0, 0.0])
        angles = [r(v) for v in c.rotation] if c.rotation else [0.0, 0.0, 0.0]
        m = rotation_matrix(angles) if any(angles) else None
        offset = np.zeros(3)
        if c.fill_kind == "lattice":
            lat = model.lattices[c.fill]
            if isinstance(lat, HexLattice):
                offset[:2] = r(lat.center[0]), r(lat.center[1])
            else:
                px, py = (r(v) for v in lat.pitch)
                offset[:2] = r(lat.lower_left[0]) + px / 2, r(lat.lower_left[1]) + py / 2
        origin = t + (m.T @ offset if m is not None else offset)
        values = [*origin, *(m.flatten() if m is not None else [])]
        if not any(values):
            return [f"fill={uni_ids[c.fill]}"]
        words = [num(v) for v in values]
        return [f"fill={uni_ids[c.fill]}", f"({words[0]}", *words[1:-1], f"{words[-1]})"]

    @staticmethod
    def _lattice(lat: Lattice, cell_id: int, uni_ids: dict[str, int], r: Resolver,
                 new_surface) -> list[str]:
        """The lattice cell: element [0,0,0] centred at the origin of the lattice universe.

        MCNP puts element [1,0,0] beyond the first listed surface, [-1,0,0] beyond the
        second, then [0,1,0], [0,-1,0], and for hexagonal prisms [-1,1,0], [1,-1,0].
        """
        own = uni_ids[lat.uid]
        if isinstance(lat, HexLattice):
            p = r(lat.pitch)
            e1, e2 = hexgrid.basis(lat.orientation, 1.0)
            region = []
            for d in (e1, -e1, e2, -e2, e2 - e1, e1 - e2):
                n = d / math.hypot(*d)
                n = np.where(np.abs(n) < 1e-12, 0.0, n) + 0.0  # no 6e-17 or -0.0
                sid = new_surface(["p", num(n[0]), num(n[1]), "0", num(p / 2)],
                                  f"{lat.name} element face")
                region.append(f"-{sid}")
            c = lat.num_rings - 1
            layout = hex_layout(lat)
            filler = uni_ids[lat.outer] if lat.outer else own  # own number: empty element
            fill = [str(uni_ids[layout[(i, j)]]) if (i, j) in layout else str(filler)
                    for j in range(-c, c + 1) for i in range(-c, c + 1)]
            ranges = [f"fill={-c}:{c}", f"{-c}:{c}", "0:0"]
            lat_type = "lat=2"
        else:
            px, py = (r(v) for v in lat.pitch)
            faces = (("px", px / 2), ("px", -px / 2), ("py", py / 2), ("py", -py / 2))
            region = []
            for k, (kind, pos) in enumerate(faces):
                sid = new_surface([kind, num(pos)], f"{lat.name} element face")
                region.append(f"-{sid}" if k % 2 == 0 else sid)
            nx, ny = lat.shape
            fill = [str(uni_ids[u]) for row in lat.universes for u in row]
            ranges = [f"fill=0:{nx - 1}", f"0:{ny - 1}", "0:0"]
            lat_type = "lat=1"
        return _card([str(cell_id), "0", *region, lat_type, f"u={own}", "imp:n=1",
                      *ranges, *fill])

    @staticmethod
    def _material(m: Material, mid: int, profile: DataProfile, r: Resolver,
                  result: ExportResult) -> list[str]:
        sign = 1.0 if m.fraction_type == "ao" else -1.0
        tokens = [f"m{mid}"]
        for comp in m.components:
            frac = r(comp.fraction)
            try:
                parsed = parse_name(comp.name)
                if parsed.is_element and comp.name not in profile.mcnp_natural:
                    pairs = expand_element(comp.name, frac, m.fraction_type)
                else:
                    pairs = [(comp.name, frac)]
                tokens += [f"{_zaid(n, profile.mcnp_suffix)} {num(sign * f)}" for n, f in pairs]
            except ValueError as exc:
                result.issues.append(Issue("error", f"material {m.name!r}: {exc}", m.uid))
        lines = [f"c Material {m.name!r}"]
        lines += [tokens[0]] + [INDENT + t for t in tokens[1:]]
        tables = []
        for t in m.thermal:
            table = profile.mcnp_thermal.get(t)
            if table is None:
                result.issues.append(Issue("error", f"material {m.name!r}: no MCNP S(a,b) table "
                                           f"for {t!r} in profile {profile.name!r}", m.uid))
            else:
                tables.append(table)
        if tables:
            lines += _card([f"mt{mid}", *tables])
        return lines
