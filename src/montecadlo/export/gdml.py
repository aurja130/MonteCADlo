"""Finite GDML 3.2 geometry from CSG cells and material compositions.

GDML has no infinite solids or transport boundary conditions.  Every universe is
clipped to a finite world, and each placement is specialised to its containing
cell; this also keeps daughters strictly inside their mother's CSG envelope.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from ..core import hexgrid
from ..core.model import Model, RectLattice
from ..core.nuclides import atomic_mass, element_mass, parse_name
from ..core.region import (
    Complement,
    Halfspace,
    Intersection,
    Region,
    Union,
    surfaces_in,
)
from ..core.surfaces import KINDS
from ..core.transform import rotation_matrix
from .base import (
    ExportResult,
    Issue,
    assign_ids,
    definition_order,
    hex_layout,
    num,
    prepare,
    unreachable_issues,
)
from .profiles import DEFAULT_PROFILE, DataProfile


class _Unsupported(ValueError):
    pass


def _ref(parent: ET.Element, tag: str, name: str) -> None:
    ET.SubElement(parent, tag, ref=name)

def _ellipsoid_parameters(c: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    q = np.array([[c["a"], c["d"] / 2, c["f"] / 2],
                  [c["d"] / 2, c["b"], c["e"] / 2],
                  [c["f"] / 2, c["e"] / 2, c["c"]]])
    eigenvalues, basis = np.linalg.eigh(q)
    if np.any(eigenvalues <= 0):
        return None
    center = -np.linalg.solve(q, np.array([c["g"], c["h"], c["j"]])) / 2
    scale = center @ q @ center - c["k"]
    if scale <= 0:
        return None
    if np.linalg.det(basis) < 0:
        basis[:, 0] *= -1
    return center, np.sqrt(scale / eigenvalues), basis


class _Builder:
    def __init__(self, model: Model, resolver, result: ExportResult):
        self.model, self.r, self.result = model, resolver, result
        self.doc = ET.Element("gdml", version="3.2.0")
        ET.SubElement(self.doc, "define")
        self.materials = ET.SubElement(self.doc, "materials")
        self.solids = ET.SubElement(self.doc, "solids")
        self.structure = ET.SubElement(self.doc, "structure")
        self.seq = 0
        self.vseq = 0
        self.solid_cache: dict[tuple, str] = {}
        self.surface_cache: dict[tuple[str, bytes, bytes], str] = {}
        self.labels: list[tuple[ET.Element, str]] = []
        self.void = "mcad_vacuum"
        self.half = self._world_half()
        self.world = self.primitive("box", x=2 * self.half, y=2 * self.half, z=2 * self.half)

    def _world_half(self) -> float:
        extent = 1.0
        for s in self.model.surfaces.values():
            c = {k: self.r(v) for k, v in s.coeffs.items()}
            extent = max(extent, KINDS[s.kind].extent(c))
            if s.kind == "quadric":
                ellipsoid = _ellipsoid_parameters(c)
                if ellipsoid is not None:
                    center, radii, basis = ellipsoid
                    extent = max(extent, float(np.max(np.abs(center) +
                                                       np.sqrt((basis * basis) @ (radii * radii)))))
        for lat in self.model.lattices.values():
            if isinstance(lat, RectLattice):
                x, y = (self.r(v) for v in lat.lower_left)
                px, py = (self.r(v) for v in lat.pitch)
                nx, ny = lat.shape
                extent = max(extent, abs(x), abs(y), abs(x + nx * px), abs(y + ny * py))
            else:
                x, y = (self.r(v) for v in lat.center)
                extent = max(extent, abs(x), abs(y)) + self.r(lat.pitch) * lat.num_rings
        return extent * 1.1 + 1.0

    def _name(self) -> str:
        self.seq += 1
        return f"mcad_s{self.seq}"

    def primitive(self, tag: str, **attrs: float) -> str:
        key = (tag, *attrs.items())
        if key not in self.solid_cache:
            name = self._name()
            attributes = {"name": name, "lunit": "cm", "aunit": "deg"}
            attributes.update({k: num(v) for k, v in attrs.items()})
            ET.SubElement(self.solids, tag, attributes)
            self.solid_cache[key] = name
        return self.solid_cache[key]

    def boolean(self, tag: str, first: str, second: str, position=(0., 0., 0.),
                angles=(0., 0., 0.)) -> str:
        name = self._name()
        elem = ET.SubElement(self.solids, tag, name=name)
        _ref(elem, "first", first)
        _ref(elem, "second", second)
        if any(position):
            ET.SubElement(elem, "position", {"name": self._name(), "unit": "cm",
                                             **dict(zip("xyz", (num(v) for v in position)))})
        if any(angles):
            ET.SubElement(elem, "rotation", {"name": self._name(), "unit": "deg",
                                             **dict(zip("xyz", (num(v) for v in angles)))})
        return name

    def intersect(self, a: str, b: str) -> str:
        return a if a == b else self.boolean("intersection", a, b)

    def subtract(self, a: str, b: str) -> str:
        return self.boolean("subtraction", a, b)

    def union(self, a: str, b: str) -> str:
        return self.boolean("union", a, b)

    def placed(self, solid: str, position, angles=(0., 0., 0.)) -> str:
        if not any(position) and not any(angles):
            return solid
        return self.boolean("intersection", self.world, solid, position, angles)

    @staticmethod
    def _orientation(axis: str) -> tuple[float, float, float]:
        return {"x": (0., 90., 0.), "y": (-90., 0., 0.), "z": (0., 0., 0.)}[axis]

    @staticmethod
    def _angles(r: np.ndarray) -> tuple[float, float, float]:
        """Euler X-Y-Z angles of the local-to-world rotation (including gimbal lock)."""
        theta = math.asin(max(-1., min(1., r[0, 2])))
        if abs(abs(r[0, 2]) - 1.) < 1e-12:
            phi = math.copysign(math.atan2(r[2, 1], r[1, 1]), theta)
            psi = 0.
        else:
            phi, psi = math.atan2(-r[1, 2], r[2, 2]), math.atan2(-r[0, 1], r[0, 0])
        return math.degrees(phi), math.degrees(theta), math.degrees(psi)

    def _plane(self, normal: np.ndarray, point: np.ndarray) -> str:
        """Negative half-space of n·(p-point), capped outside the world."""
        n = normal / np.linalg.norm(normal)
        phi = -math.degrees(math.atan2(n[1], n[2]))
        theta = math.degrees(math.asin(max(-1., min(1., n[0]))))
        block = self.primitive("box", x=8 * self.half, y=8 * self.half, z=8 * self.half)
        return self.placed(block, point - n * 4 * self.half, (phi, theta, 0.))

    def _surface(self, uid: str, matrix: np.ndarray, offset: np.ndarray) -> str:
        key = uid, matrix.tobytes(), offset.tobytes()
        if key not in self.surface_cache:
            self.surface_cache[key] = self._make_surface(uid, matrix, offset)
        return self.surface_cache[key]

    def _make_surface(self, uid: str, matrix: np.ndarray, offset: np.ndarray) -> str:
        s = self.model.surfaces[uid]
        c = {k: self.r(v) for k, v in s.coeffs.items()}
        kind = s.kind
        if kind in ("x-plane", "y-plane", "z-plane", "plane"):
            if kind == "plane":
                n = np.array([c[k] for k in "abc"])
                if not np.linalg.norm(n):
                    raise _Unsupported(f"surface {s.name!r}: plane normal is zero")
                p = n * (c["d"] / np.dot(n, n))
            else:
                axis = "xyz".index(kind[0])
                n = np.eye(3)[axis]
                p = n * c[kind[0] + "0"]
            return self._plane(matrix @ n, offset + matrix @ p)
        if kind == "quadric":
            ellipsoid_data = _ellipsoid_parameters(c)
            if ellipsoid_data is None:
                raise _Unsupported(f"surface {s.name!r}: non-ellipsoidal general quadric has no GDML solid")
            center, radii, basis = ellipsoid_data
            ellipsoid = self.primitive("ellipsoid", ax=radii[0], by=radii[1], cz=radii[2])
            return self.placed(ellipsoid, offset + matrix @ center, self._angles(matrix @ basis))
        center = np.array([c.get(k, 0.) for k in ("x0", "y0", "z0")])
        position = offset + matrix @ center
        if kind == "sphere":
            solid = self.primitive("orb", r=c["r"])
            orient = matrix
        else:
            axis = kind[0]
            local = rotation_matrix(self._orientation(axis)).T
            orient = matrix @ local
            if kind.endswith("-cone"):
                if c["r2"] <= 0:
                    raise _Unsupported(f"surface {s.name!r}: cone radius squared must be positive")
                length = 8 * self.half
                cone = self.primitive("cone", z=length, rmax1=0.,
                                      rmax2=math.sqrt(c["r2"]) * length, deltaphi=360.)
                forward = self.placed(cone, position + orient[:, 2] * length / 2,
                                      self._angles(orient))
                backward_rotation = orient @ np.diag((1., -1., -1.))
                backward = self.placed(cone, position - orient[:, 2] * length / 2,
                                       self._angles(backward_rotation))
                return self.union(forward, backward)
            if kind.endswith("-cylinder"):
                if c["r"] <= 0:
                    raise _Unsupported(f"surface {s.name!r}: radius must be positive")
                solid = self.primitive("tube", rmax=c["r"], z=8 * self.half,
                                       deltaphi=360.)
            elif kind.endswith("-torus"):
                if min(c["a"], c["b"], c["c"]) <= 0:
                    raise _Unsupported(f"surface {s.name!r}: torus radii must be positive")
                if not math.isclose(c["b"], c["c"], rel_tol=1e-12):
                    raise _Unsupported(f"surface {s.name!r}: elliptical torus has no GDML solid")
                solid = self.primitive("torus", rmin=0., rmax=c["b"], rtor=c["a"],
                                       startphi=0., deltaphi=360.)
            else:
                raise _Unsupported(f"surface {s.name!r}: no GDML equivalent")
        if kind == "sphere" and c["r"] <= 0:
            raise _Unsupported(f"surface {s.name!r}: radius must be positive")
        return self.placed(solid, position, self._angles(orient))

    def region(self, node: Region | None, matrix: np.ndarray, offset: np.ndarray) -> str:
        if node is None:
            return self.world
        if isinstance(node, Halfspace):
            solid = self._surface(node.surface, matrix, offset)
            return self.subtract(self.world, solid) if node.positive else solid
        if isinstance(node, Complement):
            return self.subtract(self.world, self.region(node.node, matrix, offset))
        if isinstance(node, (Intersection, Union)):
            parts = iter(node.nodes)
            solid = self.region(next(parts), matrix, offset)
            for child in parts:
                other = self.region(child, matrix, offset)
                solid = (self.intersect(solid, other) if isinstance(node, Intersection)
                         else self.union(solid, other))
            return solid

    def _materials(self) -> None:
        ET.SubElement(self.materials, "material", name=self.void).append(
            ET.Element("D", value="1e-25", unit="g/cm3"))
        # A vacuum material must still carry atomic composition in Geant4.
        vac = self.materials[-1]
        ET.SubElement(vac, "atom", value="1.00782503223", unit="g/mole")
        vac.set("Z", "1")
        used = {c.fill for c in self.model.cells.values() if c.fill_kind == "material"}
        isotopes: dict[str, ET.Element] = {}
        elements: dict[str, ET.Element] = {}
        for m in self.model.materials.values():
            if m.uid not in used:
                continue
            if not m.components:
                raise _Unsupported(f"material {m.name!r}: no components")
            weights: list[tuple[str, float, float]] = []
            for component in m.components:
                nuclide = parse_name(component.name)
                mass = element_mass(component.name) if nuclide.is_element else atomic_mass(component.name)
                amount = self.r(component.fraction)
                if amount <= 0:
                    raise _Unsupported(f"material {m.name!r}: fractions must be positive")
                weights.append((component.name, amount, mass))
                if nuclide.is_element:
                    if component.name not in elements:
                        e = ET.Element("element", name="mcad_e_" + component.name, Z=str(nuclide.z))
                        ET.SubElement(e, "atom", value=num(mass), unit="g/mole")
                        elements[component.name] = e
                elif component.name not in isotopes:
                    if nuclide.m:
                        self.result.issues.append(Issue("warning", f"{component.name}: GDML does not encode nuclear isomer states"))
                    e = ET.Element("isotope", name="mcad_i_" + component.name,
                                   Z=str(nuclide.z), N=str(nuclide.a))
                    ET.SubElement(e, "atom", value=num(mass), unit="g/mole")
                    isotopes[component.name] = e
            if m.fraction_type not in ("ao", "wo"):
                raise _Unsupported(f"material {m.name!r}: unknown fraction type {m.fraction_type!r}")
            weight_sum = sum(f * mass if m.fraction_type == "ao" else f for _, f, mass in weights)
            atom_sum = sum(f if m.fraction_type == "ao" else f / mass for _, f, mass in weights)
            if m.density_units == "atom/b-cm":
                density = self.r(m.density) * (weight_sum / atom_sum) * 1.66053906660
            elif m.density_units == "g/cm3":
                density = self.r(m.density)
            else:
                raise _Unsupported(f"material {m.name!r}: unknown density units {m.density_units!r}")
            if density <= 0:
                raise _Unsupported(f"material {m.name!r}: density must be positive")
            elem = ET.SubElement(self.materials, "material", name="mcad_m_" + m.uid)
            if m.temperature is not None:
                ET.SubElement(elem, "T", value=num(self.r(m.temperature)), unit="K")
            ET.SubElement(elem, "D", value=num(density), unit="g/cm3")
            combined: dict[str, float] = {}
            for name, f, mass in weights:
                combined[name] = combined.get(name, 0.) + (f * mass if m.fraction_type == "ao" else f) / weight_sum
            for name, fraction in combined.items():
                _ref_name = ("mcad_e_" if name.isalpha() else "mcad_el_") + name
                ET.SubElement(elem, "fraction", n=num(fraction), ref=_ref_name)
            if m.thermal:
                self.result.issues.append(Issue("warning", f"material {m.name!r}: thermal scattering data cannot be encoded in GDML", m.uid))
        for isotope in isotopes.values():
            self.materials.insert(0, isotope)
        for name, isotope in isotopes.items():
            e = ET.Element("element", name="mcad_el_" + name)
            ET.SubElement(e, "fraction", ref="mcad_i_" + name, n="1")
            self.materials.insert(len(isotopes), e)
        for element in elements.values():
            self.materials.insert(len(isotopes), element)

    def _volume(self, parent: ET.Element | None, solid: str, material: str, label: str) -> ET.Element:
        self.vseq += 1
        name = f"mcad_v{self.vseq}"
        volume = ET.SubElement(self.structure, "volume", name=name)
        _ref(volume, "materialref", material)
        _ref(volume, "solidref", solid)
        if parent is not None:
            phys = ET.SubElement(parent, "physvol", name=f"mcad_p{self.vseq}")
            _ref(phys, "volumeref", name)
        self.labels.append((volume, label))
        return volume

    def _universe(self, uid: str, mother: ET.Element, envelope: str,
                  matrix: np.ndarray, offset: np.ndarray) -> None:
        occupied: str | None = None
        for cid in self.model.universes[uid].cells:
            cell = self.model.cells[cid]
            region = self.region(cell.region, matrix, offset)
            solid = self.intersect(envelope, region)
            if occupied is not None:
                solid = self.subtract(solid, occupied)
            # Earlier cells win, including regions whose fills are undefined.
            occupied = region if occupied is None else self.union(occupied, region)
            material = "mcad_m_" + (cell.fill or "") if cell.fill_kind == "material" else self.void
            volume = self._volume(mother, solid, material, cell.name)
            if cell.fill_kind not in ("universe", "lattice"):
                continue
            t = np.array([self.r(v) for v in cell.translation]) if cell.translation else np.zeros(3)
            angles = [self.r(v) for v in cell.rotation] if cell.rotation else (0., 0., 0.)
            moved = matrix @ rotation_matrix(angles).T
            shifted = offset + matrix @ t
            if cell.fill_kind == "universe":
                self._universe(cell.fill or "", volume, solid, moved, shifted)
            else:
                self._lattice(cell.fill or "", volume, solid, moved, shifted)

    def _lattice(self, uid: str, mother: ET.Element, envelope: str,
                 matrix: np.ndarray, offset: np.ndarray) -> None:
        lat = self.model.lattices[uid]
        # Corners of the finite world, mapped back into lattice coordinates.
        corners = np.array([(x, y, z) for x in (-self.half, self.half)
                            for y in (-self.half, self.half) for z in (-self.half, self.half)])
        local = (corners - offset) @ matrix
        if isinstance(lat, RectLattice):
            ll = np.array([self.r(v) for v in lat.lower_left])
            pitch = np.array([self.r(v) for v in lat.pitch])
            uv = (local[:, :2] - ll) / pitch
            low = np.floor(uv.min(axis=0)).astype(int) - 1
            high = np.floor(uv.max(axis=0)).astype(int) + 1
            nx, ny = lat.shape
            if lat.outer is None:
                low = np.maximum(low, 0)
                high = np.minimum(high, (nx - 1, ny - 1))
            if np.prod(np.maximum(high - low + 1, 0)) > 10000:
                raise _Unsupported(f"lattice {lat.name!r}: too many finite GDML placements")
            entries = []
            for iy in range(low[1], high[1] + 1):
                for ix in range(low[0], high[0] + 1):
                    target = lat.universes[iy][ix] if 0 <= ix < nx and 0 <= iy < ny else lat.outer
                    if target:
                        center = ll + (np.array((ix, iy)) + 0.5) * pitch
                        entries.append((target, center, (ix, iy), pitch))
        else:
            p = self.r(lat.pitch)
            center = np.array([self.r(v) for v in lat.center])
            e1, e2 = hexgrid.basis(lat.orientation, p)
            inverse = np.linalg.inv(np.column_stack((e1, e2)))
            coords = (local[:, :2] - center) @ inverse.T
            low = np.floor(coords.min(axis=0)).astype(int) - 2
            high = np.ceil(coords.max(axis=0)).astype(int) + 2
            layout = hex_layout(lat)
            if lat.outer is None:
                n = lat.num_rings - 1
                low = np.maximum(low, -n)
                high = np.minimum(high, n)
            if np.prod(np.maximum(high - low + 1, 0)) > 10000:
                raise _Unsupported(f"lattice {lat.name!r}: too many finite GDML placements")
            entries = []
            for a in range(low[0], high[0] + 1):
                for b in range(low[1], high[1] + 1):
                    target = layout.get((a, b), lat.outer)
                    if target:
                        entries.append((target, center + a * e1 + b * e2, (a, b), p))
        for target, center, index, size in entries:
            local_center = np.array([center[0], center[1], 0.])
            global_center = offset + matrix @ local_center
            if isinstance(lat, RectLattice):
                box = self.primitive("box", x=size[0], y=size[1], z=8 * self.half)
                tile = self.placed(box, global_center, self._angles(matrix))
            else:
                tile = self.world
                angle = 90 if lat.orientation == "y" else 0
                for i in range(6):
                    theta = math.radians(angle + 60 * i)
                    n = np.array([math.cos(theta), math.sin(theta), 0.])
                    face = global_center + matrix @ (n * (size / 2))
                    tile = self.intersect(tile, self._plane(matrix @ n, face))
            clipped = self.intersect(envelope, tile)
            # Tiles themselves are the lattice's physical daughter envelopes.
            volume = self._volume(mother, clipped, self.void, f"{lat.name}[{index[0]},{index[1]}]")
            self._universe(target, volume, clipped, matrix, global_center)

    def build(self) -> str:
        self._materials()
        root = self._volume(None, self.world, self.void, "world")
        self._universe(self.model.root, root, self.world, np.eye(3), np.zeros(3))
        for volume, label in self.labels:
            ET.SubElement(volume, "auxiliary", auxtype="montecadlo.cell", auxvalue=label)
        # GDML readers resolve daughter references as they read the structure.
        self.structure[:] = reversed(self.structure)
        setup = ET.SubElement(self.doc, "setup", name="Default", version="1.0")
        _ref(setup, "world", root.attrib["name"])
        ET.indent(self.doc, space="  ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(self.doc, encoding="unicode") + "\n"


class GDMLExporter:
    key = "gdml"
    label = "GEANT4 (GDML)"
    filename = "model.gdml"

    def export(self, model: Model, profile: DataProfile = DEFAULT_PROFILE) -> ExportResult:
        result = ExportResult()
        resolver = prepare(model, result)
        if resolver is None:
            return result
        order = definition_order(model)
        result.issues.extend(unreachable_issues(model, order))
        assign_ids(model.surfaces.values(), result)
        assign_ids(model.materials.values(), result)
        assign_ids(model.cells.values(), result)
        assign_ids((model.universes[u] if kind == "universe" else model.lattices[u]
                    for kind, u in order), result)
        if not result.ok:
            return result
        for s in model.surfaces.values():
            if s.boundary not in ("transmission", "vacuum") and any(
                    s.uid in set(surfaces_in(c.region)) for c in model.cells.values()):
                result.issues.append(Issue("warning", f"surface {s.name!r}: GDML cannot encode {s.boundary} transport boundary conditions", s.uid))
        result.issues.append(Issue("warning", "GDML clips infinite geometry to a finite world; z boundaries of 2D models are artificial"))
        try:
            result.files[self.filename] = _Builder(model, resolver, result).build()
        except (ValueError, KeyError) as exc:
            result.issues.append(Issue("error", str(exc)))
        return result
