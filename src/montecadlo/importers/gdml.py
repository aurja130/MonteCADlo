"""Read GDML 3.2 analytic CSG and physical-volume placements into the core model."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.expr import Expr, Resolver
from ..core.model import Cell, Component, Material, Model, Surface, Universe
from ..core.nuclides import _data
from ..core.region import Complement, Halfspace, Intersection, Region, Union
from ..core.transform import move_surface, rotation_matrix


class GDMLImportError(ValueError):
    """An input construct cannot be represented without changing the geometry."""


_LENGTH = {"nm": 1e-7, "um": 1e-4, "micrometer": 1e-4, "mm": 0.1,
           "cm": 1.0, "m": 100.0}
_ANGLE = {"deg": 1.0, "degree": 1.0, "rad": 180 / math.pi, "radian": 180 / math.pi,
          "mrad": 0.18 / math.pi}
_DENSITY = {"g/cm3": 1.0, "mg/cm3": 0.001, "kg/m3": 0.001}
_MASS = {"g/mole": 1.0, "g/mol": 1.0, "kg/mole": 1000.0, "kg/mol": 1000.0}
_SOLIDS = {"box", "tube", "sphere", "orb", "cone", "torus", "ellipsoid",
           "union", "intersection", "subtraction"}
_SYMBOLS = {int(z): symbol for symbol, z in _data()["atomic_number"].items()}


def _and(*nodes: Region) -> Region:
    return nodes[0] if len(nodes) == 1 else Intersection(nodes)


def _or(nodes: list[Region]) -> Region:
    return nodes[0] if len(nodes) == 1 else Union(tuple(nodes))


def _location(el: ET.Element) -> str:
    return f"<{el.tag} name={el.get('name', '?')!r}>"


class _Reader:
    def __init__(self, root: ET.Element):
        self.root = root
        self.model = Model(name=root.get("name", "GDML model"))
        self.warnings: list[str] = []
        self.resolver = Resolver({})
        self.definitions: dict[str, ET.Element] = {}
        self.solids: dict[str, ET.Element] = {}
        self.volumes: dict[str, ET.Element] = {}
        self.vacuum: set[str] = set()
        self.materials: dict[str, str] = {}
        self.solid_regions: dict[str, Region] = {}
        self.solid_visiting: set[str] = set()
        self.volume_visiting: set[str] = set()
        self.volume_universes: dict[str, str] = {}
        self.moved_surfaces: dict[tuple[str, tuple[float, ...], tuple[float, ...]], str] = {}
        self.species_masses: dict[str, float] = {}
        self.serial = 0
        for section in root.findall("define") + [s for parent in (root.find("materials"), root.find("solids"))
                                                      if parent is not None for s in parent.findall("define")]:
            for el in section:
                name = el.get("name")
                if name:
                    if name in self.definitions:
                        raise GDMLImportError(f"{_location(el)}: duplicate definition {name!r}")
                    self.definitions[name] = el
        parameters = {name: el.get("value", el.text or "") for name, el in self.definitions.items()
                      if el.tag in ("constant", "variable", "quantity", "expression")}
        try:
            self.resolver = Resolver(parameters)
        except ValueError as exc:
            raise GDMLImportError(f"<define>: {exc}") from exc
        for tag, dest in (("solids", self.solids), ("structure", self.volumes)):
            section = root.find(tag)
            if section is None:
                raise GDMLImportError(f"<gdml>: missing <{tag}>")
            for el in section:
                if tag == "structure" and el.tag != "volume":
                    raise GDMLImportError(f"{_location(el)}: unsupported structure element")
                if el.tag == "define":
                    continue
                name = el.get("name")
                if not name or name in dest:
                    raise GDMLImportError(f"{_location(el)}: missing or duplicate name")
                if tag == "solids" and el.tag not in _SOLIDS:
                    raise GDMLImportError(f"{_location(el)}: unsupported solid <{el.tag}>")
                dest[name] = el

    def number(self, el: ET.Element, key: str, default: str | None = None) -> float:
        text = el.get(key, default)
        if text is None:
            raise GDMLImportError(f"{_location(el)}: missing {key!r}")
        try:
            value = self.resolver(text)
        except (ValueError, ArithmeticError, OverflowError) as exc:
            raise GDMLImportError(f"{_location(el)} {key}={text!r}: {exc}") from exc
        if not math.isfinite(value):
            raise GDMLImportError(f"{_location(el)} {key}={text!r}: non-finite value")
        return value

    def scaled(self, el: ET.Element, key: str, units: dict[str, float],
               default_unit: str, default: str | None = None, unit_key: str = "unit") -> float:
        unit = el.get(unit_key, default_unit)
        if unit not in units:
            raise GDMLImportError(f"{_location(el)}: unsupported {unit_key} {unit!r}")
        return self.number(el, key, default) * units[unit]

    @staticmethod
    def reference(el: ET.Element, tag: str) -> str:
        ref = el.find(tag)
        if ref is None or not ref.get("ref"):
            raise GDMLImportError(f"{_location(el)}: missing <{tag} ref=...>")
        return ref.get("ref", "")

    def transform(self, el: ET.Element, prefix: str = "") -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        translation = (0.0, 0.0, 0.0)
        rotation = (0.0, 0.0, 0.0)
        for kind, units, default_unit in (("position", _LENGTH, "mm"),
                                          ("rotation", _ANGLE, "rad")):
            child = el.find(prefix + kind)
            ref = el.find(prefix + kind + "ref")
            if child is not None and ref is not None:
                raise GDMLImportError(f"{_location(el)}: both {prefix + kind} and reference")
            if ref is not None:
                name = self.reference(el, prefix + kind + "ref")
                child = self.definitions.get(name)
                if child is None or child.tag != kind:
                    raise GDMLImportError(f"{_location(el)}: unknown {kind} {name!r}")
            if child is not None:
                values = (self.scaled(child, "x", units, default_unit, "0"),
                          self.scaled(child, "y", units, default_unit, "0"),
                          self.scaled(child, "z", units, default_unit, "0"))
                if kind == "position":
                    translation = values
                else:
                    rotation = values
        return translation, rotation

    def surface(self, label: str, kind: str, **coeffs: float) -> Region:
        self.serial += 1
        values: dict[str, Expr] = dict(coeffs)
        surf = self.model.add(Surface(name=f"{label}_{self.serial}", kind=kind, coeffs=values))
        return Halfspace(surf.uid, False)

    def plane_bounds(self, label: str, axis: str, low: float, high: float) -> Region:
        if low >= high:
            raise GDMLImportError(f"{label}: nonpositive solid dimension")
        return _and(Complement(self.surface(label, axis + "-plane", **{axis + "0": low})),
                    self.surface(label, axis + "-plane", **{axis + "0": high}))

    def _solid(self, name: str) -> Region:
        if name in self.solid_regions:
            return self.solid_regions[name]
        el = self.solids.get(name)
        if el is None:
            raise GDMLImportError(f"<solidref ref={name!r}>: unknown solid")
        if name in self.solid_visiting:
            raise GDMLImportError(f"{_location(el)}: circular solid reference")
        self.solid_visiting.add(name)
        try:
            region = self._make_solid(el)
            self.solid_regions[name] = region
            return region
        finally:
            self.solid_visiting.remove(name)

    def _make_solid(self, el: ET.Element) -> Region:
        tag, label = el.tag, _location(el)
        length = lambda k, d=None: self.scaled(el, k, _LENGTH, "mm", d, "lunit")
        angle = lambda k, d=None: self.scaled(el, k, _ANGLE, "rad", d, "aunit")
        if tag == "box":
            dims = [length(k) for k in "xyz"]
            return _and(*(self.plane_bounds(label, axis, -size / 2, size / 2)
                          for axis, size in zip("xyz", dims)))
        if tag in ("tube", "sphere", "orb", "cone", "torus", "ellipsoid"):
            if tag in ("tube", "cone", "torus", "sphere") and (
                    not math.isclose(angle("deltaphi"), 360, abs_tol=1e-8)
                    or not math.isclose(angle("startphi", "0") % 360, 0, abs_tol=1e-8)):
                raise GDMLImportError(f"{label}: partial azimuth is unsupported")
            if tag == "sphere" and (not math.isclose(angle("starttheta", "0"), 0, abs_tol=1e-8)
                                    or not math.isclose(angle("deltatheta"), 180, abs_tol=1e-8)):
                raise GDMLImportError(f"{label}: partial polar sphere is unsupported")
            if tag in ("tube", "cone"):
                z = length("z")
                axial = self.plane_bounds(label, "z", -z / 2, z / 2)
                if tag == "tube":
                    outer_radius, inner = length("rmax"), length("rmin", "0")
                    if outer_radius <= 0 or inner < 0 or inner >= outer_radius:
                        raise GDMLImportError(f"{label}: invalid tube radii")
                    outer = self.surface(label, "z-cylinder", r=outer_radius)
                    region = _and(axial, outer)
                    return _and(region, Complement(self.surface(label, "z-cylinder", r=inner))) if inner else region
                r1, r2 = length("rmax1"), length("rmax2")
                i1, i2 = length("rmin1", "0"), length("rmin2", "0")
                if min(r1, r2, i1, i2) < 0 or max(i1 - r1, i2 - r2) > 0 or i1 == r1 and i2 == r2:
                    raise GDMLImportError(f"{label}: invalid cone radii")
                def frustum(bottom: float, top: float) -> Region | None:
                    if bottom == top:
                        return self.surface(label, "z-cylinder", r=top) if top else None
                    slope = (top - bottom) / z
                    tip = -z / 2 - bottom / slope
                    cone = self.surface(label, "z-cone", z0=tip, r2=slope * slope)
                    cap = self.surface(label, "z-plane", z0=tip)
                    return _and(cone, Complement(cap) if slope > 0 else cap)
                outer = frustum(r1, r2)
                inner = frustum(i1, i2) if i1 or i2 else None
                if outer is None:
                    raise GDMLImportError(f"{label}: zero-volume cone")
                return _and(axial, outer, Complement(inner)) if inner else _and(axial, outer)
            if tag in ("sphere", "orb"):
                radius = length("r" if tag == "orb" else "rmax")
                if radius <= 0:
                    raise GDMLImportError(f"{label}: invalid sphere radius")
                region = self.surface(label, "sphere", r=radius)
                if tag == "sphere":
                    inner = length("rmin", "0")
                    if inner < 0 or inner >= radius:
                        raise GDMLImportError(f"{label}: invalid sphere inner radius")
                    if inner:
                        region = _and(region, Complement(self.surface(label, "sphere", r=inner)))
                return region
            if tag == "torus":
                major, outer, inner = length("rtor"), length("rmax"), length("rmin")
                if major <= 0 or outer <= 0 or inner < 0 or inner >= outer:
                    raise GDMLImportError(f"{label}: invalid torus radii")
                region = self.surface(label, "z-torus", a=major, b=outer, c=outer)
                return _and(region, Complement(self.surface(label, "z-torus", a=major, b=inner, c=inner))) if inner else region
            axes = [length(k) for k in ("ax", "by", "cz")]
            if min(axes) <= 0:
                raise GDMLImportError(f"{label}: invalid ellipsoid axes")
            cz = axes[2]
            low, high = length("zcut1", "-1000000"), length("zcut2", "1000000")
            if low >= high:
                raise GDMLImportError(f"{label}: invalid ellipsoid cuts")
            region = self.surface(label, "quadric", a=1 / axes[0] ** 2, b=1 / axes[1] ** 2,
                                  c=1 / cz ** 2, k=-1)
            if low > -cz:
                region = _and(region, Complement(self.surface(label, "z-plane", z0=low)))
            if high < cz:
                region = _and(region, self.surface(label, "z-plane", z0=high))
            return region
        if tag in ("union", "intersection", "subtraction"):
            first = self._solid(self.reference(el, "first"))
            second = self._solid(self.reference(el, "second"))
            if el.find("firstposition") is not None or el.find("firstpositionref") is not None or el.find("firstrotation") is not None or el.find("firstrotationref") is not None:
                first = self.moved(first, *self.transform(el, "first"), label)
            second = self.moved(second, *self.transform(el), label)
            if tag == "union":
                return Union((first, second))
            if tag == "intersection":
                return _and(first, second)
            return _and(first, Complement(second))
        raise GDMLImportError(f"{label}: unsupported solid <{tag}>")

    def moved(self, node: Region, position: tuple[float, ...], angles: tuple[float, ...],
              label: str) -> Region:
        if not any(position) and not any(angles):
            return node
        if isinstance(node, Halfspace):
            key = node.surface, position, angles
            uid = self.moved_surfaces.get(key)
            if uid is None:
                surface = self.model.surfaces[node.surface]
                if surface.kind.endswith("-torus") and any(angles):
                    matrix = rotation_matrix(angles).T
                    axis = "xyz".index(surface.kind[0])
                    direction = matrix[:, axis]
                    dest = int(np.argmax(abs(direction)))
                    if not math.isclose(abs(direction[dest]), 1.0, abs_tol=1e-10):
                        raise GDMLImportError(f"{label}: arbitrarily rotated torus cannot be represented")
                    center = matrix @ np.array([surface.coeffs.get(k, 0) for k in ("x0", "y0", "z0")]) + position
                    kind = "xyz"[dest] + "-torus"
                    coeffs = {**dict(zip(("x0", "y0", "z0"), center)),
                              **{k: surface.coeffs[k] for k in ("a", "b", "c")}}
                else:
                    kind, coeffs = move_surface(surface.kind, surface.coeffs,
                                                {k: float(v) for k, v in surface.coeffs.items()},
                                                position, angles)
                self.serial += 1
                uid = self.model.add(Surface(name=f"{surface.name}_m{self.serial}",
                                             kind=kind, coeffs=coeffs)).uid
                self.moved_surfaces[key] = uid
            return Halfspace(uid, node.positive)
        if isinstance(node, Complement):
            return Complement(self.moved(node.node, position, angles, label))
        children = tuple(self.moved(child, position, angles, label) for child in node.nodes)
        return Intersection(children) if isinstance(node, Intersection) else Union(children)

    def read_materials(self) -> None:
        section = self.root.find("materials")
        if section is None:
            raise GDMLImportError("<gdml>: missing <materials>")
        isotopes: dict[str, ET.Element] = {}
        elements: dict[str, ET.Element] = {}
        materials: dict[str, ET.Element] = {}
        tables = {"isotope": isotopes, "element": elements, "material": materials}
        for el in section:
            if el.tag == "define":
                continue
            if el.tag not in tables:
                raise GDMLImportError(f"{_location(el)}: unsupported material declaration")
            name = el.get("name")
            if not name or any(name in entries for entries in tables.values()):
                raise GDMLImportError(f"{_location(el)}: missing or duplicate material name")
            allowed = ({"D", "atom"} if el.tag == "isotope" else
                       {"D", "atom", "fraction"} if el.tag == "element" else
                       {"D", "Dref", "T", "Tref", "atom", "fraction", "composite"})
            for child in el:
                if child.tag not in allowed:
                    raise GDMLImportError(f"{_location(el)}: unsupported material <{child.tag}>")
            tables[el.tag][name] = el
        compositions: dict[str, tuple[dict[str, float], float]] = {}
        visiting: set[str] = set()

        def atom(el: ET.Element) -> float:
            mass = el.find("atom")
            if mass is None:
                raise GDMLImportError(f"{_location(el)}: missing <atom>")
            value = self.scaled(mass, "value", _MASS, "g/mole")
            if value <= 0:
                raise GDMLImportError(f"{_location(el)}: nonpositive atomic mass")
            return value

        def symbol_for(el: ET.Element) -> str:
            number = self.number(el, "Z")
            symbol = _SYMBOLS.get(int(number)) if number.is_integer() else None
            if symbol is None:
                raise GDMLImportError(f"{_location(el)}: invalid atomic number Z")
            return symbol

        def composition(name: str) -> tuple[dict[str, float], float]:
            if name in compositions:
                return compositions[name]
            if name in visiting:
                raise GDMLImportError(f"material/element {name!r}: circular composition")
            el = next((candidate for candidate in (
                isotopes.get(name), elements.get(name), materials.get(name))
                if candidate is not None), None)
            if el is None:
                raise GDMLImportError(f"<fraction/composite ref={name!r}>: unknown material/element/isotope")
            visiting.add(name)
            try:
                if name in isotopes:
                    symbol = symbol_for(el)
                    number = self.number(el, "N")
                    if not number.is_integer() or number <= 0:
                        raise GDMLImportError(f"{_location(el)}: invalid isotope N")
                    a = int(number)
                    parts, mass = {f"{symbol}{a}": 1.0}, atom(el)
                    self.species_masses[f"{symbol}{a}"] = mass
                elif (name in elements or name in materials) and el.find("atom") is not None:
                    symbol = symbol_for(el)
                    parts, mass = {symbol: 1.0}, atom(el)
                    self.species_masses[symbol] = mass
                else:
                    fractions = el.findall("fraction")
                    composites = el.findall("composite")
                    if not fractions and not composites or fractions and composites:
                        raise GDMLImportError(f"{_location(el)}: expected one composition type")
                    if fractions and not math.isclose(
                            sum(self.number(entry, "n") for entry in fractions), 1.0,
                            abs_tol=1e-4):
                        raise GDMLImportError(f"{_location(el)}: composition fractions must sum to one")
                    counts: dict[str, float] = defaultdict(float)
                    for entry in fractions + composites:
                        share = self.number(entry, "n")
                        if share <= 0:
                            raise GDMLImportError(f"{_location(el)}: nonpositive composition fraction")
                        ref = self.reference_entry(entry)
                        child, mean = composition(ref)
                        amount = share / mean if entry.tag == "fraction" and name in materials else share
                        # Isotopic fractions of an element are atomic abundances, not mass fractions.
                        for species, fraction in child.items():
                            counts[species] += amount * fraction
                    total = sum(counts.values())
                    parts = {species: amount / total for species, amount in counts.items()}
                    mass = sum(self.species_masses[species] * amount
                               for species, amount in parts.items())
                compositions[name] = (parts, mass)
                return parts, mass
            finally:
                visiting.remove(name)

        for name, el in materials.items():
            density_el = el.find("D")
            if density_el is None:
                ref = el.find("Dref")
                density_el = self.definitions.get(ref.get("ref", "")) if ref is not None else None
            if density_el is None:
                raise GDMLImportError(f"{_location(el)}: missing density <D> or <Dref>")
            density = self.scaled(density_el, "value", _DENSITY, "g/cm3")
            if density <= 0:
                raise GDMLImportError(f"{_location(el)}: nonpositive density")
            if name.lower() in ("mcad_vacuum", "vacuum", "g4_galactic") and density <= 1e-20:
                self.vacuum.add(name)
                continue
            parts, _ = composition(name)
            temp_el = el.find("T")
            if temp_el is None:
                ref = el.find("Tref")
                temp_el = self.definitions.get(ref.get("ref", "")) if ref is not None else None
            temp = None
            if temp_el is not None:
                unit = temp_el.get("unit", "K")
                if unit not in ("K", "kelvin", "degC"):
                    raise GDMLImportError(f"{_location(temp_el)}: unsupported temperature unit {unit!r}")
                temp = self.number(temp_el, "value") + (273.15 if unit == "degC" else 0)
            # The exporter writes weight fractions; retain the true atomic ratios.
            label = name.removeprefix("mcad_m_")
            mat = self.model.add(Material(name=label, density=density, temperature=temp,
                                          components=[Component(name=species, fraction=fraction)
                                                      for species, fraction in parts.items()]))
            self.materials[name] = mat.uid

    @staticmethod
    def reference_entry(entry: ET.Element) -> str:
        ref = entry.get("ref")
        if not ref:
            raise GDMLImportError(f"{_location(entry)}: missing ref")
        return ref


    def volume(self, name: str) -> str:
        el = self.volumes.get(name)
        if el is None:
            raise GDMLImportError(f"<volumeref ref={name!r}>: unknown volume")
        if name in self.volume_visiting:
            raise GDMLImportError(f"{_location(el)}: recursive placement")
        if name in self.volume_universes:
            return self.volume_universes[name]
        self.volume_visiting.add(name)
        try:
            universe = self.model.add(Universe(name=name))
            self.volume_universes[name] = universe.uid
            solid = self._solid(self.reference(el, "solidref"))
            material = self.reference(el, "materialref")
            if material not in self.materials and material not in self.vacuum:
                raise GDMLImportError(f"{_location(el)}: unknown material {material!r}")
            daughters: list[Region] = []
            for phys in el.findall("physvol"):
                for child in phys:
                    if child.tag not in ("volumeref", "position", "positionref", "rotation", "rotationref", "auxiliary"):
                        raise GDMLImportError(f"{_location(phys)}: unsupported placement <{child.tag}>")
                target = self.reference(phys, "volumeref")
                child_el = self.volumes.get(target)
                if child_el is None:
                    raise GDMLImportError(f"{_location(phys)}: unknown volume {target!r}")
                pos, angles = self.transform(phys)
                placed = self.moved(self._solid(self.reference(child_el, "solidref")),
                                    pos, angles, _location(phys))
                daughters.append(placed)
                child_uid = self.volume(target)
                self.model.add(Cell(name=phys.get("name", target), region=_and(solid, placed),
                                    fill_kind="universe", fill=child_uid,
                                    translation=(pos[0], pos[1], pos[2]) if any(pos) else None,
                                    rotation=(angles[0], angles[1], angles[2]) if any(angles) else None), universe=universe.uid)
            for child in el:
                if child.tag not in ("materialref", "solidref", "physvol", "auxiliary"):
                    raise GDMLImportError(f"{_location(el)}: unsupported volume child <{child.tag}>")
            label = next((aux.get("auxvalue") for aux in el.findall("auxiliary")
                          if aux.get("auxtype") == "montecadlo.cell"), name)
            remainder = _and(solid, Complement(_or(daughters))) if daughters else solid
            background = Cell(name=label or name, region=remainder,
                              fill_kind="material" if material in self.materials else "void",
                              fill=self.materials.get(material))
            self.model.add(background, universe=universe.uid)
            return universe.uid
        finally:
            self.volume_visiting.remove(name)

    def build(self) -> tuple[Model, list[str]]:
        self.read_materials()
        setup = self.root.find("setup")
        if setup is None:
            raise GDMLImportError("<gdml>: missing <setup>")
        world = self.reference(setup, "world")
        uid = self.volume(world)
        self.model.root = uid
        # The default root created by Model is not referenced by any volume.
        for key in list(self.model.universes):
            if key != uid and key not in self.volume_universes.values():
                del self.model.universes[key]
        errors = self.model.validate()
        if errors:
            raise GDMLImportError("GDML geometry: " + "; ".join(errors))
        return self.model, self.warnings


def import_gdml(path_or_text: str | Path) -> tuple[Model, list[str]]:
    """Import a GDML document or a path to one; reject unrepresentable geometry."""
    if isinstance(path_or_text, Path):
        text = path_or_text.read_text(encoding="utf-8")
    elif path_or_text.lstrip().startswith("<"):
        text = path_or_text
    else:
        text = Path(path_or_text).read_text(encoding="utf-8")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise GDMLImportError(f"GDML XML line {exc.position[0]}: {exc}") from exc
    if root.tag != "gdml":
        raise GDMLImportError(f"<{root.tag}>: expected <gdml>")
    return _Reader(root).build()
