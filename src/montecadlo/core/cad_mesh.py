"""Bounded CAD display meshes built from the model's analytic CSG surfaces.

This optional OCCT backend is imported only by the 3D viewport. STL export keeps its
separate, explicitly sampled mesh pipeline. OCCT constructs solids first, fuses
pieces of the same visible material, then triangulates their exterior faces.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_Transform,
)
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from . import hexgrid
from .cad_options import DEFAULT_CAD_VIEW_OPTIONS, CADViewOptions
from .cad_surfaces import make_negative_surface
from .geometry import Geometry, model_extent
from .mesh import Mesh
from .model import HexLattice, Model, RectLattice
from .region import Complement, Halfspace, Intersection, Union
from .transform import rotation_matrix


def _box(lo, hi):
    return BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()


def _boolean(operation, left, right):
    op = operation(left, right)
    op.Build()
    if not op.IsDone():
        raise ValueError(f"CAD {operation.__name__} failed")
    return op.Shape()


def _has_solids(shape) -> bool:
    return TopExp_Explorer(shape, TopAbs_SOLID).More()


def _move(shape, matrix, translation):
    transform = gp_Trsf()
    m = np.asarray(matrix)
    t = translation
    transform.SetValues(m[0, 0], m[0, 1], m[0, 2], t[0],
                        m[1, 0], m[1, 1], m[1, 2], t[1],
                        m[2, 0], m[2, 1], m[2, 2], t[2])
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


class _CADGeometry:
    def __init__(self, model: Model, options: CADViewOptions):
        self.model = model
        self.options = options
        self.resolve = model.resolver()
        Geometry(model)  # validate all geometry before passing shapes to the CAD kernel
        if options.bounds is None:
            extent = 1.05 * model_extent(model)
            lo, hi = np.full(3, -extent), np.full(3, extent)
        else:
            lo, hi = (np.asarray(v, dtype=float) for v in options.bounds)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (hi > lo).all()):
            raise ValueError("CAD bounds must be finite and strictly increasing")
        self.extent = float(np.max(hi - lo))
        self.big = 4 * max(float(np.max(np.abs(lo))), float(np.max(np.abs(hi)))) + 10
        self.world = _box(lo, hi)
        self._surface_cache = {}
        self.hidden = model.hidden_closure()[0] if options.visible_only else set()

    def surface(self, uid):
        if uid not in self._surface_cache:
            surface = self.model.surfaces[uid]
            coeffs = {name: self.resolve(value) for name, value in surface.coeffs.items()}
            try:
                self._surface_cache[uid] = make_negative_surface(surface.kind, coeffs, self.big)
            except (ValueError, NotImplementedError, RuntimeError) as exc:
                raise ValueError(f"surface {surface.name!r} ({surface.kind}): {exc}") from exc
        return self._surface_cache[uid]

    def region(self, node, domain):
        if node is None:
            return domain
        if isinstance(node, Halfspace):
            return _boolean(BRepAlgoAPI_Cut if node.positive else BRepAlgoAPI_Common,
                            domain, self.surface(node.surface))
        if isinstance(node, Intersection):
            for part in node.nodes:
                domain = self.region(part, domain)
                if not _has_solids(domain):
                    break
            return domain
        if isinstance(node, Union):
            result = None
            for part in node.nodes:
                piece = self.region(part, domain)
                if _has_solids(piece):
                    result = piece if result is None else _boolean(BRepAlgoAPI_Fuse, result, piece)
            return result if result is not None else _boolean(BRepAlgoAPI_Cut, domain, domain)
        if isinstance(node, Complement):
            return _boolean(BRepAlgoAPI_Cut, domain, self.region(node.node, domain))
        raise TypeError(node)

    def universe(self, uid, domain):
        pieces = defaultdict(list)
        remainder = domain
        for cell_uid in self.model.universes[uid].cells:
            cell = self.model.cells[cell_uid]
            selected = self.region(cell.region, remainder)
            if not _has_solids(selected):
                continue
            if cell.fill_kind in ("material", "void"):
                if cell.uid not in self.hidden and (cell.fill_kind == "material" or
                                                    self.options.by == "cell"):
                    key = cell.fill if self.options.by == "material" else cell.uid
                    pieces[key].append(selected)
            elif cell.uid not in self.hidden:
                if cell.rotation or cell.translation:
                    angles = [self.resolve(x) for x in cell.rotation] if cell.rotation else [0.] * 3
                    shift = np.array([self.resolve(x) for x in cell.translation]
                                     if cell.translation else [0.] * 3)
                    forward = rotation_matrix(angles).T
                    local = _move(selected, forward.T, -forward.T @ shift)
                    generated = self.universe(cell.fill, local) if cell.fill_kind == "universe" \
                        else self.lattice(cell.fill, local)
                    for key, shapes in generated.items():
                        pieces[key].extend(_move(s, forward, shift) for s in shapes)
                else:
                    generated = self.universe(cell.fill, selected) if cell.fill_kind == "universe" \
                        else self.lattice(cell.fill, selected)
                    for key, shapes in generated.items():
                        pieces[key].extend(shapes)
            if cell.region is None:
                break
            remainder = _boolean(BRepAlgoAPI_Cut, remainder, selected)
            if not _has_solids(remainder):
                break
        return pieces

    def lattice(self, uid, domain):
        lattice = self.model.lattices[uid]
        entries = []
        if isinstance(lattice, RectLattice):
            ll = np.array([self.resolve(v) for v in lattice.lower_left])
            pitch = np.array([self.resolve(v) for v in lattice.pitch])
            for iy, row in enumerate(lattice.universes):
                for ix, universe in enumerate(row):
                    lower = ll + np.array([ix, iy]) * pitch
                    center = lower + pitch / 2
                    tile = _box((lower[0], lower[1], -self.big),
                                (lower[0] + pitch[0], lower[1] + pitch[1], self.big))
                    entries.append((universe, center, tile))
        elif isinstance(lattice, HexLattice):
            pitch = self.resolve(lattice.pitch)
            center = np.array([self.resolve(v) for v in lattice.center])
            e1, e2 = hexgrid.basis(lattice.orientation, pitch)
            angle = 0 if lattice.orientation == "y" else math.pi / 6
            for ring, positions in zip(lattice.rings,
                                       hexgrid.ring_positions(lattice.num_rings)):
                for universe, (a, b) in zip(ring, positions):
                    xy = center + a * e1 + b * e2
                    polygon = BRepBuilderAPI_MakePolygon()
                    for j in range(6):
                        theta = angle + j * math.pi / 3
                        x, y = xy + pitch / math.sqrt(3) * np.array(
                            [math.cos(theta), math.sin(theta)])
                        polygon.Add(gp_Pnt(x, y, -self.big))
                    polygon.Close()
                    face = BRepBuilderAPI_MakeFace(polygon.Wire()).Face()
                    tile = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 2 * self.big)).Shape()
                    entries.append((universe, xy, tile))
        else:
            raise TypeError(lattice)
        pieces = defaultdict(list)
        remaining = domain
        for universe, center, tile in entries:
            tile = _boolean(BRepAlgoAPI_Common, domain, tile)
            if not _has_solids(tile):
                continue
            offset = np.array([*center, 0.])
            local = _move(tile, np.eye(3), -offset)
            for key, shapes in self.universe(universe, local).items():
                pieces[key].extend(_move(s, np.eye(3), offset) for s in shapes)
            if lattice.outer:
                remaining = _boolean(BRepAlgoAPI_Cut, remaining, tile)
        if lattice.outer and _has_solids(remaining):
            for key, shapes in self.universe(lattice.outer, remaining).items():
                pieces[key].extend(shapes)
        return pieces

    def build(self):
        return self.universe(self.model.root, self.world)


def _triangles(shape, deflection, angle):
    mesher = BRepMesh_IncrementalMesh(shape, deflection, False, math.radians(angle), True)
    mesher.Perform()
    if not mesher.IsDone():
        raise ValueError("CAD surface tessellation failed")
    vertices, faces = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("CAD face has no triangulation")
        base = len(vertices)
        transform = location.Transformation()
        for i in range(1, mesh.NbNodes() + 1):
            vertices.append(mesh.Node(i).Transformed(transform).Coord())
        for i in range(1, mesh.NbTriangles() + 1):
            ids = list(mesh.Triangle(i).Get())
            if face.Orientation() == TopAbs_REVERSED:
                ids.reverse()
            faces.append([base + j - 1 for j in ids])
        explorer.Next()
    return np.asarray(vertices, float).reshape(-1, 3), np.asarray(faces, np.int32).reshape(-1, 3)


def generate_cad_meshes(model: Model,
                        options: CADViewOptions = DEFAULT_CAD_VIEW_OPTIONS) -> dict[str, Mesh]:
    """Return per-material/cell display meshes; never substitute a voxel approximation."""
    if options.by not in ("material", "cell"):
        raise ValueError("CAD colour mode must be 'material' or 'cell'")
    geo = _CADGeometry(model, options)
    deflection = options.deflection
    if deflection is None:
        deflection = max(.001, .000125 * geo.extent)
    if not (math.isfinite(deflection) and deflection > 0 and math.isfinite(options.angle)
            and 0 < options.angle < 180):
        raise ValueError("CAD deflection and angle must be positive and finite")
    meshes = {}
    for key, shapes in geo.build().items():
        # Remove interfaces between repeated instances of the same material/cell.
        merged = shapes[0]
        for shape in shapes[1:]:
            merged = _boolean(BRepAlgoAPI_Fuse, merged, shape)
        unified = ShapeUpgrade_UnifySameDomain(merged, True, True, True)
        unified.Build()
        vertices, faces = _triangles(unified.Shape(), deflection, options.angle)
        if len(faces):
            meshes[key] = Mesh(key, vertices, faces)
    return meshes
