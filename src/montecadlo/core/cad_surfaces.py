"""Analytic OCCT solids for the negative sides of MonteCADlo surfaces.

The caller intersects these shapes with its bounded world.  General quadrics
are accepted only when their negative set has an exact OCCT construction;
unsupported cases must not be replaced with a sampled mesh.
"""

from __future__ import annotations

import math

import numpy as np

from .surfaces import KINDS


def _box(big):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    return BRepPrimAPI_MakeBox(gp_Pnt(-big, -big, -big),
                               gp_Pnt(big, big, big)).Shape()


def _cut(left, right):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    operation = BRepAlgoAPI_Cut(left, right)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("OCCT could not construct the negative quadric halfspace")
    return operation.Shape()


def _common(left, right):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    operation = BRepAlgoAPI_Common(left, right)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("OCCT could not construct the negative quadric halfspace")
    return operation.Shape()


def _affine(shape, matrix, center):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform
    from OCP.gp import gp_GTrsf, gp_Mat, gp_XYZ

    transform = gp_GTrsf(gp_Mat(*(float(v) for v in matrix.flat)),
                         gp_XYZ(*(float(v) for v in center)))
    return BRepBuilderAPI_GTransform(shape, transform, True).Shape()


def _double_cone(center, axis, slope, height):
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for direction in (axis, -axis):
        ax2 = gp_Ax2(gp_Pnt(*(float(v) for v in center)),
                     gp_Dir(*(float(v) for v in direction)))
        builder.Add(compound, BRepPrimAPI_MakeCone(ax2, 0.0, slope * height,
                                                   height).Shape())
    return compound


def _torus(kind, c):
    """Revolve the exact ellipse, clipping its profile at the axis for spindle tori."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt

    axis = "xyz".index(kind[0])
    center = np.array([c["x0"], c["y0"], c["z0"]], dtype=float)
    along = np.eye(3)[axis]
    radial = np.eye(3)[(axis + 1) % 3]
    major_radius, axial_radius, radial_radius = c["a"], c["b"], c["c"]
    if major_radius < 0 or axial_radius <= 0 or radial_radius <= 0:
        raise ValueError(f"{kind}: torus requires a >= 0 and b, c > 0")
    if math.isclose(major_radius, radial_radius, rel_tol=1e-12):
        raise ValueError(f"{kind}: a = c creates a singular horn torus")
    radial_major = radial_radius >= axial_radius
    major = radial if radial_major else along
    minor = along if radial_major else radial
    normal = np.cross(major, minor)
    ellipse = gp_Elips(gp_Ax2(gp_Pnt(*(center + major_radius * radial)),
                               gp_Dir(*normal), gp_Dir(*major)),
                       max(axial_radius, radial_radius),
                       min(axial_radius, radial_radius))
    if major_radius < radial_radius:
        if radial_major:
            end = math.acos(-major_radius / radial_radius)
            lo, hi = -end, end
            def point(t):
                return center + (major_radius + radial_radius * math.cos(t)) * radial + axial_radius * math.sin(t) * along
        else:
            start = math.asin(-major_radius / radial_radius)
            lo, hi = start, math.pi - start
            def point(t):
                return center + (major_radius + radial_radius * math.sin(t)) * radial + axial_radius * math.cos(t) * along
        arc = BRepBuilderAPI_MakeEdge(ellipse, lo, hi).Edge()
        closing = BRepBuilderAPI_MakeEdge(gp_Pnt(*point(hi)), gp_Pnt(*point(lo))).Edge()
        wire = BRepBuilderAPI_MakeWire(arc, closing).Wire()
    else:
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(ellipse).Edge()).Wire()
    profile = BRepBuilderAPI_MakeFace(wire).Face()
    return BRepPrimAPI_MakeRevol(profile, gp_Ax1(gp_Pnt(*center), gp_Dir(*along)),
                                 2 * math.pi, True).Shape()


def _quadric(c, big):
    """Diagonalize a quadric; build exact ellipsoids, elliptic cylinders and cones."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    q = np.array([[c["a"], c["d"] / 2, c["f"] / 2],
                  [c["d"] / 2, c["b"], c["e"] / 2],
                  [c["f"] / 2, c["e"] / 2, c["c"]]], dtype=float)
    linear = np.array([c["g"], c["h"], c["j"]], dtype=float)
    scale = max(np.max(np.abs(q)), np.max(np.abs(linear)), abs(c["k"]))
    if not np.isfinite(scale):
        raise ValueError("quadric: non-finite coefficients have no solid boundary")
    if scale == 0:
        return _box(big)
    q, linear, constant = q / scale, linear / scale, c["k"] / scale
    precision = 64 * np.finfo(float).eps
    if 0 < np.max(np.abs(q)) < precision:
        raise ValueError("quadric: quadratic terms too small for faithful classification")
    eigenvalues, basis = np.linalg.eigh(q)
    active = np.abs(eigenvalues) > precision
    rank = np.count_nonzero(active)
    if rank == 0:
        if np.linalg.norm(linear) <= precision:
            if np.any(linear):
                raise ValueError("quadric: linear terms too small for faithful classification")
            if constant <= 0:
                return _box(big)
            raise ValueError("quadric: positive constant has an empty negative set")
        return _plane(linear, -constant, big)
    projection = basis.T @ linear
    if np.any(np.abs(projection[~active]) > precision):
        raise ValueError("quadric: linear term along a null axis produces an "
                         "unsupported parabolic quadric")
    center = -0.5 * (basis[:, active] @ (projection[active] / eigenvalues[active]))
    at_center = constant + 0.5 * linear @ center
    nonzero = eigenvalues[active]
    if np.all(nonzero > 0) or np.all(nonzero < 0):
        exterior = np.all(nonzero < 0)
        depth = at_center if exterior else -at_center
        if depth <= 0:
            if exterior:
                return _box(big)
            raise ValueError("quadric: negative set has no three-dimensional interior")
        if rank == 1:
            normal = basis[:, np.flatnonzero(active)[0]]
            radius = math.sqrt(depth / abs(nonzero[0]))
            position = normal @ center
            slab = _common(_common(_box(big), _plane(normal, position + radius, big)),
                           _plane(-normal, radius - position, big))
            return _cut(_box(big), slab) if exterior else slab
        if rank == 3:
            radii = np.sqrt(depth / np.abs(eigenvalues))
            solid = _affine(BRepPrimAPI_MakeSphere(1.0).Shape(),
                            basis @ np.diag(radii), center)
        else:
            # The null eigenvector is the cylinder's unbounded axial direction.
            indices = list(np.flatnonzero(active)) + list(np.flatnonzero(~active))
            frame = basis[:, indices]
            radii = np.sqrt(depth / np.abs(eigenvalues[indices[:2]]))
            height = 4 * big + 2 * np.linalg.norm(center)
            cylinder = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0, 0, -height / 2), gp_Dir(0, 0, 1)), 1.0,
                height).Shape()
            solid = _affine(cylinder, frame @ np.diag([*radii, 1.0]), center)
        return _cut(_box(big), solid) if exterior else solid
    if rank == 3 and abs(at_center) <= 4 * precision:
        # A non-degenerate indefinite quadratic with zero value at its vertex
        # is a double elliptic cone; the opposite sign is its exterior.
        positive = np.flatnonzero(eigenvalues > 0)
        negative = np.flatnonzero(eigenvalues < 0)
        exterior = len(positive) == 1
        radial_indices = negative if exterior else positive
        axial_index = positive[0] if exterior else negative[0]
        axial_weight = abs(eigenvalues[axial_index])
        radii = np.sqrt(axial_weight / np.abs(eigenvalues[radial_indices]))
        frame = basis[:, [*radial_indices, axial_index]]
        height = 2 * big + np.linalg.norm(center)
        cone = _affine(_double_cone((0, 0, 0), np.array([0., 0., 1.]),
                                    1.0, height),
                       frame @ np.diag([*radii, 1.0]), center)
        return _cut(_box(big), cone) if exterior else cone
    raise ValueError("quadric: indefinite quadratic is a hyperboloid or hyperbolic "
                     "cylinder; no exact OCCT solid construction is available")


def _plane(normal, offset, big):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    length_squared = float(normal @ normal)
    if length_squared == 0:
        raise ValueError("plane: zero normal does not define a halfspace")
    point = normal * (offset / length_squared)
    direction = normal / math.sqrt(length_squared)
    face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*point), gp_Dir(*direction)),
                                   -2 * big, 2 * big, -2 * big, 2 * big).Face()
    return BRepPrimAPI_MakeHalfSpace(face, gp_Pnt(*(point - direction))).Solid()


def make_negative_surface(kind: str, c: dict[str, float], big: float):
    """Return an exact OCCT shape containing points where the surface evaluates <= 0.

    ``big`` bounds capped primitives and the finite complement of exterior
    quadrics. It must enclose the caller's world; no sampled fallback is used.
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    if kind not in KINDS:
        raise ValueError(f"Unknown surface kind {kind!r}")
    if not math.isfinite(big) or big <= 0:
        raise ValueError(f"{kind}: big must be finite and positive")
    if kind == "quadric":
        return _quadric(c, big)
    if kind == "plane":
        return _plane(np.array([c[k] for k in "abc"], dtype=float), c["d"], big)
    if kind.endswith("-plane"):
        axis = "xyz".index(kind[0])
        return _plane(np.eye(3)[axis], c[f"{kind[0]}0"], big)
    if kind == "sphere":
        return BRepPrimAPI_MakeSphere(gp_Pnt(c["x0"], c["y0"], c["z0"]),
                                      c["r"]).Shape()
    if kind.endswith("-torus"):
        return _torus(kind, c)
    axis = "xyz".index(kind[0])
    center = np.array([c.get(k, 0.0) for k in ("x0", "y0", "z0")], dtype=float)
    direction = np.eye(3)[axis]
    height = 2 * big + abs(center[axis])
    if kind.endswith("-cone"):
        if c["r2"] <= 0:
            raise ValueError(f"{kind}: r2 must be positive for a solid double cone")
        return _double_cone(center, direction, math.sqrt(c["r2"]), height)
    base = center - height / 2 * direction
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*base), gp_Dir(*direction)),
                                    c["r"], height).Shape()
