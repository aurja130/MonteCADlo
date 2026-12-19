"""Exact OCCT negative solids agree with the surface evaluator."""

import math

import numpy as np
import pytest
from geometry_models import shapes

pytest.importorskip("OCP", reason="install cadquery-ocp for CAD surfaces")

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_IN, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from montecadlo.core.cad_surfaces import make_negative_surface
from montecadlo.core.surfaces import KINDS


def _compare(kind, coeffs, points, big=12):
    solid = make_negative_surface(kind, coeffs, big)
    if kind == "plane" or kind.endswith("-plane"):
        # An infinite OCCT halfspace is a Boolean tool, not a closed bounded solid.
        bounded = BRepPrimAPI_MakeBox(gp_Pnt(-big, -big, -big),
                                      gp_Pnt(big, big, big)).Shape()
        operation = BRepAlgoAPI_Common(bounded, solid)
        operation.Build()
        assert operation.IsDone()
        solid = operation.Shape()
    assert BRepCheck_Analyzer(solid).IsValid(), kind
    for xyz in points:
        f = KINDS[kind].evaluate(xyz[0], xyz[1], xyz[2], coeffs)
        assert abs(f) > 1e-5, (kind, xyz)
        # A double cone is a compound of two solids; classify each lobe.
        explorer = TopExp_Explorer(solid, TopAbs_SOLID)
        inside = False
        while explorer.More():
            state = BRepClass3d_SolidClassifier(
                TopoDS.Solid(explorer.Current()), gp_Pnt(*xyz), 1e-7).State()
            inside |= state == TopAbs_IN
            explorer.Next()
        assert inside == (f < 0), (kind, xyz, f)


def test_special_fixture_torus_ellipsoid_and_both_cone_lobes():
    by_name = {s.name: s for s in shapes().surfaces.values()}
    cases = {
        "T": [(0, 3.4, 0), (0, 2.2, 0), (.8, 3.4, 0), (0, 3.4, 2)],
        "Q": [(-1.5, -2, 0), (-1, -2, .2), (1, -2, 0), (-1.5, -2, 2)],
        "K": [(3, -1.4, 0), (1, -1.4, 0), (2, 0, 0), (2, -1.5, 1)],
    }
    for name, points in cases.items():
        surface = by_name[name]
        _compare(surface.kind, surface.coeffs, points)


@pytest.mark.parametrize("kind,coeffs,points", [
    ("x-plane", {"x0": 1.5}, [(0, 0, 0), (2, 0, 0)]),
    ("y-plane", {"y0": -2.0}, [(0, -3, 0), (0, 0, 0)]),
    ("z-plane", {"z0": .5}, [(0, 0, 0), (0, 0, 1)]),
    ("plane", {"a": 1., "b": 2., "c": -1., "d": 3.},
     [(1, 0, 0), (2, 2, 0)]),
    ("sphere", {"x0": 1., "y0": -2., "z0": .5, "r": 1.2},
     [(1, -2, .5), (3, -2, .5)]),
    ("x-cylinder", {"y0": -2., "z0": 1., "r": .8},
     [(-5, -2, 1), (5, 0, 1)]),
    ("y-cylinder", {"x0": 2., "z0": .5, "r": .8},
     [(2, -5, .5), (0, 5, .5)]),
    ("z-cylinder", {"x0": -1., "y0": 2., "r": .8},
     [(-1, 2, -5), (0, 2, 5)]),
    # OCCT's point classifier is degenerate exactly on a cone's symmetry axis.
    ("y-cone", {"x0": .2, "y0": 1., "z0": -.3, "r2": .25},
     [(.3, 3, -.3), (.3, -1, -.3), (2, 1, -.3)]),
    ("z-cone", {"x0": .2, "y0": 1., "z0": -.3, "r2": .25},
     [(.3, 1, 2), (.3, 1, -2), (2, 1, -.3)]),
    ("y-torus", {"x0": 0., "y0": 0., "z0": 0., "a": 2., "b": .8, "c": .4},
     [(2, 0, 0), (0, 0, 0), (2, 1, 0)]),
    ("z-torus", {"x0": 0., "y0": 0., "z0": 0., "a": 2., "b": .8, "c": .4},
     [(2, 0, 0), (0, 0, 0), (2, 0, 1)]),
    ("x-torus", {"x0": 0., "y0": 0., "z0": 0., "a": .25, "b": .6, "c": .5},
     [(0, 0, 0), (0, .25, 0), (1, 0, 0), (0, 1, 0)]),
    ("x-torus", {"x0": 0., "y0": 0., "z0": 0., "a": .25, "b": .3, "c": .5},
     [(0, 0, 0), (0, .25, 0), (0, 1, 0), (.6, 0, 0)]),
    ("x-torus", {"x0": 0., "y0": 0., "z0": 0., "a": 0., "b": .3, "c": .5},
     [(0, 0, 0), (0, .25, 0), (0, 1, 0), (.6, 0, 0)]),
])
def test_axis_primitives_and_elliptical_tori(kind, coeffs, points):
    _compare(kind, coeffs, points)


def test_singular_horn_torus_is_reported_instead_of_silently_rendered():
    with pytest.raises(ValueError, match="singular horn"):
        make_negative_surface("x-torus", {"x0": 0., "y0": 0., "z0": 0.,
                                           "a": .5, "b": .6, "c": .5}, 12)


def _quadric(matrix, center, offset=-1):
    linear = -2 * matrix @ center
    return {"a": matrix[0, 0], "b": matrix[1, 1], "c": matrix[2, 2],
            "d": 2 * matrix[0, 1], "e": 2 * matrix[1, 2],
            "f": 2 * matrix[0, 2], "g": linear[0], "h": linear[1],
            "j": linear[2], "k": center @ matrix @ center + offset}


def test_rotated_shifted_triaxial_ellipsoid_and_exterior():
    theta = math.pi / 5
    rotation = np.array([[math.cos(theta), -math.sin(theta), 0],
                         [math.sin(theta), math.cos(theta), 0],
                         [0, 0, 1]])
    center = np.array([1.2, -1.3, .8])
    quadratic = rotation @ np.diag([.25, 1 / .64, 1 / 1.44]) @ rotation.T
    inside = center + rotation @ np.array([.5, .2, -.3])
    outside = center + rotation @ np.array([3., 0, 0])
    _compare("quadric", _quadric(quadratic, center), [center, inside, outside])
    _compare("quadric", _quadric(-quadratic, center, offset=1),
             [center, inside, outside])


def test_rotated_elliptic_cylinder_and_double_cone_quadrics():
    angle = .4
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                         [math.sin(angle), math.cos(angle), 0],
                         [0, 0, 1]])
    center = np.array([.6, -.4, .3])
    cylinder_q = rotation @ np.diag([.25, 1., 0.]) @ rotation.T
    cylinder = _quadric(cylinder_q, center)
    _compare("quadric", cylinder,
             [center + np.array([0, 0, 6]), center + rotation[:, 0] * 3])
    cone_q = rotation @ np.diag([1., 2., -.5]) @ rotation.T
    cone = _quadric(cone_q, center, offset=0)
    _compare("quadric", cone,
             [center + np.array([0, 0, 3]), center - np.array([0, 0, 3]),
              center + rotation[:, 0] * 2])


def test_rotated_quadratic_slabs_and_cylinder_exteriors():
    angle = .4
    axis = np.array([math.cos(angle), math.sin(angle), 0])
    center = np.array([.6, -.4, .3])
    quadratic = np.outer(axis, axis)
    _compare("quadric", _quadric(quadratic, center),
             [center, center + 2 * axis, center + np.array([0, 0, 5])])
    _compare("quadric", _quadric(-quadratic, center, offset=1),
             [center, center + 2 * axis, center + np.array([0, 0, 5])])
    cylinder = np.diag([1., 1., 0.])
    _compare("quadric", _quadric(-cylinder, center, offset=1),
             [center, center + np.array([3, 0, 0]), center + np.array([0, 0, 5])])


def test_unrepresentable_quadric_reports_kind_and_reason():
    hyperboloid = {"a": 1., "b": 1., "c": -1., "d": 0., "e": 0.,
                   "f": 0., "g": 0., "h": 0., "j": 0., "k": -1.}
    with pytest.raises(ValueError, match="quadric.*hyperboloid"):
        make_negative_surface("quadric", hyperboloid, 10)
    parabolic = dict(hyperboloid, c=0., j=1.)
    with pytest.raises(ValueError, match="quadric.*parabolic"):
        make_negative_surface("quadric", parabolic, 10)
