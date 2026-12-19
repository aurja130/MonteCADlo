"""Project files: JSON with a schema version. Regions are stored as expressions over uids."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .model import (
    Cell,
    Component,
    Entity,
    Group,
    HexLattice,
    Lattice,
    Material,
    Model,
    RectLattice,
    RunSettings,
    Surface,
    Universe,
)
from .region import format_region, parse_region

FORMAT = "montecadlo"
SCHEMA_VERSION = 1

# schema_version -> function upgrading a dict from that version to the next one
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


class ProjectError(ValueError):
    pass


def _entity(e: Entity) -> dict[str, Any]:
    d: dict[str, Any] = {"uid": e.uid, "name": e.name}
    if e.id is not None:
        d["id"] = e.id
    if not e.visible:
        d["visible"] = False
    if e.color is not None:
        d["color"] = list(e.color)
    return d


def _common(d: dict[str, Any]) -> dict[str, Any]:
    return {"uid": d["uid"], "name": d["name"], "id": d.get("id"),
            "visible": d.get("visible", True),
            "color": tuple(d["color"]) if d.get("color") else None}


def _lattice(lat: Lattice) -> dict[str, Any]:
    if isinstance(lat, HexLattice):
        return _entity(lat) | {"type": "hex", "center": list(lat.center), "pitch": lat.pitch,
                               "orientation": lat.orientation,
                               "rings": [list(r) for r in lat.rings], "outer": lat.outer}
    return _entity(lat) | {"type": "rect", "lower_left": list(lat.lower_left),
                           "pitch": list(lat.pitch), "universes": [list(r) for r in lat.universes],
                           "outer": lat.outer}


def _triple(v: list[Any] | None) -> tuple[Any, Any, Any] | None:
    return (v[0], v[1], v[2]) if v else None


def to_dict(model: Model) -> dict[str, Any]:
    def region(c: Cell) -> str:
        return format_region(c.region, lambda uid: uid)

    return {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "name": model.name,
        "parameters": dict(model.parameters),
        "root": model.root,
        "settings": {
            "particles": model.settings.particles,
            "batches": model.settings.batches,
            "inactive": model.settings.inactive,
            "source_point": list(model.settings.source_point),
            "source_box": list(model.settings.source_box) if model.settings.source_box else None,
        },
        "surfaces": [_entity(s) | {"kind": s.kind, "coeffs": dict(s.coeffs),
                                   "boundary": s.boundary} for s in model.surfaces.values()],
        "materials": [_entity(m) | {
            "density": m.density, "density_units": m.density_units,
            "fraction_type": m.fraction_type,
            "components": [[c.name, c.fraction] for c in m.components],
            "temperature": m.temperature, "thermal": list(m.thermal),
            "depletable": m.depletable, "volume": m.volume} for m in model.materials.values()],
        "cells": [_entity(c) | {"region": region(c), "fill_kind": c.fill_kind, "fill": c.fill,
                                "temperature": c.temperature}
                  | ({"translation": list(c.translation)} if c.translation else {})
                  | ({"rotation": list(c.rotation)} if c.rotation else {})
                  for c in model.cells.values()],
        "universes": [_entity(u) | {"cells": list(u.cells)} for u in model.universes.values()],
        "lattices": [_lattice(lat) for lat in model.lattices.values()],
        "groups": [_entity(g) | {"members": list(g.members)} for g in model.groups.values()],
    }


def from_dict(data: dict[str, Any]) -> Model:
    if data.get("format") != FORMAT:
        raise ProjectError("not a MonteCADlo project")
    version = data.get("schema_version", 0)
    if version > SCHEMA_VERSION:
        raise ProjectError(f"project schema {version} is newer than supported ({SCHEMA_VERSION})")
    while version < SCHEMA_VERSION:
        data = MIGRATIONS[version](data)
        version += 1

    s = data["settings"]
    model = Model(
        name=data["name"],
        parameters=dict(data["parameters"]),
        root=data["root"],
        settings=RunSettings(
            particles=s["particles"], batches=s["batches"], inactive=s["inactive"],
            source_point=tuple(s["source_point"]),
            source_box=tuple(s["source_box"]) if s.get("source_box") else None),
    )
    for d in data["surfaces"]:
        model.surfaces[d["uid"]] = Surface(**_common(d), kind=d["kind"], coeffs=dict(d["coeffs"]),
                                           boundary=d["boundary"])
    for d in data["materials"]:
        model.materials[d["uid"]] = Material(
            **_common(d), density=d["density"], density_units=d["density_units"],
            fraction_type=d["fraction_type"],
            components=[Component(name=n, fraction=f) for n, f in d["components"]],
            temperature=d.get("temperature"), thermal=list(d.get("thermal", [])),
            depletable=d.get("depletable", False), volume=d.get("volume"))

    def resolve(uid: str) -> str:
        if uid not in model.surfaces:
            raise KeyError(uid)
        return uid

    for d in data["cells"]:
        model.cells[d["uid"]] = Cell(**_common(d), region=parse_region(d["region"], resolve),
                                     fill_kind=d["fill_kind"], fill=d.get("fill"),
                                     temperature=d.get("temperature"),
                                     translation=_triple(d.get("translation")),
                                     rotation=_triple(d.get("rotation")))
    for d in data["universes"]:
        model.universes[d["uid"]] = Universe(**_common(d), cells=list(d["cells"]))
    for d in data["lattices"]:
        if d["type"] == "hex":
            model.lattices[d["uid"]] = HexLattice(
                **_common(d), center=tuple(d["center"]), pitch=d["pitch"],
                orientation=d["orientation"], rings=[list(r) for r in d["rings"]],
                outer=d.get("outer"))
        else:
            model.lattices[d["uid"]] = RectLattice(
                **_common(d), lower_left=tuple(d["lower_left"]), pitch=tuple(d["pitch"]),
                universes=[list(r) for r in d["universes"]], outer=d.get("outer"))
    for d in data["groups"]:
        model.groups[d["uid"]] = Group(**_common(d), members=list(d["members"]))
    errors = model.validate()
    if errors:
        raise ProjectError("; ".join(errors))
    return model


def save(model: Model, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_dict(model), indent=1) + "\n", encoding="utf-8")


def load(path: str | Path) -> Model:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
