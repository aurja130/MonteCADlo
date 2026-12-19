"""Command line: ``montecadlo [gui] [FILE]``, ``export``, ``check``, ``new``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import io
from .core.geometry import check_geometry, model_extent
from .export import EXPORTERS, all_profiles
from .importers import IMPORTERS
from .templates import TEMPLATES


def _export(args: argparse.Namespace) -> int:
    model = io.load(args.file)
    if args.to == "stl":
        from .core.mesh import MeshOptions

        box = args.mesh_box
        bounds = ((box[0], box[1], box[2]), (box[3], box[4], box[5])) if box else None
        result = EXPORTERS["stl"].export(
            model, all_profiles()[args.profile],
            options=MeshOptions(by=args.stl_by, bounds=bounds, resolution=args.mesh_resolution))
    else:
        result = EXPORTERS[args.to].export(model, all_profiles()[args.profile])
    for issue in result.issues:
        print(issue, file=sys.stderr)
    if not result.ok:
        return 1
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, contents in result.files.items():
        target = out / name
        if isinstance(contents, bytes):
            target.write_bytes(contents)
        else:
            target.write_text(contents, encoding="utf-8")
        print(target)
    return 0


def _import(args: argparse.Namespace) -> int:
    model, warnings = IMPORTERS[args.from_format](args.input)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    io.save(model, args.output)
    print(args.output)
    return 0


def _check(args: argparse.Namespace) -> int:
    model = io.load(args.file)
    h = args.half_width or 1.05 * model_extent(model)
    res = check_geometry(model, (-h, -h, -h), (h, h, h), samples=args.samples)
    print(f"{res.samples} points in [-{h:g}, {h:g}]^3: {res.undefined} undefined, "
          f"{res.overlaps} in overlapping cells")
    for p in res.overlap_points:
        print(f"  overlap at ({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})")
    return 1 if res.overlaps else 0


def _volumes(args: argparse.Namespace) -> int:
    from .core.volumes import estimate_volumes, mass_density

    model = io.load(args.file)
    if args.box:
        lower, upper = args.box[:3], args.box[3:]
    else:
        h = 1.05 * model_extent(model)
        lower, upper = (-h, -h, -h), (h, h, h)
    res = estimate_volumes(model, lower, upper, samples=args.samples)
    r = model.resolver()
    print(f"{res.samples} samples in a {res.box_volume:.6g} cm³ box")
    print(f"{'material':<24} {'volume [cm³]':>14} {'± 1σ':>10} {'mass [g]':>14}")
    for uid, est in res.materials.items():
        m = model.materials[uid]
        print(f"{m.name:<24} {est.volume:>14.6g} {est.std:>10.2g} "
              f"{est.volume * mass_density(m, r):>14.6g}")
    if args.store:
        for uid, est in res.materials.items():
            if est.volume > 0:
                model.materials[uid].volume = float(f"{est.volume:.6g}")
        io.save(model, args.file)
        print(f"stored material volumes in {args.file}")
    return 0


def _new(args: argparse.Namespace) -> int:
    io.save(TEMPLATES[args.template][1](), args.file)
    print(args.file)
    return 0


def _gui(args: argparse.Namespace) -> int:
    from .gui.app import run

    return run(args.file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="montecadlo", description="MonteCADlo")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("gui", help="open the GUI (default)")
    p.add_argument("file", nargs="?")
    p.set_defaults(func=_gui)

    p = sub.add_parser("export", help="write a transport-code input")
    p.add_argument("file")
    p.add_argument("--to", choices=sorted(EXPORTERS), required=True)
    p.add_argument("--profile", choices=sorted(all_profiles()), default="endfb71",
                   help="nuclear data profile (add your own in profiles.json, see README)")
    p.add_argument("-o", "--output", default=".", help="output directory")
    p.add_argument("--stl-by", choices=("material", "cell"), default="material",
                   help="STL mesh grouping (only for --to stl)")
    p.add_argument("--mesh-resolution", type=float, help="STL voxel spacing in cm")
    p.add_argument("--mesh-box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                   help="STL bounds in cm (default: model extent)")
    p.set_defaults(func=_export)

    p = sub.add_parser("import", help="convert a transport input to a MonteCADlo project")
    p.add_argument("input", help="input deck, GDML/XML file, or OpenMC XML directory")
    p.add_argument("--from", dest="from_format", choices=sorted(IMPORTERS), required=True)
    p.add_argument("-o", "--output", required=True, help="output .mcad.json path")
    p.set_defaults(func=_import)

    p = sub.add_parser("check", help="sample points for overlaps / undefined regions")
    p.add_argument("file")
    p.add_argument("--samples", type=int, default=200_000)
    p.add_argument("--half-width", type=float, help="half width of the sampled cube (cm)")
    p.set_defaults(func=_check)

    p = sub.add_parser("volumes", help="estimate material volumes and masses by sampling")
    p.add_argument("file")
    p.add_argument("--samples", type=int, default=1_000_000)
    p.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                   help="sampling box (default: a cube around the model extent)")
    p.add_argument("--store", action="store_true", help="write the volumes into the project")
    p.set_defaults(func=_volumes)

    p = sub.add_parser("new", help="create a project from a template")
    p.add_argument("template", choices=sorted(TEMPLATES))
    p.add_argument("file")
    p.set_defaults(func=_new)

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["gui", *(argv if argv is not None else sys.argv[1:])])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
