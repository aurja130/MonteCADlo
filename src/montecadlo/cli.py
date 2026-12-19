"""Command line: ``montecadlo [gui] [FILE]``, ``export``, ``check``, ``new``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import io
from .core.geometry import check_geometry, model_extent
from .export import EXPORTERS, PROFILES
from .templates import TEMPLATES


def _export(args: argparse.Namespace) -> int:
    model = io.load(args.file)
    result = EXPORTERS[args.to].export(model, PROFILES[args.profile])
    for issue in result.issues:
        print(issue, file=sys.stderr)
    if not result.ok:
        return 1
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in result.files.items():
        (out / name).write_text(text, encoding="utf-8")
        print(out / name)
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
    p.add_argument("--profile", choices=sorted(PROFILES), default="endfb71")
    p.add_argument("-o", "--output", default=".", help="output directory")
    p.set_defaults(func=_export)

    p = sub.add_parser("check", help="sample points for overlaps / undefined regions")
    p.add_argument("file")
    p.add_argument("--samples", type=int, default=200_000)
    p.add_argument("--half-width", type=float, help="half width of the sampled cube (cm)")
    p.set_defaults(func=_check)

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
