# MonteCADlo

A GUI for building Monte Carlo transport models (CSG geometry + materials) and exporting
them as inputs for transport codes. MIT licensed; runs on Linux, macOS and Windows.

Status: early scaffold. Working today:

- Model: surfaces (planes, axis cylinders, spheres), CSG cells, universes, rectangular
  lattices, materials, organizational groups, named parameters/expressions.
- 2D slice view: pan (drag), zoom (wheel), xy/xz/yz planes, click-to-select, probe readout,
  colour by material or cell, outlines, surface traces, overlap highlighting.
- Visibility toggles for every entity; undo/redo; JSON project files.
- Export to **OpenMC** (Python API script) and **Serpent 2**, with a live preview and
  per-code capability checks.

See [PLAN.md](PLAN.md) for design decisions and the roadmap.

## Install (development)

```sh
pyenv virtualenv 3.13.12 montecadlo_venv   # .python-version selects it in this directory
pip install -e ".[dev]"
```

## Use

```sh
montecadlo                      # GUI (opens a pin cell example)
montecadlo gui model.mcad.json
montecadlo new assembly3x3 model.mcad.json
montecadlo export model.mcad.json --to openmc -o run/      # writes run/model.py
montecadlo export model.mcad.json --to serpent -o run/     # writes run/input
montecadlo check model.mcad.json                           # overlap / gap sampling
```

The OpenMC export is a script: `python model.py` writes `model.xml`, then run `openmc`.

## Tests

```sh
pytest                                    # unit + GUI tests (offscreen)
MONTECADLO_OPENMC_PYTHON=$(pyenv prefix openmc_venv)/bin/python pytest -m integration
```

Integration tests run the real codes and are skipped when they are unavailable. They need
`openmc` and `sss2` on `PATH`, `OPENMC_CROSS_SECTIONS` and `SERPENT_ACELIB`. They check:

- Godiva k-eff ≈ 1 in both codes.
- Pin-cell k∞ agrees between OpenMC and Serpent.
- OpenMC `find_material` and Serpent geometry-plot pixels match MonteCADlo's own
  classifier point by point.
