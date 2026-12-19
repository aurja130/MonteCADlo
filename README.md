# MonteCADlo

A GUI for building Monte Carlo transport models (CSG geometry + materials) and exporting
them as inputs for transport codes. MIT licensed; runs on Linux, macOS and Windows.

Status: early scaffold. Working today:

- Model: surfaces (planes, axis cylinders, spheres), CSG cells, universes, rectangular and
  hexagonal lattices, materials, organizational groups, named parameters/expressions.
- 2D slice view: pan (drag), zoom (wheel), xy/xz/yz planes, click-to-select, probe readout,
  colour by material or cell, outlines, surface traces, overlap highlighting.
- Visibility toggles for every entity; undo/redo; JSON project files.
- Export to **OpenMC** (Python API script), **Serpent 2** and **MCNP6**, with a live preview
  and per-code capability checks.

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
montecadlo new hexcore model.mcad.json
montecadlo export model.mcad.json --to openmc -o run/      # writes run/model.py
montecadlo export model.mcad.json --to serpent -o run/     # writes run/input
montecadlo export model.mcad.json --to mcnp -o run/        # writes run/input.mcnp
montecadlo check model.mcad.json                           # overlap / gap sampling
```

The OpenMC export is a script: `python model.py` writes `model.xml`, then run `openmc`.

## Tests

```sh
pytest                                    # unit + GUI tests (offscreen)
MONTECADLO_OPENMC_PYTHON=$(pyenv prefix openmc_venv)/bin/python \
MONTECADLO_MCNP_ADAPTER=/path/to/openmc_mcnp_adapter/src pytest -m integration
```

Integration tests run the real codes and are skipped when they are unavailable. They need
`openmc` and `sss2` on `PATH`, `OPENMC_CROSS_SECTIONS` and `SERPENT_ACELIB`. They check:

- Godiva k-eff ≈ 1 in OpenMC, Serpent and (via the adapter) the MCNP deck.
- Pin-cell k∞ agrees between OpenMC and Serpent, and between the OpenMC and MCNP exports.
- OpenMC `find_material` and Serpent geometry-plot pixels match MonteCADlo's own classifier
  point by point for rectangular and hexagonal lattices (both orientations); the
  adapter-converted MCNP deck does so for the pin cell and the rectangular lattice.

MCNP is not run directly. Its decks are read back with
[openmc_mcnp_adapter](https://github.com/openmc-dev/openmc_mcnp_adapter), which does not
support hexagonal (LAT=2) lattices; those decks are checked against the MCNP manual's element
convention in a unit test only.
