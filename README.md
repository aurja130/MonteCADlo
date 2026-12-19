# MonteCADlo

A GUI for building Monte Carlo transport models (CSG geometry + materials) and exporting
them as inputs for transport codes. MIT licensed; runs on Linux, macOS and Windows.

Status: early development. Working today:

- Model: surfaces (planes, cylinders, spheres, cones, tori, general quadrics; translate/rotate),
  CSG cells, universes with fill translation/rotation, rectangular and hexagonal lattices,
  materials, organizational groups, named parameters/expressions.
- Building helpers: primitives (box, cylinder, hex prism, pin builder), lattice grid editor,
  material library (72 PNNL-15870 compositions, UO2 enrichment helper), stochastic volumes.
- 2D slice view: pan (drag), zoom (wheel), xy/xz/yz planes, click-to-select, probe readout,
  colour by material or cell, outlines, surface traces, overlap highlighting; renders off the
  GUI thread.
- Visibility toggles for every entity; undo/redo; JSON project files.
- Export to **OpenMC** (Python API script), **Serpent 2**, **MCNP6** and **PHITS**, with a live
  preview, per-code capability checks and nuclear-data profiles.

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
montecadlo export model.mcad.json --to phits -o run/       # writes run/input.phits
montecadlo export model.mcad.json --to serpent --profile endfb81 -o run/
montecadlo check model.mcad.json                           # overlap / gap sampling
montecadlo volumes model.mcad.json --samples 1000000 --store
```

The OpenMC export is a script: `python model.py` writes `model.xml`, then run `openmc`.
PHITS has no criticality mode; its deck is a fixed-source problem using the model's source.

### Nuclear-data profiles

A profile maps nuclides, natural elements, isomers and S(α,β) names to a library's naming
for each code. Built in:

| Profile | Serpent | MCNP / PHITS |
|---|---|---|
| `endfb71` (default) | VTT `s2v0_endfb71` (`.03c`) | LANL ENDF71x (`.80c`) |
| `endfb71x` | ENDF71x (`.80c`) | ENDF71x (`.80c`) |
| `endfb81` | Lib81 (`.10c`) | Lib81 (`.10c`) |
| `jeff40` | JEFF-4.0 ACE (`.40c`, no S(α,β)) | JEFF-4.0 ACE (`.40c`) |

Exports warn about names missing from the library in `SERPENT_ACELIB` / `$DATAPATH/xsdir`.
Own profiles go in `profiles.json` in the user config directory (or the file named by
`MONTECADLO_PROFILES`), in the format of `src/montecadlo/data/profiles.json`.

## Tests

```sh
pytest                                    # unit + GUI tests (offscreen)
MONTECADLO_OPENMC_PYTHON=$(pyenv prefix openmc_venv)/bin/python \
MONTECADLO_MCNP_ADAPTER=/path/to/openmc_mcnp_adapter/src pytest -m integration
```

Integration tests run the real codes and are skipped when they are unavailable. They need
`openmc` and `sss2` on `PATH`, `OPENMC_CROSS_SECTIONS` and `SERPENT_ACELIB`
(`MONTECADLO_DATA_ROOT` = a Serpent data tree with `endf71/`, `endf71x/`, `endf81/`,
`jeff40/` enables the profile checks). They check:

- Godiva k-eff ≈ 1 in OpenMC, Serpent and (via the adapter) the MCNP deck.
- Pin-cell k∞ agrees between OpenMC and Serpent, and between the OpenMC and MCNP exports.
- OpenMC `find_material` and Serpent geometry-plot pixels match MonteCADlo's own classifier
  point by point for rectangular and hexagonal lattices (both orientations); the
  adapter-converted MCNP deck does so for the pin cell and the rectangular lattice.
- Every name each profile writes exists in its Serpent and MCNP library; the pin cell runs in
  Serpent with each profile.

MCNP is not run directly. Its decks are read back with
[openmc_mcnp_adapter](https://github.com/openmc-dev/openmc_mcnp_adapter), which does not
support hexagonal (LAT=2) lattices; those decks are checked against the MCNP manual's element
convention in a unit test only.
