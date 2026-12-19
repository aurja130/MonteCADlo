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
  GUI thread. Optional 3D tab: bounded meshes, clipping plane, transparency, and visibility.
- Visibility toggles for every entity; undo/redo; JSON project files; import OpenMC XML
  (`model.xml` or `geometry.xml` + `materials.xml`).
- Export to **OpenMC**, **Serpent 2**, **MCNP6**, **PHITS**, **GEANT4 GDML** and binary
  **STL** (per material or per cell), with a live text preview, per-code capability checks
  and nuclear-data profiles. GDML clips unbounded CSG geometry to a finite world and does
  not encode neutron-transport boundary conditions.

See [PLAN.md](PLAN.md) for design decisions and the roadmap.

## Install (development)

```sh
pyenv virtualenv 3.13.12 montecadlo_venv   # .python-version selects it in this directory
pip install -e ".[dev]"
```

The 3D viewport and STL mesher need `pip install -e ".[3d]"`; all other features need only
the base install. Meshing samples the resolved CSG model on a finite grid and closes solids
at the chosen bounds. It has a work budget rather than silently computing a huge core at
pin-scale resolution; use `--mesh-box` and `--mesh-resolution` to focus on a smaller region.

## Use

```sh
montecadlo                      # GUI (opens a pin cell example)
montecadlo gui model.mcad.json
montecadlo new hexcore model.mcad.json
montecadlo import /path/to/model.xml --from openmc -o model.mcad.json
montecadlo import /path/to/xml-directory --from openmc -o model.mcad.json
montecadlo import run/input --from serpent -o serpent.mcad.json
montecadlo import run/input.mcnp --from mcnp -o mcnp.mcad.json
montecadlo import run/input.phits --from phits -o phits.mcad.json
montecadlo import run/model.gdml --from gdml -o gdml.mcad.json
montecadlo export model.mcad.json --to openmc -o run/      # writes run/model.py
montecadlo export model.mcad.json --to serpent -o run/     # writes run/input
montecadlo export model.mcad.json --to mcnp -o run/        # writes run/input.mcnp
montecadlo export model.mcad.json --to phits -o run/       # writes run/input.phits
montecadlo export model.mcad.json --to gdml -o run/        # writes run/model.gdml
montecadlo export model.mcad.json --to serpent --profile endfb81 -o run/
montecadlo export model.mcad.json --to stl --stl-by material -o run/
montecadlo export model.mcad.json --to stl --stl-by cell --mesh-box -5 -5 -5 5 5 5 --mesh-resolution 0.1 -o run/
montecadlo check model.mcad.json                           # overlap / gap sampling
montecadlo volumes model.mcad.json --samples 1000000 --store
```

The OpenMC export is a script: `python model.py` writes `model.xml`, then run `openmc`.
Import is also available through **File → Import → [format]…** in the GUI.
An OpenMC XML import preserves geometry, materials, lattices, fill transforms and settings;
unsupported or approximated settings produce warnings rather than silently changing the
model. GDML is geometry/materials only, not a transport input with a source and run settings.

For the BEAVRS fixture in this workstation:

```sh
montecadlo import /home/aurja/Programming/OpenMC_inputs/BEAVRS_minimal/aurora_point_kinetics_params/model.xml --from openmc -o beavrs.mcad.json
montecadlo export beavrs.mcad.json --to serpent -o beavrs-serpent/
cd beavrs-serpent && sss2 -omp 8 input
```

Set `SERPENT_ACELIB` to the chosen profile's xsdata directory file and `SERPENT_DATA` to
that file's parent directory before running Serpent. The BEAVRS regression imports the
XML, saves and reloads JSON, compares 2,000 point classifications against OpenMC, then
exports and runs the Serpent deck with a shortened population.
PHITS has no criticality mode; its deck is a fixed-source problem using the model's source.

### Input formats

`montecadlo import INPUT --from FORMAT -o model.mcad.json` reads `openmc` XML,
`serpent` input, `mcnp` input, `phits` sectioned input and `gdml` geometry. The parsers
support analytic CSG surfaces/solids, materials, universes/lattices and fill transforms
where the source format has them. Unsupported geometry syntax is rejected with a
specific error; non-geometric run settings that cannot be represented are reported
as warnings. A successful import does **not** imply that every card in an arbitrary
transport input has an equivalent in MonteCADlo.

STL is an output mesh, not a transport-code model: triangle vertices do not encode CSG
half-spaces, cell universes, materials or nuclear settings. An STL file therefore
cannot be imported as a lossless editable MonteCADlo model.

### Standalone binaries

The [binary workflow](.github/workflows/binaries.yml) builds PyInstaller GUI bundles on
Linux, macOS and Windows when run manually or on a `v*` tag. The bundles include 3D
dependencies and packaged nuclear-data profiles, not external transport executables or
ACE/cross-section libraries. Only the Linux build can be checked on this workstation.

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
For temperature-labelled S(α,β) tables, profiles select/interpolate the Serpent tables
bracketing each material temperature and select the nearest MCNP table. Out-of-range
temperatures are warned about, not silently clamped.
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
- BEAVRS `model.xml` import → project JSON → Serpent 2 input runs in `sss2`; its point
  classifications match the OpenMC model at 2,000 deterministic sample points.

MCNP is not run directly. Its decks are read back with
[openmc_mcnp_adapter](https://github.com/openmc-dev/openmc_mcnp_adapter), which does not
support hexagonal (LAT=2) lattices; those decks are checked against the MCNP manual's element
convention in a unit test only.
