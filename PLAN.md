# MonteCADlo — plan

GUI for building Monte Carlo transport models (geometry + materials) and exporting
them to OpenMC, Serpent 2, MCNP, PHITS, GEANT4 (GDML) and STL.

- License: MIT. Python ≥ 3.11. Linux, macOS, Windows.
- GUI: PySide6 (LGPL; MIT-compatible when dynamically linked — never PyQt, it is GPL).
- Core: numpy only. The core package never imports Qt.

## Decisions (settled)

| # | Topic | Decision |
|---|---|---|
| 1 | Geometry authoring | CSG core: surfaces + region expressions. Primitives (box, cylinder, hex prism, pin…) are *generators* of surfaces/cells, not a second representation. |
| 2 | Surface types | Superset in the core; each exporter lowers what it can (rotated cylinder → GQ, macrobody → planes) and reports what it cannot via a capability check. |
| 3 | Compound entities ("groups") | Organizational only, strict tree (one parent), never affect transport. Exported as names/comments. "Promote group → universe" action later. |
| 4 | Lattices | v1 scope: rectangular (done first) and hexagonal. |
| 5 | Export scope | Runnable inputs: geometry, materials, boundary conditions, minimal run settings (eigenvalue: particles/batches/inactive/source). Tallies later. |
| 6 | Code order | OpenMC → Serpent 2 → MCNP → PHITS → GEANT4 (GDML) → STL. |
| 7 | Identity | Internal short random `uid`s for references; user `name`s; integer IDs assigned at export, user-pinnable via `id`, stable across exports. |
| 8 | Project file | JSON, `schema_version` + migrations. Regions stored as expression strings over uids. |
| 9 | Units | cm everywhere (GDML gets `lunit="cm"`). |
| 10 | Nuclear data | Export-time *data profile*: library suffixes, generic→code S(α,β) names, natural-element handling. Nuclides named GNDS-style (`U235`, `Am242_m1`). |
| 11 | Headless core | `montecadlo` package usable from Python and a CLI (`montecadlo export/check/new`); GUI is a layer on top. |
| 12 | Importers | OpenMC XML early; MCNP later. |
| — | Visibility | View-only state. Never affects export. |
| — | Numeric fields | Accept expressions over named model parameters (`pitch = 1.26`, `r = pitch*0.325`), evaluated by a whitelisted AST evaluator. Exports write resolved numbers. |
| — | Boundary conditions | Per surface (OpenMC style): transmission, vacuum, reflective, white. Exporters translate (Serpent `outside` cell + `set bc`; MCNP `*`/graveyard). |

## Architecture

```
src/montecadlo/
  core/
    expr.py        safe expression evaluator + parameter resolution
    surfaces.py    surface types: coefficients, vectorized evaluation
    region.py      CSG region AST, parser (& | ~ ( ), juxtaposition = &), formatter, De Morgan
    model.py       Model, Material, Cell, Universe, RectLattice, Group, RunSettings
    geometry.py    vectorized point classification through universes/lattices, probe, overlap check
    io.py          JSON save/load, schema versioning
    nuclides.py    element/nuclide data (natural abundances, masses) → data/nuclides.json
  export/
    base.py        Exporter interface, Issue, ID assignment, DataProfile
    openmc.py      Python-API script (build_model() → openmc.Model)
    serpent.py     Serpent 2 input
  templates.py     pin cell, Godiva, 3×3 lattice assembly
  cli.py           montecadlo [gui|export|check|new]
  gui/
    document.py    ModelDocument (model + QUndoStack + change signal) and undo commands
    main_window.py menus, docks, toolbar
    model_tree.py  tree with visibility checkboxes
    slice_view.py  2D slice raster: pan/zoom/pick/probe, color by cell/material, outlines, surface overlay
    properties.py  property editor for the selected entity
    preview.py     live export preview + capability issues
tests/
tools/gen_nuclide_data.py   regenerates data/nuclides.json from the openmc Python package
```

Data model:

- `Cell.fill` is one of `void`, material, universe, lattice. Cells belong to exactly one universe; `Model.root` is the root universe.
- `Group.members` hold uids of any entity kind, including other groups.

## Rendering strategy

- **2D slices (now):** classify pixel centers by point-in-cell evaluation (what MCNP/Serpent/OpenMC plotters do). Exact, cost independent of model size.
- **3D (later):** what CAD does — boundary representation tessellated into triangles and rasterized on the GPU. For CSG: mesh each universe's cells clipped to a world box with manifold3d (`level_set` for non-primitive quadrics), mesh each universe once and instance it, render in VTK via pyvistaqt. Same meshes → STL. GPU ray-cast of the CSG tree is the fallback if instancing does not scale.

## Code quirks found by running the codes

- Serpent: group constant generation is on by default and aborts unless active cycles are a multiple of 20 → always `set gcu -1`.
- Serpent: `outside` cells may not contain unions; reflective/periodic BCs need a single-surface outer boundary (`rect`/`cuboid`/`sqc`/hex). The exporter synthesizes `mcad_boundary` from the boundary planes; vacuum-only boundaries become disjoint outside cells.
- Serpent: `burn 1` requires a material volume or mass.
- Serpent: square lattice (type 1) rows are listed bottom row first; centre coordinates, single pitch.
- Serpent: `trans f <cell> x y z <M> 1` takes our fill matrix M (u = M(p − t)) row by row, not Mᵀ (checked by plotting); ORD = 1.
- Serpent: card names (`pin`, `plot`, `set`, `mat`, `trans`, …) cannot be used as cell/universe/material names → renamed.
- Isomer ZAIDs depend on the library, not the code: LANL ENDF71x and Lib81 use `Z*1000 + A + 300 + 100*m` (Am-242m = 95642); VTT `s2v0_endfb71` and JEFF-4.0 ACE use `Z*1000 + (A mod 100) + 300 + 100*(m−1)` (Am-242m = 95342, Co-58m = 27358). PHITS documents `Z*1000 + A + 50`.
- Data sets: ENDF71x has no O-18 (merged into O-16 by the profiles); Lib81 has no natural carbon (C-12 only); the JEFF-4.0 ACE set has no S(α,β) tables.
- OpenMC: `RectLattice.universes` rows are top row first; universe and lattice IDs share one namespace.
- Hex lattices: core uses OpenMC's ring layout. Serpent type 2 (X-type) = orientation `x`, fast index along 0°, slow along 60°; type 3 (Y-type) = orientation `y`, fast along 90°, slow along 30°; positions of the n×n parallelogram outside the rings get the outer universe (or a synthetic empty one).
- MCNP: element [1,0,0] lies beyond the 1st lattice surface, [-1,0,0] the 2nd, [0,±1,0] the 3rd/4th, [-1,1,0]/[1,-1,0] the 5th/6th (LAT=2). Fill universes are positioned relative to element [0,0,0], so the exporter centres [0,0,0] on the lattice-universe origin and shifts it with `fill=L (tx ty 0)`. Cells need at least one surface: "everywhere" cells use `-S : S` with a huge sphere. Graveyard = complement of the boundary-condition surfaces.
- PHITS: same cell/surface/lattice syntax as MCNP, but sections, outer void material `-1`, no `imp`, `fill=U(o1 o2 o3 b1 … b9)`, `nlib=` per material, `c` comments not allowed in `[ Material ]`, 200-column lines. No k-eigenvalue mode → exported as fixed source.

## Verification strategy

- Unit tests for expressions, regions, classification, JSON round trip, capability checks.
- **Cross-checks against real codes** (skipped when codes are absent):
  - OpenMC: `openmc.lib.find_material` at sample points must match our classifier (pin cell, rect and both hex orientations); k-eff for Godiva ≈ 1.
  - Serpent: `sss2 -plot` PNG pixel colours (material `rgb`) must match our classifier (rect and both hex orientations); k-eff for Godiva ≈ 1.
  - Pin cell / lattice k∞ OpenMC vs Serpent within library-difference tolerance.
  - MCNP (not runnable here): decks are converted back with the independent openmc_mcnp_adapter and run in OpenMC (Godiva k-eff, pin-cell k∞ vs the OpenMC export, `find_material` maps). The adapter has no LAT=2 support, so hex MCNP decks are only checked against the manual's element convention in a unit test.
- Env: `MONTECADLO_OPENMC_PYTHON` = interpreter with `openmc` importable; `MONTECADLO_MCNP_ADAPTER` = adapter `src` dir (or install it there); `openmc` and `sss2` on PATH; usual cross-section env vars.

## Milestones

### M1 — scaffold (done)
- [x] Packaging: `pyproject.toml`, MIT `LICENSE`, README, `.gitignore`, pyenv `.python-version` (`montecadlo_venv`), git init
- [x] Core: expr, surfaces (planes, axis cylinders, sphere), region, model, geometry, io, nuclide data
- [x] Rect lattices (2D)
- [x] OpenMC exporter + cross-check tests
- [x] Serpent exporter + cross-check tests
- [x] Templates: pin cell, Godiva, 3×3 assembly
- [x] CLI: export, check, new
- [x] GUI: main window, tree with visibility, slice view (pan/zoom/plane/probe/pick), properties editor with undo, live preview, export, geometry check

### M2 — breadth
- [x] Hex lattices (OpenMC `x`/`y` orientation ↔ Serpent types 2/3 ↔ MCNP LAT=2), cross-checked by point queries
- [x] Cones, tori, general quadric; surface/fill transforms (translation, rotation)
- [x] MCNP exporter (`*`/`+` BCs, graveyard, IMP, LAT=1/2, TMP, MT)
- [x] PHITS exporter (fixed source; geometry identical to the MCNP deck; not run — PHITS unavailable)
- [ ] Run hex MCNP decks through MCNP (or an adapter with LAT=2) once available
- [ ] Run PHITS decks once PHITS is available
- [x] Outer universe for rectangular lattices
- [x] Primitive generators (box, cylinder, hex prism, pin builder) in GUI
- [x] Lattice grid editor; material library (72 PNNL-15870 materials) + enrichment helper
- [x] Stochastic volume/mass estimation (then Serpent `burn 1` + `vol`)
- [x] Surface traces for surfaces of intermediate universes
- [x] Data profiles: `endfb71`, `endfb71x`, `endfb81`, `jeff40` (selectable in the GUI preview), checked against the local libraries and run in Serpent
- [x] Render slices off the GUI thread (half resolution while panning/zooming)

### M3 — 3D and more formats
- [x] 3D viewport with background sampled CSG meshing, opacity, clipping planes and per-entity visibility (manifold3d level-set callback crashed on this environment; scikit-image marching cubes is used, bounded by sample/work budgets)
- [x] Binary STL export (per cell / per material, configurable voxel spacing and bounds)
- [x] GEANT4 GDML exporter (bounded solids, mother/daughter hierarchy; schema + point-classification checks; GEANT4 not installed)
- [x] OpenMC XML importer (`model.xml` or split files) and BEAVRS geometry point checks
- [x] MCNP input importer (CSG, materials, rectangular/hex lattices, fill transforms)
- [x] Serpent 2 input importer (surfaces, CSG, pin/nest, lattices, materials, transforms, includes)
- [x] PHITS input importer (sectioned MCNP-compatible geometry/materials; fixed-source settings warn)
- [x] GEANT4 GDML importer (supported analytic solids and placement hierarchy)
- [x] Document STL as triangle-only: cannot reconstruct a transport model's CSG/materials
- [x] Packaging: PyInstaller binary builds configured in CI for Linux/macOS/Windows; local Linux binary built and launched
- [ ] Run and inspect macOS/Windows release artifacts on those operating systems

### Proposed next scope — run settings and material modifiers (not implemented)

1. Validate coupled run settings in the model and at export: positive particles/batches,
   `0 ≤ inactive < batches`, and ordered source-box bounds. Keep rejected GUI edits undo-safe.
   Warn when a target cannot represent the selected run settings.
2. Replace the free-text S(α,β) editor with profile-aware choices. Show the code-specific
   table mapping and supported temperature range; preserve imported custom names, but
   identify unavailable names and out-of-range temperatures before export.
3. Store the selected nuclear-data profile with the JSON project. Reopening the GUI and
   exporting on the CLI should use it unless `--profile` explicitly overrides it;
   missing custom profiles should produce a clear error, not silently choose another.
4. Add focused tests for invalid settings, GUI edits, JSON round trips, profile selection,
   and per-code export diagnostics.

This scope does not add transport-code-specific run modes or solver controls.
