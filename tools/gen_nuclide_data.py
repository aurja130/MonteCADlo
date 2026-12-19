"""Regenerate src/montecadlo/data/nuclides.json from the openmc Python package.

Sources (via openmc.data): natural isotopic abundances (IUPAC/CIAAW) and atomic
masses (AME2020). Run with an interpreter where ``import openmc`` works:

    python tools/gen_nuclide_data.py
"""

import json
from pathlib import Path

import openmc
import openmc.data as d

d.atomic_mass("H1")  # populate the lazily loaded mass table
masses = {name: round(mass, 8) for name, mass in sorted(d.data._ATOMIC_MASS.items())}

abundances: dict[str, dict[str, float]] = {}
for nuclide, frac in d.NATURAL_ABUNDANCE.items():
    element = "".join(ch for ch in nuclide if ch.isalpha())
    abundances.setdefault(element, {})[nuclide] = frac

out = {
    "source": f"openmc {openmc.__version__} (IUPAC natural abundances, AME2020 masses)",
    "atomic_number": dict(sorted(d.ATOMIC_NUMBER.items(), key=lambda kv: kv[1])),
    "natural_abundance": abundances,
    "atomic_mass": masses,  # keys lowercase, e.g. "u235"
}
path = Path(__file__).resolve().parents[1] / "src" / "montecadlo" / "data" / "nuclides.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"wrote {path} ({path.stat().st_size} bytes, {len(masses)} masses)")
