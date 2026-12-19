"""Extract elemental (or printed isotopic) weight fractions from PNNL-15870 Rev. 2 (``pdftotext -layout`` output).

Usage: ``python tools/extract_pnnl.py reference/materials/PNNL-15870Rev2.pdf``
prints ``number<TAB>name<TAB>page<TAB>density<TAB>json(weight fractions)`` per material.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

_HEAD = re.compile(r"^(\d{1,3})\.\s+(\S.*?)\s*$")
_DENS = re.compile(r"Density \(g/cm3\) =\s*([0-9.Ee+-]+)")
_ELEM = re.compile(r"^([A-Z][a-z]?)\s+(\d+)\s+-([0-9.]+)\s")
_PAGE = re.compile(r"^\s{20,}(\d{1,3})\s*$")


def extract(text: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    cur: dict | None = None
    section = None
    page = 0
    for line in text.splitlines():
        line = line.removeprefix("\f")
        if m := _PAGE.match(line):
            page = int(m.group(1))
            for e in out.values():  # number printed at the bottom of the page each entry starts on
                if e["page"] is None:
                    e["page"] = page
            continue
        if (m := _HEAD.match(line)) and "...." not in line:
            cur = {"number": int(m.group(1)), "name": m.group(2), "page": None, "density": None, "wf": {}}
            out.setdefault(cur["number"], cur)
            section = None
            continue
        if cur is None:
            continue
        if cur["density"] is None and (m := _DENS.search(line)):
            cur["density"] = float(m.group(1))
        s = line.strip()
        if s in ("Isotopic", "Elemental"):
            section = s
        elif s.startswith("Comments"):
            section = None
        elif section == "Elemental" and (m := _ELEM.match(s)):
            # ZAID Z000 = natural element; otherwise the row is a specific isotope (e.g. U235, H2 in D2O)
            a = int(m.group(2)) % 1000
            cur["wf"][m.group(1) + (str(a) if a else "")] = float(m.group(3))
    return out


if __name__ == "__main__":
    txt = subprocess.run(["pdftotext", "-layout", sys.argv[1], "-"], capture_output=True, text=True, check=True).stdout
    for n, e in sorted(extract(txt).items()):
        print(f"{n}\t{e['name']}\t{e['page']}\t{e['density']}\t{json.dumps(e['wf'])}")
