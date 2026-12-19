# Reference documentation (local, not committed)

Openly downloadable reference material for the MonteCADlo exporters. Everything in
`reference/` except this README is git-ignored: redistribution rights are unclear, so
fetch the files again from the source URLs below when needed. All items were downloaded
2026-12-19 without login or registration.

| Title | Version / date | Source URL | Local path | License / terms |
|---|---|---|---|---|
| Geant4 Book For Application Developers (complete, 519 pp.; geometry and materials are under *Detector Definition and Response*) | Release 11.5, Rev11.5, 2026-12-04 | https://geant4-userdoc.web.cern.ch/UsersGuides/ForApplicationDeveloper/fo/BookForApplicationDevelopers.pdf (HTML: https://geant4-userdoc.web.cern.ch/UsersGuides/ForApplicationDeveloper/html/index.html) | `geant4/BookForApplicationDevelopers.pdf` | © Geant4 Collaboration. Publicly downloadable; the Geant4 Software License covers the toolkit. The manual has no separate redistribution statement, so keep it for local use only. |
| GDML User's Guide (50 pp.) | Version 3.0.1 (standalone PDF) | https://gdml.web.cern.ch/GDML/doc/GDMLmanual.pdf | `gdml/GDMLmanual.pdf` | CERN / GDML project. Publicly downloadable; no explicit license is stated. |
| GDML release: XSD schema (`gdml.xsd` plus all includes `gdml_core`, `gdml_define`, `gdml_materials`, `gdml_solids`, `gdml_replicas`, `gdml_parameterised`, `gdml_extensions`), example `.gdml` files, release notes, and the bundled user's guide (Version 3.0) | GDML_3_2_0, 2026-06-24 | https://service-spi.web.cern.ch/service-spi/app/releases/GDML/downloads/GDML_3_2_0.tar.gz (linked from https://gdml.web.cern.ch/GDML) | `gdml/GDML_3_2_0/{schema,schema/examples,doc,ReleaseNotes}` | CERN / GDML project, the same schema Geant4 ships. The `.xsd` files are byte-identical to the live canonical schema at `https://service-spi.web.cern.ch/service-spi/app/releases/GDML/schema/`. |
| PHITS User's Manual, English (PDF, 383 pp.) | Ver. 3.35 (PDF dated 2025-04-09; newest PDF published) | https://phits.jaea.go.jp/manual/manualE-phits.pdf | `phits/manualE-phits.pdf` | © JAEA. The manual is publicly downloadable, but the PHITS code itself needs registration. No redistribution terms are given. |
| PHITS User's Manual, English (Sphinx HTML edition: reST sources, figures, search index) | 3.371 documentation (newer than the PDF) | https://phits.jaea.go.jp/manual/PHITS-en/index.html (sources from `…/PHITS-en/_sources/<doc>.rst.txt`, figures from `…/PHITS-en/_images/`) | `phits/PHITS-en/rst/` (137 `.rst.txt`), `phits/PHITS-en/images/` (108 figures), `phits/PHITS-en/docnames.txt`, `phits/PHITS-en/searchindex.js` | © JAEA. Same terms as the PDF. Stored the same way as the local OpenMC and Serpent docs: reST sources with figures, not rendered HTML. |
| PNNL-15870 Rev. 2, *Compendium of Material Composition Data for Radiation Transport Modeling* (298 pp.) | Rev. 2, April 2021 (200-DMAMC-128170) | https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf (OSTI: https://www.osti.gov/biblio/1782721) | `materials/PNNL-15870Rev2.pdf` | U.S. DOE technical report (PNNL, contract DE-AC05-76RL01830), publicly released. See the disclaimer inside the document. |

Verification: every PDF was checked with `file` and `pdfinfo` (page count) and by reading
its title page with `pdftotext`. The PHITS reST sources were checked for HTML or
bot-challenge pages (none found). Every PHITS figure was checked with `file` and is a
real image.

## Existing local docs: `/home/aurja/Nuclear_Knowledge` (do not modify)

- `Serpent/modern_docs/rst/`: reST sources of the current Serpent 2 documentation: input syntax, methodology, tutorials, data, and version history. Figures are in `images/`.
- `Serpent/legacy_wiki/wikitext/`: wikitext dump of the legacy Serpent wiki (134 pages: input syntax manual, output, examples). Includes `images/` and `page_order.txt`.
- `OpenMC/docs/rst/`: reST sources of the OpenMC documentation: Python API, I/O formats (XML input), methods, C API, release notes.
- `OpenMC/examples/`: the official OpenMC example models (pincell, assembly, lattice, jezebel, custom sources, depletion, multigroup, random ray).
- `MCNP/*.pdf`: *MCNP 6.3.2 theory and user manual* (the full manual, including input card syntax) and the LANL *MCNP6 source primer*. `MCNP/core_docs/` holds the MCNP primer v1.0 (2024-04).

## Not obtained

Nothing is missing. Notes:
- There is no PDF of PHITS 3.36 or 3.37: `manualE-phits336.pdf`, `manualE-phits337.pdf` and `manualE-phits3371.pdf` all return 404. The newest content is therefore the 3.371 HTML/reST edition, and the PDF stays at 3.35.
- The PHITS site was not mirrored as rendered HTML. A recursive wget2 crawl escaped into the rest of the site, and a second crawl hung, so the reST sources and figures were fetched directly instead.
