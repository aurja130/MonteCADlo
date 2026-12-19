# MonteCADlo

MonteCADlo is a desktop app for building Monte Carlo transport models. It opens with
a pin-cell example; you do not need OpenMC, Serpent, MCNP, PHITS or nuclear-data files
just to use the GUI.

## Install and open the GUI

### Option 1: Download a ready-made bundle

If the [Standalone binaries workflow](https://github.com/aurja130/MonteCADlo/actions/workflows/binaries.yml)
has a successful run, open it and download the artifact for your operating system:
`MonteCADlo-Linux`, `MonteCADlo-macOS` or `MonteCADlo-Windows`. GitHub may ask you
to sign in to download an Actions artifact.

1. Extract the downloaded ZIP. It contains another archive
   (`MonteCADlo-Linux.tar.gz`, `MonteCADlo-macOS.tar.gz` or
   `MonteCADlo-Windows.zip`); extract that too.
2. Keep the resulting `MonteCADlo` folder intact. Do not move only the executable
   out of it.
3. Open it:

   - **Linux:** In a terminal in the folder containing `MonteCADlo`, run
     `./MonteCADlo/MonteCADlo`.
   - **macOS:** In Terminal in the folder containing `MonteCADlo`, run
     `./MonteCADlo/MonteCADlo`.
   - **Windows:** Open `MonteCADlo` in File Explorer and double-click
     `MonteCADlo.exe`. From PowerShell in its parent folder, the equivalent is
     `.\MonteCADlo\MonteCADlo.exe`.

If a bundle will not start, use the source installation below. macOS may block
the unsigned bundle; the source installation avoids that download.

### Option 2: Install from this repository

Open the [MonteCADlo repository](https://github.com/aurja130/MonteCADlo), choose
**Code → Download ZIP**, and extract it, or use an existing checkout. Open a
terminal **inside the extracted folder containing `pyproject.toml`**. Install
[Python 3.13](https://www.python.org/downloads/) first if you do not have it.
The project requires Python 3.11 or newer.

**Linux:** In your file manager, open the extracted repository folder and choose
**Open in Terminal**. Check `python3 --version` first. If it is older than 3.11,
install a newer Python from your distribution and use its command in place of
`python3`. If creating the environment fails because `venv` is missing, install
your distribution's Python venv package (for example `python3-venv` on Debian/Ubuntu).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install ".[3d]"
.venv/bin/montecadlo
```

**macOS:** Install Python 3.13 from the link above, then open a new Terminal window.
Type `cd ` (including the space), drag the extracted repository folder into Terminal,
and press Return before running these commands:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install ".[3d]"
.venv/bin/montecadlo
```

**Windows:** Install Python 3.13 from the link above with the Python launcher
enabled. In File Explorer, open the repository folder, click the address bar,
type `powershell` and press Enter. Then run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install ".[3d]"
.\.venv\Scripts\montecadlo.exe
```

The commands create a private `.venv` folder, install the GUI and its optional 3D
viewport, then open MonteCADlo. To reopen it later, run only the **last command**
for your platform from the same repository folder. You do not need to activate the
environment or change PowerShell execution policy. If the large 3D dependency
download fails, replace `".[3d]"` in the install command with `"."` for the
2D GUI.

## First use

The GUI starts with an editable pin-cell example. Use **File → Import** to open an
OpenMC XML model, Serpent 2 input, MCNP input, PHITS input or GDML geometry. Use
**File → Save as…** to keep an editable `.mcad.json` project, and **File → Export**
to write a transport input or an STL mesh. The **3D** tab displays bounded CAD
surfaces tessellated independently of the sampled STL export. If a surface cannot be
represented faithfully, the viewport reports it instead of drawing a coarse substitute.
Unsupported input constructs are reported instead of being silently changed; STL
cannot be imported back as an editable CSG/material model.

Exported transport inputs need the corresponding external transport program and
its nuclear-data libraries to run. Those programs and libraries are not included
in either installation method.
