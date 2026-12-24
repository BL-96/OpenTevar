# OpenTevar

<!-- Badges: enable once the public repository and its Zenodo record exist
     (docs/RELEASING.md). Replace the DOI.
[![tests](https://github.com/BL-96/OpenTevar/actions/workflows/tests.yml/badge.svg)](https://github.com/BL-96/OpenTevar/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)

**Virtual stent-graft deployment in the thoracic aorta, from the patient's CT
to an Abaqus/Explicit deck, written entirely in Python.** OpenTevar
takes the segmented surfaces of a dissected aorta (wall, true lumen, flap) or
of an aneurysm, builds a structured hexahedral mesh of the wall and of the
dissection flap, brings a delivery catheter and a commercial endograft onto
the patient's centerline, and writes a complete Abaqus/Explicit deck that
crimps the device, bends it along the arch and releases it in the true lumen.
No Fortran user subroutine and no CAE template: every line of the deck comes
from versioned code, so a new patient is a new folder, not a new model.

![The GUI on CASE0: true lumen (red), false lumen (blue) and dissection flap of the generated vessel mesh](docs/images/gui_inspect_case0.png)

<!-- FIGURES TO ADD (instructions in docs/RELEASING.md, "Figures"):
     1. hero image: released graft in the true lumen vs the post-op stent (ParaView)
     2. GIF of the deployment (crimp -> bend -> release), 10-15 s
     3. pipeline diagram: CT surfaces -> mesh -> deck -> Abaqus -> validation -->

## Features

- **Patient-specific geometry**: centerlines with maximum-inscribed-sphere
  radius, cross-sections and Fourier smoothing; the aorta stays in the CT
  frame, catheter and device are brought onto it.
- **Hexahedral mesh** of the aortic wall (C3D8R, 4 elements through the
  thickness) and of the dissection flap, merged into one conforming Part,
  with automatic true/false lumen classification.
- **Subroutine-free delivery**: crimping, bending along the centerline,
  optional pre-expansion and progressive release are written as nodal
  boundary conditions; the deck runs without `user=` and without a Fortran
  compiler.
- **Device library**: commercial endografts (nitinol wire + graft fabric) are
  read from library entries with a versioned schema; the deck crimps them from
  their nominal shape, so the wire stores the energy that reopens it.
- **Contact scheduling** that has gone through crimp and release on clinical
  cases: device ↔ wall and flap from the first release, flap ↔ false-lumen
  wall without initial overclosure, no flap pairs for an aneurysm.
- **Checks before spending a licence token**: static deck check, landing-zone
  fit check, increment estimate, structural regression test of the deck.
- **GUI and CLI** on the same functions: a seven-step PyQt5 window and a
  phase-by-phase command line (`check`, `geometry`, `preprocess`, `deploy`,
  `validate`), plus campaigns of runs from a JSON manifest. Every GUI label
  is linked to its code variable in [`docs/GUI_LABELS.md`](docs/GUI_LABELS.md).

## What runs without Abaqus

| step | needs | output |
|---|---|---|
| geometry (STL surfaces → centerlines, sections) | VMTK, `pip install vmtk` (Python ≥ 3.12) | `output/geom/*.vtp` |
| preprocess (mesh) | Python only | vessel `.inp` |
| deploy (catheter, device, steps, contacts) | Python only | `run/assembly_final.inp` |
| simulation | **Abaqus/Explicit** 2024 or 2025 licence | `.odb` |
| post-processing / video | Abaqus Python, ParaView | `.pvd`, `.mp4` |

Everything up to the complete deck runs on a laptop with open-source Python
packages. Abaqus is needed only to run the deck.

## Tutorial: CASE0, from the STL surfaces to the deck

CASE0 is an idealised dissected aorta shipped with the code (no patient data,
[details](examples/CASE0/README.md)), and
[`endograft_template`](examples/devices/endograft_template/README.md) a
generic ring-stent endograft (four nitinol Z-rings, fabric membrane,
sutures; 31.3 mm, i.e. 20% oversizing on the CASE0 proximal landing zone).
Python 3.12 or 3.13, Windows or Linux:

```bash
git clone https://github.com/BL-96/OpenTevar.git
cd OpenTevar
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt vmtk
python examples/CASE0/run_case0_template.py ../CASE0_tutorial
```

In about a minute it runs the same phases as a real case, through the same
command line (`tevar_case.py`): **geometry** (VMTK centerlines with the
maximum-inscribed-sphere radius, 200 aortic cross-sections, flap
centerline) from `case/*.stl`, **preprocess** (hexahedral wall and flap,
true/false lumen classification) and **deploy** (catheter on the landing
zone 60–120 mm, crimp, bend along the arch, proximal-first release in the
true lumen). It ends with `check_deck: OK` and the path of
`../CASE0_tutorial/run/assembly_final.inp` (~216 000 nodes). With Abaqus:

```bash
cd ../CASE0_tutorial/run
abaqus job=case0_tutorial input=assembly_final.inp datacheck double=both interactive
abaqus job=case0_tutorial input=assembly_final.inp double=both cpus=4 interactive
```

The deck fits an academic *teaching* licence (~250 000 nodes, 4 cpus).
<!-- RESULTS: replace this comment with the outcome of the run (completed
     steps, wall-clock time, ALLKE/ALLIE) once verified. -->

Each phase can be run alone, e.g. `python tevar_case.py preprocess
../CASE0_tutorial`, and the GUI (`python launch_gui.py`) opens the same
folder.

### Regression check

`python examples/CASE0/run_case0.py ../CASE0_check` (Python 3.10+, no VMTK)
builds CASE0 from the shipped centerlines with a placeholder tube and
compares the deck with [`expected.json`](examples/CASE0/expected.json): it
must end with `CASE0: matches expected.json`. CI runs it on Windows and
Linux.

## Your own case

Put the segmented surfaces in a folder (`Aorta`, `TL`, `FL`, `FLAP`, any of
`.stl .vtp .vtu .vtk .ply .obj`; only `Aorta` for an aneurysm, with
`--pathology aneurysm`) and run the
phases:

```bash
python tevar_case.py check      <case>
python tevar_case.py geometry   <case>                              # needs VMTK
python tevar_case.py preprocess <case>
python tevar_case.py deploy     <case> --device-library <entry> --landing-zone 120mm,230mm
python tools/check_deck.py      <case>/run/assembly_final.inp
```

or open the GUI: `pip install -r requirements.txt`, then
`python launch_gui.py`. Each phase starts from the files of the previous one,
so a new landing zone or device is a new `deploy`, not a new mesh.

## Optional components

- **VMTK** is needed by the geometry phase only. Installed with pip in the
  same environment it is found automatically; a VMTK elsewhere (e.g. an old
  conda VMTK 1.4) is set with `VMTK_PYTHON` in `.env` (template:
  `.env.example`).
- The **post-operative validation** (`TEVAR_validation`, comparison of the
  simulated stent with the post-op CT) and the generator of the
  **commercial device library** are companion repositories, not public
  yet. The repository ships a generic device,
  `examples/devices/endograft_template`, with its generator, and three
  ready meshes in the families of common devices (C-TAG-, Relay Pro- and
  Najuta-like) sized on CASE0: `run_case0_template.py --device <ID>`, see
  [examples](examples/README.md#three-example-devices-on-case0).

## Documentation

- [Developer guide](docs/DEVELOPER.md): the patient folder, every phase, the
  Abaqus deck (materials, steps, contacts), configuration, layout, tests.
- [Module inventory](docs/MANUAL.md), [geometry front end](docs/GEOM_FRONTEND.md),
  [examples and campaigns](examples/README.md),
  [ParaView videos](paraview/README.md).
- [Rules for AI coding agents](AGENTS.md): invariants and checks for agents
  that change this code.
- [Changelog](CHANGELOG.md).

## Tests

```bash
python -m pytest            # fast, seconds
python -m pytest -m slow    # synthetic case, CASE0 and the tutorial to the deck, ~5 min
```

CI runs both on Windows (pinned versions) and Linux (latest versions). The
CASE0 deck is compared structurally (keywords, sets, ids and connectivity
exactly, coordinates within 1e-4 mm), so the check passes on any platform;
its SHA-256 is printed as information.

## How to cite

If you use OpenTevar, please cite the software with the version you used
([`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button
reads it, and every release has its own Zenodo DOI). A paper describing the
pipeline is in preparation and will be added here once published.

## License

[MIT](LICENSE), code and CASE0 geometry. The CASE0 geometry was created at
Ghent University.
