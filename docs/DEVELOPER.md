# Developer guide

The full documentation of the pipeline, for whoever runs real cases or changes
the code. The project overview and the five-minute quick start are in the
[README](../README.md).

## Working with AI agents

The repository is meant to be operated by AI coding agents under the
supervision of the analyst. The agent's working rules (where each thing
lives, the invariants, the code conventions and the checks to run) are in
[`AGENTS.md`](../AGENTS.md). The invariants that matter most:

- mesh generation, contact handling and deck export are validated on a
  clinical case: a refactor must leave the deck **byte-for-byte identical**
  on the same machine
  (the slow tests and `examples/CASE0/expected.json` check it structurally
  on any machine, `run_case0.py` prints the SHA-256 to compare);
- no Fortran subroutine and no CAE template: every line of the deck comes
  from versioned code, the physics from `pipeline/deck_physics.py`;
- the deploy centerline must carry `MaximumInscribedSphereRadius`;
- patient data never enter the repository; cases and outputs live outside it;
- `.odb` files are not deleted without the analyst's confirmation.

The analyst stays responsible for the physical choices and for accepting each
result: the agent prepares, launches and checks (`pytest`, `check_deck`, the
Abaqus datacheck, energy ratios, the post-op CT metrics of
`TEVAR_validation`).

---

## Contents

1. [Working folders](#1-working-folders)
2. [Installation](#2-installation)
3. [The patient folder](#3-the-patient-folder)
4. [Quick start](#4-quick-start)
5. [The pipeline, phase by phase](#5-the-pipeline-phase-by-phase)
6. [The Abaqus deck](#6-the-abaqus-deck)
7. [Configuration](#7-configuration)
8. [Repository layout](#8-repository-layout)
9. [Tests and checks](#9-tests-and-checks)
10. [Rules for developers](#10-rules-for-developers)
11. [Known issues and open questions](#11-known-issues-and-open-questions)

---

## 1. Working folders

This repository holds only code. Two optional companion components live
elsewhere and are found by path:

| external folder | used here by | needed for | how it is found |
|---|---|---|---|
| device library, `<library>/<entry>` | `pipeline/device_library.py` | deploy with a commercial device | `--device-library`, `TEVAR_DEVICE_LIBRARY`, or by walking up the tree |
| `TEVAR_validation/run_case.py` | `pipeline/validation_runner.py` | **validate** phase only | `TEVAR_VALIDATION`, or by walking up the tree |
| VMTK | `pipeline/vmtk_runner.py` | **geometry** phase only | `pip install vmtk` in this environment, or `VMTK_PYTHON` |

The repository ships one device entry, `examples/devices/endograft_template`
(a generic ring-stent graft with its generator), so that the whole chain runs
from a fresh clone.

From the **preprocess** phase up to the deck, this repo plus the device library
entry is all you need. No case file and no output lives in here: the code is
here, the cases live wherever you like.

The format of a library entry is a contract between two repos, defined in
`pipeline/device_library.py` and in `endograft_precrimp/library.py`
(`SCHEMA_VERSION`): if you change it on one side, change it on the other too.

```
<entry>/
├── device.json           manifest (schema, manufacturer, part_name, nominal/crimped radii)
├── device_expanded.inp   nominal geometry
├── device_crimped.inp    stage A output
└── sutures.json          only if the graft is tied with *Equation
```

## 2. Installation

**Python ≥ 3.10** (developed on 3.10 Windows, also tested on 3.13 Linux).

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`PyQt5` and `pyvistaqt` are only needed by the GUI; the command line only needs
numpy, scipy, vtk and pyvista.

**VMTK** (*geometry* phase only): `pip install vmtk` (wheels for Python
3.12–3.14 on Windows, Linux and macOS; it pins `vtk==9.6.2`, which pyvista
accepts). Installed in the same environment it is found automatically. A
VMTK in another environment (e.g. the old conda VMTK 1.4, Python 3.6) is set
with `VMTK_PYTHON`: the pipeline always calls it in a subprocess.

**`.env`** — copy `.env.example` to `.env` (not versioned) and set what
autodetection does not find on your machine: `TEVAR_PYTHON`, `VMTK_PYTHON`,
`TEVAR_DEVICE_LIBRARY`, `TEVAR_VALIDATION`, `TEVAR_CASES`. It is read by
`run_tevar.bat` (GUI), `tevar_case.py` (CLI) and the GUI.

**Abaqus**: the deck targets Abaqus/Explicit 2024 and 2025 (`abq2024`,
`abq2025`), with no user subroutines and therefore no Fortran compiler.

Checking the installation, with no patient data and no Abaqus:

```bash
python -m pytest                  # fast tests (seconds)
python -m pytest -m slow          # synthetic case, CASE0, tutorial (with VMTK) → deck (~5 min)
```

## 3. The patient folder

```
<patient>/
├── Aorta.stl              aortic wall (the only required file for an aneurysm)
├── TL.vtp                 true lumen
├── FL.vtp                 false lumen (optional)
├── FLAP.vtp               dissection flap
├── Post_op/
│   └── stent_registrato.stl   stent from the post-op CT, registered to the pre-op frame
│                               (optional: click-to-pick landing zone and validation)
│
├── output/                ← written by the pipeline
│   ├── geom/              VMTK centerlines and sections       (geometry phase)
│   ├── aorta_hex.inp      wall mesh                           (preprocess phase)
│   ├── flap_hex.inp       flap mesh
│   ├── dissected_aorta.inp            wall + flap merged, Part AORTA-1
│   └── dissected_aorta_classified.inp + TL/FL surfaces  ← the deck's vessel
├── run/                   ← the deck and its files             (deploy phase)
└── validation/            ← TEVAR_validation results          (validate phase)
```

With the **canonical names** (`Aorta`, `TL`, `FL`, `FLAP`, any extension among
`.stl .vtp .vtu .vtk .ply .obj`, case-insensitive) role detection is exact.
Other names go through name scoring and a geometric fallback
(`pipeline/case_inputs.py`); `tevar_case.py check` shows what was recognised.

## 4. Quick start

### GUI

```bash
run_tevar.bat              # Windows: reads .env, picks the interpreter, launches
python launch_gui.py       # anywhere: checks the dependencies and launches
```

The window has a sidebar with the seven steps, in pipeline order, and on each
page a parameter panel, the 3D viewports and the log; panel and log are
resizable (drag the gaps between them). A task that fails also shows an error
banner at the top until dismissed. The wheel scrolls the panel and changes a
field only after clicking into it. Look and shell live in `gui_theme.py`;
`QT_ENABLE_HIGHDPI_SCALING=0` turns off high-DPI scaling if a graphics driver
renders the viewports badly with it.

| step | what it does |
|---|---|
| 0. Case & geometry | patient folder, pathology, library entry; VMTK centerline and sections from seeds picked in the viewport; the **▶ Generate the full case** button (= `tevar_case.py all`) |
| 1. Vessel mesh | section smoothing, wall mesh, ideal sections and flap mesh, merge, TL/FL classification |
| 2. Catheter | parametric generator, **debug only**: the deploy builds its own catheter |
| 3. Landing zone | proximal/distal points on the centerline (also click-picked from the post-op stent), minimum diameter, standard/reduced case |
| 4. Deploy & assembly | crimping, release, step durations, mass scaling, anchoring nsets → `run/` |
| 5. Inspect TL / FL | surfaces of the generated deck |
| 6. Results | runs `TEVAR_validation` on the `.odb` and summarises its metrics |

### Command line

`tevar_case.py` does the same things as the GUI, with the same modules and the
same defaults, on the patient folder:

```bash
python tevar_case.py check      <patient>                          # recognised roles
python tevar_case.py geometry   <patient>                          # VMTK + sections → output/geom
python tevar_case.py preprocess <patient>                          # mesh → output/
python tevar_case.py deploy     <patient> --device-library <entry> \
                                [--landing-zone 120mm,230mm]       # deck → run/
python tevar_case.py all        <patient> --device-library <entry> # the three phases together

cd <patient>/run
abaqus job=tevar_run input=assembly_final.inp cpus=8 double=both interactive

python tevar_case.py validate   <patient> --odb <patient>/run/tevar_run.odb
```

Add `--pathology aneurysm` for an aneurysm. Each phase starts from the files
left by the previous one, so you can redo just the deploy (another landing
zone, another mass scaling) without remeshing. Any deploy configuration key
can be passed with `--set key=value` (JSON value),
e.g. `--set release_phases=4 --set sheath_device_friction='"rough"'`.

`master_pipeline.py` is the deploy-only CLI, with the files given one by one
(`--centerline`, `--vessel`, `--device` or `--device-library`): useful in
batch scripts and when the files do not follow the folder convention.

### Reference cases

[`examples/`](../examples/README.md): **CASE0** (idealised dissected aorta with
its expected outputs, see the Quickstart), a device demo on the synthetic
case (one deck per example device). Patient data are never included.

### A campaign of runs

```bash
python tools/campaign.py build  examples/campaigns/2026-11_graft_release.json <campaign dir>
<campaign dir>/run_campaign.bat          # or .sh: every deck in sequence, then its validation
python tools/campaign.py status <campaign dir> --write
```

The manifest lists the runs (a patient folder, the synthetic case with an example device,
or a recipe: a Python file with `recipe_cfg`); `build` writes one deck per run, named
after its id, and records in `campaign.json` the commit it was built from;
`status` reads the `.sta` of every job and the `status.json` of every
validation into one table (`CAMPAIGN_STATUS.md`). A run that cannot be built
is recorded with its error and the others go on. See
[`examples/README.md`](../examples/README.md#campaigns).

### Without patient data

CASE0, an idealised dissected aorta with real surfaces, see the
[Quickstart](../README.md#quick-start-case0-in-five-minutes) and
[`examples/CASE0`](../examples/CASE0/README.md). The synthetic case, a curved
tube, is lighter still:

```bash
python tests/synthetic_case.py /tmp/synthetic            # writes output/geom + a library entry
python tevar_case.py preprocess /tmp/synthetic
python tevar_case.py deploy /tmp/synthetic --device-library /tmp/synthetic/device_library \
                            --landing-zone 60mm,130mm
python tools/check_deck.py /tmp/synthetic/run/assembly_final.inp
```

## 5. The pipeline, phase by phase

```
 case STL/VTP
      │  geometry    geom_frontend + vmtk_runner + sections
      ▼
 output/geom/   ALL_section_raw.vtp, aorta_CL.vtp, true_lumen_CL.vtp, flap_CL.vtp
      │  preprocess  case_pipeline.run_preprocess
      ▼
 output/dissected_aorta_classified.inp     (aneurysm: output/aorta_hex.inp)
      │  deploy      deployment_core.build_deployment  ← library entry
      ▼
 run/assembly_final.inp ──► Abaqus/Explicit ──► .odb
                                                  │  validate   TEVAR_validation
                                                  ▼
                                    <patient>/validation/<job>/
```

GUI and CLI call the **same functions**: `pipeline/case_pipeline.py` for the
sequence, `deployment_core.build_deployment` for the deploy. Never duplicate
this logic elsewhere: it is what keeps the GUI and the CLI from diverging.

### 5.1 Case — `pipeline/case_inputs.py`

Scans the folder, assigns roles (canonical names → name scoring → geometric
fallback) and checks the files required by the pathology (dissection: aorta,
flap, true lumen; aneurysm: aorta). It also finds the registered post-op stent
(`stent_registrato.stl` / `stent_registered.stl`, in the case folder, in
`Post_op/` or one level up).

### 5.2 Geometry — `pipeline/geom_frontend.py`, `pipeline/vmtk_runner.py`

| product | how | why this way |
|---|---|---|
| `aorta_CL.vtp`, `true_lumen_CL.vtp` | VMTK (`vmtkcenterlines` + resampling + smoothing), in a subprocess | the maximum-inscribed-sphere path; the pyvista fallback gets the radius wrong by ~0.5 mm, i.e. 1 mm of diameter on the crimping target |
| `ALL_section_raw.vtp` | `sections.extract_along_centerline` (pyvista planes normal to the centerline) | 200 sections × 64 points; planes at an open end and spurious sections (out-of-scale radius, crossing planes) are removed |
| `flap_CL.vtp` | VMTK if the flap seeds are available, otherwise from the sections | carries `ParallelTransportNormals`, the membrane direction |

The centerlines **must** carry `MaximumInscribedSphereRadius`: it decides the
standard/reduced case and the crimping target; without it the deploy stops
with an explicit error. Details and measurements in
[`docs/GEOM_FRONTEND.md`](GEOM_FRONTEND.md).

### 5.3 Preprocess (mesh) — `pipeline/case_pipeline.run_preprocess`

| # | module | output |
|---|---|---|
| 1 | `user_smooth_sections` | `ALL_sections_smooth.vtp`: resampled sections (200 × 84 points), Fourier smoothing |
| 2 | `user_artery_mesh` | `aorta_hex.inp`: wall in C3D8R, 2 mm thick, 4 elements through the thickness, 64 around the circumference |
| 3 | `user_flap_sections_ideal` | `flap_sections_ideal.vtp`: thin-lens flap sections, with the tips snapped to the inner wall |
| 4 | `user_flap_sections` + `user_flap_mesh` | automatic keypoints and `flap_hex.inp` (24 × 2 hex in the section), with `flap_quality_guard` |
| 5 | `user_merge_vessel` | `dissected_aorta.inp`: Part `AORTA-1`, flap edge nodes merged with the wall (conforming mesh, no `*Tie`) |
| 6 | `classify_lumen` | `dissected_aorta_classified.inp`: true and false lumen surfaces |
| — | `tools/drop_degenerate_elements` | removes the flap hexes flagged `ERR_FLAP_DEGENERATE` (zero volume: Abaqus rejects them) |

For an **aneurysm** the preprocess stops at step 2 and writes the wall directly
as Part `AORTA-1` with material `ARTERY_MAT`.

The **ideal** flap sections are the default, not a fallback: on the real
sections the flap mesher produced 92% of hexes rejected by the Abaqus volume
check, on the ideal ones 0.45%.

**The vessel Part** (contract with the deploy):

| name | what | notes |
|---|---|---|
| `AORTA-1` / instance `AORTA-1-1` | vessel Part | |
| `EARTERY` → `ARTERY_MAT` | wall elements | |
| `MEMBRANEELEMENTSFL` → `FLAP_MAT` | flap elements | dissection only |
| `Surf-1-TL` (alias `INNER_SURF`) | inner wall, face S6 | |
| `OUTER_SURF` | outer wall, S4 | |
| `SURF-FL-INNER` | true-lumen side of the flap, S4 | dissection only |
| `SURF-FL-OUTER` | false-lumen side of the flap, S6 | dissection only |
| `SURF_FALSE_LUMEN_ARTERY` | inner wall facing the false lumen, S6 (`classify_lumen`) | dissection only; main surface of the flap ↔ wall pair (`artery_fl_surf`) |
| `SURF-FL-OUTER-FREE` | `SURF-FL-OUTER` without the flap root (faces within 2.5 mm of the wall seam) | written by `module_04`; secondary surface of the flap ↔ wall pair |
| `ARTERYend` (= `ARTERYinlet` + `ARTERYoutlet`) | wall ends | default anchoring |

### 5.4 Device — `pipeline/device_library.py`, `pipeline/device_inp.py`

The device comes from a **library entry** (see §1). Two modes
(`--device-mode`):

- **`expanded`** (default for the GUI and `tevar_case.py`): the deck starts
  from the nominal device and crimps it in the first step, to the profile
  declared by the entry (`crimped_radius_mm` → `delivery_profile_fr`). This is
  how the nitinol stores the elastic energy that reopens it at release. At t=0
  the expanded device interpenetrates the wall, but no contact pair sees it
  while it is inside the sheath: this is why the mode sets
  `allow_initial_overclosure`;
- **`crimped`**: starts from `device_crimped.inp` and skips the crimping. That
  file only carries the deformed coordinates, not the nitinol stresses: the
  wire is unloaded and at release nothing reopens it. It is kept for when the
  prestress is transferred (see §11). It is the historical default of
  `master_pipeline.py --device-library`.

`device_inp` measures the device axis and radius with a cylinder fit, assigns
it `MAT_GORE` with section controls `EC-1` and the surface `SURF-STENT`, and
moves it onto the landing zone. A graft already present in the device
(`SURF-GRAFT`, e.g. the GORE C-TAG from Endograft_Precrimp) is automatically
included in the contacts; `add_graft=True` generates one
(`pipeline/user_stent_graft.py`) for devices that do not have one.

### 5.5 Deploy — `deployment_core.build_deployment`

Single source of truth, shared by the GUI, `tevar_case.py` and
`master_pipeline.py`. It does not raise exceptions: errors are returned as
`{"status": "error", "error": ...}`.

1. **centerline** of the true lumen (of the aorta for an aneurysm), with radii;
2. **device** imported first: its dimensions size the catheter;
3. **landing zone**: automatic (a window as long as the device whose median
   diameter gives an oversizing between 5% and 30%, discarding those too
   narrow at their minimum) or given as indices (`847,1387`) or as abscissae in
   mm (`120mm,230mm`); `d_min` = minimum lumen diameter over the segment
   (widened by `lz_delta` indices);
4. **catheter**: inner sheath at `R_device + 0.5 mm`; in the **reduced case**
   (`d_min < 10 mm`) also an outer sheath. Built **straight** along the chord
   of the landing zone (`straight_delivery=True`, default): the bending onto
   the centerline is a `Bend` step, anchored at the proximal landing point
   (`bend_anchor="proximal"`: the section on it does not move);
5. **device** coaxial inside the sheath, with its proximal end on the proximal
   landing point (`device_placement="proximal"`, default). Convention of the
   library devices: built along local Z, **proximal end at max Z**; the axis
   sign is fixed by `device_inp.orient_device_axis`, not by the SVD (whose
   sign depends on the BLAS/LAPACK build and once placed the device reversed
   on some machines). A Part not along its local Z gets a deterministic sign
   and a warning: check which end lands proximally;
6. **crimping plan** (`pipeline/crimp_bc.py`):
   - crimping radius = `delivery_profile_fr / 6` if given, otherwise
     `crimp_pct × d_min / 2` (90%), with a floor `r_crimp_min_mm`
     (3.49 mm, ~21 Fr) because no endograft compresses down to 1–2 mm;
   - reduced case: after `Crimp`, `PreExpand` brings the outer sheath to 10 mm;
   - release in `release_phases` bands (1, proximal-first, default), opening
     radius `release_factor × R sheath` (1.2), with a continuous front within
     each band. One band on purpose: at every new step the vessel
     `*Contact Pair` re-search finds the device nodes the flap carried past the
     surface and resolves them in one increment (patient case A, 2026-10);
7. **fit check** (`check_fit`): if the system cannot fit in the lumen it stops
   right away instead of letting the run blow up hours later;
8. **steps** (`pipeline/deck_steps.py`) and **assembly** (`module_04`), §6.

`run/` receives:

| file | what |
|---|---|
| `assembly_final.inp` | the deck |
| `catheter.inp` | Part `CATH` built on the landing zone |
| copies of the vessel and the device | to rebuild the deck without the case folder |
| `README.md` | case parameters (landing zone, catheter, crimping, steps) |
| `restart_from_stepN.inp/.bat` | restart decks: they resume from the end of step N-1, e.g. with a different mass scaling |

### 5.6 Analysis — Abaqus/Explicit

```bash
abaqus job=tevar_run input=assembly_final.inp cpus=8 double=both interactive
```

Tools in `tools/`:

| tool | purpose |
|---|---|
| `check_deck.py` | static check of the references (materials, surfaces, sets, amplitudes), without Abaqus |
| `deck_stats.py` | mesh size and estimated increments per step, no licence needed |
| `quick_release_check.bat` | datacheck of the deck and of a "fast" variant |
| `make_fast_deck.py` | variant with more aggressive mass scaling (then check ALLKE/ALLIE < 5–10%) |
| `run_local_abaqus.py` | local run that waits for licence tokens, then runs the validation |
| `trim_vessel.py` | cut the vessel mesh to a window around the device along a centerline (fewer elements, approximation to declare) |

### 5.7 Validation — `TEVAR_validation`

Separate repo, no imports in either direction: the Results tab and
`tevar_case.py validate` run `TEVAR_validation/run_case.py <patient>` in a
subprocess (`pipeline/validation_runner.py`). It compares the simulated stent
with `stent_registrato.stl` (metrics from Fernandez 2025 and Ramella 2022:
errors on radius, length, translation and angle, overlap, maximum distance)
and writes `<patient>/validation/<job>/status.json` and
`validation/validation_summary.json`.

### 5.8 Visualisation — `paraview/`

`odb_to_paraview.py` (with `abaqus python`) converts every frame of the `.odb`
into a `.pvd` series; `make_video.py` (with `pvbatch`) turns it into a video.
See [`paraview/README.md`](../paraview/README.md).

## 6. The Abaqus deck

`assembly_final.inp` is composed by `pipeline/module_04_write_assembly.py`:

```
*Heading, *Preprint
PARTS      AORTA-1 (vessel), CATH (sheaths, SFM3D4R), STENT (device)
ASSEMBLY   three *Instance (+ suture *Equation, two-sided graft surface)
MATERIALS / SECTION CONTROLS / INTERACTION PROPERTIES   ← pipeline/deck_physics.py
STEPS      ← pipeline/deck_steps.py, with the contacts added by module_04
```

### Physics — `pipeline/deck_physics.py`

Units: mm, t, s, MPa.

| name | what | values |
|---|---|---|
| `ARTERY_MAT` | wall | E 0.5 MPa, ν 0.3, ρ 1e-9, Rayleigh α 264 β 1e-9 |
| `FLAP_MAT` | flap (configurable: `flap_E`, `flap_nu`, ...) | E 0.277 MPa, ν 0.49, ρ 1.2e-9, α 264 β 1e-9 |
| `MAT_GORE` | nitinol wire, `*SUPERELASTIC` | E 47800 MPa, ε_L 0.063, plateau 550–620 (loading) and 450–250 MPa (unloading), T0 37 °C; `*Elastic` 57500 MPa; ρ 6.45e-9 |
| `EPFTE` | graft fabric | E 55.2 MPa, ν 0.46, yield 6.6 MPa |
| `EC-1` | section controls of the wire | hourglass ENHANCED, no distortion control (halves the artificial energy of the wire, patient case A) |
| `SECCONTROL_FL` | section controls of the flap | hourglass ENHANCED, distortion control |
| `ART` | sheath/device ↔ vessel | friction 0.1 |
| `PEN` | hard contact | friction 0.3 |
| `SELFC` | endograft self-contact | hard, frictionless, damping 0.2 of critical |
| `SHEATH` | "rough" sheath ↔ device | `*Friction, ROUGH` (only with `sheath_device_friction`) |

Whoever changes a material changes it there, in git: the change is meant to
show up in the repo history.

### Steps — `pipeline/deck_steps.py`

`Crimp` → (`Bend`, straight delivery only) → (`PreExpand`, reduced case only)
→ `Release` (`Release-1..N` with `release_phases` > 1). Dynamic/Explicit, bulk
viscosity 0.06/0.12, fixed + variable mass scaling at dt 1e-7 (every 100
increments), durations 20 ms (crimp), 10 ms (bend), 5 ms (pre-expansion) and
90 ms (release), 10 output frames and 50 history points per step, 4 restart
points per step (a run cut by licence or network resumes with
`abaqus job=<job> recover`). Output: `U, V, RF, CF, COORD`;
`S, LE, PE, PEEQ, SDV, EDT`; `CSTRESS` (what `TEVAR_validation` reads). Anchoring in every step: zero acceleration on DOFs
`1,2,3` of the selected nsets (default `ARTERYend`, inlet + outlet).

### Contacts — `module_04.build_assembly_vessel`

| from | pairs |
|---|---|
| first step | wire self-contact (`SELFC`); inner sheath ↔ wire (`ART`, or `SHEATH`). The graft is in no contact until the first `Release` (`graft_contact_scheme="release"`, default) |
| first `Release` | device (wire and graft) ↔ inner wall, ↔ TL side of the flap, ↔ FL side of the flap; outer sheath ↔ wall and flap (reduced case only) |
| second `Release` | flap FL side without its root ↔ wall facing the false lumen (`flap_wall_contact`, default on): pure master-slave, so the true-lumen wall behind the flap is never a candidate and the pair starts without overclosure |
| last step | sheath ↔ device is removed (`*Contact Exclusions`) only with `cath_device_release_exclusion=True`; default off, because the exclusion is a change of the general contact after crimping |

**The graft during crimping.** With the default `graft_contact_scheme="release"`
the fabric folds freely inside the sheath: no graft self-contact, no graft ↔
wire, no sheath ↔ graft. It is the scheme of the hand-built 2025 patient case B
deck (GORE 4545150, conforming M3D4R fabric), the only graft deck that went
through crimping and release (case B v3, 2026-10-16); every run with the fabric
in contact from the first step died in Crimp or Bend on fabric elements (patient case A
v10–v13 and v_easy4c/5, case B v1/v2). `graft_contact_scheme="full"` restores
the previous scheme.

The inner sheath **never touches the vessel**. For an aneurysm, the pairs that
name the flap are not written. General contact is defined once (`op=NEW`) and
afterwards only modified with the new pairs (`op=MOD`); with
`vessel_contact_mode="pairs"` the vessel pairs become `*Contact Pair` and
general contact is no longer touched after crimping (default; the rationale is
in the comments of `module_04`). A `*Contact Pair` needs a simply connected
surface: a device whose fabric or wire is split into pieces (closed terminal
rings, `Endograft_Precrimp closed_rings.py --graft`; separate rings) declares
them as `ELSET_GRAFT_CPn` / `SURF-STENT-CPn` and gets one pair per piece.

The defaults reproduce patient case A `v_new_real_b` (GORE C-TAG 40-40-150, whole
aorta, flap ↔ wall on; COMPLETED 2026-11-04): a case script only gives the
geometries, the landing zone, the device and the delivery profile.

## 7. Configuration

`deployment_core.DEFAULT_CFG` is the one and only deploy configuration: GUI and
CLI merge their own overrides on top of it. The most used keys:

| group | keys |
|---|---|
| input | `centerline_vtp`, `vessel_inp`, `device_inp`, `device_prestate`, `pathology` |
| landing zone | `landing_zone`, `lz_delta`, `fit_tolerance_mm`, `allow_initial_overclosure` |
| catheter | `cath_clearance_mm`, `cath_outer_gap_mm`, `cath_n_circ`, `cath_n_long`, `straight_delivery`, `bend_anchor` (`"proximal"`: the proximal landing point stays fixed during `Bend`), `device_placement` (`"center"` or `"proximal"` on the landing zone) |
| contact surfaces | `artery_fl_surf` (main of the flap ↔ wall pair) |
| crimping and release | `crimp_pct`, `delivery_profile_fr`, `r_crimp_min_mm`, `reduced_threshold_mm`, `release_factor`, `release_phases`, `release_direction`, `release_peel_window` |
| solver | `step_time_*_s`, `mass_scaling_dt`, `variable_mass_scaling`, `output_intervals` |
| contacts | `self_contact_damping`, `self_contact_penalty_scale`, `device_contacts_fl_outer`, `vessel_contact_mode`, `sheath_device_friction`, `flap_wall_contact`, `cath_device_release_exclusion` |
| wall | `anchor_nsets`, `anchor_dofs`, `flap_E`, `flap_nu`, ... |

Every key is commented in `deployment_core.py` with the reason for its default
value (almost always a patient case A run that went wrong without it).

## 8. Repository layout

```
OpenTevar/
├── tevar_case.py          CLI: check / geometry / preprocess / deploy / all / validate
├── master_pipeline.py     deploy-only CLI, explicit files
├── deployment_core.py     deploy: single source of truth (DEFAULT_CFG, build_deployment)
├── tevar_gui.py           GUI (PyQt5 + pyvistaqt)
├── gui_theme.py           GUI look and shell: palette, stylesheet, sidebar
├── launch_gui.py          GUI launcher with dependency check
├── run_tevar.bat          GUI launcher on Windows (reads .env)
├── pipeline/
│   ├── case_inputs.py         recognition of the case files
│   ├── case_registry.py       registry of the cases used in the GUI
│   ├── case_pipeline.py       the geometry → preprocess → deploy sequence
│   ├── geom_frontend.py       STL → centerline + sections
│   ├── vmtk_runner.py         VMTK in a subprocess
│   ├── user_smooth_sections.py, user_artery_mesh.py,
│   │   user_flap_sections_ideal.py, user_flap_sections.py,
│   │   user_flap_mesh.py, flap_quality_guard.py,
│   │   user_merge_vessel.py, classify_lumen.py      vessel mesh
│   ├── device_library.py      reading of library entries
│   ├── device_inp.py          device import and positioning
│   ├── user_stent_graft.py    generated graft + sutures (optional)
│   ├── lz_geometry.py         centerline, landing zone, local frame
│   ├── catheter_py.py         sheaths on the landing zone
│   ├── crimp_bc.py            nodal BCs for crimping / pre-expansion / release
│   ├── deck_steps.py          *Step blocks and contact scheduling
│   ├── deck_physics.py        materials, section controls, contact properties
│   ├── module_04_write_assembly.py   deck composition + contacts + restart
│   ├── module_01/02_*.py      reading of the Parts (and v3 transforms)
│   ├── paths.py               .env and external folders
│   └── validation_runner.py   bridge to TEVAR_validation
├── tools/                 check_deck, deck_stats, make_fast_deck, quick_release_check,
│                          run_local_abaqus, drop_degenerate_elements, trim_vessel,
│                          cleanup_workspace, make_manual
├── examples/CASE0/        reference case (idealised dissection) + expected outputs
├── tests/                 pytest tests + synthetic case
├── paraview/              .odb → ParaView → video
└── docs/                  MANUAL (module inventory), GEOM_FRONTEND
```

## 9. Tests and checks

```bash
python -m pytest                 # fast: deck physics, crimping, static check
python -m pytest -m slow         # synthetic case (CLI, deploy variants, aneurysm) + CASE0
python examples/CASE0/run_case0.py <dir>   # CASE0 deck vs examples/CASE0/expected.json
python tools/check_deck.py run/assembly_final.inp
python tools/make_manual.py --check   # is docs/MANUAL.md in sync with the code?
```

The synthetic case (`tests/synthetic_case.py`) is a curved tube with a flap, a
true lumen and a tubular stent: it goes through preprocess and deploy with the
same modules as a real case. It says nothing about the physics, but it tells
you within a minute whether a change has broken the chain or the deck.

After changing `crimp_bc`: `crimp_bc.verify_bend_regression` (it is in the
tests) — on a straight centerline the bend-aware targets must coincide with
the radial ones.

Before a long run: `tools/check_deck.py`, then the Abaqus datacheck
(`tools/quick_release_check.bat`).

## 10. Rules for developers

- **Branches and commits**: `main` is the shared version; every change goes on
  a branch and through a pull request. Messages `feat(module): ...`,
  `fix(module): ...`, `refactor(module): ...`, `docs: ...`, `test: ...`, in
  English, saying **why**. Only sources in git: `.inp`, `.odb`, `.stl`, `.vtp`
  and the `output/` and `run/` folders are excluded by `.gitignore`.
- **A single source of truth**: the sequence lives in `case_pipeline`, the
  deploy in `deployment_core`, the physics in `deck_physics`. GUI and CLI call
  them, they do not reimplement them.
- **No defaults that name a case**: a code path is resolved against the code
  folder, a case path comes from the GUI or the CLI.
- **Do not reintroduce** the Fortran subroutine or a CAE template.
- **Mesh, contacts and deck export** are validated on patient case A: changing them is a
  decision to be discussed, not a refactor. A refactor of these modules must
  leave the deck **byte-for-byte identical** on the synthetic case (compare
  `run/` before and after).
- **Comments explain why**: in the existing modules, the long comments tell
  the story of the run or the bug that line fixed. Keep the convention: it is
  worth more than brevity.
- Before wrapping up: `pytest -m slow`, and `tools/make_manual.py` if you have
  added public functions.

## 11. Known issues and open questions

- **Pre-expansion in the reduced case.** The outer sheath comes into contact
  with the wall and the flap from the first `Release`
  (`contact_schedule_from_meta`: `cath_step` = first release), so during
  `PreExpand` it expands without dilating the true lumen. Still to decide
  whether to bring the contact forward to `PreExpand`.
- **`crimped` mode** without prestress: see §5.4. Until stage A transfers the
  nitinol stresses and state variables, use `expanded`.
- **Meshes with zero-volume elements**: some historical wall meshes fail the
  datacheck because of zero-volume wall elements, regardless of the deck.
  `check_deck` does not catch it: the datacheck is needed.

## Licence and citation

Code and CASE0 are released under the [MIT licence](../LICENSE). If you use the
pipeline, please cite it as described in [`CITATION.cff`](../CITATION.cff).
