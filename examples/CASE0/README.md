# CASE0 — idealised dissected aorta

The reference case of the repository: an idealised (CAD) thoracic aorta with
a type B dissection, no patient data. The whole chain runs on it, and its
expected outputs let a user or an agent check a fresh install before touching
a real case.

Source geometry: `source/CASE0_source_geometry.stl`, one
closed solid (wall + flap, ascending aorta to descending, three supra-aortic
branches, flap with an entry and a re-entry tear). The geometry was created
at Ghent University.
Released with the code under the MIT licence.

## Run it

```bash
python examples/CASE0/run_case0.py ../CASE0_run      # ~20 s, no VMTK, no Abaqus
```

It copies the case to `../CASE0_run` (outputs never go into the repository),
runs `tevar_case.py preprocess` and `tevar_case.py deploy` from the shipped
geometry, checks the deck with `tools/check_deck.py`, and compares the result
with [`expected.json`](expected.json). It must end with
`CASE0: matches expected.json` (the line on the SHA-256 that follows is
informative, see below). The same, by hand:

```bash
python tevar_case.py check      ../CASE0_run
python tevar_case.py preprocess ../CASE0_run
python tevar_case.py deploy     ../CASE0_run --device-library ../CASE0_run/device_library \
                                --landing-zone 60mm,120mm
python tools/check_deck.py ../CASE0_run/run/assembly_final.inp
cd ../CASE0_run/run
abaqus job=case0 input=assembly_final.inp datacheck double=both interactive
```

With VMTK (`pip install vmtk`, Python >= 3.12) the geometry phase can be
rerun too: `run_case0.py <dir> --from-stl`, or the README tutorial
`run_case0_template.py`, which always starts from the STLs. The VMTK
centerlines may then differ in the last digits from the shipped ones, and so
the checksum: the statistics in the report tell whether the mesh changed.

## What is in here

| path | what |
|---|---|
| `source/` | the original solid |
| `case/` | `Aorta.stl` (outer wall), `TL.stl`, `FL.stl`, `FLAP.stl`: canonical names, made by `build_inputs.py` |
| `geom/` | output of `tevar_case.py geometry` on `case/` (VMTK centerlines with `MaximumInscribedSphereRadius`, aortic sections) |
| `expected.json` | vessel and deck statistics, structural fingerprint of the deck (`tools/deck_fingerprint.py`), deck SHA-256 of the reference platform, `check_deck` problems (none) |
| `build_inputs.py` | source solid → `case/` (voxel grid; needs VMTK for one centerline) |
| `run_case0.py` | `case/` + `geom/` → deck, compared with `expected.json` |
| `run_case0_template.py` | `case/` + `geom/` + the endograft template → a deck with a complete device, checked by `check_deck` |

How `case/` is derived from the solid (details in `build_inputs.py`): the five
end annuli are plugged so that the lumen is a cavity; `Aorta` is the outer
wall surface with the branches removed by an 8 mm morphological opening (small
bumps remain at the ostia) and inlet/outlet cut 9 mm inside the source ends;
`FLAP` is the solid deeper than 2.4 mm from the exterior; the lumen is split
by the flap (tears closed for the labelling only) into the smaller channel,
`TL`, and `FL`.

## Expected results (2026-11-13)

| phase | result |
|---|---|
| geometry | aorta centerline 259.7 mm (radius 12.7–17.5 mm), TL 247.0 mm (5.7–15.4 mm), flap 133 mm; 195 aortic sections (4 at 91–98 mm dropped as outliers, a 6.6 mm hole the wall mesher bridges) |
| preprocess | wall 187 200 nodes over the whole aorta centerline (0–260 mm, all 195 sections, 585 lofted rings), scaled Jacobian min 0.42, 0 elements ≤ 0; vessel 196 267 nodes, 155 622 C3D8R; TL/FL wall elements 71 / 29 % (the non-dissected arch is all TL); 0 fatal elements |
| deploy | synthetic 26 mm × 60 mm tube (`tests/synthetic_case.py`), landing zone 60–120 mm along the TL centerline (distal arch into the dissected TL, inside the wall mesh), Crimp, Bend, Release; deck 203 523 nodes |
| `check_deck` | OK |
| Abaqus/Explicit datacheck | 2026-11-26, Abaqus 2025, Windows, on the deck before the flap root fix of v1.1.0 (203 483 nodes, 181 flap hexes with a zero-length edge; now 0): completes with 0 errors and 20 warnings (1218 distorted vessel elements by the isoparametric-angle check, set `WarnElemDistorted`; `*SECTION CONTROLS` parameters not relevant to some element types; `SDV` output with no components). The template deck (`run_case0_template.py`) gives the same 0 errors and the same 1218 distorted elements, 35 warnings. The previous deck (2026-11-03, wall 76–260 mm only, 135 312 nodes) completed on 2024 and 2025 with 0 errors and 6 warnings |

Until 2026-11-13 the wall covered only 76–260 mm: the section sort started
inside the vessel and the mesher cut it at the 6.6 mm hole, so the landing
zone started 11 mm before the mesh.

The deck is deterministic on one machine: two runs from the shipped geometry
give the same bytes. Across machines it is not byte-identical: the last
printed digit of a coordinate follows the floating-point path of
numpy/scipy/vtk, and the placeholder device can come out end-to-end reversed
(same shape, other node numbering). So `run_case0.py` checks a **structural
fingerprint** (keywords, names, ids and connectivity exactly; reals within
1e-4 mm, or 1e-5 relative), which passes on any platform with any library
version as long as the deck is the same, and prints the SHA-256 as
information: it matches `expected.json` only on the reference platform
(Windows, Python 3.10, the versions of `.github/constraints.txt`). The device is a placeholder tube, not a
commercial endograft (for a complete ring-stent device on the same case, see
`run_case0_template.py` and `../devices/endograft_template`): the commercial devices come from the device library
(`OTS_devices_Library/Endograft_Precrimp`). The case has not been run to
completion in Abaqus.
