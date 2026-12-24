# Geometry front end — from STL to `.vtp`, without opening VMTK by hand

> Written on 2026-09-11, updated on 2026-11-28.
> Modules: `pipeline/vmtk_runner.py`, `pipeline/geom_frontend.py`,
> `pipeline/sections.py`, tab 0 (Case and geometry) in `tevar_gui.py`.
>
> **Update 2026-11-28.** VMTK now comes from pip (`pip install vmtk`, 1.5.2,
> Python >= 3.12) and lives in the pipeline environment: the CASE0 aorta
> centerline it gives is bit-identical to the shipped one. The sections are
> cut by `pipeline/sections.py` (same pyvista approach, median radius within
> 0.005 mm of the previous `stl_extract` on CASE0), so the geometry phase no
> longer depends on another repository. The measurements below are those of
> 2026-09 and still hold; the paragraphs on the conda VMTK and on
> `stl_extract` are history.

---

## 1. The problem

The Preprocess tab required four ready-made `.vtp` files — `ALL_section_raw.vtp`,
`flap_sections_smooth.vtp`, `flap_centerline.vtp`, `TL_coll_clip_CL.vtp` —
produced by hand by opening VMTK and clicking two seeds per surface. A new case
could not start until that round had been repeated.

## 2. The decision: VMTK for the curves, pyvista for the cuts

This is not a preference: it is based on measurements taken on the porcine
case on 2026-09-11.

`aneurysm_pipe/stl_extract.py` has a pyvista fallback that does not depend on
VMTK. It works and it is fast (true lumen: 200 sections + centerline in
5.9 s). But the curve it produces **is not** the VMTK one:

| surface | deviation from the VMTK centerline |
|---|---|
| true lumen | median **1.8 mm**, p90 **13.5 mm**, max 27.8 mm; 69 points out of 200 within 1 mm |
| true lumen, radius | systematically **−0.53 mm** (median) over the common segment |
| flap, from `flap_extended_decimated.stl` | median **6.53 mm**, p90 9.22 |
| flap, from `flap_closed.stl` | median **6.26 mm**, p90 9.48 |

Half a millimetre of radius is one millimetre of diameter on the crimping
target. And as the project's own yardstick: the June fix P1-c was considered
resolved when the path↔lumen distance dropped to 0.236 mm.

On the flap the deviation **does not improve with refinement** — I tried the
centroid of the sections perpendicular to the aortic centerline, then the same
with a filter keeping only the nearest connected component, on two different
STLs: it stays between 6.2 and 6.5 mm. It is structural: VMTK traces the
**maximum inscribed sphere** path between two seeds, not the centroid. On a
lens ~2 mm thick, a 6 mm offset is not a median curve, it is a different curve.

Hence: **centerline from VMTK, sections from pyvista.**

## 3. Why a subprocess and not `import vmtk`

Until 2026-11 VMTK was `~/VMTK/python.exe`: a standalone
conda environment, **Python 3.6, VTK 8.1**. The pipeline interpreter is
Python 3.10 with PyVista 0.48, which wants a recent VTK. The two cannot live in
the same process — verified: `import vmtk` from the pipeline interpreter gives
`ModuleNotFoundError`.

A historical consequence to keep in mind: `stl_extract.extract_from_stl` with
`method="auto"` tries `import vmtk`, fails, and **always falls back to
pyvista**. Every result obtained so far along that route comes from the
fallback, not from VMTK, even when the log said `auto`.

### The CLI `pointlist` seed selector is broken

```
vmtkcenterlines -seedselector pointlist -sourcepoints x y z -targetpoints x y z
→ TypeError: 'float' object cannot be interpreted as an integer
```

Line 128 of `vmtkcenterlines.py` does `range(len(self.SourcePoints)/3)`:
Python 2 code that was never updated. In the same class, the `% 3 != 0` check
above it is correct — it is only that division.

`vmtk_runner` works around it without touching the installation: it converts
the coordinates into **point ids** with a `vtkPointLocator` — exactly what that
selector would do — and uses `-seedselector idlist`, which does not have the
bug.

## 4. Validation

`flap_centerline.vtp` regenerated from `flap_extended.stl` (114 057 points),
with the seeds taken at the ends of the original curve:

| | historical file | regenerated |
|---|---|---|
| points | 429 | 423 |
| length | 427.97 mm | 422.63 mm |
| **point-to-curve deviation** | — | **median 0.307 mm, p95 0.495 mm**, max 0.82 |
| median `MaximumInscribedSphereRadius` | 1.253 mm | 1.256 mm |
| arrays produced | 9 | the same 9 |

The arrays are `MaximumInscribedSphereRadius`, `TCoords`, `Abscissas`,
`ParallelTransportNormals`, `Curvature`, `Torsion`, `FrenetTangent`,
`FrenetNormal`, `FrenetBinormal` — i.e. the chain
`vmtkCenterlines → CenterlineSmoothing → CenterlineResampling(1.0) →
CenterlineAttributes → CenterlineGeometry`, the same as in
`CASE_1_PIG/CASE1/STL/vmtk_pipeline.py`. Time: **29.7 s**.

True lumen, regenerated from `TrueLumen_collateral_smooth.stl`: deviation from
the historical curve **median 0.539 mm**, p95 2.09 mm; median radius 6.74
versus 6.88 mm. Compare with the 1.8 mm median and 13.5 mm p90 of the pyvista
fallback.

> ⚠️ `TL_coll_clip_CL.vtp` has 2318 points for 1005.6 mm of polyline inside a
> 352 mm bounding box: 0.43 mm spacing, i.e. **it is not resampled at 1 mm**
> and it almost certainly runs back along the collateral. The regenerated curve
> follows only the source→target trunk (470 points, 469.6 mm) and lies on it
> within half a millimetre. If the collateral is needed, it must be requested
> explicitly with a third seed.

Full `build_case_geometry` on the porcine case — three centerlines plus the
aortic sections — **44.2 s**.

## 5. What it produces, and what it does not

```
geom_frontend.build_case_geometry
    ├── aorta       → aorta_CL.vtp        (VMTK)
    │                 ALL_section_raw.vtp (pyvista, along that curve)
    ├── true_lumen  → true_lumen_CL.vtp   (VMTK)
    └── flap        → flap_CL.vtp         (VMTK, with ParallelTransportNormals)
```

**The flap sections are not generated here**, and this is not an oversight:
`user_flap_sections_ideal` snaps the lens tips to the inner aortic wall, so it
needs `output/aorta_hex.inp`, which is created in step 2 of the Preprocess. The
correct order is:

```
tab 0 Case and geometry →  aortic sections + TL centerline + flap centerline
tab 1 Preprocess 1-2    →  smooth + aorta_hex.inp
user_flap_sections_ideal  →  flap_sections_ideal.vtp
tab 1 Preprocess 4-6    →  flap mesh, merge, classify

(from the command line: tevar_case.py geometry, then tevar_case.py preprocess)
```

The **ideal** sections are the default choice, not a fallback: on the real
sections the flap mesher produces 92 % of hexes rejected by the Abaqus volume
check, on the ideal ones 0.45 % (see the docstring of
`pipeline/user_flap_sections_ideal.py`).

## 6. Usage

### From the GUI

Tab 0 (Case and geometry). For each surface: choose the role (the path is
filled in automatically from tab 0), load it, then pick the seeds and click the
proximal and distal points in the viewport — the gesture that used to be done
in VMTK. Then compute the centerline of that surface, or generate everything
at once when all three surfaces have their two seeds. The files produced
prefill the fields of the Preprocess tab.

Exposed parameters: resampling step (mm), smoothing on/off, number of
sections, points per section (must match `n_circ` of the aortic mesher),
output folder, path of the VMTK Python.

### From code

```python
from pipeline import geom_frontend as gf

gf.centerline_of("flap_extended.stl", "out/flap_CL.vtp",
                 seed_source, seed_target,
                 cfg=dict(resampling_step_mm=1.0), log=print)

gf.build_case_geometry(roles, seeds, "output/geom", log=print)
```

`roles` is the dict returned by `case_inputs.scan_case_dir`; `seeds` is
`{role: (source_point, target_point)}` in coordinates.

## 7. Dependencies and breaking points

- **VMTK interpreter.** Looked up in `$VMTK_PYTHON`, then the current
  interpreter if it can import `vmtk` (pip), then `~/VMTK/python.exe`,
  `~/vmtk/python.exe`, `C:/VMTK/python.exe`. If it is not found, it raises
  `VmtkNotFound` saying how to install it. Never a silent fallback.
- **Sections** are cut in this repository (`pipeline/sections.py`); the
  former `stl_extract` of a separate repository is no longer used.
- **Paths with spaces.** `TEVAR pipeline/` contains a space and some VMTK
  scripts of this version cannot handle it: the runner copies input and output
  into a temporary folder when needed.
- **No type annotations in `vmtk_runner`**: half of that file runs under
  Python 3.6.

## 8. `.vtu` input (flap as a volume grid)

The flap does not always come as an STL: it is often an **unstructured grid**,
i.e. a volume mesh. `geom_frontend.as_surface` normalises the input:

| format | what it does |
|---|---|
| `.stl`, `.vtp` | nothing, VMTK already reads them |
| `.vtu`, `.vtk`, `.ply`, `.obj` | `extract_surface` → `triangulate` → `clean` → writes an `.stl` next to the output |

The converted file is **reused** if it is newer than the source, so relaunching
the GUI does not pay for the conversion again. `case_inputs.SURFACE_EXT` now
includes `.vtu`/`.vtk`, so tab 0 recognises them too; the geometric scoring
already copes because `_surface_metrics` was calling `extract_surface` anyway.

### ⚠️ The boundary of a hexahedral mesh is NOT a good VMTK input

Tried on `output/flap_hex.vtu` (21 600 nodes, 13 754 hexahedra). The conversion
works — 15 030 points, 30 084 faces, no degenerate triangles, sound areas — but
the centerline VMTK extracts from it is **garbage**:

```
614 points, 611.8 mm, radius 518.732 mm CONSTANT
```

on a 2 mm thick flap, inside a bounding box whose diagonal is 372 mm.
Tried without success: `-delaunaytolerance` from 1e-3 to 1e-7 (identical),
`fill_holes` (no effect: the 35 open edges are not boundary loops), normals
reoriented with `auto_orient_normals`, `FlipNormals=1` (collapses to 2 points,
albeit with a plausible radius of 0.76 mm).

The very same chain on `flap_extended.stl` — the original **segmentation**,
114 057 points — gives a 0.307 mm deviation from the historical file. The
difference is not the format: the boundary of a hexahedral mesh is faceted,
thin and coarse, and the Delaunay/Voronoi path of VMTK is designed for smooth
segmented surfaces.

**Rule of thumb: give VMTK the surface the mesh was built from, not the
boundary of the mesh.** `.vtu` input is supported and correct as far as the
code is concerned; if your `.vtu` is a segmentation and not a remeshed mesh, it
will work. If it is a mesh, the guard below will tell you.

## 9. The centerline guard

VMTK **can fail by returning a well-formed result**: no error, no warning, a
valid `.vtp` with all nine arrays in place — and inside it a straight line with
a constant radius. Without a check, those 518 mm would have ended up in the
crimping target and in the standard/reduced case decision, and the error would
have surfaced much further downstream and been much harder to trace.

`validate_centerline` checks four things and fails if any of them is off:

1. fewer than 5 points → path collapsed between the seeds;
2. constant radius → signature of a degenerate tessellation;
3. maximum radius above ¼ of the bounding-box diagonal → not a radius;
4. length above 1.6× the diagonal → the curve leaves the geometry or runs back
   over itself.

The message lists the typical causes in order of likelihood. It can be turned
off with `cfg["strict"] = False`, which warns without raising — but think
twice.

## 10. Not done yet

- **Seeds saved in the case.** Today they live in memory: closing the GUI means
  picking them again. They belong in `case.json`, together with the
  multi-patient reorganisation (T2).
- **Flap sections inside the GUI.** Today `user_flap_sections_ideal.py` is run
  by hand between steps 2 and 4 of the Preprocess.
- **Surface smoothing upstream of the STL.** The work package asked for it
  (`smooth_surface`, Taubin); it was not added because none of the
  measurements above made it necessary on the case at hand. If a poorly
  segmented STL requires it, this is where it goes.
- **No test in Abaqus.** Everything above is verified on geometry and formats,
  not with a datacheck.
