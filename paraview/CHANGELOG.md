# TEVAR ParaView — CHANGELOG / version history

Tracks the working versions of the ParaView module (extractor + video) and of
the related pipeline fixes for orientation. Most recent first.
Versions marked **OK** are confirmed working.

> Tip: for real versioning, from PowerShell in the `vessel_pipe` folder run
> `git init` once and then `git add -A; git commit -m "..."` after every OK
> version. (Not run automatically: the session file system was serving
> truncated copies of the modified files, so a commit from the session risked
> saving incomplete files — the files on the Windows disk are complete.)

---

## v6 — 2026-06-29 — clip: correct half + colours on the section
**make_video.py**
- CLIP: now keeps the half FAR from the camera (`--clip-invert` default 1) →
  you see the inside of the cut (stent against the flap), no longer the outer
  surface. `--flip-view` also flips the clipped half consistently.
- COLOURS on the section: wall/flap coloured by RF_mag and rendered
  **semi-transparent** (opacity 0.5) so that the stent (von Mises) apposed to
  the flap stays visible; legends shown for both.
- Catheter HIDDEN during the pauses (it does not occlude the section),
  restored afterwards.

## v5 — 2026-06-29 — video refinements **OK**
- `--duration` (default 20s): slows down by repeating frames.
- Legend: black/white text depending on the background (it was white on
  white).
- Disappearing catheter sets: the extractor tags `ESET` (`--tag-elsets`,
  default ECATHETER,ECATHETER1); make_video `--cath-drop ECATHETER:Step-2,
  ECATHETER1:Step-5` → ECATHETER disappears after Step-2, ECATHETER1 after
  Step-5.
- ffmpeg: also searched next to pvbatch; if missing, it writes
  `build_video.bat`.

## v4 — 2026-06-29 — automatic anatomical camera **OK**
- `--view auto` (default): PCA of the aorta → long axis vertical, curvature
  plane facing the camera (as in the slides). Presets `+x/-x/.../iso`,
  `--flip-up`.

## v3 — 2026-06-19 — aorta↔path orientation fix (shared frame) **OK**
- `master_pipeline` + `tevar_gui` Tab-4: the mesh transformation adopts the
  angles **and the ref_point** of the VDISP path (previously the GUI applied no
  override → catheter ~90 mm outside the lumen). Now path↔lumen ~12.7 mm.

## v2 — 2026-06-18 — faithful mesh + contact forces **OK**
- Extractor: fields read with `getSubset(region=instance)` (previously labels
  shared between instances tore the stent mesh apart).
- RF_mag/CF_mag fields for the wall; stent von Mises.
- Pauses with a longitudinal clip at the end of Step-4 and Step-6.

## v1 — 2026-06-16 — first ParaView module **OK**
- `odb_to_paraview.py`: odb → `.vtu` + `.pvd` series (per instance), all
  frames.
- `make_video.py`: automatic scene + animation via `pvbatch`.
- Resilience to incomplete/locked odb.

---

## Pending
- **#1 extractor with `bulkDataBlocks` + numpy** (~10–50× extraction
  speed-up) — to be implemented.
- **#2 "sparse" colour scan** in make_video (samples ~10 timesteps) — on hold.
