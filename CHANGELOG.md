# Changelog

## Unreleased

## 1.1.0 (2026-12-24)

- docs: cite the software only (CITATION.cff without the paper and its
  placeholder DOI, README "How to cite"); the paper is added once published.
  Deck unchanged.
- docs: the example devices are stated to be synthetic models sized after
  catalogue devices, with a trademark note (`examples/README.md`). Deck
  unchanged.
- fix(examples): `RELAYPRO_like_3030104` and `NAJUTA_like_3131100` declare their
  simply connected contact pieces (`SURF-STENT-CPn` per ring, `ELSET_GRAFT_CPn` per
  membrane half-band): without them the Abaqus datacheck rejected SURF-STENT and
  SURF-GRAFT-2S in the *Contact Pairs ("not simply connected"). The three CASE0
  example decks now pass the datacheck with 0 errors. Meshes unchanged.
- fix(gui): Case & geometry page, the pathology, device and device-state
  menus sit on their own full-width line under the label (`add_stacked_row`):
  beside the label they were cut ("Dissection — Aorta, TL, F", "— choose a
  devic"). Deck unchanged.
- docs: README GUI screenshot rendered again from the current GUI (it still
  showed the labels from before 2026-12-09); the headless procedure is spelled
  out in `docs/RELEASING.md` (private). Deck unchanged.
- feat(gui): viewer titles of the Vessel mesh tab say which surface they show
  ("Smoothed cross-sections (aortic wall)", "Ideal cross-sections (flap)").
  Final-assembly view: vessel opacity, brightness, graft light/solid/hidden,
  catheter on/off and mesh edges, inside the viewer card; the stent is drawn
  shaded and light. fix(gui): the device graft (membrane elements) was not
  drawn at all, `gui_mesh.py` now splits stent and graft. Display only, CASE0
  deck unchanged.
- feat(gui): labels spelled out ("Nodes around the circumference" for
  `n_circ`, "Elements through the wall thickness" for `n_wall`, ...), steps
  named instead of "tab N", every field's tooltip names its code variable;
  table in `docs/GUI_LABELS.md`, kept in sync by `tests/test_gui_labels.py`.
  Code variables and CASE0 deck unchanged.
- fix(gui): the device menu also lists the example devices of
  `examples/devices` (`[example]`): without a library in `.env`, as in a fresh
  clone, it was empty. Deck unchanged.
- feat(examples): three ready-to-run example devices for CASE0, with the shape
  laws of the device library at the catalogue size closest to the CASE0 true
  lumen: `GORE_like_3131100` (closed-end helix), `RELAYPRO_like_3030104`
  (sinusoidal rings, non-bare) and `NAJUTA_like_3131100` (independent
  Z-rings); `run_case0_template.py --device <ID>` builds the CASE0 deck with
  any example device on the landing zone of its `device.json`. They replace
  the `GORE_3030175` and `TERUMO_RELAY_PRO_3030164` entries, which had no
  mesh, also in the synthetic-case demo and the example campaign.
- chore(privacy): generic names for the clinical cases in comments and docs,
  patient recipe example removed, CASE0 source STL renamed. Deck unchanged.
- docs: public name OpenTevar, repository `BL-96/OpenTevar` (the name of the
  GitHub repository): README, CITATION.cff, .zenodo.json, GUI title, docs.
  Deck unchanged.
- docs: verification procedure of the tutorial deck before a release
  (`docs/RELEASING.md`, private).
- fix(gui): the deploy tab takes its defaults from `DEFAULT_CFG` (it had 3
  release phases, distal-first: GUI and CLI wrote different decks for the
  same case); parameter panel widened to its content and viewer titles
  wrapped, so nothing is cut at 1024x768 or at 125-200% scaling; window
  title OpenTEVAR; one Italian log line translated. CASE0 deck unchanged.
- chore(release): `publish_snapshot.sh` also stops on personal paths and
  credentials; generic paths in `.env.example`.
- docs: public `AGENTS.md` (generic rules for AI coding agents, exported to
  the public repository); maintainer's name removed from four code
  comments. Deck unchanged (byte-identical).
- feat(geometry): the geometry phase runs from a fresh clone. Sections cut
  by the new `pipeline/sections.py` (replaces `stl_extract` of a private
  repository, `ANEURYSM_PIPE` removed); VMTK from pip (`pip install vmtk`)
  found in the pipeline environment. The README tutorial
  (`run_case0_template.py`) now starts from the CASE0 STLs. CASE0 reference
  deck unchanged (it starts from the shipped centerlines).
- docs(examples): CASE0 README records the Abaqus/Explicit datacheck of the
  current deck (2026-11-26, Abaqus 2025, Windows): 0 errors, 20 warnings,
  1218 distorted vessel elements; the template deck the same, 35 warnings.
  Deck unchanged.
- feat(examples): generic ring-stent endograft template
  (`examples/devices/endograft_template`: generator, library entry with
  wire, fabric and sutures, 20% oversizing on CASE0) and
  `examples/CASE0/run_case0_template.py`, a CASE0 deck with a complete device
  ready for Abaqus/Explicit. Not run in Abaqus yet. CASE0 reference deck
  unchanged.
- docs: public name OpenTEVAR (`BL-96/opentevar`) in README, CITATION.cff,
  .zenodo.json and the release docs; package and private repository
  unchanged. Deck unchanged.
- fix(device_inp): deterministic device axis sign (`orient_device_axis`):
  library devices are built along local Z with the proximal end at max Z,
  and that end now always lands on the proximal landing point. The SVD sign
  depends on the BLAS/LAPACK build and placed the device end-to-end reversed
  on some machines. CASE0 deck: identical on Linux with the pinned versions,
  changed (now equal to the pinned one) with numpy 2.5 / scipy 1.18; Windows
  reference to be regenerated (`run_case0.py --update-expected`).
- chore(release): public snapshot plumbing: `export-ignore` rules,
  `tools/publish_snapshot.sh`, `docs/RELEASING.md`, release-notes template,
  `.zenodo.json`, abstract in `CITATION.cff`.
- docs: public-facing README (pitch, features, what runs without Abaqus,
  CASE0 quick start, GUI screenshot, how to cite); the previous README is
  now `docs/DEVELOPER.md`. `environment-vmtk.yml` for the optional geometry
  phase.
- ci: a Linux job (Python 3.12, latest numpy/scipy/vtk/pyvista, unpinned)
  next to the pinned Windows one, and manual runs (`workflow_dispatch`).
- test(case0): the CASE0 check compares a structural fingerprint of the deck
  (`tools/deck_fingerprint.py`: keywords, names, ids and connectivity exactly,
  reals within a tolerance) instead of failing on the SHA-256, which differs
  on every platform other than the reference one; the hash is still printed
  as information. Deck unchanged.
- docs: until the public release, work goes directly on `main` (rules in
  `CLAUDE.md`, "Git and versions").
- feat(deploy): `vessel_section_controls` (off by default) assigns a section
  control to the wall and flap sections; `SECCONTROL_FL` was defined but
  never used. Deck unchanged with the default.
- fix(preprocess): flap root nodes snap to distinct wall nodes: a thin flap
  no longer gets zero-length through-thickness edges on the attachment
  (case C: 0 instead of 434). Changes the flap mesh of dissection cases.
- fix(preprocess): the flap face named SURF-FL-INNER is checked against the true-lumen
  centerline and swapped with SURF-FL-OUTER when it faces the false lumen (case C
  vessel rebuilt with the whole-vessel mesh: device and dilator met the flap's
  back face). patient case A and CASE0 unchanged.
- feat(deploy): `lumen_dilator_r_open_mm` sets the dilator opening radius (the
  crimped graft floats outside the sheath before the Release); default unchanged.
- feat(deploy): optional lumen dilator (`lumen_dilator=True`, off by default,
  CASE0 deck unchanged): an M3D4R tube with the graft membrane material on
  the Bend arc, in penalty pairs with the true lumen, opens a true lumen
  narrower than the crimped system before the Release.
- fix(geometry): `ANEURYSM_PIPE` and `VMTK_PYTHON` are also read from the
  `.env` next to the code, not only from the environment: a GUI started with
  `python launch_gui.py` or from an IDE ignored them ("Cannot find
  stl_extract.py"). Deck unchanged.
- feat(gui): new look and shell (`gui_theme.py`): sidebar with the seven
  steps, page header, resizable parameter panel and log, viewer cards, error
  banner, high-DPI scaling; rows no longer cut on the right, spin-box arrows
  restored, wheel changes a field only after clicking into it. Deck unchanged.
- feat(gui): worker threads stream their output to the log live and per
  thread (`pipeline/stdout_router.py`), one task per tab, confirmation when
  closing during a run; landing-zone index boxes accept 0. Deck unchanged.
- docs: "Git and versions" rules (branches, commits, pre-push checks, CASE0
  deck as contract, pull requests, SemVer) added to `CLAUDE.md`.
- fix(user_artery_mesh): the wall covers the whole vessel. The section sort
  starts at a true end, holes shorter than 0.75 ring radii are bridged
  instead of cutting the vessel, and a wall whose inner layers fold is
  rebuilt offset along the ring-plane normals. CASE0 deck changed: wall 0-260
  mm instead of 76-260 mm, 0 inverted hexes, 203 483 nodes (was 135 312).
  Walls from gap-free ordered sections are unchanged.

## 1.0.0 (2026-11-04)

First shared release.

- Geometry front-end: centrelines with maximum-inscribed-sphere radius (VMTK),
  cross-sections, Fourier smoothing.
- Structured hexahedral mesh of aortic wall and dissection flap (idealised
  lenticular flap sections), true/false-lumen classification of the inner wall.
- Deployment deck for Abaqus/Explicit written entirely by code: crimping,
  bending along the lumen centreline anchored at the proximal landing point,
  progressive release; no user subroutine.
- Contact scheduling: graft out of contact until release; flap to false-lumen
  wall pair without initial overclosure.
- Wire section controls with enhanced hourglass control and no distortion
  control.
- Device library interface (expanded devices; schema shared with the device
  generator).
- Phase-by-phase CLI (`tevar_case.py`), GUI, campaigns of runs
  (`tools/campaign.py`).
- CASE0, an idealised dissected aorta with expected outputs; synthetic test
  case; CI with pyflakes, fast and slow tests and a byte-for-byte check of the
  CASE0 deck.
