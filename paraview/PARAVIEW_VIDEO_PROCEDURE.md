# Procedure — Creating the deployment video in ParaView

> Steps, in order, to generate the TEVAR deployment video (aorta + catheter + stent) from an Abaqus `.odb`.
> Two paths: **A) automatic** (batch/script) and **B) manual** (ParaView GUI). Tick off each step in the checklist as you go.

---

## 0. Prerequisites (check BEFORE starting)

- [ ] **COMPLETE odb**: the simulation has finished and there is **no** `.lck` file next to the `.odb` (a `.lck` means it is still being written → incomplete/aborted extraction).
- [ ] **Abaqus** installed and the `abaqus` command reachable (or the full path, e.g. `C:\SIMULIA\Commands\abq2024.bat`).
- [ ] **ParaView** installed (`pvbatch.exe` is needed, usually in `C:\Program Files\ParaView X.Y\bin\`).
- [ ] **ffmpeg** available (to assemble the frames into the `.mp4` in the automatic path).

Reference files:
- extractor: `paraview/odb_to_paraview.py`
- automatic video: `paraview/make_video.py`
- all-in-one batch: `<patient>/run/Crea_video_deployment.bat`

---

## 1. Extracting the frames from the odb (Abaqus → .vtu/.pvd)

From "Abaqus Command", in the folder containing the `.odb`:

```bat
abaqus python "..\paraview\odb_to_paraview.py" "<job>.odb" --out paraview_export
```

- [ ] The extraction finishes without errors and creates the `paraview_export/` folder with:
  - `paraview_export/vtu/*.vtu` (time series)
  - `ARTERY-1.pvd` (or `AORTA-1-1.pvd`), `CATH-1.pvd`, `STENT-1.pvd`, `deployment.pvd`
  - `meta.json`
- [ ] **Export quality check**: in `meta.json` the `instances` entry must list **only** the parts of your simulation (aorta, `CATH-1`, `STENT-1`) and `aborted` must be absent/`null`. `n_written_frames` = the expected number of frames (not 7 if the simulation is long).

> Note: the extractor now **cleans** `vtu/` and the old `.pvd` files at every start, so no frames/instances from previous extractions are left behind (that was the cause of the "dirty stent" and the "foreign structures").

Useful extractor flags:
- `--instances ARTERY-1,STENT-1,CATH-1` → extract only some parts
- `--steps Step-1,Step-2` → only some steps
- `--every N` → 1 frame every N (lighter export)
- `--first-of-step` → only the first frame of each step
- `--no-stress` → skip S/von Mises (faster, but no stent colouring)

---

## 2A. AUTOMATIC PATH — the video with a double click

1. - [ ] Open `<patient>/run/Crea_video_deployment.bat` in an editor and set, at the top:
     - `ODB` = name of your `.odb` (default `Assembly_Manual_v2.odb`)
     - `AORTA_FIELD=RF_mag` (wall colour), `STENT_FIELD=S_Mises` (stent colour)
     - `STOP_STEPS=Step-4,Step-6`, `PAUSE_SECONDS=2.5`, `RESOLUTION=1920x1080`, `FPS=30`
     - if they are not found automatically: `ABAQUS_CMD` and `PVBATCH` with the full paths
2. - [ ] Double-click the `.bat` (or drag an `.odb` onto the `.bat`). It runs, in sequence: extraction → frame rendering → assembly of `deployment.mp4`.
3. - [ ] The video is written to `paraview_export/deployment.mp4`.

Manual equivalent of the two commands the batch runs:
```bat
abaqus python "..\paraview\odb_to_paraview.py" "<job>.odb" --out paraview_export
"<...>\pvbatch.exe" "..\paraview\make_video.py" --export paraview_export --out deployment.mp4 ^
   --aorta-field RF_mag --stent-field S_Mises --stop-steps Step-4,Step-6 ^
   --pause-seconds 2.5 --resolution 1920x1080 --fps 30
```

Useful `make_video.py` flags: `--reveal-spin`, `--clip-invert 0/1`, `--background`, `--azimuth`, `--elevation`, `--no-status-clean`, `--keep-frames`.

---

## 2B. MANUAL PATH — interactive handling in ParaView (GUI)

1. - [ ] Open ParaView → **File ▸ Open** and load the **three per-part files** as separate objects:
     `ARTERY-1.pvd`, `STENT-1.pvd`, `CATH-1.pvd` (in `paraview_export/`). Press **Apply** on each.
     *("Warp By Vector" is NOT needed: the geometry in the `.vtu` files is already deformed = ref+U.)*
2. - [ ] **Aorta** (`ARTERY-1`): in the *Properties* panel → **Coloring** = `RF_mag`; **Opacity** ≈ `0.30`; colour preset of your choice (e.g. *Inferno*).
3. - [ ] **Stent** (`STENT-1`): **Coloring** = `S_Mises`; **Opacity** = `1.0`; preset *Cool to Warm*.
4. - [ ] **Catheter** (`CATH-1`): **Coloring** = *Solid Color*; **Opacity** ≈ `0.55`.
5. - [ ] **Two legends**: with the aorta selected, show the `RF_mag` colour bar (*Toggle Color Legend* icon) and move it to the bottom right; with the stent selected, show the `S_Mises` one at the top right. Rename them (double-click the title), e.g. "Reaction force" and "von Mises".
6. - [ ] **Colour scale over the whole animation**: for each field use *Rescale to Data Range Over All Timesteps* (so the legend does not "jump" between frames).
7. - [ ] (Optional) **Longitudinal section**: apply a **Clip** filter on the aorta (plane along the axis) to show the stent's apposition from the inside.
8. - [ ] (Optional) **Annotate Time** to print the step/time on screen.
9. - [ ] Set the **camera** and press **Play** to check the deployment.
10. - [ ] **Export**: *File ▸ Save Animation* → PNG per frame, then assemble with ffmpeg; or save `.avi/.mp4` directly.

---

## 3. Final checks on the video (quality checklist)

- [ ] **Only** aorta + catheter + stent appear (no foreign structure/instance).
- [ ] Semi-transparent aorta, coloured by `RF_mag`, with its legend.
- [ ] Opaque stent, coloured by `S_Mises` (von Mises), with its legend.
- [ ] The stent does **not** have a "dirty/torn" mesh (if it does → frames from an old extraction: re-extract from a complete odb).
- [ ] The deployment runs from start to finish (not only the first frames → if it is short, the odb was incomplete).

---

## 4. Known problems → cause → remedy

| Symptom | Cause | Remedy |
|---|---|---|
| Stent with a dirty/torn mesh | old (pre-fix) frames in `vtu/` | the extractor now cleans up by itself: **re-extract** from a complete odb |
| "Foreign structures" in the scene | leftover instances from a different odb (e.g. `AORTA-1-1` vs `ARTERY-1`) | re-extract (the folder is cleaned); check `meta.json → instances` |
| Video too short / stops | incomplete odb or `.lck` present | wait for the simulation to finish / remove the `.lck`, then re-extract |
| Part rendered grey/opaque with no colour | instance name not recognised as aorta/stent/cath | check the patterns in `make_video.py` (`ROLE_KEYS`) |
| The REAL stent→wall contact force is needed | the odb has no `CPRESS`/`CNORMF` | add `CSTRESS`/`CNORMF` to the deck's `*Output`, then re-extract (`RF_mag` is only a proxy = constraint reactions) |

---

*Full detailed manual: see [`README.md`](README.md) in this same folder.*
