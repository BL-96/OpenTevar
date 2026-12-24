# TEVAR → ParaView — deployment video

Visualisation pipeline that, **after an Abaqus run**, extracts **every frame
of every step** from the `.odb` and converts them into a time series that
ParaView opens as an animation, from which a video of the stent deployment is
exported.

ParaView **cannot read** `.odb` files **directly**: a conversion step is
needed, done by `odb_to_paraview.py` (it runs with `abaqus python`, the same
environment as the `TEVAR_validation` extractors).

> Difference from `results/extract_odb.py`: that one exports **only the last
> frame** for the metrics; this one walks **the whole time history** to make
> the movie.

```
Abaqus  ──►  odb_to_paraview.py  ──►  paraview_export/
   .odb        (abaqus python)          ├─ deployment.pvd   ← OPEN THIS
                                        ├─ vtu/*.vtu        (1 file per part/frame)
                                        └─ meta.json
                                              │
                                  ParaView ◄──┘   (animate → Save Animation → video)
```

For a step-by-step checklist, see
[`PARAVIEW_VIDEO_PROCEDURE.md`](PARAVIEW_VIDEO_PROCEDURE.md).

---

## 1. Extracting the data from the odb

From the folder containing the `.odb` (e.g. `<patient>/run/`):

```bash
abaqus python /path/to/odb_to_paraview.py assembly_final_contactfix_v3.odb \
    --out paraview_export
```

> On Windows, if `abaqus` is not on the PATH, use the "Abaqus Command" prompt
> or the full path to `abq2023.bat` (or your version). Alternatively:
> `abaqus viewer -noGUI odb_to_paraview.py -- assembly_final_contactfix_v3.odb --out paraview_export`

The following are written to `paraview_export/`:

| File | Content |
|------|---------|
| `deployment.pvd` | **the file to open in ParaView** — links all the frames and all the parts as a single multi-block time series |
| `vtu/<INSTANCE>_<frame>.vtu` | **deformed** mesh of one part at one frame (geometry + fields) |
| `meta.json` | steps, frames, times and fields actually exported |

Exported fields (if present in the odb):

| Field | Type | Use |
|-------|------|-----|
| `U` / `U_mag` | nodal | displacement (vector) and its magnitude |
| `S_Mises` | nodal | von Mises averaged at the nodes → load regions (used for the **stent**) |
| `S_MaxPrinc` | nodal | max principal stress |
| `PEEQ` | nodal | equivalent plastic strain (if in the odb) |
| `RF_mag` | nodal | magnitude of the **reaction force** = contact/constraint force at the node → used to colour the **aortic wall** (where the stent pushes, RF is high) |
| `CF_mag` | nodal | magnitude of the concentrated force (if present) |
| `STATUS` | per cell | 1 = live element, 0 = deleted (Explicit), if present |
| `Part` | per cell | part id (0=first instance, 1=second, …) |

> **Important (clean mesh):** every field is read with
> `getSubset(region=instance)`. Node/element labels are **not** unique across
> instances (stent and aorta both have a node "5"): without restricting to the
> instance, the displacement of one part ends up on the other and the mesh
> comes out "torn". This is why fields must be read per instance.

> **Important:** the coordinates in the `.vtu` files are **already deformed**
> (`reference + U`). In ParaView the *Warp By Vector* filter is **not**
> needed: the motion is in the geometry itself.

> **Which fields come out** depends on what is in the odb. In this model the
> output is `S, LE, EDT` (elements) and `RF, CF, U, COORD` (nodes): no CPRESS,
> so the contact force on the wall is represented by **RF_mag**.

### Useful options

```bash
# only stent and wall, one frame out of 2, only the release steps
abaqus python odb_to_paraview.py job.odb \
    --instances STENT-1,AORTA-1-1 --every 2 --steps Step-5,Step-6

# very light preview: only the first frame of each step
abaqus python odb_to_paraview.py job.odb --first-of-step

# geometry only (no stress): much faster
abaqus python odb_to_paraview.py job.odb --no-stress
```

| Flag | Effect |
|------|--------|
| `--out DIR` | output folder (default `paraview_export`) |
| `--instances A,B` | parts to export (default: **all**; here `STENT-1, AORTA-1-1, CATH-1`) |
| `--steps S1,S2` | steps to export (default: all, in order) |
| `--every N` | keep 1 frame every N (the last one of each step is always kept) |
| `--first-of-step` | keep only the first frame of each step |
| `--no-stress` | skip `S`/`PEEQ` (geometry only, faster) |
| `--tag-elsets A,B` | writes an `ESET` cell field for these elsets (default `ECATHETER,ECATHETER1`) → lets make_video hide the catheter sets per step |

> **Number of frames and smoothness.** How smooth the video is depends on how
> many frames the odb contains, i.e. on `*OUTPUT, NUMBER INTERVAL=...` in the
> deck. A smooth video needs many intervals (e.g. 50–100 for the release step).
> If the odb has few, the movie will be "choppy": increase the output intervals
> and rerun the simulation, or use ParaView's temporal interpolation
> (**Temporal Interpolator** filter).

---

## 2. Opening the series in ParaView

1. **File → Open** → select `paraview_export/deployment.pvd` → **Apply**.
2. An object appears with the timeline populated (the ▶ animation controls at
   the top). If you see several blocks (stent, aorta, catheter) that is
   correct: the `.pvd` loads them as **multi-block**.
3. In the **Information** tab check that *Time* goes from 0 to the final time
   and that the number of *Timesteps* matches the extracted frames.

### Basic scene for the deployment

The typical goal: **semi-transparent aortic wall**, **solid metallic stent**,
thin **catheter**.

1. In the **Pipeline Browser** select the `deployment.pvd` object.
2. Colour by part: in the **Coloring** bar choose `Part` (or
   `vtkBlockColors`). This gives the three structures distinct colours.
3. To handle them separately (different transparency for wall and stent):
   - **Filters → Alphabetical → Extract Block** (or right click →
     *Extract Block*) and choose the **wall** block (`AORTA-1-1`); **Apply**.
   - On that block set **Opacity ≈ 0.3** and **Representation = Surface**.
   - Repeat **Extract Block** for `STENT-1` (Opacity 1.0, metallic colour)
     and, if you like, `CATH-1`.
   Alternatively, keep everything in a single block and use `Part`/`STATUS`
   with *Threshold* to hide what you do not need.

---

## 3. Colouring by a field (stress, displacement, plasticity)

1. Select the object (or the block) → **Coloring** bar → choose the field:
   `U_mag`, `S_Mises`, `S_MaxPrinc` or `PEEQ`.
2. Click **Rescale to Data Range Over All Timesteps** (the clock icon next to
   *Rescale*). **Essential**: it fixes the colour scale over the whole
   animation, otherwise the legend "jumps" at every frame.
3. **Edit Color Map** (rainbow icon) to choose a palette (e.g. *Cool to Warm*
   for stress, *Viridis* for `U_mag`) and enable the **Color Legend** (colour
   bar icon).
4. For stress: `S_Mises` and `PEEQ` are meaningful on the wall and the stent;
   on the catheter (surface elements) they may be missing → give it a solid
   colour.

> Units: stresses are in the odb units (typically **MPa** with the SI-mm
> system). Check `meta.json` / the deck.

---

## 4. Making the video "detailed"

Ideas for a movie that shows the deployment well:

- **Seeing the inside (stent opening in the lumen):**
  **Filters → Clip** (plane) or **Slice**. With a *Clip* on a longitudinal
  plane you see the stent expand inside the wall. Tick *Crinkle clip* to avoid
  cutting the elements.
- **Hiding deleted elements** (if `STATUS` is present):
  **Filters → Threshold** on the `STATUS` field, range `0.5–1`. Keeps only the
  live elements → no "exploded" elements in the movie.
- **Showing the mesh:** Representation **Surface With Edges** (or reduce the
  edge opacity) to show the discretisation.
- **Time on screen:** **Filters → Annotate Time** (or *Annotate Time Filter*)
  to print the current time/step on the video.
- **Displacement vectors:** **Filters → Glyph** with `U` (Arrow, *Orientation*
  and *Scale* = `U`) for motion arrows. Use *Glyph Mode = Every Nth Point* to
  avoid clutter.
- **Rotating camera:** see below (Camera orbit in the animation settings).
- **Background and lighting:** **View → (Background)** white or gradient; in
  the representation *Properties* you can enable *Ambient/Specular* for a
  metallic look of the stent.

---

## 5. Exporting the video

1. Set up the view the way you want it (camera, colours, transparency,
   legend).
2. **View → Animation View** to adjust the timing:
   - **Mode = Snap To TimeSteps** → one video frame per odb frame
     (recommended: it respects the real simulation times);
   - or **Mode = Sequence** and set *No. Frames* to control the duration
     (ParaView interpolates between timesteps).
   - *(Optional)* add a **Camera → Orbit / Follow Path** track for a camera
     that rotates during the animation.
3. **File → Save Animation…**
   - **Format:** `*.avi` or `*.mp4` (if available in your build) for a direct
     video; or `*.png` (image sequence) as a more robust fallback.
   - **Image Resolution:** e.g. `1920 × 1080`.
   - **Frame Rate:** 24–30 fps for a smooth movie.
   - **Frame Window:** leave the full range for the whole animation.
4. **OK** → ParaView generates the file.

### If you need an .mp4 and ParaView only exports PNG

Export a `frame_%04d.png` sequence and assemble it with ffmpeg:

```bash
ffmpeg -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 deployment.mp4
```

---

## 6. Automation: the video with a single command (`make_video.py`)

`make_video.py` builds the scene and saves the video **without opening the
GUI**, using ParaView's Python (`pvbatch`). It relies on the per-part `.pvd`
files written by the extractor (`STENT-1.pvd`, `AORTA-1-1.pvd`, `CATH-1.pvd`).
It renders the movie **frame by frame** (needed to insert the pauses) and then
assembles the PNGs with **ffmpeg**.

```bash
pvbatch make_video.py --export paraview_export --out deployment.mp4
```

Full example:

```bash
pvbatch make_video.py --export paraview_export --out deploy.mp4 \
    --aorta-field RF_mag --stent-field S_Mises \
    --stop-steps Step-4,Step-6 --pause-seconds 2.5 \
    --resolution 1920x1080 --fps 30
```

> If `pvbatch` is not on the PATH, use the full path, e.g. on Windows:
> `"C:\Program Files\ParaView 5.12.0\bin\pvbatch.exe" make_video.py --export ...`

What it does automatically:

- **aortic wall** coloured by the **contact force** (`RF_mag`, magnitude of
  the reaction force), semi-transparent;
- **stent** coloured by the **von Mises stress** (`S_Mises`), solid;
- thin **catheter** in a solid colour;
- the deployment plays over time and **at the end of Step-4 and Step-6 it
  pauses** for a few seconds on a **longitudinal clip** that cuts the aorta in
  half along its axis, to show the stent's **apposition** to the wall; during
  the pause the camera rotates slowly;
- fixes the **colour scale over the whole animation** (the legend does not
  "jump");
- hides deleted elements (Threshold on `STATUS`, if present);
- assembles the video with ffmpeg (if missing, it leaves the PNGs in
  `paraview_export/frames/` and prints the ffmpeg command).

Main options:

| Flag | Default | Effect |
|------|---------|--------|
| `--export DIR` | — | folder produced by `odb_to_paraview.py` |
| `--out FILE` | `deployment.mp4` | output video (`.mp4`/`.avi`) |
| `--aorta-field` | `RF_mag` | field that colours the **wall** (automatic fallback if missing) |
| `--stent-field` | `S_Mises` | field that colours the **stent** |
| `--stop-steps` | `Step-4,Step-6` | steps after which to pause with the clip (empty = no pause) |
| `--pause-seconds` | `2.5` | duration of each pause |
| `--reveal-spin` | `45` | degrees of camera rotation during the pause |
| `--clip-invert` | `1` | which half of the aorta to keep at the clip (0/1; 1 keeps the half far from the camera, so the cut interior is visible) |
| `--resolution` | `1920x1080` | resolution `WxH` |
| `--fps` | `30` | frames per second |
| `--duration` | `20` | duration (s) of the deployment part: slows the video down by repeating frames |
| `--cath-drop` | `ECATHETER:Step-2,ECATHETER1:Step-5` | hides the catheter elsets after the given step (requires the `ESET` tag from the extractor) |
| `--background` | `white` | `white`/`black`/`r,g,b` |
| `--view` | `auto` | camera framing: `auto` (PCA: long axis of the vessel vertical, curvature plane facing the camera — as in the slides) · `+x/-x/+y/-y/+z/-z` · `iso` |
| `--flip-view` | off | look at the vessel from the opposite side (auto view) |
| `--flip-up` | off | swap which end of the vessel is at the top |
| `--azimuth` `--elevation` | `0`/`0` | extra camera rotation after framing |
| `--no-status-clean` | off | do not hide deleted elements |
| `--keep-frames` | off | do not delete the PNGs after creating the video |

> **Orientation "as in the slides".** By default (`--view auto`) the camera
> orients itself on the aorta automatically: it computes the principal axes
> (PCA) of the point cloud and puts the long axis of the vessel **vertical**
> with the **curvature plane facing the camera** (frontal anatomical view). If
> you see it from the wrong side use `--flip-view`; if it is upside down use
> `--flip-up`. For a fixed view along an axis use `--view +y` etc., and add
> `--azimuth/--elevation` for a touch of 3D perspective.

> **ffmpeg is required** to get the `.mp4` directly (the script always renders
> the PNGs into `frames/` and then joins them). Without ffmpeg, the PNGs stay
> there and the script prints the command to run.

Complete flow (from the odb to the video):

```bash
# 1) extraction (Abaqus)
abaqus python odb_to_paraview.py assembly_final_contactfix_v3.odb --out paraview_export
# 2) video (ParaView)
pvbatch make_video.py --export paraview_export --out deployment.mp4
```

---

## 7. Troubleshooting

| Symptom | Cause / remedy |
|---------|----------------|
| `odbAccess not available` | you are using plain Python: run it with `abaqus python` (or `abaqus viewer -noGUI ... --`). |
| `Handle is not to an Array object ... File may be unusable` | the `.odb` is **incomplete / being written / corrupted**: often the job is still running (there is a `.lck`) or was interrupted. Wait for the simulation to finish (no `.lck`) and rerun, or use a complete `.odb`. The script **no longer hangs**: it stops and finalises the video with the frames already read. |
| "instance not found" | check the actual names in `meta.json` or in the `.odb`; pass them with `--instances`. Expected defaults: `STENT-1, AORTA-1-1, CATH-1`. |
| Only one frame shows up in ParaView | you opened a single `.vtu` instead of `deployment.pvd`. Open the `.pvd`. |
| The geometry does not move | you did not open the `.pvd` (the `.vtu` files are already deformed). Check that the timeline has more than one timestep. |
| The colour legend "jumps" at every frame | press **Rescale to Data Range Over All Timesteps**. |
| `S_Mises`/`PEEQ` missing | that field is not in the odb output for that part (e.g. the catheter). Request it in the deck (`*OUTPUT, FIELD` with `S`, `PEEQ`) and rerun, or use a solid colour. |
| "Choppy" video | few frames in the odb: increase `NUMBER INTERVAL` in the deck, or use the **Temporal Interpolator** filter. |
| Slow extraction on large meshes | use `--every N`, `--first-of-step` or `--no-stress` for a light version. |
| "Exploded" elements (Explicit) | filter with **Threshold** on `STATUS` (0.5–1). |

---

Troubleshooting entries specific to the automation:

| Symptom | Cause / remedy |
|---------|----------------|
| `make_video.py`: `No module named paraview` | you ran it with plain Python: use `pvbatch` (or `pvpython`), not `python`. |
| "no .pvd files in ..." | the extraction is missing: run `odb_to_paraview.py` first. |
| Only one part in the video / no styling | the per-part `.pvd` files are missing (old extraction): rerun the updated extractor; failing that, the script falls back to `deployment.pvd`. |
| Video not generated, only PNGs | the ParaView build has no encoder: use the `ffmpeg` command printed at the end of the run, or `--out deploy.avi`. |
| `--aorta-field` / `--stent-field` does not colour | that field does not exist on that part: pick another one. |

## Files in this folder

- `odb_to_paraview.py` — odb → `.vtu` + `.pvd` series converter (`abaqus python`).
- `make_video.py` — builds the scene and exports the video automatically (`pvbatch`).
- `PARAVIEW_VIDEO_PROCEDURE.md` — step-by-step checklist (automatic and manual paths).
- `CHANGELOG.md` — version history of the ParaView module.
- `README.md` — this manual.
