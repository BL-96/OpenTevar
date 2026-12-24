# GUI labels and code variables

The GUI labels are written for people ("Nodes around the circumference"),
the code keeps its short names (`n_circ`). This table links the two, page by
page. The tooltip of every field also ends with `Code: <variable>`.

Where the variable is a configuration key, it is the key of the dict passed to
the module named in the "module" column: change the default there, not in the
GUI. Units are in the label; when the GUI and the code use different units
(ms vs s, % vs fraction) the "notes" column says so.

`tests/test_gui_labels.py` checks that every label below still exists in
`tevar_gui.py`: rename a label there and here in the same commit.

## 0. Case & geometry

| label | code variable | module | notes |
|---|---|---|---|
| `Patient folder:` | `case_dir` | `pipeline/case_inputs.scan_case_dir` | the case folder; `output/` and `run/` are written inside it |
| `Registered cases:` | case registry entry | `pipeline/case_registry` | |
| `Aortic wall:` | `roles['aorta']` | `pipeline/case_inputs` | `Aorta.stl` |
| `True lumen (TL):` | `roles['true_lumen']` | `pipeline/case_inputs` | `TL.vtp` / `TL.stl` |
| `False lumen (FL):` | `roles['false_lumen']` | `pipeline/case_inputs` | `FL.vtp` / `FL.stl` |
| `Device:` | library entry folder | `pipeline/device_library.load_entry` | |
| `Device initial state:` | `device_mode` (`expanded` / `crimped`) | `pipeline/case_pipeline.device_cfg` | |
| `Centerline (.vtp):` | `centerline_tl` | `app_state` | true-lumen centerline (aortic in the aneurysm) |
| `Surface to process:` | role whose centerline/sections are computed | `pipeline/geom_frontend` | |
| `Centerline point spacing (mm):` | `resampling_step_mm` | `pipeline/geom_frontend` | `vmtkCenterlineResampling -length` |
| `Smooth the centerline (VMTK)` | `smoothing` | `pipeline/geom_frontend` | `vmtkCenterlineSmoothing` |
| `Number of cross-sections:` | `n_sections` | `pipeline/geom_frontend` | |
| `Points per cross-section:` | `n_circ` | `pipeline/geom_frontend` | must equal the wall mesh `n_circ` |
| `Geometry output folder:` | `geom_dir` | `pipeline/geom_frontend.build_case_geometry` | default `<case>/output/geom` |
| `VMTK Python interpreter (empty = auto):` | `vmtk_python` | `pipeline/vmtk_runner.vmtk_python` | empty = `VMTK_PYTHON` from environment or `.env` |

## 1. Vessel mesh

| label | code variable | module | notes |
|---|---|---|---|
| `Aortic wall cross-sections (.vtp):` | `aorta_sections` | `pipeline/user_smooth_sections` | `ALL_section_raw.vtp` |
| `Flap cross-sections (.vtp):` | `flap_sections` | `pipeline/user_flap_mesh` | |
| `Flap centerline (.vtp):` | `flap_centerline` | `pipeline/user_flap_sections_ideal` | |
| `Nodes around the circumference:` | `n_circ` | `pipeline/user_artery_mesh` `CFG` | nodes per wall ring |
| `Elements through the wall thickness:` | `n_wall` | `pipeline/user_artery_mesh` `CFG` | |
| `Wall thickness (mm):` | `wall_thickness_mm` | `pipeline/user_artery_mesh` `CFG` | |
| `Axial density (element rings per mm):` | `long_density` | `pipeline/user_artery_mesh` `CFG` | rings = arc length × density, at least 3 per cross-section |
| `Cross-sections kept after smoothing:` | `target_n_sections`, `target_input_sec` | `pipeline/user_smooth_sections`, `pipeline/user_artery_mesh` | one field feeds both |
| `Node merge tolerance (mm):` | `merge_tolerance_mm` | `pipeline/user_merge_vessel` | |
| `True-lumen centerline (.vtp):` | `centerline_tl` | `pipeline/classify_lumen` | |
| `Output folder:` | `output_dir` | all preprocess steps | `<case>/output` |
| `Flap thickness (mm):` | `flap_thickness_mm` | `pipeline/user_flap_sections_ideal` | maximum, in the body of the flap |
| `Number of flap cross-sections:` | `n_sections` | `pipeline/user_flap_sections_ideal` | |
| `Points per flap cross-section:` | `n_points_section` | `pipeline/user_flap_sections_ideal` | even: half per face |
| `Flap keypoints (indices):` | `keypoints` | `pipeline/user_flap_mesh` | `auto` or a list of section indices |

Viewer titles: the bracket names the surface shown and changes with the step
that drew it (display only, `TabBase.set_viewer_title`).

| label | code variable | module | notes |
|---|---|---|---|
| `1. Raw cross-sections (aortic wall)` | `view_raw` | `tevar_gui.PreprocessTab` | input of step 1, `aorta_sections` |
| `2. Smoothed cross-sections (aortic wall)` | `view_smooth` | `tevar_gui.PreprocessTab` | output of step 1, `ALL_sections_smooth.vtp` |
| `2. Ideal cross-sections (flap)` | `view_smooth` | `tevar_gui.PreprocessTab` | same viewer, after "ideal flap sections" |
| `3. Hex mesh (aortic wall)` | `view_aorta` | `tevar_gui.PreprocessTab` | `aorta_hex.inp` |
| `3. Hex mesh (aortic wall + flap, yellow)` | `view_aorta` | `tevar_gui.PreprocessTab` | after the flap mesh |
| `4. Merged vessel (wall + flap, Part AORTA-1)` | `view_merge` | `tevar_gui.PreprocessTab` | `dissected_aorta.inp` |

## 2. Catheter (debug)

| label | code variable | module | notes |
|---|---|---|---|
| `Inner sheath radius (mm):` | `r_inner` | `pipeline/catheter_py.build_catheter_system` | |
| `Outer sheath radius (mm, 0 = none):` | `r_outer` | `pipeline/catheter_py.build_catheter_system` | 0 → `None` |
| `Sheath length (mm):` | `length` | `pipeline/catheter_py.build_catheter_system` | |
| `Nodes around the circumference:` | `n_circ` | `pipeline/catheter_py.build_catheter_system` | |
| `Elements along the length:` | `n_long` | `pipeline/catheter_py.build_catheter_system` | `n_long + 1` rings |
| `Abaqus element type:` | `element_type` | `pipeline/catheter_py.build_catheter_system` | |
| `Catheter file (.inp):` | output path | `tevar_gui.CatheterTab` | |

## 3. Landing zone

| label | code variable | module | notes |
|---|---|---|---|
| `True-lumen centerline (.vtp):` | `centerline_tl` | `pipeline/lz_geometry` | |
| `Proximal end:` | `id_start` | `pipeline/lz_geometry.landing_zone` | index or mm, depending on the mode |
| `Distal end:` | `id_end` | `pipeline/lz_geometry.landing_zone` | index or mm, depending on the mode |
| `Margin for the minimum diameter (points):` | `delta` | `pipeline/lz_geometry.landing_zone` | |
| `Post-op stent (.stl):` | registered stent | `pipeline/case_inputs.find_postop_stent` | `stent_registrato.stl` |

## 4. Deploy & assembly

All keys are in `deployment_core.DEFAULT_CFG`.

| label | code variable | module | notes |
|---|---|---|---|
| `True-lumen centerline (.vtp):` | `centerline_vtp` | `deployment_core` | must carry `MaximumInscribedSphereRadius` |
| `Reduced-case threshold, min. TL diameter (mm):` | `reduced_threshold_mm` | `deployment_core` | |
| `Crimped diameter (% of min. TL diameter):` | `crimp_pct` | `deployment_core` | GUI in %, code as a fraction (90 → 0.90) |
| `Release radius / sheath radius:` | `release_factor` | `deployment_core` | |
| `Number of release steps:` | `release_phases` | `deployment_core` | |
| `Release starts from:` | `release_direction` | `deployment_core` | `proximal` / `distal` |
| `Straight delivery: Crimp and Bend as two separate steps` | `straight_delivery` | `deployment_core` | |
| `Delivery system profile (Fr):` | `delivery_profile_fr` | `deployment_core` | only with straight delivery |
| `Target stable time increment (s):` | `mass_scaling_dt` | `deployment_core` | mass scaling `type=BELOW MIN` |
| `Variable mass scaling (re-applied every 100 increments)` | `variable_mass_scaling` | `deployment_core` | frequency: `mass_scaling_frequency` |
| `Crimp step duration (ms):` | `step_time_crimp_s` | `deployment_core` | GUI in ms, code in s |
| `Bend step duration (ms):` | `step_time_bend_s` | `deployment_core` | GUI in ms, code in s |
| `Duration of each release step (ms):` | `step_time_release_s` | `deployment_core` | GUI in ms, code in s |
| `Restart states saved per step:` | `restart_intervals` | `deployment_core` | `*Restart, write, number interval` |
| `Device to inner sheath clearance (mm):` | `cath_clearance_mm` | `deployment_core` | |
| `Inner to outer sheath gap (mm):` | `cath_outer_gap_mm` | `deployment_core` | reduced case only |
| `Sheath nodes around the circumference:` | `cath_n_circ` | `deployment_core` | |
| `Sheath elements along the length:` | `cath_n_long` | `deployment_core` | |
| `Fixed directions:` | `anchor_dofs` | `deployment_core` | with `anchor_nsets`, the checked node sets |
| `Run folder (Abaqus deck):` | `run_dir` | `deployment_core` | `assembly_final.inp` is written here |

Final-assembly view controls (inside the viewer card; display only, the deck
is not rebuilt). The device `.inp` is split into stent (solid or beam
elements) and graft (membrane/shell elements) by `gui_mesh.device_components`.

| label | code variable | module | notes |
|---|---|---|---|
| `Vessel opacity` | `vessel_opacity_w` | `tevar_gui.AssemblyTab._draw_full` | 0 hides the wall |
| `Brightness` | `brightness_w` | `tevar_gui.AssemblyTab._draw_full` | ambient light of every part |
| `Graft: light (secondary)` | `graft_mode_w` = `light` | `tevar_gui.AssemblyTab._draw_full` | also `Graft: solid`, `Graft: hidden` |
| `Catheter` | `show_cath_w` | `tevar_gui.AssemblyTab._draw_full` | drawn faint: it wraps the device |
| `Mesh edges: none` | `edges_mode_w` | `tevar_gui.AssemblyTab._draw_full` | also `Mesh edges: device`, `Mesh edges: all` |

## 5. Inspect TL / FL

| label | code variable | module | notes |
|---|---|---|---|
| `Classified vessel mesh (.inp):` | input deck | `tevar_gui.parse_inp_full` | elsets `ETRUE_LUMEN`, `EFALSE_LUMEN`, `MEMBRANEELEMENTSFL` |

## 6. Results

| label | code variable | module | notes |
|---|---|---|---|
| `Simulation (.odb) to analyse:` | `.odb` path | `pipeline/validation_runner` | |
| `Also stress, wall apposition and energy` | FEA metrics flag | `pipeline/validation_runner` | |
| `Reuse exports already extracted (skip Abaqus)` | skip-extraction flag | `pipeline/validation_runner` | |
