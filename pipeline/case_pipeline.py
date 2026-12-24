"""
pipeline/case_pipeline.py
=========================
From the patient folder to the Abaqus deck in a single call.

**Why it exists.** Until 2026-09-17 a new case was built tab by tab: seeds
clicked by hand on three surfaces, six Preprocess buttons in the right order
(with the ideal flap sections squeezed between 2 and 3), then the Deploy.
Every step wrote files that the next one had to find again in a GUI field.
Here the same sequence is a function: the GUI runs it with the "Build the
complete case" button of tab 0, and it can be exercised without the GUI.

It duplicates no logic: every step calls the module the GUI already calls
(``geom_frontend``, ``user_smooth_sections``, ``user_artery_mesh``,
``user_flap_sections_ideal``, ``user_flap_sections``, ``user_flap_mesh``,
``user_merge_vessel``, ``classify_lumen``) and the deploy goes through
``deployment_core.build_deployment``, the single source of truth.

Outputs, all inside the patient folder::

    <patient>/output/geom/   centerlines and sections (geom_frontend)
    <patient>/output/        vessel mesh: dissected_aorta_classified.inp
                             (dissection) or aorta_hex.inp (aneurysm)
    <patient>/run/           assembly_final.inp + support files

The two pathologies share the chain. In the aneurysm the preprocess stops at
the wall (no flap, merge or classification) and writes it directly as Part
``AORTA-1`` with material ``ARTERY_MAT``, the names the deploy expects; the
deploy centerline is the aorta one, which there is the lumen.

File names of ``geom_frontend`` (inside ``output/geom``), used by
``geometry_from_dir`` to resume a case without redoing the geometry:
``ALL_section_raw.vtp``, ``aorta_CL.vtp``, ``true_lumen_CL.vtp``,
``flap_CL.vtp``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

log_ = logging.getLogger(__name__)

#: Preprocess parameters: the defaults of the GUI tabs, not new values.
PREPROCESS_CFG = dict(
    smooth_target_n_sections=200,
    smooth_n_points_per_section=84,
    smooth_fourier_modes=1,
    wall_thickness_mm=2.0,
    n_wall=4,
    n_circ=64,
    long_density=0.8,
    aorta_fourier_modes=8,
    flap_thickness_mm=2.0,
    flap_n_sections=200,
    flap_n_points_section=84,
    flap_n_trans=24,
    flap_n_thick=2,
    flap_long_density=1.0,
    flap_M_min=40,
    flap_M_max=300,
    merge_tolerance_mm=0.15,
)

#: Device states selectable for a library entry.
DEVICE_MODES = ("expanded", "crimped")

#: Files that ``geom_frontend.build_case_geometry`` writes in ``output/geom``.
GEOM_FILES = dict(aorta_sections="ALL_section_raw.vtp",
                  aorta_centerline="aorta_CL.vtp",
                  true_lumen_centerline="true_lumen_CL.vtp",
                  flap_centerline="flap_CL.vtp")

#: Geometry keys the preprocess needs, per pathology.
GEOM_REQUIRED = {
    "dissection": ("aorta_sections", "flap_centerline", "true_lumen_centerline"),
    "aneurysm": ("aorta_sections", "aorta_centerline"),
}


def geometry_from_dir(geom_dir) -> dict:
    """The files of an already computed geometry (without re-running VMTK)."""
    d = Path(geom_dir)
    return {k: str(d / n) for k, n in GEOM_FILES.items() if (d / n).is_file()}


#: Vessel mesh that ``run_preprocess`` leaves in ``<case>/output`` for the deploy.
VESSEL_INP = dict(dissection="dissected_aorta_classified.inp",
                  aneurysm="aorta_hex.inp")


def vessel_inp_path(case_dir, pathology: str = "dissection") -> Path:
    """The preprocessed vessel of a case folder (it may not exist yet)."""
    if pathology not in VESSEL_INP:
        raise RuntimeError(f"unknown pathology: {pathology!r}")
    return Path(case_dir) / "output" / VESSEL_INP[pathology]


def deploy_centerline(geom: dict, pathology: str = "dissection") -> str:
    """Centerline used for the deploy: true lumen, or aorta in an aneurysm."""
    key = "aorta_centerline" if pathology == "aneurysm" else "true_lumen_centerline"
    if not geom.get(key):
        raise RuntimeError(f"{key} missing from the case geometry")
    return geom[key]


def device_cfg(entry, mode: str = "expanded") -> dict:
    """``deployment_core`` overrides for a library entry.

    ``"expanded"`` (default): the deck starts from the NOMINAL device and
    crimps it in the first step, like the completed ``vessel_pipe`` decks
    (``run_v8``). The nitinol thus stores the elastic energy that re-opens it
    at release. At t=0 the expanded device penetrates the wall, but no contact
    pair sees it while it is in the sheath (stent<->aorta enters at release,
    catheter<->aorta never): hence ``allow_initial_overclosure``. The crimping
    radius is the one the entry was crimped to in stage A.

    ``"crimped"``: starts from ``device_crimped.inp`` and skips the Crimp. That
    file carries **only the deformed coordinates** (``extract_crimped_device.py``
    transfers neither stresses nor nitinol state variables): the wire is
    unloaded in the crimped configuration and at release has nothing that
    re-opens it. Stage B of 18-09 on patient case A died at increment 0 from excessive
    distortion of 6 wire elements. It stays selectable for when the prestress
    is transferred.
    """
    if mode not in DEVICE_MODES:
        raise ValueError(f"mode {mode!r}: expected {DEVICE_MODES}")
    if mode == "crimped":
        return entry.deployment_cfg()
    cfg = dict(device_inp=str(entry.expanded), device_prestate="expanded",
               allow_initial_overclosure=True)
    if entry.manifest.get("part_name"):
        cfg["stent_part_name"] = entry.manifest["part_name"]
    if entry.sutures:
        cfg["device_sutures_json"] = str(entry.sutures)
    r_t = (entry.manifest.get("provenance") or {}).get("r_target_mm") \
        or entry.manifest.get("crimped_radius_mm")
    if r_t:
        # delivery_profile_fr is in French: D[mm] = Fr / 3
        cfg["delivery_profile_fr"] = round(6.0 * float(r_t), 3)
    return cfg


def run_preprocess(geom: dict, out_dir, cfg: dict | None = None,
                   log: Callable[[str], None] = print,
                   pathology: str = "dissection") -> dict:
    """Vessel mesh from the files of ``geom_frontend.build_case_geometry``.

    Dissection, same sequence as the Preprocess tab: smooth -> aorta hex ->
    IDEAL flap sections (they need ``aorta_hex.inp``) -> keypoints -> flap
    hex -> merge -> TL/FL classification -> removal of degenerate hexes.
    Aneurysm: smooth -> aorta hex (Part AORTA-1), and that's all.

    Returns the produced paths; ``vessel_inp`` is the file to give the deploy.
    """
    from pipeline import user_flap_sections_ideal as ufsi
    from pipeline import (user_smooth_sections as uss, user_artery_mesh as uar,
                          user_flap_sections as ufs, user_flap_mesh as ufm,
                          user_merge_vessel as umv)
    from pipeline.classify_lumen import classify_and_inject

    c = dict(PREPROCESS_CFG, **(cfg or {}))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if pathology not in GEOM_REQUIRED:
        raise RuntimeError(f"unknown pathology: {pathology!r}")
    aneurysm = pathology == "aneurysm"
    for key in GEOM_REQUIRED[pathology]:
        if not geom.get(key):
            raise RuntimeError(f"{key} missing from the case geometry")
    p = {k: str(out / n) for k, n in dict(
        smooth="ALL_sections_smooth.vtp", aorta_inp="aorta_hex.inp",
        aorta_vtu="aorta_hex.vtu", flap_sections="flap_sections_ideal.vtp",
        keypoints="proposed_keypoints.txt", flap_inp="flap_hex.inp",
        flap_vtu="flap_hex.vtu", merged="dissected_aorta.inp",
        merged_vtu="dissected_aorta.vtu",
        vessel_inp="dissected_aorta_classified.inp").items()}

    n = 2 if aneurysm else 6
    log(f"[1/{n}] smoothing the aorta sections")
    uss.CFG.update(input_sections=geom["aorta_sections"],
                   output_sections=p["smooth"],
                   target_n_sections=c["smooth_target_n_sections"],
                   n_points_per_section=c["smooth_n_points_per_section"],
                   fourier_modes=c["smooth_fourier_modes"])
    uss.main()

    log(f"[2/{n}] hexahedral mesh of the aorta")
    uar.CFG.update(input_sections=p["smooth"], output_inp=p["aorta_inp"],
                   output_vtu=p["aorta_vtu"],
                   wall_thickness_mm=c["wall_thickness_mm"], n_wall=c["n_wall"],
                   n_circ=c["n_circ"], long_density=c["long_density"],
                   target_input_sec=c["smooth_target_n_sections"],
                   fourier_modes=c["aorta_fourier_modes"],
                   # in an aneurysm the wall IS the vessel of the deck
                   part_name="AORTA-1" if aneurysm else "ARTERY",
                   material_name="ARTERY_MAT" if aneurysm else "ARTERY")
    uar.main()
    if aneurysm:
        p["vessel_inp"] = p["aorta_inp"]
        return p

    log("[3/6] ideal flap sections")
    fcfg = dict(ufsi.CFG)
    fcfg.update(input_centerline=geom["flap_centerline"],
                input_aorta_inp=p["aorta_inp"],
                output_sections=p["flap_sections"],
                flap_thickness_mm=c["flap_thickness_mm"],
                n_sections=c["flap_n_sections"],
                n_points_section=c["flap_n_points_section"])
    secs, _ = ufsi.build_ideal_sections(fcfg)
    ufsi.write_vtp_ascii(p["flap_sections"], secs)

    log("[4/6] keypoints and hexahedral mesh of the flap")
    ufs.CFG.update(input_sections=p["flap_sections"],
                   input_centerline=geom["flap_centerline"],
                   input_aorta_inp=p["aorta_inp"], n_keypoints_target=13,
                   twist_threshold_rad=0.25, min_spacing_mm=25.0,
                   min_spacing_idx=18, use_tip_distance_filter=True,
                   max_tip_dist_mm=5.0,
                   output_proposed_indices=p["keypoints"])
    kp = [int(i) for i in ufs.main()]
    log(f"      keypoints: {kp}")
    mcfg = dict(ufm.CFG)
    mcfg.update(input_sections=p["flap_sections"],
                input_centerline=geom["flap_centerline"],
                input_aorta_inp=p["aorta_inp"], output_inp=p["flap_inp"],
                output_vtu=p["flap_vtu"], n_trans=c["flap_n_trans"],
                n_thick=c["flap_n_thick"], long_density=c["flap_long_density"],
                M_min=c["flap_M_min"], M_max=c["flap_M_max"],
                keypoint_indices=kp, material_name="FLAP_MAT")
    ufm.build_flap_hex(mcfg)

    log("[5/6] merge aorta + flap")
    gcfg = dict(umv.CFG)
    gcfg.update(input_aorta_inp=p["aorta_inp"], input_flap_inp=p["flap_inp"],
                output_merged_inp=p["merged"], output_merged_vtu=p["merged_vtu"],
                merge_tolerance_mm=c["merge_tolerance_mm"], safe_merge=True,
                part_name="AORTA-1", instance_name="AORTA-1-1",
                material_name_artery="ARTERY_MAT", material_name_flap="FLAP_MAT")
    umv.merge_aorta_flap(gcfg)

    log("[6/6] true / false lumen classification")
    classify_and_inject(dissected_inp=p["merged"],
                        centerline_tl=geom["true_lumen_centerline"],
                        output_inp=p["vessel_inp"])
    p["keypoint_indices"] = kp
    p["dropped_elements"] = _drop_flagged_flap_elements(p["vessel_inp"], log)
    return p


def _drop_flagged_flap_elements(vessel_inp, log) -> int:
    """Remove from the vessel the flap hexes the guard marked as unusable.

    ``flap_quality_guard`` works fail-soft: the hexahedra it cannot repair end
    up in ``ERR_FLAP_DEGENERATE`` and leave the contact surfaces, but stay in
    the mesh. The Abaqus vol-check rejects them anyway: on the full patient case A
    of 2026-09-18 **one** of them (``AORTA-1-1.156028``) was enough to fail the
    datacheck. They are elements without volume, hence without material:
    removing them is what ``tools/drop_degenerate_elements.py`` already did by
    hand.
    """
    import re
    from tools.drop_degenerate_elements import _parse_elset_ids, drop_elements

    path = Path(vessel_inp)
    text = path.read_text(encoding="utf-8", errors="replace")
    victims = set()
    for m in re.finditer(r"^\*Elset\s*,\s*elset\s*=\s*ERR_FLAP_DEGENERATE\b"
                         r"([^\n]*)\n((?:(?!\*)[^\n]*\n)*)",
                         text, re.IGNORECASE | re.MULTILINE):
        victims |= _parse_elset_ids(m.group(2), "generate" in m.group(1).lower())
    if not victims:
        return 0
    new_text, n_removed, _ = drop_elements(text, victims)
    path.write_text(new_text, encoding="utf-8")
    log(f"      removed {n_removed} degenerate flap hexes (ERR_FLAP_DEGENERATE)")
    return n_removed


def run_full_case(case_dir, roles: dict, device_entry, *,
                  device_mode: str = "expanded", seeds: dict | None = None,
                  geom_cfg: dict | None = None,
                  preprocess_cfg: dict | None = None,
                  deploy_cfg: dict | None = None,
                  pathology: str = "dissection",
                  log: Callable[[str], None] = print) -> dict:
    """Patient folder + library entry -> ``run/assembly_final.inp``.

    ``roles``        : roles as in ``case_inputs.scan_case_dir``.
    ``device_entry`` : ``device_library.DeviceEntry`` already checked.
    ``seeds``        : optional; without them ``geom_frontend`` proposes them.
    ``deploy_cfg``   : ``deployment_core`` overrides (landing zone, steps...)
                       applied ON TOP of the device ones.

    Raises ``RuntimeError`` at the first failing step, with that step's
    message: the GUI shows it in the log.
    """
    from pipeline import geom_frontend as gf

    if not device_entry.ok:
        raise RuntimeError("library entry not usable: "
                           + "; ".join(device_entry.problems))
    case = Path(case_dir)
    out, geom_dir = case / "output", case / "output" / "geom"
    t0 = time.time()

    wanted = ("aorta",) if pathology == "aneurysm" else ("aorta", "true_lumen",
                                                          "flap")
    log("=== GEOMETRY (VMTK centerlines + sections) ===")
    geom = gf.build_case_geometry(
        {k: v for k, v in roles.items() if k in wanted},
        seeds or {}, geom_dir, cfg=geom_cfg, log=log)

    log("=== PREPROCESS (vessel mesh) ===")
    pre = run_preprocess(geom, out, preprocess_cfg, log=log,
                         pathology=pathology)

    log("=== DEPLOY (catheter, crimping, assembly) ===")
    res = run_deploy(case, geom, pre["vessel_inp"], device_entry,
                     device_mode=device_mode, deploy_cfg=deploy_cfg,
                     pathology=pathology, log=log)
    log(f"Complete case in {time.time() - t0:.0f} s: "
        f"{res['outputs']['assembly_inp']}")
    return dict(geometry=geom, preprocess=pre, deploy=res)


def run_deploy(case_dir, geom: dict, vessel_inp, device_entry, *,
               device_mode: str = "expanded",
               deploy_cfg: dict | None = None,
               pathology: str = "dissection",
               log: Callable[[str], None] = print) -> dict:
    """Deploy with the case folder conventions (``<case>/run``).

    ``device_entry`` is a library entry; ``deploy_cfg`` is applied on top of
    what the entry sets (landing zone, steps, mass scaling...).
    Raises ``RuntimeError`` if ``build_deployment`` fails.
    """
    import deployment_core as dc

    case = Path(case_dir)
    run_dir = case / "run"
    cfg = dict(centerline_vtp=deploy_centerline(geom, pathology),
               vessel_inp=str(vessel_inp), pathology=pathology,
               run_dir=str(run_dir), cath_inp=str(run_dir / "catheter.inp"),
               output_inp_name="assembly_final.inp")
    cfg.update(device_cfg(device_entry, device_mode))
    cfg.update(deploy_cfg or {})
    res = dc.build_deployment(cfg, base_dir=str(case),
                              progress=lambda i, n, m: log(f"[{i}/{n}] {m}"))
    if res["status"] != "ok":
        raise RuntimeError(f"deploy: {res['error']}\n{res.get('traceback', '')}")
    return res
