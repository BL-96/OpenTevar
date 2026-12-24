#!/usr/bin/env python3
"""
master_pipeline.py
==================
LEVEL 2 of the TEVAR pipeline - command-line interface.

A thin shell around ``deployment_core.build_deployment``, the single source
of truth shared with the GUI: this way CLI and GUI cannot diverge.

VERSION 2026-09 - FORTRAN SUBROUTINE REMOVED
--------------------------------------------
The previous version generated ``vdisp_stent_deploy.f`` from the centerline
and launched Abaqus with ``user=...``. Now the catheter motion (crimping,
optional pre-expansion, progressive release) is written as explicit nodal
``*Boundary`` inside the deck: neither the subroutine nor a Fortran compiler
is needed any more.

Required inputs
    <centerline_vtp>            centerline of the TRUE LUMEN, with the radii
                                of the inscribed sphere
                                (MaximumInscribedSphereRadius)
    output/dissected_aorta.inp  Part AORTA-1 (artery + flap merged)
    <device_inp>                device .inp (left unmodified), or a library
                                entry (--device-library)

Materials, section controls and contact properties do not come from any
file: they live in ``pipeline/deck_physics.py``.

Output
    run/
        assembly_final.inp      deck ready for Abaqus
        catheter.inp            Part CATH generated on the landing zone
        README.md               case parameters and launch command
        restart_from_stepN.*    per-step restart decks

Usage (relative paths are resolved against --base-dir)
    python master_pipeline.py --base-dir <case> \\
        --centerline output/geom/true_lumen_CL.vtp \\
        --vessel output/dissected_aorta_classified.inp \\
        --device-library <entry> --device-mode expanded \\
        --landing-zone 120mm,230mm --run-dir run

To work on the case folder with the GUI conventions, without naming every
file, use ``tevar_case.py``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from deployment_core import DEFAULT_CFG, build_deployment


def _parse_landing_zone(text):
    """``"847,1387"`` -> (847, 1387); ``"120mm,230mm"`` -> {"mm": (120., 230.)}."""
    if not text:
        return None
    a, b = [t.strip() for t in text.split(",")]
    if a.lower().endswith("mm") or b.lower().endswith("mm"):
        return {"mm": (float(a.rstrip("mM ").rstrip("mM")),
                       float(b.rstrip("mM ").rstrip("mM")))}
    return (int(a), int(b))


def build_parser():
    p = argparse.ArgumentParser(
        description="Generate the TEVAR deployment deck (no subroutine).")
    p.add_argument("--base-dir", default=".",
                   help="working folder (default: current)")
    p.add_argument("--centerline", help="true-lumen centerline .vtp")
    p.add_argument("--vessel", help="Part AORTA-1 (.inp) from preprocess/merge")
    p.add_argument("--device", help="device .inp to implant")
    p.add_argument("--anchor-nsets", metavar="A,B",
                   help="nsets of the vessel Part fixed in every step "
                        "(default: ARTERYend = inlet + outlet)")
    p.add_argument("--anchor-dofs", metavar="1,2,3",
                   help="DOFs fixed on the anchoring nsets (default 1,2,3)")
    p.add_argument("--landing-zone", metavar="A,B",
                   help="two centerline indices, or two abscissae in mm "
                        "(e.g. 120mm,230mm). Omitted = automatic.")
    p.add_argument("--crimp-pct", type=float,
                   help=f"fraction of the minimum true-lumen diameter "
                        f"(default {DEFAULT_CFG['crimp_pct']})")
    p.add_argument("--reduced-threshold", type=float,
                   help=f"reduced-case threshold in mm "
                        f"(default {DEFAULT_CFG['reduced_threshold_mm']})")
    p.add_argument("--release-phases", type=int,
                   help=f"progressive release phases "
                        f"(default {DEFAULT_CFG['release_phases']})")
    p.add_argument("--run-dir", help="output folder (default: run)")
    # Stage B downstream of pre-crimping (done in Endograft_Precrimp): without
    # these options a launch .bat had no way to say that the device is
    # already crimped. With --device-library the entry folder is enough.
    p.add_argument("--device-library", metavar="FOLDER",
                   help="entry of the pre-crimped library (device.json + .inp): "
                        "replaces --device, --device-prestate, "
                        "--device-expanded and --device-sutures")
    p.add_argument("--device-mode", choices=("crimped", "expanded"),
                   default="crimped",
                   help="with --device-library: 'crimped' (historical default of "
                        "this CLI) starts from the crimped geometry of "
                        "stage A; 'expanded' crimps the nominal device in "
                        "the deck, like the GUI and tevar_case.py")
    p.add_argument("--device-prestate", choices=("expanded", "crimped"),
                   help="state of the device in --device (default: expanded)")
    p.add_argument("--device-expanded",
                   help="with --device-prestate crimped: .inp of the EXPANDED "
                        "device, for the nominal radius")
    p.add_argument("--device-sutures",
                   help="stage A sutures.json sidecar (only devices with "
                        "*Equation; the shared-node GORE has none)")
    p.add_argument("--mass-scaling-dt",
                   help=f"mass scaling target DT "
                        f"(default {DEFAULT_CFG['mass_scaling_dt']})")
    return p


def cfg_from_args(args):
    """Map the CLI arguments onto the ``DEFAULT_CFG`` keys (data only)."""
    mapping = {
        "centerline": "centerline_vtp",
        "vessel": "vessel_inp",
        "device": "device_inp",
        "crimp_pct": "crimp_pct",
        "reduced_threshold": "reduced_threshold_mm",
        "release_phases": "release_phases",
        "run_dir": "run_dir",
        "device_prestate": "device_prestate",
        "device_expanded": "device_expanded_inp",
        "device_sutures": "device_sutures_json",
        "mass_scaling_dt": "mass_scaling_dt",
    }
    cfg = {key: getattr(args, attr) for attr, key in mapping.items()
           if getattr(args, attr, None) is not None}
    if getattr(args, "device_library", None):
        from pipeline import device_library
        from pipeline.case_pipeline import device_cfg
        entry = device_library.load_entry(args.device_library)
        if not entry.ok:
            raise SystemExit("invalid library entry:\n  "
                             + "\n  ".join(entry.problems))
        cfg.update(device_cfg(entry, getattr(args, "device_mode", "crimped")))
    if getattr(args, "anchor_nsets", None):
        cfg["anchor_nsets"] = [n.strip() for n in args.anchor_nsets.split(",")
                               if n.strip()]
    if getattr(args, "anchor_dofs", None):
        cfg["anchor_dofs"] = tuple(int(d) for d in args.anchor_dofs.split(",")
                                   if d.strip())
    lz = _parse_landing_zone(getattr(args, "landing_zone", None))
    if lz is not None:
        cfg["landing_zone"] = lz
    return cfg


def main(cfg=None, base_dir="."):
    """
    Generate the deck. ``cfg`` (dict) overrides ``deployment_core.DEFAULT_CFG``;
    unknown keys are ignored, so an old CFG with the VDISP fields does not
    blow up the call.
    """
    C = {k: v for k, v in (cfg or {}).items() if k in DEFAULT_CFG}

    print("\n" + "=" * 70)
    print("  TEVAR MASTER PIPELINE -> deployment_core.build_deployment")
    print("=" * 70)
    res = build_deployment(cfg=C, base_dir=base_dir,
                           progress=lambda i, n, m: print(f"  [{i}/{n}] {m}"))
    if res["status"] != "ok":
        print("\n*** DEPLOYMENT FAILED ***\n  " + str(res["error"]))
        return res

    _print_summary(res)
    return res


def _print_summary(res):
    lz, cr, dv, ct = (res["landing_zone"], res["crimp"],
                      res["device"], res["catheter"])
    print(f"\n  Deck      : {res['outputs']['assembly_inp']}")
    print(f"  Catheter  : {res['outputs']['catheter_inp']}")
    print(f"\n  Device      : {Path(dv['path']).name}  "
          f"D={dv['diameter']:.2f} mm  L={dv['length']:.2f} mm")
    print(f"  Landing zone: indices {lz['id_start']}->{lz['id_end']}, "
          f"segment {lz['seg_length']:.1f} mm, "
          f"minimum diameter {lz['min_diameter']:.2f} mm")
    sheaths = "inner + outer" if ct["dual"] else "single"
    print(f"  Catheter    : case {cr['case'].upper()}, sheaths {sheaths}, "
          f"R_int={ct['r_inner']:.2f} mm, L={ct['length']:.1f} mm")
    clamp = ("  (limited by the minimum device profile)"
             if cr.get("r_crimp_clamped") else "")
    print(f"  Crimping    : r={cr['r_crimp']:.2f} mm{clamp}")
    if cr.get("r_pre"):
        print(f"  Pre-expand. : r={cr['r_pre']:.2f} mm")
    print(f"  Release     : {cr['release_phases']} phases "
          f"({cr['release_direction']}-first)")
    print("\n  STEP:")
    for m in res["steps"]:
        print(f"    {m['index']}. {m['name']:<12s} {m['kind']:<10s} "
              f"target {m['target_mm']:6.2f} mm   t={m['time_s']:g} s")
    print("\n  Abaqus launch (no user=):")
    print(f"    abaqus job=tevar_run "
          f"input={Path(res['outputs']['assembly_inp']).name} "
          f"cpus=8 double=both interactive\n")


if __name__ == "__main__":
    args = build_parser().parse_args()
    result = main(cfg=cfg_from_args(args), base_dir=args.base_dir)
    sys.exit(0 if result["status"] == "ok" else 1)
