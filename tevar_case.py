#!/usr/bin/env python3
"""
tevar_case.py
=============
The TEVAR pipeline from the command line, one phase at a time or all
together. It does exactly what the GUI does (same modules, same defaults), on
the **patient folder**:

    check       which case files have been recognised
    geometry    case STL/VTP -> VMTK centerline + sections      (output/geom/)
    preprocess  sections -> hexahedral mesh of the vessel       (output/)
    deploy      vessel + device -> Abaqus deck                  (run/)
    all         geometry + preprocess + deploy
    validate    completed .odb vs post-op CT (TEVAR_validation repo)

Examples::

    python tevar_case.py check      D:/cases/PZ01
    python tevar_case.py all        D:/cases/PZ01 --device-library <entry>
    python tevar_case.py preprocess D:/cases/PZ01
    python tevar_case.py deploy     D:/cases/PZ01 --device-library <entry> \\
                                    --landing-zone 120mm,230mm
    abaqus job=tevar_run input=assembly_final.inp cpus=8 double=both interactive
    python tevar_case.py validate   D:/cases/PZ01 --odb D:/cases/PZ01/run/tevar_run.odb

Each phase reads the files the previous one left in the case folder, so a
single phase can be redone (e.g. the deploy with another landing zone)
without redoing the others. ``geometry`` is the only one that needs VMTK
(``pip install vmtk``, Python >= 3.12); from ``preprocess`` on, the core
dependencies are enough.

``master_pipeline.py`` remains as the deploy-only CLI with explicit files
(centerline, vessel and device given one by one).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from pipeline import paths  # noqa: E402


def _load_dotenv() -> None:
    """Put the ``.env`` variables into the environment, unless already set.

    ``run_tevar.bat`` does it for the GUI; from the command line this
    function does it, so ``VMTK_PYTHON`` applies here too.
    """
    for k, v in paths.read_dotenv().items():
        os.environ.setdefault(k, v)


def _scan(case_dir, pathology):
    from pipeline import case_inputs as ci
    return ci.scan_case_dir(case_dir, pathology=pathology)


def _device_entry(path):
    from pipeline import device_library as dl
    entry = dl.load_entry(path)
    if not entry.ok:
        raise SystemExit("invalid library entry:\n  "
                         + "\n  ".join(entry.problems))
    return entry


def _deploy_overrides(a) -> dict:
    """``deployment_core`` overrides from the command line."""
    from master_pipeline import _parse_landing_zone
    cfg = {}
    lz = _parse_landing_zone(a.landing_zone)
    if lz is not None:
        cfg["landing_zone"] = lz
    if a.anchor_nsets:
        cfg["anchor_nsets"] = [n.strip() for n in a.anchor_nsets.split(",")
                               if n.strip()]
    if a.mass_scaling_dt:
        cfg["mass_scaling_dt"] = a.mass_scaling_dt
    for kv in a.set or []:
        k, _, v = kv.partition("=")
        try:
            cfg[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k.strip()] = v
    return cfg


# ── phases ───────────────────────────────────────────────────────────────────

def cmd_check(a) -> int:
    """Roles recognised in the case folder and missing files."""
    from pipeline import case_inputs as ci
    case = _scan(a.case_dir, a.pathology)
    print(ci.describe(case))
    ok, problems, warnings = ci.validate_case(case, device_inp="(library)")
    for w in warnings:
        print(f"  warning: {w}")
    for p in problems:
        if "device" not in p:     # the device comes from --device-library
            print(f"  PROBLEM: {p}")
    real = [p for p in problems if "device" not in p]
    print("OK" if not real else "INCOMPLETE")
    return 1 if real else 0


def cmd_geometry(a) -> dict:
    from pipeline import geom_frontend as gf
    case = _scan(a.case_dir, a.pathology)
    wanted = ("aorta",) if a.pathology == "aneurysm" else \
        ("aorta", "true_lumen", "flap")
    roles = {k: v for k, v in case["roles"].items() if k in wanted and v}
    missing = [r for r in wanted if r not in roles]
    if missing:
        raise SystemExit(f"roles missing in the case folder: {missing} "
                         f"(see 'tevar_case.py check')")
    geom = gf.build_case_geometry(roles, {}, Path(a.case_dir) / "output" / "geom",
                                  log=print)
    print("geometry:", json.dumps({k: v for k, v in geom.items()
                                     if k != "seeds"}, indent=2))
    return geom


def _geometry(a) -> dict:
    from pipeline import case_pipeline as cp
    geom = cp.geometry_from_dir(Path(a.case_dir) / "output" / "geom")
    missing = [k for k in cp.GEOM_REQUIRED[a.pathology] if k not in geom]
    if missing:
        raise SystemExit(f"output/geom incomplete ({missing}): run "
                         f"'tevar_case.py geometry' first")
    return geom


def cmd_preprocess(a, geom=None) -> dict:
    from pipeline import case_pipeline as cp
    geom = geom or _geometry(a)
    pre = cp.run_preprocess(geom, Path(a.case_dir) / "output", log=print,
                            pathology=a.pathology)
    print("vessel mesh:", pre["vessel_inp"])
    return pre


def _vessel_inp(a) -> str:
    from pipeline import case_pipeline as cp
    vessel = cp.vessel_inp_path(a.case_dir, a.pathology)
    if not vessel.is_file():
        raise SystemExit(f"output/{vessel.name} missing: run "
                         f"'tevar_case.py preprocess' first")
    return str(vessel)


def cmd_deploy(a, geom=None, vessel_inp=None) -> dict:
    from pipeline import case_pipeline as cp
    if not a.device_library:
        raise SystemExit("--device-library <entry folder> is required")
    res = cp.run_deploy(a.case_dir, geom or _geometry(a),
                        vessel_inp or _vessel_inp(a),
                        _device_entry(a.device_library),
                        device_mode=a.device_mode,
                        deploy_cfg=_deploy_overrides(a),
                        pathology=a.pathology, log=print)
    from master_pipeline import _print_summary
    _print_summary(res)
    return res


def cmd_all(a) -> int:
    geom = cmd_geometry(a)
    pre = cmd_preprocess(a, geom)
    cmd_deploy(a, geom, pre["vessel_inp"])
    return 0


def cmd_validate(a) -> int:
    import subprocess
    from pipeline import validation_runner as vr
    # The axis of the comparison is the TRUE-LUMEN centerline the deck was built on. Without it
    # run_case.py guessed from the file names and, before its own fix of 14 Nov 2026, picked
    # aorta_CL.vtp; the case's own true_lumen_CL.vtp is the default, --centerline overrides it.
    cl = a.centerline
    if not cl and (Path(a.case_dir) / "output" / "geom" / "true_lumen_CL.vtp").is_file():
        cl = Path(a.case_dir) / "output" / "geom" / "true_lumen_CL.vtp"
    cmd = vr.command(a.case_dir, odb=a.odb, centerline=cl, abaqus=a.abaqus,
                     skip_extract=a.skip_extract)
    if cmd is None:
        raise SystemExit("TEVAR_validation not found: set "
                         "TEVAR_VALIDATION in .env (see .env.example)")
    exe, args = cmd
    print("launching:", exe, " ".join(args))
    return subprocess.call([exe] + args)


# ── parser ───────────────────────────────────────────────────────────────────

HELP = dict(
    check="roles recognised in the case folder",
    geometry="STL -> VMTK centerline + sections (output/geom)",
    preprocess="sections -> hexahedral vessel mesh (output/)",
    deploy="vessel + device -> Abaqus deck (run/)",
    all="geometry + preprocess + deploy",
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tevar_case.py",
        description="TEVAR pipeline on the patient folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples::")[1].split("Each phase")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("case_dir", help="patient folder")
        p.add_argument("--pathology", choices=("dissection", "aneurysm"),
                       default="dissection")

    def deploy_opts(p):
        p.add_argument("--device-library", metavar="ENTRY",
                       help="library entry folder (device.json)")
        p.add_argument("--device-mode", choices=("expanded", "crimped"),
                       default="expanded",
                       help="expanded (default, like the GUI): the deck crimps "
                            "the nominal device; crimped: starts from the "
                            "crimped geometry of stage A")
        p.add_argument("--landing-zone", metavar="A,B",
                       help="centerline indices or abscissae in mm "
                            "(120mm,230mm); omitted = automatic")
        p.add_argument("--anchor-nsets", metavar="A,B",
                       help="wall nsets to fix (default ARTERYend)")
        p.add_argument("--mass-scaling-dt", help="mass scaling target DT")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="any deployment_core.DEFAULT_CFG key "
                            "(JSON or string value), repeatable")

    for name, fn, extra in (
            ("check", cmd_check, None),
            ("geometry", cmd_geometry, None),
            ("preprocess", cmd_preprocess, None),
            ("deploy", cmd_deploy, deploy_opts),
            ("all", cmd_all, deploy_opts)):
        p = sub.add_parser(name, help=HELP[name])
        common(p)
        if extra:
            extra(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("validate", help="run TEVAR_validation/run_case.py")
    common(p)
    p.add_argument("--odb", help=".odb to analyse (default: run_case.py "
                                 "looks for it in the case folder)")
    p.add_argument("--centerline", help="true-lumen centerline (.vtp) of the "
                                        "comparison (default: output/geom/"
                                        "true_lumen_CL.vtp of the case)")
    p.add_argument("--abaqus", help="abaqus command (default: the one of "
                                    "TEVAR_validation)")
    p.add_argument("--skip-extract", action="store_true",
                   help="reuse the extraction already done from the .odb")
    p.set_defaults(fn=cmd_validate)
    return ap


def main(argv=None) -> int:
    # Modules print "✔"/"×": a redirected Windows stdout (cp1252) would crash on them.
    for st in (sys.stdout, sys.stderr):
        st.reconfigure(errors="replace")
    _load_dotenv()
    a = build_parser().parse_args(argv)
    if not Path(a.case_dir).is_dir():
        raise SystemExit(f"case folder does not exist: {a.case_dir}")
    # build_deployment resolves relative inputs against the case folder, not
    # the cwd: `deploy examples/...` failed with "missing input" (2026-11-03)
    a.case_dir = str(Path(a.case_dir).resolve())
    if getattr(a, "device_library", None):
        a.device_library = str(Path(a.device_library).resolve())
    try:
        r = a.fn(a)
    except RuntimeError as exc:
        print(f"\n*** {a.cmd} FAILED ***\n{exc}", file=sys.stderr)
        return 1
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
