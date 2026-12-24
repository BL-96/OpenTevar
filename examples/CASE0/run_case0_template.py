#!/usr/bin/env python3
"""CASE0 tutorial: from the STL surfaces to a complete deck, ready for Abaqus.

    python examples/CASE0/run_case0_template.py <work_dir>                     # from the STLs
    python examples/CASE0/run_case0_template.py <work_dir> --shipped-geometry  # no VMTK

The whole chain of a real case, through the real CLI (``tevar_case.py``):
``geometry`` (VMTK centerlines with ``MaximumInscribedSphereRadius``, aortic
cross-sections, flap centerline) from ``case/*.stl`` -> ``preprocess``
(hexahedral wall and flap) -> ``deploy``. ``--shipped-geometry`` skips the
geometry phase and starts from ``geom/`` like ``run_case0.py``. The device is the generic
ring-stent endograft of ``examples/devices/endograft_template`` (nitinol
Z-rings + fabric membrane + sutures, sized with 20% oversizing on the
true-lumen diameter at the proximal landing point) instead of the
placeholder tube. Landing zone 60-120 mm along the true-lumen centerline:
from the distal arch into the dissected true lumen, which the device
re-expands.

The deck ``<work_dir>/run/assembly_final.inp`` is checked with
``tools/check_deck.py`` and is ready for Abaqus/Explicit (no user
subroutine). Exit 0 if the deck was written and ``check_deck`` found no
problem. The deck has not been run to completion in Abaqus yet: see
``examples/devices/endograft_template/README.md``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[1]
sys.path.insert(0, str(CODE_DIR))

import tevar_case  # noqa: E402
from pipeline.case_pipeline import GEOM_FILES  # noqa: E402
from tools.check_deck import check_deck  # noqa: E402
from tools.deck_stats import parse_deck  # noqa: E402

DEVICES = CODE_DIR / "examples" / "devices"
DEVICE = DEVICES / "endograft_template"


def landing_zone(device: Path) -> str:
    """The CASE0 landing zone the example device was sized on (``device.json``)."""
    return json.loads((device / "device.json").read_text(encoding="utf-8"))["sizing"]["landing_zone"]


def run(work: Path, from_stl: bool = True, device: Path = DEVICE) -> dict:
    """Copy CASE0 into ``work``, run it to the deck with an example device, report."""
    work.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "case").glob("*.stl"):
        shutil.copy2(f, work)
    if not from_stl:
        geom = work / "output" / "geom"
        geom.mkdir(parents=True, exist_ok=True)
        for name in GEOM_FILES.values():
            shutil.copy2(HERE / "geom" / name, geom)
    if not (device / "device_expanded.inp").is_file():
        raise SystemExit(f"missing {device / 'device_expanded.inp'}")
    case = str(work)
    phases = ([["geometry", case]] if from_stl else []) + [
        ["preprocess", case],
        ["deploy", case, "--device-library", str(device),
         "--landing-zone", landing_zone(device)]]
    for argv in phases:
        if tevar_case.main(argv):
            raise SystemExit(f"tevar_case.py {argv[0]} failed")
    deck = work / "run" / "assembly_final.inp"
    nodes, elems, steps = parse_deck(deck.read_text(encoding="utf-8").splitlines())
    return dict(deck=str(deck), nodes=nodes, elements=dict(sorted(elems.items())),
                steps=[s["name"] for s in steps], check_deck=check_deck(deck))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir")
    ap.add_argument("--shipped-geometry", action="store_true",
                    help="start from examples/CASE0/geom instead of running the "
                         "geometry phase (no VMTK needed)")
    ap.add_argument("--device", default=DEVICE.name,
                    choices=sorted(p.name for p in DEVICES.iterdir() if (p / "device.json").is_file()),
                    help="example device in examples/devices (default: %(default)s)")
    a = ap.parse_args(argv)
    rep = run(Path(a.work_dir).resolve(), from_stl=not a.shipped_geometry,
              device=DEVICES / a.device)
    print(f"\nCASE0 + {a.device}: {rep['deck']}")
    print(f"  nodes {rep['nodes']:,}, elements {rep['elements']}, steps {rep['steps']}")
    if rep["check_deck"]:
        print("  check_deck: PROBLEMS")
        for p in rep["check_deck"]:
            print("   -", p)
        return 1
    print("  check_deck: OK")
    print("  run it:  cd", str(Path(rep["deck"]).parent))
    print(f"           abaqus job=case0_{a.device.lower()} input=assembly_final.inp "
          "double=both cpus=4 interactive")
    return 0


if __name__ == "__main__":
    sys.exit(main())
