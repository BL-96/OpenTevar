#!/usr/bin/env python3
"""Run CASE0 to the Abaqus deck and compare it with the expected outputs.

    python examples/CASE0/run_case0.py <work_dir>               # from the shipped geometry
    python examples/CASE0/run_case0.py <work_dir> --from-stl    # also the geometry phase
    python examples/CASE0/run_case0.py <work_dir> --update-expected

The case is copied into ``<work_dir>`` (outputs never go into the repo), then
the same phases as by hand are run through the real CLI, ``tevar_case.py``:

    geometry    only with --from-stl: needs VMTK (``pip install vmtk``)
    preprocess  shipped geometry -> hexahedral vessel mesh
    deploy      synthetic 26 mm tube (``tests/synthetic_case.py``), landing
                zone LANDING_ZONE along the true-lumen centerline

and the deck is checked with ``tools/check_deck.py``. The report (mesh
statistics, structural fingerprint of the deck, check_deck problems) is
compared with ``expected.json``: exit 0 if everything matches.

The fingerprint (``tools/deck_fingerprint.py``) compares keywords, names,
ids and connectivity exactly and the reals within 1e-4: it is what passes on
any platform with any numpy/scipy/vtk, as long as the deck is the same. The
SHA-256 of the deck is printed too, as information: it is identical only on
the reference platform (``REFERENCE_PLATFORM``), because the last printed
digit of a coordinate depends on the floating-point path, and the device of
CASE0 can come out end-to-end reversed on another machine (same shape, other
node numbering; see ``tools/deck_fingerprint.py``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "tests"))

import synthetic_case as sc  # noqa: E402
import tevar_case  # noqa: E402
from pipeline.case_pipeline import GEOM_FILES  # noqa: E402
from tools.check_deck import check_deck  # noqa: E402
from tools.deck_fingerprint import compare as compare_fingerprint  # noqa: E402
from tools.deck_fingerprint import fingerprint  # noqa: E402
from tools.deck_stats import parse_deck  # noqa: E402

EXPECTED = HERE / "expected.json"
#: Proximal landing in the distal arch (true-lumen radius ~13 mm), distal end
#: in the dissected true lumen (~6 mm): it covers the entry tear.
LANDING_ZONE = "60mm,120mm"
#: Where the reference ``deck_sha256`` of expected.json was made (the pinned
#: versions are in .github/constraints.txt).
REFERENCE_PLATFORM = "Windows, Python 3.10"
#: Keys of the report that are printed but never fail the comparison.
INFORMATIVE = ("deck_sha256",)


def mesh_stats(inp: Path) -> dict:
    nodes, elems, steps = parse_deck(inp.read_text(encoding="utf-8").splitlines())
    out = dict(nodes=nodes, elements=dict(sorted(elems.items())))
    if steps:
        out["steps"] = [s["name"] for s in steps]
    return out


def run(work: Path, from_stl: bool = False) -> dict:
    """Copy the case into ``work``, run it to the deck, return the report."""
    work.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "case").glob("*.stl"):
        shutil.copy2(f, work)
    geom = work / "output" / "geom"
    geom.mkdir(parents=True, exist_ok=True)
    if not from_stl:
        for name in GEOM_FILES.values():
            shutil.copy2(HERE / "geom" / name, geom)
    device = sc.write_library_entry(work / "device_library")

    case = str(work)
    phases = ([["geometry", case]] if from_stl else []) + [
        ["preprocess", case],
        ["deploy", case, "--device-library", str(device),
         "--landing-zone", LANDING_ZONE]]
    for argv in phases:
        if tevar_case.main(argv):
            raise SystemExit(f"tevar_case.py {argv[0]} failed")

    deck = work / "run" / "assembly_final.inp"
    return dict(
        vessel=mesh_stats(work / "output" / "dissected_aorta_classified.inp"),
        deck=mesh_stats(deck),
        deck_fingerprint=fingerprint(deck),
        deck_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),
        check_deck=check_deck(deck),
    )


def compare(report: dict, expected: dict) -> list[str]:
    """Differences that fail the check: everything but ``INFORMATIVE``.

    The fingerprint is compared with its tolerance, the rest exactly.
    """
    diffs = []
    for k, v in report.items():
        if k in INFORMATIVE:
            continue
        if k == "deck_fingerprint":
            if "deck_fingerprint" not in expected:
                diffs.append("deck_fingerprint: missing from expected.json")
            else:
                diffs.extend(compare_fingerprint(v, expected[k])[:20])
        elif expected.get(k) != v:
            diffs.append(f"{k}: expected {expected.get(k)!r}, got {v!r}")
    return diffs


def sha_line(report: dict, expected: dict) -> str:
    """The informative line on the byte-for-byte checksum."""
    if report.get("deck_sha256") == expected.get("deck_sha256"):
        return "deck SHA-256: identical to the reference, byte for byte"
    return (f"deck SHA-256: {report.get('deck_sha256', '')[:12]}..., reference "
            f"{expected.get('deck_sha256', '')[:12]}... ({REFERENCE_PLATFORM}): "
            "a different checksum is expected on another platform or with other "
            "library versions; the structural comparison above is the check")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir")
    ap.add_argument("--from-stl", action="store_true",
                    help="also run the geometry phase (VMTK, pipeline/sections)")
    ap.add_argument("--update-expected", action="store_true",
                    help=f"write the report to {EXPECTED.name}")
    a = ap.parse_args(argv)
    report = run(Path(a.work_dir).resolve(), from_stl=a.from_stl)
    if a.update_expected:
        EXPECTED.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"written {EXPECTED}")
        return 0
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    diffs = compare(report, expected)
    print("\nCASE0:", "matches expected.json" if not diffs else "DIFFERS")
    for d in diffs:
        print("  -", d)
    print("  " + sha_line(report, expected))
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
