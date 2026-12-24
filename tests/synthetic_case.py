"""
tests/synthetic_case.py
=======================
A **synthetic** dissection case that runs through the whole in-repo chain,
from preprocess to the Abaqus deck, without VMTK and
without the device library.

**Why it exists.** The repo is opening up to other developers: there must be
a way to check that geometry -> mesh -> ``.inp`` works on any machine, in a
minute, without patient data. The case has no anatomical ambitions: it is a
curved tube (arch + descending) of constant radius, with a centred flap and a
true lumen on one side. What matters is that it carries the same files, with
the same arrays, that ``geom_frontend.build_case_geometry`` produces on a
real case:

===============================  ==========================================
file                             role (as in ``geom_frontend``)
===============================  ==========================================
``output/geom/ALL_section_raw``  wall sections (closed polylines)
``output/geom/aorta_CL``         vessel axis with
                                 ``MaximumInscribedSphereRadius`` (aneurysm)
``output/geom/true_lumen_CL``    centerline of the TRUE LUMEN, with radii
``output/geom/flap_CL``          flap centerline with
                                 ``ParallelTransportNormals`` (direction of
                                 the membrane, for ``user_flap_sections_ideal``)
``device_library/``              library entry: tubular C3D8R stent
===============================  ==========================================

Usage::

    python tests/synthetic_case.py <folder>          # input files only
    python tests/synthetic_case.py <folder> --run    # + preprocess + deploy

    # or, on the files just written, the real CLI:
    python tevar_case.py preprocess <folder>
    python tevar_case.py deploy <folder> --device-library <folder>/device_library \
                         --landing-zone 60mm,130mm

The deck ends up in ``<folder>/run/assembly_final.inp``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

#: Tube geometry (mm). The lumen radius is that of an adult thoracic aorta;
#: the flap splits the lumen into a true lumen ~13 mm wide, above the
#: reduced-case threshold (10 mm): the synthetic case is STANDARD.
LUMEN_RADIUS = 14.0
ARC_RADIUS = 60.0
ARC_DEG = 120.0
STRAIGHT_LEN = 120.0
N_CL = 400
N_CIRC = 96

#: The flap is shifted by FLAP_OFFSET from the axis towards the false lumen;
#: the true lumen is the circular segment on the other side.
FLAP_OFFSET = 3.0

#: Device: tube of hexahedra, like a 26 mm nominal endograft.
DEVICE_RADIUS = 13.0
DEVICE_LENGTH = 60.0
DEVICE_THICK = 0.3
#: Crimping radius declared in the library entry: 21 Fr profile.
CRIMPED_RADIUS = 3.5


def vessel_axis(n: int = N_CL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vessel axis: arc in the xz plane, then a straight segment.

    Returns ``(points, tangents, binormal)``. The binormal is constant (the
    tube is planar): it is the direction along which the flap is shifted, so
    its parallel-transport normal is trivial and known.
    """
    s_arc = np.radians(ARC_DEG) * ARC_RADIUS
    s = np.linspace(0.0, s_arc + STRAIGHT_LEN, n)
    pts = np.zeros((n, 3))
    tan = np.zeros((n, 3))
    for i, si in enumerate(s):
        if si <= s_arc:
            a = si / ARC_RADIUS
            pts[i] = [ARC_RADIUS * (1 - np.cos(a)), 0.0, ARC_RADIUS * np.sin(a)]
            tan[i] = [np.sin(a), 0.0, np.cos(a)]
        else:
            a = np.radians(ARC_DEG)
            p0 = np.array([ARC_RADIUS * (1 - np.cos(a)), 0.0,
                           ARC_RADIUS * np.sin(a)])
            t0 = np.array([np.sin(a), 0.0, np.cos(a)])
            pts[i] = p0 + (si - s_arc) * t0
            tan[i] = t0
    return pts, tan, np.array([0.0, 1.0, 0.0])


def _write_polydata(path: Path, points, lines, point_data=None) -> None:
    import pyvista as pv
    poly = pv.PolyData()
    poly.points = np.asarray(points, float)
    cells = []
    for ln in lines:
        cells += [len(ln), *ln]
    poly.lines = np.asarray(cells, dtype=np.int64)
    for k, v in (point_data or {}).items():
        poly.point_data[k] = np.asarray(v)
    poly.save(str(path))


def write_sections(path: Path, pts, tan, binorm) -> None:
    """Circular sections of the inner wall, one closed polyline each."""
    th = np.linspace(0.0, 2 * np.pi, N_CIRC, endpoint=False)
    allp, lines = [], []
    for p, t in zip(pts, tan):
        n1 = np.cross(binorm, t)
        n1 /= np.linalg.norm(n1)
        ring = p + LUMEN_RADIUS * (np.outer(np.cos(th), n1)
                                   + np.outer(np.sin(th), binorm))
        base = sum(len(x) for x in allp)
        allp.append(ring)
        lines.append(list(range(base, base + N_CIRC)) + [base])
    _write_polydata(path, np.vstack(allp), lines)


def write_centerline(path: Path, pts, extra=None) -> None:
    _write_polydata(path, pts, [list(range(len(pts)))], extra)


def write_device(path: Path, radius: float = DEVICE_RADIUS) -> None:
    """Tubular C3D8R stent along +Z, one element through the thickness.

    ``device_inp`` measures axis and radius with a cylinder fit and then
    brings the Part onto the landing zone: a tube centred at the origin is
    enough here.
    """
    nc, nl = 48, 40
    th = np.linspace(0.0, 2 * np.pi, nc, endpoint=False)
    z = np.linspace(-0.5 * DEVICE_LENGTH, 0.5 * DEVICE_LENGTH, nl + 1)
    radii = (radius - 0.5 * DEVICE_THICK, radius + 0.5 * DEVICE_THICK)

    def nid(k, j, i):
        return 1 + i + nc * (j + (nl + 1) * k)

    lines = ["*Part, name=STENT", "*Node"]
    for k, r in enumerate(radii):
        for j, zj in enumerate(z):
            for i, t in enumerate(th):
                lines.append(f"{nid(k, j, i)}, {r * np.cos(t):.6f}, "
                             f"{r * np.sin(t):.6f}, {zj:.6f}")
    lines.append("*Element, type=C3D8R")
    e = 0
    for j in range(nl):
        for i in range(nc):
            i2 = (i + 1) % nc
            e += 1
            lines.append(", ".join(str(x) for x in (
                e, nid(0, j, i), nid(0, j, i2), nid(0, j + 1, i2), nid(0, j + 1, i),
                nid(1, j, i), nid(1, j, i2), nid(1, j + 1, i2), nid(1, j + 1, i))))
    lines += ["*Elset, elset=ELSET_STRUTS, generate", f"1, {e}, 1",
              "*End Part", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_library_entry(folder: Path) -> Path:
    """Minimal library entry (``device.json`` + the two ``.inp``).

    Same format that ``OTS_devices_Library/Endograft_Precrimp`` publishes and
    ``pipeline/device_library.py`` reads. The "crimped" one is the same tube
    at reduced radius: enough for the deploy in ``expanded`` mode (the
    default), which only uses the crimping radius declared in the manifest.
    """
    import json
    folder.mkdir(parents=True, exist_ok=True)
    write_device(folder / "device_expanded.inp")
    write_device(folder / "device_crimped.inp", radius=CRIMPED_RADIUS)
    (folder / "device.json").write_text(json.dumps(dict(
        schema=1, manufacturer="SYNTHETIC", model="tube", catalog_code="T26",
        part_name="STENT", nominal_radius_mm=DEVICE_RADIUS,
        crimped_radius_mm=CRIMPED_RADIUS,
        files=dict(expanded="device_expanded.inp",
                   crimped="device_crimped.inp")), indent=2),
        encoding="utf-8")
    return folder


def make_case(case_dir) -> dict:
    """Write the synthetic case files as ``geometry`` would leave them.

    The names in ``output/geom`` are those of ``geom_frontend`` (see
    ``case_pipeline.GEOM_FILES``), so from here on the case is handled like a
    real one: ``python tevar_case.py preprocess <folder>`` and so on.
    """
    from pipeline.case_pipeline import GEOM_FILES

    d = Path(case_dir)
    geom = d / "output" / "geom"
    geom.mkdir(parents=True, exist_ok=True)
    pts, tan, b = vessel_axis()
    files = {k: geom / n for k, n in GEOM_FILES.items()}
    write_sections(files["aorta_sections"], pts, tan, b)

    # Aorta (in the aneurysm it is the lumen): tube axis, full radius.
    write_centerline(files["aorta_centerline"], pts,
                     {"MaximumInscribedSphereRadius":
                      np.full(len(pts), LUMEN_RADIUS)})

    # True lumen: circular segment beyond the flap, on the -b side. The
    # centre of the inscribed sphere lies halfway between flap and wall, and
    # its radius is half the sagitta of the segment.
    r_tl = 0.5 * (LUMEN_RADIUS - FLAP_OFFSET)
    tl = pts - (FLAP_OFFSET + r_tl) * b
    write_centerline(files["true_lumen_centerline"], tl,
                     {"MaximumInscribedSphereRadius": np.full(len(tl), r_tl)})

    # Flap: plane containing the tangent and n1 = b x t, at +FLAP_OFFSET.
    # ParallelTransportNormals = direction of the membrane in the section.
    flap = pts + FLAP_OFFSET * b
    ptn = np.cross(b, tan)
    ptn /= np.linalg.norm(ptn, axis=1)[:, None]
    write_centerline(files["flap_centerline"], flap,
                     {"ParallelTransportNormals": ptn,
                      "MaximumInscribedSphereRadius": np.full(len(flap), 1.0)})

    out = {k: str(v) for k, v in files.items()}
    out["device_library"] = str(write_library_entry(d / "device_library"))
    return out


#: Landing zone of the synthetic case: halfway along the curved segment, to
#: get a truly bent catheter.
DEPLOY_CFG = dict(landing_zone={"mm": (60.0, 130.0)})


def run_case(case_dir, pathology: str = "dissection",
             deploy_cfg: dict | None = None, log=print) -> dict:
    """Preprocess + deploy on the synthetic case (same modules as the GUI)."""
    from pipeline import case_pipeline as cp
    from pipeline import device_library as dl

    files = make_case(case_dir)
    case = Path(case_dir)
    pre = cp.run_preprocess(files, case / "output", log=log,
                            pathology=pathology)
    res = cp.run_deploy(case, files, pre["vessel_inp"],
                        dl.load_entry(files["device_library"]),
                        deploy_cfg=dict(DEPLOY_CFG, **(deploy_cfg or {})),
                        pathology=pathology, log=log)
    return dict(files=files, preprocess=pre, deploy=res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case_dir")
    ap.add_argument("--run", action="store_true",
                    help="also run preprocess and deploy")
    ap.add_argument("--pathology", choices=("dissection", "aneurysm"),
                    default="dissection")
    a = ap.parse_args(argv)
    if not a.run:
        for k, v in make_case(a.case_dir).items():
            print(f"{k:24s} {v}")
        return 0
    out = run_case(a.case_dir, pathology=a.pathology)
    print("DECK:", out["deploy"]["outputs"]["assembly_inp"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
