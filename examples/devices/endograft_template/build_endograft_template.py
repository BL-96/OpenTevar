#!/usr/bin/env python3
"""
build_endograft_template.py
===========================
Generic ring-stent endograft for the public example: nitinol Z-rings swept
as hexahedra (C3D8R), a fabric tube as a membrane (M3D4R) around them, and
node-to-node sutures between the two. It writes a complete device library
entry (``device.json``, ``device_expanded.inp``, ``sutures.json``) that
``pipeline/device_library.py`` reads like the ones of Endograft_Precrimp.

    python examples/devices/endograft_template/build_endograft_template.py            # rewrites this folder
    python examples/devices/endograft_template/build_endograft_template.py --out <dir>

Why it exists. The commercial devices of the library come from a companion
repository that is not public, and the only device of the quick start was a
plain tube. This template is a *generic* device of the family of the
ring-stent grafts (sinusoidal rings sewn to a fabric tube, the design of
e.g. the Relay family), with no manufacturer geometry: with CASE0 it gives a
first complete placement-and-release deck that a stranger can open, check
and run.

Sizing (CASE0, see ``examples/CASE0/run_case0_template.py``): the landing
zone is 60-120 mm along the true-lumen centerline; the true-lumen diameter at
the proximal landing point (60 mm) is 26.1 mm, and the device is sized with
the usual clinical **20% oversizing** on it: nominal (fabric) diameter
1.20 x 26.1 = 31.3 mm. Distally the dissected true lumen is ~12 mm wide: the
device is meant to re-expand it, as in a clinical TEVAR for dissection.
Length 60 mm = the landing zone.

Conventions of the library (``pipeline/device_inp.orient_device_axis``):
axis along local Z, **proximal end at max Z**; Part ``STENT``; wire elset
``ELSET_STRUTS`` with surface ``SURF-STENT``; fabric elset ``ELSET_GRAFT``
with surface ``SURF-GRAFT`` (SPOS = outward, towards the wall). Because the
rings are separate closed wires, each one is also declared as a surface
``SURF-STENT-CPn``: a ``*Contact Pair`` rejects a surface made of several
disconnected tori ("not simply connected", patient case A v_easy6, 2026-10-16), and
``module_04`` pairs the vessel with each piece.

Materials: the wire references ``MAT_GORE`` and the fabric ``EPFTE``, the
superelastic nitinol and the graft fabric defined in
``pipeline/deck_physics.py`` (the names are the deck's, not a statement on
the manufacturer). The fabric hangs ``STANDOFF`` outside the outer envelope
of the wire, like the graft that ``pipeline/user_stent_graft.py`` generates.

Sutures (``sutures.json``, written as ``*Equation`` by the deploy): at every
crown the ``SUTURES_PER_CROWN`` fabric nodes closest to the outermost wire
node, plus one every ``WIRE_SUTURE_STRIDE`` wire stations along the struts.
Crowns alone constrained ~3% of the fabric on patient case A and the free fabric
flapped and hourglassed during crimping (see ``user_stent_graft.CFG``).

Everything is deterministic: the same parameters give the same bytes on one
machine (the regression test compares it structurally, as for CASE0).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ── sizing on CASE0 (see the module docstring) ──────────────────────────────
LZ_DIAMETER_MM = 26.1        # true lumen at the proximal landing point (60 mm)
OVERSIZING = 0.20
GRAFT_DIAMETER_MM = round((1.0 + OVERSIZING) * LZ_DIAMETER_MM, 2)   # 31.32
LENGTH_MM = 60.0
#: delivery radius of the Crimp step: the value the library entries use
#: (5 mm has completed on the GORE decks; a catalogue ~3.3 mm has not run)
CRIMPED_RADIUS_MM = 5.0

# ── wire ────────────────────────────────────────────────────────────────────
WIRE_DIAMETER_MM = 0.5
N_RINGS = 4
N_PEAKS = 6                  # peaks per ring (sinusoidal Z-ring)
RING_HEIGHT_MM = 11.0        # peak-to-valley
END_MARGIN_MM = 2.0          # fabric beyond the first/last crown
WIRE_STATION_MM = 0.5        # target spacing of the cross-sections of the wire
SECTION_GRID = 4             # nodes per side of the cross-section (3x3 hexes)

# ── fabric ──────────────────────────────────────────────────────────────────
STANDOFF_MM = 0.10
GRAFT_THICKNESS_MM = 0.10
GRAFT_N_CIRC = 96            # ~1.0 mm around the circumference
GRAFT_AXIAL_MM = 1.0

# ── sutures ─────────────────────────────────────────────────────────────────
SUTURES_PER_CROWN = 3
SUTURE_RADIUS_MM = 1.5
WIRE_SUTURE_STRIDE = 4       # one suture every 4 stations (~2 mm) along a strut


def _ring_centerline(z0: float, r: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and unit tangents of one sinusoidal ring, uniform in arc length.

    Ring: ``(r cos t, r sin t, z0 + A cos(N_PEAKS t))``, A = half the ring
    height, crowns at ``t = k pi / N_PEAKS``. Sampled densely, then
    resampled at ``n`` equal arc lengths so that the hexes have a uniform
    length along the wire (no crushed elements at the crowns).
    """
    a = 0.5 * RING_HEIGHT_MM
    t = np.linspace(0.0, 2.0 * np.pi, 20001)
    p = np.column_stack([r * np.cos(t), r * np.sin(t), z0 + a * np.cos(N_PEAKS * t)])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tq = np.interp(np.linspace(0.0, s[-1], n, endpoint=False), s, t)
    pts = np.column_stack([r * np.cos(tq), r * np.sin(tq),
                           z0 + a * np.cos(N_PEAKS * tq)])
    tan = np.column_stack([-r * np.sin(tq), r * np.cos(tq),
                           -a * N_PEAKS * np.sin(N_PEAKS * tq)])
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    return pts, tan


def _section_offsets() -> np.ndarray:
    """(G*G, 2) offsets of the cross-section nodes, square grid mapped to a disc.

    Elliptical grid mapping ``x = u sqrt(1 - v^2/2)``, ``y = v sqrt(1 - u^2/2)``:
    no degenerate corner, unlike a polar O-grid with a centre node.
    """
    g = np.linspace(-1.0, 1.0, SECTION_GRID)
    u, v = np.meshgrid(g, g, indexing="ij")
    x = u * np.sqrt(1.0 - 0.5 * v ** 2)
    y = v * np.sqrt(1.0 - 0.5 * u ** 2)
    return 0.5 * WIRE_DIAMETER_MM * np.column_stack([x.ravel(), y.ravel()])


def _signed_volume(P: np.ndarray, conn: list[int]) -> float:
    """Sign of the hex in the Abaqus node order (positive = valid)."""
    p = P[np.asarray(conn) - 1]
    return float(np.dot(np.cross(p[1] - p[0], p[3] - p[0]), p[4] - p[0]))


def build(out: Path) -> dict:
    """Write the library entry into ``out``; return a summary."""
    out.mkdir(parents=True, exist_ok=True)
    r_wire = 0.5 * GRAFT_DIAMETER_MM - STANDOFF_MM - 0.5 * WIRE_DIAMETER_MM
    pitch = (LENGTH_MM - 2 * END_MARGIN_MM - N_RINGS * RING_HEIGHT_MM) / (N_RINGS - 1)
    if pitch <= 0:
        raise ValueError("rings longer than the device: lower N_RINGS or RING_HEIGHT_MM")
    # ring centres along Z; z = 0 is the distal end of the fabric, z = LENGTH
    # the proximal one (library convention: proximal at max Z)
    z_centres = [END_MARGIN_MM + 0.5 * RING_HEIGHT_MM + k * (RING_HEIGHT_MM + pitch)
                 for k in range(N_RINGS)]
    # stations per ring from the arc length of the ring
    p_dense, _ = _ring_centerline(0.0, r_wire, 20000)
    arc = float(np.linalg.norm(np.diff(np.vstack([p_dense, p_dense[:1]]), axis=0),
                               axis=1).sum())
    n_st = int(round(arc / WIRE_STATION_MM / (2 * N_PEAKS))) * 2 * N_PEAKS
    off = _section_offsets()
    gsec = SECTION_GRID * SECTION_GRID

    nodes: list[np.ndarray] = []
    elems: list[list[int]] = []
    ring_elems: list[tuple[int, int]] = []
    crown_nodes: list[int] = []          # outermost node at each crown
    stride_nodes: list[int] = []         # outermost node every WIRE_SUTURE_STRIDE stations
    nid0 = 1
    for zc in z_centres:
        pts, tan = _ring_centerline(zc, r_wire, n_st)
        radial = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts))])
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        nrm = radial - np.sum(radial * tan, axis=1, keepdims=True) * tan
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        bin_ = np.cross(tan, nrm)
        ring_nodes = (pts[:, None, :] + off[None, :, 0:1] * nrm[:, None, :]
                      + off[None, :, 1:2] * bin_[:, None, :])            # (n_st, G*G, 3)
        nodes.append(ring_nodes.reshape(-1, 3))
        outer = int(np.argmax(off[:, 0]))       # the grid node furthest along +normal
        per_crown = n_st // (2 * N_PEAKS)       # stations between two crowns
        crown_nodes += [nid0 + k * gsec + outer for k in range(0, n_st, per_crown)]
        stride_nodes += [nid0 + k * gsec + outer for k in range(n_st)
                         if k % per_crown and k % WIRE_SUTURE_STRIDE == 0]
        e_first = len(elems) + 1
        G = SECTION_GRID
        for k in range(n_st):
            k2 = (k + 1) % n_st
            for i in range(G - 1):
                for j in range(G - 1):
                    q = [i * G + j, (i + 1) * G + j, (i + 1) * G + j + 1, i * G + j + 1]
                    elems.append([nid0 + k * gsec + x for x in q]
                                 + [nid0 + k2 * gsec + x for x in q])
        ring_elems.append((e_first, len(elems)))
        nid0 += n_st * gsec
    P = np.vstack(nodes)
    # one orientation for all the hexes, checked on the first: the section
    # frame is right-handed everywhere, so they share the sign
    if _signed_volume(P, elems[0]) < 0:
        elems = [c[:4][::-1] + c[4:][::-1] for c in elems]
    bad = sum(1 for c in elems if _signed_volume(P, c) <= 0)
    if bad:
        raise RuntimeError(f"{bad} wire hexes with non-positive volume")
    n_wire_nodes, n_wire_elems = len(P), len(elems)

    # fabric: cylinder at the graft radius, nodes after the wire ones
    r_g = 0.5 * GRAFT_DIAMETER_MM
    n_ax = int(round(LENGTH_MM / GRAFT_AXIAL_MM))
    th = np.linspace(0, 2 * np.pi, GRAFT_N_CIRC, endpoint=False)
    zg = np.linspace(0.0, LENGTH_MM, n_ax + 1)
    G_xyz = np.array([[r_g * math.cos(t), r_g * math.sin(t), z] for z in zg for t in th])
    g0 = n_wire_nodes + 1

    def gid(j, i):
        return g0 + j * GRAFT_N_CIRC + (i % GRAFT_N_CIRC)

    # counter-clockwise seen from outside: normal outward, SPOS towards the wall
    gel = [[gid(j, i), gid(j, i + 1), gid(j + 1, i + 1), gid(j + 1, i)]
           for j in range(n_ax) for i in range(GRAFT_N_CIRC)]
    e_g0 = n_wire_elems + 1

    # sutures: graft node -> wire node, each graft node at most once (a node
    # cannot be the dependent term of two *Equation on the same DOF)
    used: set[int] = set()
    pairs: list[list[int]] = []

    def tie(wire_nid: int, k: int) -> None:
        d = np.linalg.norm(G_xyz - P[wire_nid - 1], axis=1)
        taken = 0
        for idx in np.argsort(d)[:4 * k]:
            if taken >= k or d[idx] > SUTURE_RADIUS_MM:
                break
            g = g0 + int(idx)
            if g in used:
                continue
            used.add(g)
            pairs.append([g, int(wire_nid)])
            taken += 1

    for n in crown_nodes:
        tie(n, SUTURES_PER_CROWN)
    for n in stride_nodes:
        tie(n, 1)

    L = ["** Generic ring-stent endograft template (examples/devices/endograft_template)",
         "** written by build_endograft_template.py: do not edit by hand",
         "*Part, name=STENT", "*Node"]
    L += [f"{i + 1}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in enumerate(P)]
    L += [f"{g0 + i}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in enumerate(G_xyz)]
    # elsets as explicit *Elset blocks, not only elset= on *Element: the
    # assembly references STENT-1.ELSET_GRAFT and tools/check_deck.py (like
    # a reader of the deck) looks for the *Elset declaration
    L.append("*Element, type=C3D8R")
    L += [", ".join(map(str, [e + 1] + c)) for e, c in enumerate(elems)]
    L.append("*Element, type=M3D4R")
    L += [", ".join(map(str, [e_g0 + e] + c)) for e, c in enumerate(gel)]
    L += ["*Elset, elset=ELSET_STRUTS, generate", f"1, {n_wire_elems}, 1",
          "*Elset, elset=ELSET_GRAFT, generate",
          f"{e_g0}, {e_g0 + len(gel) - 1}, 1"]
    for k, (a_, b_) in enumerate(ring_elems, 1):
        L += [f"*Elset, elset=ELSET_RING_{k}, generate", f"{a_}, {b_}, 1"]
    L += ["*Solid Section, elset=ELSET_STRUTS, material=MAT_GORE", ",",
          "*Membrane Section, elset=ELSET_GRAFT, material=EPFTE",
          f"{GRAFT_THICKNESS_MM},",
          "*Surface, type=ELEMENT, name=SURF-STENT", "ELSET_STRUTS,"]
    for k in range(1, len(ring_elems) + 1):
        L += [f"*Surface, type=ELEMENT, name=SURF-STENT-CP{k}", f"ELSET_RING_{k},"]
    L += ["*Surface, type=ELEMENT, name=SURF-GRAFT", "ELSET_GRAFT, SPOS",
          "*End Part", ""]
    (out / "device_expanded.inp").write_text("\n".join(L), encoding="utf-8", newline="\n")
    (out / "sutures.json").write_text(json.dumps(pairs) + "\n", encoding="utf-8", newline="\n")

    manifest = dict(
        schema=1, id="endograft_template", manufacturer="GENERIC",
        model="ring-stent endograft template", catalog_code="TEMPLATE-31-60",
        part_name="STENT", has_graft=True,
        nominal_radius_mm=round(r_g, 3), crimped_radius_mm=CRIMPED_RADIUS_MM,
        length_mm=LENGTH_MM, generator="examples/devices/endograft_template/build_endograft_template.py",
        materials=dict(stent="nitinol_superelastic (MAT_GORE)", graft="fabric membrane (EPFTE)"),
        sizing=dict(case="CASE0", landing_zone="60mm,120mm",
                    landing_diameter_mm=LZ_DIAMETER_MM, oversizing=OVERSIZING),
        geometry=dict(rings=N_RINGS, peaks_per_ring=N_PEAKS, ring_height_mm=RING_HEIGHT_MM,
                      wire_diameter_mm=WIRE_DIAMETER_MM, graft_thickness_mm=GRAFT_THICKNESS_MM),
        note=("Generic device, no manufacturer geometry. Expanded-only entry: "
              "files.crimped points to the expanded file; use --device-mode expanded "
              "(default). Proximal end at max Z."),
        files=dict(expanded="device_expanded.inp", crimped="device_expanded.inp",
                   sutures="sutures.json"),
    )
    (out / "device.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    return dict(wire_nodes=n_wire_nodes, wire_hexes=n_wire_elems,
                graft_nodes=len(G_xyz), graft_membranes=len(gel),
                sutures=len(pairs), stations_per_ring=n_st,
                ring_pitch_gap_mm=round(pitch, 3), wire_radius_mm=round(r_wire, 3))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(HERE), help="entry folder (default: this one)")
    a = ap.parse_args(argv)
    summary = build(Path(a.out))
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
