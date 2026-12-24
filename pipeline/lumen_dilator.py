#!/usr/bin/env python3
"""
lumen_dilator.py
================
Kinematic dilator that opens a too narrow true lumen BEFORE the device gets
there (``cfg["lumen_dilator"]``, off by default).

Why it exists
-------------
The sheath never touches the vessel (README §6) and the device enters the
vessel contacts only at the first Release. Where the true lumen is narrower
than the crimped system, the Bend therefore lays sheath and device THROUGH
the flap, and the Release starts from penetrations of several mm that the
penalty pairs push out at once. Second dissected patient case C (24 Nov 2026):
true-lumen diameter 7.0-7.6 mm over the distal ~100 mm of a 200 mm device
against a crimped system of 10-12 mm; seven runs (jobs 6589-6591, 6594-6596,
standard and reduced path, 24-33 Fr, open and closed helix) all died within
~5 us of the Release (dt 1e-14). The reduced-case outer sheath cannot help:
it is built at the crimped radius, so it is already inside the flap too.

What it is
----------
One SFM3D4R surface (no stiffness, prescribed motion on every node) laid on
the SAME centerline arc the Bend brings the inner sheath to
(``crimp_bc.chord_arc_geometry`` with the sheath length, frame and anchor).
Every ring starts INSIDE the lumen, at ``frac`` x the radial distance of the
nearest vessel node (capped at the opening radius), and in step 1
moves radially to the opening radius, which is the largest radius any sheath
reaches before the Release plus ``cath_clearance_mm``. Only the stretch under
the device (+ ``margin_mm``) opens; the rest of the tube does not move and,
being inside the lumen, touches nothing. From step 2 on the nodes are held
(zero velocity), so at the Release the device starts with the lumen around
it already wider than the sheath. The pair is vessel (secondary, weight 0) ->
dilator (main): the device never touches the dilator, and once expanded
(post-op stent 27-31 mm) it lies far outside it.

ponytail: the dilator stays at the opening radius until the end; it never
retracts. Fine while the expanded device is everywhere wider than the
opening radius (true for case C by a factor ~2). Add a retraction in the Release
if a case ends with the device narrower than the sheath.
"""

import math

import numpy as np

from . import crimp_bc

PART_NAME = "DILATOR"
INSTANCE_NAME = "DILATOR-1"
SURFACE_NAME = "SURF-DIL"
NSET_ALL = "NDIL"
ELSET_ALL = "EDIL"
AMPLITUDE = "AMP-DILATE"


def opening_radius(plan, clearance_mm):
    """Largest radius any sheath holds before the first Release, + clearance."""
    r = 0.0
    for ph in plan["phases"]:
        if ph["kind"] == "release":
            break
        r = max(r, max(float(np.max(v)) for v in ph["r"].values()))
    return r + float(clearance_mm)


def build_dilator(sheath_length, R, mid, cl_pts, vessel_xyz, anchor, r_open,
                  device_length, device_offset=0.0, frac=0.8, margin_mm=10.0,
                  ds_mm=2.0, n_circ=40):
    """Geometry and motion of the dilator.

    The tube has the sheath length and frame, so ``chord_arc_geometry`` maps
    it onto the same arc as the sheath. The start radius of a ring is
    ``frac`` x the radial distance of the nearest vessel node within half a
    ring spacing of it, so the tube starts with no vessel node inside.
    [FIX] the inscribed-sphere radius of the centerline is NOT a safe bound:
    on case C at 0.8 x that radius 1656 vessel nodes (flap hexes, up to 3.7 mm
    deep) were already inside the tube.

    Returns a dict with ``nodes`` (M,3), ``disp`` (M,3) step-1 displacement,
    ``elements`` [(eid,n1..n4)], ``r0`` / ``r1`` (M,) start and end radii,
    ``n_open`` nodes that move.
    """
    from scipy.spatial import cKDTree

    n_long = max(1, int(math.ceil(float(sheath_length) / float(ds_mm))))
    sheath_like = dict(radius=1.0, length=float(sheath_length))
    coords, theta, z = _local_tube(float(sheath_length), n_circ, n_long)
    sheath_like.update(coords1=coords, theta1=theta)
    _, Cs, e = crimp_bc.chord_arc_geometry(sheath_like, R, mid, cl_pts,
                                           anchor=anchor)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)

    # one centre and tangent per ring (all n_circ nodes of a ring share Cs)
    Cr = Cs.reshape(n_long + 1, n_circ, 3)[:, 0]
    T = np.gradient(Cr, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    V = np.asarray(vessel_xyz, float)
    tree = cKDTree(V)
    h = 0.5 * float(sheath_length) / n_long          # half ring spacing
    r_ring = np.full(n_long + 1, np.inf)
    for j, idx in enumerate(tree.query_ball_point(
            Cr, np.hypot(float(r_open) / float(frac), h) + 1e-6)):
        if not idx:
            continue
        w = V[idx] - Cr[j]
        ax = w @ T[j]
        w -= ax[:, None] * T[j]
        rad = np.linalg.norm(w, axis=1)[np.abs(ax) <= h]
        if rad.size:
            r_ring[j] = rad.min()
    r0 = np.repeat(np.minimum(float(frac) * r_ring, float(r_open)), n_circ)
    half = 0.5 * float(device_length) + float(margin_mm)
    under_device = np.abs(z - float(device_offset)) <= half
    r1 = np.where(under_device, float(r_open), r0)

    return dict(nodes=Cs + r0[:, None] * e,
                disp=(r1 - r0)[:, None] * e,
                elements=_quads(n_circ, n_long),
                r0=r0, r1=r1, n_open=int(np.count_nonzero(r1 > r0 + 1e-9)),
                n_circ=n_circ, n_long=n_long)


def _local_tube(length, n_circ, n_long):
    """Unit-radius tube along local z, centred on 0 (catheter_py layout)."""
    th = 2.0 * math.pi * np.arange(n_circ) / n_circ
    zr = -0.5 * length + length * np.arange(n_long + 1) / n_long
    theta = np.tile(th, n_long + 1)
    z = np.repeat(zr, n_circ)
    coords = np.column_stack([np.cos(theta), np.sin(theta), z])
    return coords, theta, z


def _quads(n_circ, n_long):
    """Same connectivity as catheter_py: normal = e_theta x t = outward."""
    out, eid = [], 1
    for i in range(n_long):
        for j in range(n_circ):
            a = i * n_circ + j + 1
            b = i * n_circ + (j + 1) % n_circ + 1
            out.append((eid, a, b, b + n_circ, a + n_circ))
            eid += 1
    return out


def part_block(dil, material="EPFTE", thickness=0.1):
    """``*Part`` of the dilator (global coordinates, one SPOS surface).

    M3D4R with the graft material and thickness, not SFM3D4R: the penalty
    stiffness of a pair comes from its facets, and a surface element has
    none (run). Every node is prescribed, so the material only sets
    that stiffness (graft-like, the pairs that work at the Release)."""
    L = [f"*Part, name={PART_NAME}", f"*Node, nset={NSET_ALL}"]
    L += [f"{i}, {p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}"
          for i, p in enumerate(dil["nodes"], start=1)]
    L.append(f"*Element, type=M3D4R, elset={ELSET_ALL}")
    L += [f"{e}, {a}, {b}, {c}, {d}" for e, a, b, c, d in dil["elements"]]
    L += [f"*Membrane Section, elset={ELSET_ALL}, material={material}",
          f"{thickness:g},",
          f"*Surface, type=ELEMENT, name={SURFACE_NAME}",
          f"{ELSET_ALL}, SPOS",
          "*End Part"]
    return "\n".join(L) + "\n"


def step_bc_lines(dil, step_index, t_step):
    """BCs of the dilator in one step (every step needs them: the anchoring
    block of deck_steps uses op=NEW, which drops the BCs of earlier steps)."""
    inst = INSTANCE_NAME
    if step_index == 1:
        L = ["** lumen dilator: radial opening (displacement from zero, exact)",
             f"*Amplitude, name={AMPLITUDE}, definition=SMOOTH STEP",
             f"0., 0., {t_step:g}, 1.",
             # op=NEW like every other *Boundary of the step: Abaqus refuses
             # a step mixing NEW and MOD (run, DATACHECK_KO)
             f"*Boundary, op=NEW, amplitude={AMPLITUDE}"]
        for i, d in enumerate(dil["disp"], start=1):
            L += [f"{inst}.{i}, {k + 1}, {k + 1}, {d[k]:.6f}" for k in range(3)]
        return L
    return ["** lumen dilator: held open",
            "*Boundary, type=VELOCITY, op=NEW",
            f"{inst}.{NSET_ALL}, 1, 3, 0."]


def inject_bcs(steps_text, dil, meta):
    """Insert the dilator BCs in every step, before its output requests."""
    import re
    blocks = re.findall(r"\*Step\b.*?\*End Step", steps_text,
                        flags=re.DOTALL | re.IGNORECASE)
    if len(blocks) != len(meta):
        raise ValueError(f"lumen_dilator: {len(blocks)} steps in the text, "
                         f"{len(meta)} in the metadata")
    new = []
    for blk, m in zip(blocks, meta):
        bc = "\n".join(step_bc_lines(dil, int(m["index"]), float(m["time_s"])))
        head, sep, tail = blk.partition("**\n** OUTPUT REQUESTS")
        if not sep:
            raise ValueError(f"lumen_dilator: no output block in step {m['name']}")
        new.append(head + bc + "\n" + sep + tail)
    return re.sub(r"\*Step\b.*?\*End Step", lambda _m: new.pop(0), steps_text,
                  flags=re.DOTALL | re.IGNORECASE)


def contact_entries(vessel_surfaces, prop, mode="pair", penalty_scale=None):
    """Contact entries (module_04 format) of the dilator from step 1.

    ``mode="pair"``: one ``*Contact Pair`` per vessel surface, the vessel the
    only secondary (weight 0). PENALTY on a membrane dilator: the pair
    stiffness comes from the facets (run: SFM3D4R, no stiffness, CPRESS
    1e-24, vessel not pushed). KINEMATIC is not an option here: two kinematic
    pairs on the flap-edge nodes are redundant (run) and one surface of
    wall + flap is not manifold at the flap edge (jobs 6600-6601).

    ``mode="general"``: the same surfaces in the general contact (``*Contact
    Inclusions`` + property), as the two-layer catheter of the VDISP decks
    pre-expanded the lumen. On the whole case C vessel the pairs let the wall
    into the dilator (run: 3850 vessel nodes inside it at the Release
    against 881 on the vessel cut before the arch, run), and general
    contact takes overlapping surfaces such as wall + flap edge without the
    redundancy of two pairs. ``penalty_scale`` (general only) multiplies the
    penalty stiffness of those surfaces (``*Contact Controls Assignment,
    type=SCALE PENALTY``), for a wall that still gets into the dilator."""
    main = f"{INSTANCE_NAME}.{SURFACE_NAME}"
    surfs = [s for s in vessel_surfaces if s]
    if mode == "pair":
        if penalty_scale is not None:
            raise ValueError("lumen_dilator: penalty_scale needs mode='general'")
        return [(1, "pair", f"{s} , {main} , {prop} , 0.0") for s in surfs]
    if mode == "general":
        ctrl = ([(1, "controls", f"{s} , {main} , {float(penalty_scale):g}")
                 for s in surfs] if penalty_scale is not None else [])
        return ([(1, "inclusion", f"{s} , {main}") for s in surfs]
                + [(1, "property", f"{s} , {main} , {prop}") for s in surfs]
                + ctrl)
    raise ValueError(f"lumen_dilator: contact mode {mode!r} is not 'pair' or 'general'")


def demo():
    """Self-check on a straight lumen that narrows from r 15 to r 3.5 mm."""
    s = np.linspace(0.0, 300.0, 301)
    cl = np.column_stack([np.zeros_like(s), np.zeros_like(s), s])
    rad = np.where(s < 150.0, 15.0, 3.5)
    # vessel = rings of nodes at the lumen radius, every 1 mm
    a = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    ves = np.vstack([np.column_stack([r * np.cos(a), r * np.sin(a),
                                      np.full_like(a, zz)])
                     for zz, r in zip(s, rad)])
    R = np.eye(3)
    mid = np.array([0.0, 0.0, 150.0])
    d = build_dilator(270.0, R, mid, cl, ves, anchor=np.array([0.0, 0.0, 50.0]),
                      r_open=6.0, device_length=200.0)
    xy = np.linalg.norm(d["nodes"][:, :2], axis=1)
    assert np.allclose(xy, d["r0"], atol=1e-6)
    assert (d["r0"] <= np.minimum(0.8 * 15.0, 6.0) + 1e-9).all()
    assert (d["r0"][d["nodes"][:, 2] > 155.0] <= 0.8 * 3.5 + 1e-9).all()
    end = np.linalg.norm((d["nodes"] + d["disp"])[:, :2], axis=1)
    assert np.allclose(end, d["r1"], atol=1e-6) and d["r1"].max() == 6.0
    # outward normal of the first element
    n = d["nodes"]
    e, a, b, c, _ = d["elements"][0]
    nrm = np.cross(n[b - 1] - n[a - 1], n[c - 1] - n[b - 1])
    assert np.dot(nrm, n[a - 1] - np.array([0, 0, n[a - 1][2]])) > 0
    g = contact_entries(["A.S1", None, "A.S2"], "ART", mode="general")
    assert [k for _, k, _ in g] == ["inclusion"] * 2 + ["property"] * 2
    assert g[2][2] == "A.S1 , DILATOR-1.SURF-DIL , ART"
    g = contact_entries(["A.S1"], "ART", mode="general", penalty_scale=10)
    assert g[-1] == (1, "controls", "A.S1 , DILATOR-1.SURF-DIL , 10")
    print(f"ok: {len(n)} nodes, {d['n_open']} move, r0 min {d['r0'].min():.2f}")


if __name__ == "__main__":
    demo()
