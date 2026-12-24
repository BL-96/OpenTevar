#!/usr/bin/env python3
"""
catheter_py.py
==============
Generator of the CATHETER SET of the TEVAR deployment, in pure Python.

Replaces ``user_catheter.py`` (removed with the v3 chain, which wrote a fixed
cylinder at the origin along +Z and then forced the aorta to be rotated into
that frame) and the whole "Position/Acclimate/Bend" part of the Fortran VDISP.

Differences from ``user_catheter.generate_catheter_inp``:

  * the catheter is built CENTRED on the origin along +Z (z from -L/2 to
    +L/2), so it can be placed directly on the midpoint of the landing zone
    and oriented along the proximal->distal axis;
  * ``build_catheter_system`` RETURNS the node arrays (local frame) and the
    metadata needed to compute the crimping/release BCs node by node (no
    subroutine);
  * it supports the REDUCED CASE of the specification: two concentric sheaths
    in the SAME Part, the INNER one moving with the device and the OUTER one
    in charge of pre-expanding the true lumen.

Mesh convention (identical to the original, so the contacts are untouched):
  each sheath has 2 overlapping node layers -> double-faced SFM3D4R membrane
  elements; each layer has (n_long+1) rings of n_circ nodes.

      local node, layer 1:
          id   = ring*n_circ + j + 1        ring=0..n_long , j=0..n_circ-1
          x    = R cos(theta_j)
          y    = R sin(theta_j)
          z    = -L/2 + ring*step_z

  The ring index of a local node i (0-based) is ``ring = i // n_circ``: the
  progressive band-by-band release is based on this axial index.

Node numbering in the Part (sheath k = 0 inner, 1 outer):
      layer 1 : k*2M + 1        ... k*2M + M
      layer 2 : k*2M + M + 1    ... k*2M + 2M
"""

import math

import numpy as np


# nset/elset/surface names per sheath (index 0 = inner, 1 = outer)
SHEATH_NAMES = [
    dict(nset1="NCATHETER", nset2="NCATHETER1",
         elset1="ECATHETER", elset2="ECATHETER1",
         surf1="CONTACTCATETER1", surf2="CONTACTCATETER2"),
    dict(nset1="NCATHOUT", nset2="NCATHOUT1",
         elset1="ECATHOUT", elset2="ECATHOUT1",
         surf1="CONTACTCATHOUT1", surf2="CONTACTCATHOUT2"),
]


# ═════════════════════════════════════════════════════════════════════════════
# LOCAL GEOMETRY
# ═════════════════════════════════════════════════════════════════════════════

def catheter_local_geometry(diameter, length, n_circ, n_long):
    """Return ``(coords[M,3], theta[M], z[M])`` of layer 1 only, local frame."""
    radius = diameter / 2.0
    step_z = length / n_long
    step_a = 2.0 * math.pi / n_circ
    coords, theta, zc = [], [], []
    for ring in range(n_long + 1):
        z = -length / 2.0 + ring * step_z
        for j in range(n_circ):
            a = j * step_a
            coords.append((radius * math.cos(a), radius * math.sin(a), z))
            theta.append(a)
            zc.append(z)
    return np.asarray(coords, float), np.asarray(theta, float), np.asarray(zc, float)


def _quad_elements(n_circ, n_long, node_offset=0, eid_offset=0):
    elems = []
    eid = eid_offset + 1
    for i in range(n_long):
        for j in range(n_circ):
            n1 = i * n_circ + (j % n_circ) + 1 + node_offset
            n2 = i * n_circ + ((j + 1) % n_circ) + 1 + node_offset
            n3 = (i + 1) * n_circ + ((j + 1) % n_circ) + 1 + node_offset
            n4 = (i + 1) * n_circ + (j % n_circ) + 1 + node_offset
            elems.append((eid, n1, n2, n3, n4))
            eid += 1
    return elems


def build_sheath(diameter, length, n_circ=40, n_long=40,
                 element_type="SFM3D4R", node_offset=0, eid_offset=0,
                 role="inner"):
    """
    Build ONE sheath (2 layers of coincident nodes) in the local frame.

    Returns a dict with:
        role          : "inner" | "outer"
        radius        : nominal radius (mm)
        length        : length (mm)
        coords1       : (M,3) local coordinates of layer 1
        theta1        : (M,)  polar angle per node
        ring1         : (M,)  axial ring index (0..n_long)
        n_per_layer   : M = n_circ*(n_long+1)
        node_offset   : offset of the first node id of layer 1 in the Part
        elements1/2   : lists (eid,n1,n2,n3,n4) of the two layers
        names         : dict of nset/elset/surface names
    """
    coords1, theta1, _ = catheter_local_geometry(diameter, length, n_circ, n_long)
    M = n_circ * (n_long + 1)
    e1 = _quad_elements(n_circ, n_long, node_offset=node_offset,
                        eid_offset=eid_offset)
    e2 = _quad_elements(n_circ, n_long, node_offset=node_offset + M,
                        eid_offset=eid_offset + len(e1))
    names = SHEATH_NAMES[0] if role == "inner" else SHEATH_NAMES[1]
    return dict(
        role=role,
        radius=diameter / 2.0,
        length=float(length),
        coords1=coords1,
        theta1=theta1,
        ring1=np.arange(M) // n_circ,
        n_per_layer=M,
        node_offset=int(node_offset),
        elements1=e1, elements2=e2,
        element_type=element_type,
        n_circ=int(n_circ), n_long=int(n_long),
        names=names,
    )


def build_catheter_system(r_inner, length, n_circ=40, n_long=40,
                          element_type="SFM3D4R", r_outer=None):
    """
    Build the complete CATHETER SET.

    ``r_outer=None``  -> STANDARD case: a single sheath (the one holding the
                         device). Equivalent to the historical catheter, but
                         centred on the origin.
    ``r_outer`` given -> REDUCED case: two concentric sheaths IN THE SAME
                         Part. The inner one moves with the device, the outer
                         one pre-expands the true lumen to 10 mm before the
                         release.

    Keeping both sheaths in a single Part avoids adding a fourth Part to the
    assembly (``module_04`` composes vessel + cath + stent): only the
    nset/elset/surface names change, and contacts reference them by name.

    Returns a dict with ``sheaths`` (list) and the totals of the Part.
    """
    sheaths = []
    node_off = 0
    eid_off = 0
    inner = build_sheath(2.0 * r_inner, length, n_circ, n_long, element_type,
                         node_offset=node_off, eid_offset=eid_off, role="inner")
    sheaths.append(inner)
    node_off += 2 * inner["n_per_layer"]
    eid_off += len(inner["elements1"]) + len(inner["elements2"])

    if r_outer is not None:
        outer = build_sheath(2.0 * r_outer, length, n_circ, n_long, element_type,
                             node_offset=node_off, eid_offset=eid_off,
                             role="outer")
        sheaths.append(outer)
        node_off += 2 * outer["n_per_layer"]
        eid_off += len(outer["elements1"]) + len(outer["elements2"])

    return dict(
        sheaths=sheaths,
        dual=len(sheaths) == 2,
        n_nodes=node_off,
        n_elements=eid_off,
        length=float(length),
        n_circ=int(n_circ), n_long=int(n_long),
        element_type=element_type,
    )


def inner_sheath(system):
    return system["sheaths"][0]


def outer_sheath(system):
    return system["sheaths"][1] if system["dual"] else None


# ═════════════════════════════════════════════════════════════════════════════
# WRITING THE PART
# ═════════════════════════════════════════════════════════════════════════════

def catheter_part_block(system, coords_global_per_sheath, part_name="CATH",
                        surface_density=1e-4):
    """
    Emit the ``*Part`` block of the catheter in GLOBAL coordinates (the
    transformation is already baked into the nodes).

    ``coords_global_per_sheath`` is a list, one entry per sheath, with the
    already transformed (M,3) coordinates of layer 1; layer 2 uses the same
    coordinates (id offset = M), as in the historical Part.

    Also emits the ``*Surface Section`` and the contact ``*Surface`` expected
    by ``module_04.ensure_cath_surfaces`` / by the assembly contacts.
    """
    L = [f"*Part, name={part_name}"]

    for sh, coords in zip(system["sheaths"], coords_global_per_sheath):
        M = sh["n_per_layer"]
        off = sh["node_offset"]
        nm = sh["names"]
        L.append(f"*Node, nset={nm['nset1']}")
        for i, p in enumerate(coords, start=1):
            L.append(f"{off + i}, {p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}")
        L.append(f"*Node, nset={nm['nset2']}")
        for i, p in enumerate(coords, start=1):
            L.append(f"{off + M + i}, {p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}")

    for sh in system["sheaths"]:
        nm = sh["names"]
        et = sh["element_type"]
        L.append(f"*Element, type={et}, elset={nm['elset1']}")
        for (eid, a, b, c, d) in sh["elements1"]:
            L.append(f"{eid}, {a}, {b}, {c}, {d}")
        L.append(f"*Element, type={et}, elset={nm['elset2']}")
        for (eid, a, b, c, d) in sh["elements2"]:
            L.append(f"{eid}, {a}, {b}, {c}, {d}")

    L.append("*Nset, nset=NCATH_ALL, generate")
    L.append(f"1, {system['n_nodes']}, 1")

    for sh in system["sheaths"]:
        nm = sh["names"]
        L.append(f"*Surface Section, elset={nm['elset1']}, density={surface_density}")
        L.append(f"*Surface Section, elset={nm['elset2']}, density={surface_density}")
    for sh in system["sheaths"]:
        nm = sh["names"]
        L.append(f"*Surface, type=ELEMENT, name={nm['surf1']}")
        L.append(f"{nm['elset1']}, SPOS")
        L.append(f"*Surface, type=ELEMENT, name={nm['surf2']}")
        L.append(f"{nm['elset2']}, SPOS")

    L.append("*End Part")
    return "\n".join(L) + "\n"


def bake_system(system, R, mid, cl_pts=None):
    """
    Global coordinates of layer 1 of every sheath (list of (M,3) arrays).

    With ``cl_pts`` the sheath is built directly ON THE ARC of the centerline
    instead of on the chord of the landing zone. Two reasons:

      * the sheath is born already curved like the vessel, so the initial
        transient in which it had to "bend" into place disappears;
      * the displacement towards a radius ``r`` becomes ``(r - R_sheath) * e``,
        i.e. purely radial and proportional. That is the condition that lets a
        scalar amplitude interpolate exactly between two phases and therefore
        gives continuity between steps (see ``crimp_bc.arc_frame``).

    Without ``cl_pts`` the chord behaviour is kept.
    """
    R = np.asarray(R, float)
    mid = np.asarray(mid, float)
    if cl_pts is None:
        return [(R @ sh["coords1"].T).T + mid for sh in system["sheaths"]]
    from . import crimp_bc
    return [crimp_bc.arc_frame(sh, R, mid, cl_pts)[0]
            for sh in system["sheaths"]]


def contact_surfaces(system):
    """Names of the contact surfaces, sheath by sheath."""
    return [(sh["role"], sh["names"]["surf1"], sh["names"]["surf2"])
            for sh in system["sheaths"]]


if __name__ == "__main__":
    sysd = build_catheter_system(r_inner=8.0, length=90.0, n_circ=16, n_long=10,
                                 r_outer=10.0)
    print(f"sheaths  : {len(sysd['sheaths'])} (dual={sysd['dual']})")
    print(f"nodes    : {sysd['n_nodes']}")
    print(f"elements : {sysd['n_elements']}")
    for sh in sysd["sheaths"]:
        z = sh["coords1"][:, 2]
        print(f"  {sh['role']:5s} R={sh['radius']:.2f} mm  "
              f"z in [{z.min():.1f}, {z.max():.1f}]  offset={sh['node_offset']}")
