#!/usr/bin/env python3
"""
crimp_bc.py
===========
CRIMPING, PRE-EXPANSION and RELEASE of the catheter written node by node as
``*Boundary, type=DISPLACEMENT``: this is the module that replaces the
Fortran VDISP subroutine (``vdisp_sg_depl_template.f`` + ``vdisp_generator.py``).

Idea (ported from ``ANEURYSM/Python_LB/aneurysm_pipe/crimp_bc.py``):
  the catheter is a cylinder of radius R_cath built along the landing zone.
  Compression is obtained by PRESCRIBING the displacement of every node
  towards a target position:

      crimp       : the node goes to r_crimp    (towards the axis)
      pre-expand  : the OUTER sheath goes to r_pre (dilates the true lumen)
      release     : the node goes to r_release  (sheath open, device free)

  Displacements are TOTAL with respect to the initial configuration, as
  Abaqus expects for a DISPLACEMENT *Boundary: at every step the total value
  is prescribed again.

The two layers of every sheath share coordinates: node i (1..M) of the first
layer corresponds to node i+M of the second, which receives the same
displacement.

Bend-aware targets
------------------
Computing the target purely RADIALLY around the CHORD of the landing zone
would keep the catheter perfectly straight: on a curved aorta the axial
component of the displacement would stay 0.000 mm on all nodes and the device
would never be brought onto the curved vessel.

``compute_node_displacements`` therefore maps the local pair (theta, z) of
every node onto the REAL ARC of the centerline under the catheter footprint,
using a PARALLEL-TRANSPORT frame along the arc (it avoids the spurious torsion
a Frenet frame accumulates where the curvature tends to zero):

    target(theta, z) = C(s(z)) + r * (cos(theta) * N(s) + sin(theta) * B(s))

On a straight centerline this reduces EXACTLY to the radial displacement
around the chord: that is the non-regression check implemented in
``verify_bend_regression``.
"""

import numpy as np


# ═════════════════════════════════════════════════════════════════════════════
# CENTERLINE ARC UNDER THE CATHETER
# ═════════════════════════════════════════════════════════════════════════════

def _project_point_to_polyline(cl_pts, d_all, point):
    """
    Closest-point projection of ``point`` onto the polyline (linear
    interpolation within each segment), returned as arc length ``s``.
    Continuous in ``point``: unlike snapping to the nearest SAMPLE it does not
    introduce a systematic offset of up to half a sampling step.
    """
    A = cl_pts[:-1]
    Bv = cl_pts[1:]
    AB = Bv - A
    seglen2 = np.einsum("ij,ij->i", AB, AB)
    seglen2 = np.where(seglen2 < 1e-18, 1e-18, seglen2)
    t = np.einsum("ij,ij->i", point[None, :] - A, AB) / seglen2
    t = np.clip(t, 0.0, 1.0)
    proj = A + t[:, None] * AB
    d2 = np.einsum("ij,ij->i", proj - point[None, :], proj - point[None, :])
    k = int(np.argmin(d2))
    return float(d_all[k] + t[k] * (d_all[k + 1] - d_all[k]))


#: Smoothing of the centerline window, as a fraction of its length.
#: The raw VMTK centerline is noisy: on the reference case the local radius of
#: curvature dropped to 2.35 mm, with 113 points of 394 below the device radius
#: (13.6 mm). Where Rc < r bending onto the arc INVERTS the elements ->
#: "The volume of N elements is zero, small, or negative".
#: With this value Rc_min goes back up to ~25 mm and the curve moves by at most
#: ~1.2 mm, irrelevant for the vessel dimensions. Setting it to 0 disables it.
ARC_SMOOTH_FRAC = 0.005


def _smooth_window(C, su, frac=ARC_SMOOTH_FRAC):
    """Smoothing spline on the window; returns C if anything goes wrong."""
    if not frac or len(C) < 8:
        return C
    try:
        from scipy.interpolate import splprep, splev
        L = float(su[-1] - su[0])
        s = (frac * L) ** 2 * len(C)
        tck, _ = splprep(C.T, u=su, s=s, k=3)
        return np.asarray(splev(su, tck)).T
    except Exception:
        return C


def _resample_centerline_window(cl_pts, center, half_len, n=400,
                                smooth_frac=ARC_SMOOTH_FRAC):
    """
    Resample ``cl_pts`` on ``n`` points in a window ``2*half_len`` long,
    centred as much as possible on ``center`` (truncated to the available
    extent). Returns ``(C[n,3], su[n])``.

    The window is smoothed (see ``ARC_SMOOTH_FRAC``): sheath and device are
    "baked" onto THIS curve, so they must share it and be free of the
    curvature spikes of the raw data.
    """
    cl_pts = np.asarray(cl_pts, float)
    seg = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1)
    d_all = np.concatenate(([0.0], np.cumsum(seg)))
    s0 = _project_point_to_polyline(cl_pts, d_all, np.asarray(center, float))
    s_lo = max(d_all[0], s0 - half_len)
    s_hi = min(d_all[-1], s_lo + 2.0 * half_len)
    s_lo = max(d_all[0], s_hi - 2.0 * half_len)
    su = np.linspace(s_lo, s_hi, n)
    C = np.column_stack([np.interp(su, d_all, cl_pts[:, k]) for k in range(3)])
    return _smooth_window(C, su, smooth_frac), su


def _parallel_transport_frame(C, axis_hint):
    """
    Parallel-transport frame (T, N, B) along the polyline ``C``. ``N[0]`` is
    initialised from ``axis_hint`` projected orthogonally to ``T[0]``, then
    propagated by minimal rotation: no torsion accumulates where the
    curvature vanishes (unlike the Frenet frame).
    """
    C = np.asarray(C, float)
    n = len(C)
    T = np.gradient(C, axis=0)
    norm = np.linalg.norm(T, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    T = T / norm

    ref = np.asarray(axis_hint, float)
    nref = np.linalg.norm(ref)
    ref = ref / nref if nref > 1e-12 else np.array([0.0, 0.0, 1.0])
    if abs(np.dot(T[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0]) if abs(T[0][0]) < 0.9 \
            else np.array([0.0, 1.0, 0.0])

    N = np.zeros_like(T)
    v0 = ref - np.dot(ref, T[0]) * T[0]
    nv0 = np.linalg.norm(v0)
    N[0] = v0 / nv0 if nv0 > 1e-12 else np.array([1.0, 0.0, 0.0])
    for i in range(1, n):
        v = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        nv = np.linalg.norm(v)
        N[i] = N[i - 1] if nv < 1e-12 else v / nv
    B = np.cross(T, N)
    return T, N, B


def _parallel_transport_frame_anchored(C, ia, axis_hint):
    """
    Parallel-transport frame initialised at sample ``ia`` (not at ``C[0]``)
    and propagated both forwards and backwards from there. At the anchor the
    frame is the straight one tilted onto the local tangent, with no spin
    about the axis: the section sitting on the anchor only rotates as much as
    the tangent differs from the chord.
    """
    C = np.asarray(C, float)
    ia = int(np.clip(ia, 0, len(C) - 1))
    Tf, Nf, Bf = _parallel_transport_frame(C[ia:], axis_hint)
    if ia == 0:
        return Tf, Nf, Bf
    Tb, Nb, Bb = _parallel_transport_frame(C[:ia + 1][::-1], axis_hint)
    # backwards curve: T is reversed, N is shared, B = T x N changes sign
    T = np.vstack((-Tb[::-1][:-1], Tf))
    N = np.vstack((Nb[::-1][:-1], Nf))
    B = np.vstack((-Bb[::-1][:-1], Bf))
    return T, N, B


def _centerline_window_extended(cl_pts, s_lo, s_hi, n):
    """
    The RAW centerline between arc lengths ``s_lo`` and ``s_hi`` (arc length
    of the input polyline), on ``n`` samples. Where the window goes beyond
    the polyline the curve is continued STRAIGHT along the end tangent
    (averaged over the last 5 mm): the sheath is longer than the landing
    zone and, anchored at the proximal point, may run past the start of a
    clipped centerline. Returns ``(C[n,3], s[n])``.
    """
    cl_pts = np.asarray(cl_pts, float)
    seg = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1)
    d_all = np.concatenate(([0.0], np.cumsum(seg)))
    su = np.linspace(s_lo, s_hi, n)
    C = np.column_stack([np.interp(su, d_all, cl_pts[:, k]) for k in range(3)])

    def at(s):
        return np.array([np.interp(s, d_all, cl_pts[:, k]) for k in range(3)])

    h = min(5.0, 0.5 * float(d_all[-1]))
    t0 = at(d_all[0] + h) - at(d_all[0])
    t1 = at(d_all[-1]) - at(d_all[-1] - h)
    t0 /= max(np.linalg.norm(t0), 1e-12)
    t1 /= max(np.linalg.norm(t1), 1e-12)
    lo, hi = su < d_all[0], su > d_all[-1]
    C[lo] = cl_pts[0] + (su[lo] - d_all[0])[:, None] * t0
    C[hi] = cl_pts[-1] + (su[hi] - d_all[-1])[:, None] * t1
    return C, su


# ═════════════════════════════════════════════════════════════════════════════
# NODAL DISPLACEMENTS
# ═════════════════════════════════════════════════════════════════════════════

def arc_frame(sheath, R, mid, cl_pts):
    """
    Position of the sheath nodes ON THE ARC of the centerline and local radial
    unit vector of each node.

    Returns ``(P0[M,3], e[M,3])`` with
        P0 = C(s(z)) + R_sheath * e        e = cos(theta)*N(s) + sin(theta)*B(s)

    Why it is needed
    ----------------
    Building the sheath on the CHORD of the landing zone and bringing it onto
    the arc with a displacement, the displacement towards radius ``r`` is
    ``d(r) = [C(s) - P0_chord] + r*e``: as ``r`` varies it describes a LINE,
    not a ray from the origin. Two different phases therefore give NON-parallel
    vectors, and no scalar amplitude can interpolate between them: that is why
    every step after the first restarted from zero displacement (the sheath
    snapped back to the nominal radius).

    Baking the sheath directly onto the arc instead gives
    ``d(r) = (r - R_sheath) * e``: purely radial and PROPORTIONAL, so a scalar
    amplitude interpolates exactly between two phases. On top of that the
    initial bending transient disappears, because the sheath is born already
    curved.
    """
    R = np.asarray(R, float)
    mid = np.asarray(mid, float)
    cl_pts = np.asarray(cl_pts, float)
    coords1_loc = np.asarray(sheath["coords1"], float)
    theta = np.asarray(sheath["theta1"], float)
    z_loc = coords1_loc[:, 2]
    R_sheath = float(sheath["radius"])
    cth, sth = np.cos(theta)[:, None], np.sin(theta)[:, None]

    L_cath = float(z_loc.max() - z_loc.min())
    if L_cath < 1e-9 or len(cl_pts) < 3:
        # free space / degenerate centerline: straight cylinder in the frame of R
        radial = np.column_stack([np.cos(theta), np.sin(theta),
                                  np.zeros_like(theta)])
        e = (R @ radial.T).T
        P0 = (R @ coords1_loc.T).T + mid
        return P0, e

    C, su = _resample_centerline_window(cl_pts, mid, 0.5 * L_cath, n=400)
    _, N, B = _parallel_transport_frame(C, axis_hint=R[:, 0])
    f = (z_loc - z_loc.min()) / L_cath
    s_target = su[0] + f * (su[-1] - su[0])
    Cs = np.column_stack([np.interp(s_target, su, C[:, k]) for k in range(3)])
    Ns = np.column_stack([np.interp(s_target, su, N[:, k]) for k in range(3)])
    Bs = np.column_stack([np.interp(s_target, su, B[:, k]) for k in range(3)])
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    Bs /= np.linalg.norm(Bs, axis=1, keepdims=True)
    e = cth * Ns + sth * Bs
    # N and B are interpolated along the arc, so their combination is not
    # exactly unit length (~8e-4 on case A): normalising, the node falls
    # exactly at R_sheath from the axis and the target radii are exact.
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    return Cs + R_sheath * e, e


def radial_displacements(e, R_sheath, r_target):
    """``d = (r_target - R_sheath) * e`` for a sheath baked onto the arc.

    ``r_target`` can be a scalar or an (M,) array - one radius per node, as
    needed by the progressive band-by-band release."""
    r = np.asarray(r_target, float)
    if r.ndim == 0:
        return (float(r) - R_sheath) * np.asarray(e, float)
    return (r - R_sheath)[:, None] * np.asarray(e, float)


def chord_arc_geometry(sheath, R, mid, cl_pts, anchor=None):
    """
    Geometric pieces for STRAIGHT delivery (v4).

    ``anchor`` (3,), normally the proximal point of the landing zone: the
    section of the straight sheath lying on it stays there during the Bend
    (its centre does not move, it only tilts onto the local tangent) and
    every other section goes to the centerline at its own straight distance
    from the anchor, measured as arc length. Without ``anchor`` the mapping
    is centred on ``mid`` and clipped to the available centerline (legacy):
    on a curved landing zone the arc is longer than the chord, so the
    proximal point slid along the centerline (49 mm on patient case A).

    The sheath is built on the CHORD of the landing zone (``cl_pts=None`` in
    ``catheter_py.bake_system``), as it comes from the pipeline/GUI: a
    straight cylinder. The displacement towards radius ``r`` on the arc is
    then

        d(r) = (Cs - P0) + r * e          e = cos(th)*N(s) + sin(th)*B(s)

    i.e. BENDING (constant term ``Cs - P0``) + CRIMPING (term ``r*e``) in a
    single field: what is needed to have crimp and bending in the same step.

    Returns ``(P0[M,3], Cs[M,3], e[M,3])``.

    NB: unlike the arc-baked case, ``d(r)`` is AFFINE in ``r`` and not
    proportional, so two phases are not parallel vectors and continuity with
    a scalar amplitude is not exact (see ``continuity_groups_affine``).
    """
    R = np.asarray(R, float)
    mid = np.asarray(mid, float)
    cl_pts = np.asarray(cl_pts, float)
    coords1_loc = np.asarray(sheath["coords1"], float)
    theta = np.asarray(sheath["theta1"], float)
    z_loc = coords1_loc[:, 2]

    P0 = (R @ coords1_loc.T).T + mid                 # STRAIGHT position
    cth, sth = np.cos(theta)[:, None], np.sin(theta)[:, None]

    L_cath = float(z_loc.max() - z_loc.min())
    if L_cath < 1e-9 or len(cl_pts) < 3:
        radial = np.column_stack([np.cos(theta), np.sin(theta),
                                  np.zeros_like(theta)])
        e = (R @ radial.T).T
        return P0, P0 - float(sheath["radius"]) * e, e

    # [FIX] BEND target: the RAW centerline, reparametrised with ITS OWN arc
    # length.
    #  * no smoothing: it served to avoid inverting the elements when the
    #    device was bent GEOMETRICALLY (device_inp.arc_mapper). With straight
    #    delivery the BCs bend the device, so there is nothing left to protect
    #    and smoothing would only introduce an offset (measured up to 1.24 mm)
    #    from the true centerline.
    #  * parametrisation: `su` is the arc length of the INPUT polyline; using
    #    it on a curve of different length placed the sections at a NON
    #    uniform spacing (measured 2.86-3.28 mm instead of 3.142). Here the
    #    arc length is recomputed on the curve actually used, so the section
    #    at height z ends exactly at arc length z of the centerline.
    if anchor is not None:
        anchor = np.asarray(anchor, float)
        seg = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1)
        d_all = np.concatenate(([0.0], np.cumsum(seg)))
        s_a = _project_point_to_polyline(cl_pts, d_all, anchor)
        z_a = float(R[:, 2] @ (anchor - mid))          # local height of anchor
        z_lo, z_hi = float(z_loc.min()), float(z_loc.max())
        n = max(400, int(np.ceil((z_hi - z_lo) / 0.25)) + 1)
        C, s_raw = _centerline_window_extended(
            cl_pts, s_a + (z_lo - z_a), s_a + (z_hi - z_a), n)
        # arc length of the curve actually used, shifted so that the anchor
        # sits exactly at its own straight height
        su = np.concatenate(([0.0], np.cumsum(
            np.linalg.norm(np.diff(C, axis=0), axis=1))))
        su_a = float(np.interp(s_a, s_raw, su))
        ia = int(np.argmin(np.abs(s_raw - s_a)))
        _, N, B = _parallel_transport_frame_anchored(C, ia, axis_hint=R[:, 0])
        s_target = su_a + (z_loc - z_a)
        Cs = np.column_stack([np.interp(s_target, su, C[:, k]) for k in range(3)])
        Ns = np.column_stack([np.interp(s_target, su, N[:, k]) for k in range(3)])
        Bs = np.column_stack([np.interp(s_target, su, B[:, k]) for k in range(3)])
        Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
        Bs /= np.linalg.norm(Bs, axis=1, keepdims=True)
        return P0, Cs, cth * Ns + sth * Bs

    C, _ = _resample_centerline_window(cl_pts, mid, 0.5 * L_cath, n=400,
                                       smooth_frac=0.0)
    su = np.concatenate(([0.0],
                         np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))))
    _, N, B = _parallel_transport_frame(C, axis_hint=R[:, 0])
    f = (z_loc - z_loc.min()) / L_cath
    s_target = su[0] + f * (su[-1] - su[0])
    Cs = np.column_stack([np.interp(s_target, su, C[:, k]) for k in range(3)])
    Ns = np.column_stack([np.interp(s_target, su, N[:, k]) for k in range(3)])
    Bs = np.column_stack([np.interp(s_target, su, B[:, k]) for k in range(3)])
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    Bs /= np.linalg.norm(Bs, axis=1, keepdims=True)
    return P0, Cs, cth * Ns + sth * Bs


def chord_arc_displacements(geom, r_target):
    """``d = (Cs - P0) + r*e`` with ``r`` scalar or per node (M,)."""
    P0, Cs, e = geom
    r = np.asarray(r_target, float)
    if r.ndim == 0:
        return (Cs - P0) + float(r) * e
    return (Cs - P0) + r[:, None] * e


def continuity_groups_affine(geom, r_prev, r_new, n_groups=24):
    """
    Like ``continuity_groups`` but for straight delivery, where ``d(r)`` is
    affine and not proportional: the exact initial amplitude does not exist.
    The least-squares value

        a0 = (d_new . d_prev) / |d_new|^2

    which minimises ``|a0*d_new - d_prev|`` is used, and the nodes are grouped
    into ``n_groups`` classes so the number of amplitudes does not explode.

    Returns ``(groups, max_residual_mm)`` with ``groups`` a list of
    ``(a0, indices)``. The residual must be CHECKED: it is the displacement
    jump imposed at the start of the step.
    """
    d_new = chord_arc_displacements(geom, r_new)
    d_prev = chord_arc_displacements(geom, r_prev)
    num = np.einsum("ij,ij->i", d_new, d_prev)
    den = np.einsum("ij,ij->i", d_new, d_new)
    a0 = np.where(den > 1e-20, num / np.maximum(den, 1e-20), 1.0)
    a0 = np.clip(a0, 0.0, 1.0)

    # group so as not to generate one amplitude per node
    lo, hi = float(a0.min()), float(a0.max())
    if hi - lo < 1e-9:
        groups = [(round(float(a0[0]), 9), list(range(len(a0))))]
    else:
        edges = np.linspace(lo, hi, n_groups + 1)
        idx = np.clip(np.digitize(a0, edges[1:-1]), 0, n_groups - 1)
        groups = []
        for g in range(n_groups):
            sel = np.where(idx == g)[0]
            if len(sel):
                groups.append((round(float(a0[sel].mean()), 9), sel.tolist()))
    resid = 0.0
    for a, sel in groups:
        resid = max(resid, float(np.abs(a * d_new[sel] - d_prev[sel]).max()))
    return groups, resid


def compute_node_displacements(sheath, R, mid, cl_pts, radii_target):
    """
    GLOBAL (M,3) displacements of the layer-1 nodes of ``sheath``, one per
    requested target radius.

    Parameters
    ----------
    sheath       : dict from ``catheter_py.build_sheath`` (coords1, theta1, radius)
    R            : (3,3) landing-zone matrix, local +Z -> axis
    mid          : (3,) midpoint of the landing zone (global)
    cl_pts       : (N,3) true-lumen centerline, global coordinates
    radii_target : float or sequence of floats (mm from the cylinder centre)

    Returns
    -------
    (M,3) if ``radii_target`` is a scalar, otherwise a list of (M,3).
    """
    scalar = np.isscalar(radii_target)
    targets = [float(radii_target)] if scalar else [float(r) for r in radii_target]

    R = np.asarray(R, float)
    mid = np.asarray(mid, float)
    cl_pts = np.asarray(cl_pts, float)
    coords1_loc = np.asarray(sheath["coords1"], float)
    theta = np.asarray(sheath["theta1"], float)
    z_loc = coords1_loc[:, 2]
    R_sheath = float(sheath["radius"])

    P0 = (R @ coords1_loc.T).T + mid                     # initial global nodes
    cth = np.cos(theta)[:, None]
    sth = np.sin(theta)[:, None]

    L_cath = float(z_loc.max() - z_loc.min())
    if L_cath < 1e-9 or len(cl_pts) < 3:
        # degenerate case: fall back to radial motion around the chord
        radial = np.column_stack([np.cos(theta), np.sin(theta),
                                  np.zeros_like(theta)])
        out = [(R @ ((r - R_sheath) * radial).T).T for r in targets]
        return out[0] if scalar else out

    C, su = _resample_centerline_window(cl_pts, mid, 0.5 * L_cath, n=400)
    _, N, B = _parallel_transport_frame(C, axis_hint=R[:, 0])

    # continuous arc length per node (linear interpolation, not snapping)
    f = (z_loc - z_loc.min()) / L_cath
    s_target = su[0] + f * (su[-1] - su[0])
    Cs = np.column_stack([np.interp(s_target, su, C[:, k]) for k in range(3)])
    Ns = np.column_stack([np.interp(s_target, su, N[:, k]) for k in range(3)])
    Bs = np.column_stack([np.interp(s_target, su, B[:, k]) for k in range(3)])
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    Bs /= np.linalg.norm(Bs, axis=1, keepdims=True)

    out = [Cs + r * (cth * Ns + sth * Bs) - P0 for r in targets]
    return out[0] if scalar else out


# ═════════════════════════════════════════════════════════════════════════════
# PROGRESSIVE BAND-BY-BAND RELEASE
# ═════════════════════════════════════════════════════════════════════════════

def node_open_phase(sheath, n_phases, direction="distal"):
    """
    For every layer-1 node, the release phase (1..n_phases) in which it starts
    opening. The nodes are grouped into ``n_phases`` axial bands by ring
    index: with ``direction="distal"`` the distal band (local +Z end) opens
    first, with ``"proximal"`` the proximal one.
    """
    n_phases = max(1, int(n_phases))
    ring = np.asarray(sheath["ring1"], int)
    n_long = int(sheath["n_long"])
    frac = ring / max(n_long, 1)
    band = np.minimum((frac * n_phases).astype(int), n_phases - 1)
    if direction == "proximal":
        return band + 1
    return n_phases - band


def release_phase_radii(sheath, r_closed, r_open, n_phases, direction="distal"):
    """
    List of ``n_phases`` (M,) arrays of TARGET RADIUS per node: in phase k the
    bands already open are at ``r_open``, those still closed at ``r_closed``.

    Radius version of ``release_phase_displacements``: working on radii (not
    vectors) is what lets every step have an amplitude that starts from the
    value of the previous phase instead of from zero.
    """
    n_phases = max(1, int(n_phases))
    open_phase = node_open_phase(sheath, n_phases, direction)
    M = int(sheath["n_per_layer"])
    out = []
    for k in range(1, n_phases + 1):
        r = np.full(M, float(r_closed))
        r[open_phase <= k] = float(r_open)
        out.append(r)
    return out


def release_phase_displacements(sheath, d_closed, d_open, n_phases,
                                direction="distal"):
    """
    List of ``n_phases`` (M,3) arrays: in phase k the bands already open use
    ``d_open``, those still closed stay at ``d_closed``. The last phase is
    the complete release.
    """
    n_phases = max(1, int(n_phases))
    open_phase = node_open_phase(sheath, n_phases, direction)
    out = []
    for k in range(1, n_phases + 1):
        opened = (open_phase <= k)[:, None]
        out.append(np.where(opened, d_open, d_closed))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# PHASE PLAN (NEW_TASK specification)
# ═════════════════════════════════════════════════════════════════════════════

def plan_deployment_phases(system, R, mid, cl_pts, min_diameter_mm, cfg,
                           anchor=None):
    """
    Build the whole deployment plan according to the specification.

    STANDARD CASE (``min_diameter_mm >= reduced_threshold_mm``, default 10 mm)
        1. ``Crimp``      : the sheath (with the device inside) crimps down to
                            ``crimp_pct`` (default 90%) of the minimum
                            true-lumen diameter;
        2. ``Release-k``  : progressive band-by-band release.

    REDUCED CASE (``min_diameter_mm < reduced_threshold_mm``)
        1. ``Crimp``      : BOTH sheaths crimp to 90% of the minimum true-lumen
                            diameter;
        2. ``PreExpand``  : the OUTER sheath expands up to
                            ``reduced_threshold_mm`` (10 mm) dilating the true
                            lumen; the INNER one stays crimped on the device;
        3. ``Release-k``  : from here on the standard workflow (progressive
                            release of both sheaths).

    Returns a dict:
        case          : "standard" | "reduced"
        r_crimp       : crimping radius (mm)
        r_pre         : pre-expansion radius (mm) or None
        r_release     : {role: release radius}
        phases        : list of dicts
                        {name, amplitude, kind, disp: {role: (M,3)}}
    """
    thr = float(cfg.get("reduced_threshold_mm", 10.0))
    crimp_pct = float(cfg.get("crimp_pct", 0.90))
    rel_factor = float(cfg.get("release_factor", 1.20))
    n_phases = max(1, int(cfg.get("release_phases", 3)))
    direction = cfg.get("release_direction", "distal")

    outer = system["sheaths"][1] if system["dual"] else None

    d_min = float(min_diameter_mm)
    r_crimp = 0.5 * crimp_pct * d_min

    # [v4] explicit delivery profile (French): 1 Fr = 1/3 mm of DIAMETER. It
    # takes precedence over crimp_pct, which crimps only "as much as needed to
    # pass" and leaves the device too wide to clear the flap (measured: the
    # flap comes within 1.5 mm of the centerline, so r < ~3 mm is needed).
    fr = cfg.get("delivery_profile_fr")
    if fr:
        r_crimp = float(fr) / 3.0 / 2.0
    reduced = d_min < thr
    r_pre = 0.5 * thr if reduced else None

    # Crimping cannot go below the radius the device can physically be
    # compressed to (in a nearly occluded true lumen 90% of the diameter would
    # give a 1-2 mm target radius, unreachable for an endograft): below this
    # floor the deck would generate penetrations Abaqus/Explicit cannot
    # resolve.
    r_crimp_floor = float(cfg.get("r_crimp_min_mm", 0.0) or 0.0)
    r_crimp_clamped = False
    if r_crimp_floor > 0.0 and r_crimp < r_crimp_floor:
        r_crimp = r_crimp_floor
        r_crimp_clamped = True

    # gap between the two sheaths: crimping them to the SAME radius would make
    # them coincident and the general contact would chatter.
    gap = float(cfg.get("cath_outer_gap_mm", 1.0))
    r_crimp_by_role = {"inner": r_crimp, "outer": r_crimp + gap}
    # [REDUCED case, fix 23 Nov 2026] the OUTER sheath has no contact with the device nor with the inner sheath (module_04 includes only
    # CONTACTCATETER* <-> device), so it does not need the gap: it starts INSIDE the narrowest true lumen, at `reduced_outer_crimp_pct`
    # (default 0.8) of its radius, and pre-expands to r_pre pressing on the wall from the PreExpand step on (deck_steps.
    # contact_schedule_from_meta). Before this fix it started at r_crimp + gap = r_pre (24 Fr: 4.0 + 1.0 = 5.0), PreExpand did nothing
    # and the vessel contacts of the whole device came in together at the first increment of Release (case C, run: dt 1e-14 s).
    # reduced <=> d_min < thr, so 0.5 * pct * d_min < r_pre = 0.5 * thr for pct <= 1.
    if reduced:
        r_crimp_by_role["outer"] = 0.5 * float(cfg.get("reduced_outer_crimp_pct", 0.8)) * d_min

    # The device can arrive ALREADY CRIMPED from stage A (Endograft_Precrimp
    # library, see ``pipeline.device_library``). In that case the sheath was
    # built at the crimped radius and there is NO crimping phase to do: the
    # release starts right away. The opening radius, however, cannot be sized
    # on the sheath radius (small by then, ~4 mm): it must exceed the NOMINAL
    # radius of the device, otherwise the sheath would keep squeezing it and
    # the device would never expand.
    prestate = str(cfg.get("device_prestate", "expanded")).lower()
    precrimped = prestate == "crimped"
    r_nom = cfg.get("device_nominal_radius_mm")
    if precrimped and not r_nom:
        raise ValueError(
            "device_prestate='crimped' requires device_nominal_radius_mm "
            "(radius of the expanded device): it sizes the release radius of "
            "the sheath.")

    if precrimped:
        r_release = {sh["role"]: rel_factor * float(r_nom)
                     for sh in system["sheaths"]}
    else:
        r_release = {sh["role"]: rel_factor * sh["radius"]
                     for sh in system["sheaths"]}

    # --- radial frame on the arc, sheath by sheath ---------------------------
    # The plan works in TARGET RADII per node, not in displacement vectors:
    # with the sheath baked onto the arc the displacement is (r - R_sheath)*e,
    # so any two phases are proportional and a scalar amplitude interpolates
    # exactly between them (see arc_frame).
    # [v4] STRAIGHT delivery: the sheath is built on the chord and the bending
    # is imposed by the BCs.
    straight = bool(cfg.get("straight_delivery", False))
    geoms = ({sh["role"]: chord_arc_geometry(sh, R, mid, cl_pts, anchor=anchor)
              for sh in system["sheaths"]} if straight else None)
    # radial unit vector around the CHORD: needed by the straight Crimp, which
    # stays proportional (d = (r - R_s)*e_chord) and therefore exact with
    # displacement BCs and group continuity.
    frames_chord = None
    if straight:
        Rm = np.asarray(R, float)
        frames_chord = {}
        for sh in system["sheaths"]:
            th = np.asarray(sh["theta1"], float)
            radial = np.column_stack([np.cos(th), np.sin(th), np.zeros_like(th)])
            frames_chord[sh["role"]] = (Rm @ radial.T).T

    frames = {sh["role"]: arc_frame(sh, R, mid, cl_pts)[1]
              for sh in system["sheaths"]}
    R_sheath = {sh["role"]: float(sh["radius"]) for sh in system["sheaths"]}
    M_of = {sh["role"]: int(sh["n_per_layer"]) for sh in system["sheaths"]}

    def const_r(role, value):
        return np.full(M_of[role], float(value))

    # starting radius of every sheath (as-built configuration)
    r_start = {role: const_r(role, R_sheath[role]) for role in R_sheath}
    # with an already crimped device the sheath stays where it is until release
    r_held = ({role: const_r(role, R_sheath[role]) for role in R_sheath}
              if precrimped
              else {role: const_r(role, r_crimp_by_role[role])
                    for role in R_sheath})

    phases = []

    # [1] crimping ----------------------------------------------------------
    # With straight delivery crimping and bending are two SEPARATE steps
    # (the maintainer's specification):
    #   Crimp : compression to the catheter diameter while staying STRAIGHT
    #   Bend  : the catheter is bent onto the centerline, radius unchanged
    # This way the Crimp step can be SKIPPED when the device arrives already
    # crimped from a pre-crimp .inp (with its prestress state): then only the
    # Bend remains. See deployment_core.device_prestate.
    if not precrimped:
        phases.append(dict(
            name="Crimp", amplitude="AMP-CRIMP", kind="crimp",
            r={role: r_held[role].copy() for role in r_held},
            target_mm=r_crimp,
        ))
    if straight:
        phases.append(dict(
            name="Bend", amplitude="AMP-BEND", kind="bend",
            r={role: r_held[role].copy() for role in r_held},
            target_mm=r_crimp,
        ))

    # [2] pre-expansion (reduced case only) -------------------------------
    if reduced:
        if outer is None:
            raise ValueError(
                "Reduced case (minimum true-lumen diameter "
                f"{d_min:.2f} mm < {thr:.1f} mm) but the catheter set has a "
                "single sheath: build the system with r_outer "
                "(build_catheter_system).")
        r_held["outer"] = const_r("outer", r_pre)
        phases.append(dict(
            name="PreExpand", amplitude="AMP-PREEXP", kind="preexpand",
            r={role: r_held[role].copy() for role in r_held},
            target_mm=r_pre,
        ))

    # [3] progressive release ----------------------------------------------
    per_role_phases = {
        sh["role"]: release_phase_radii(
            sh, float(r_held[sh["role"]][0]), r_release[sh["role"]],
            n_phases, direction)
        for sh in system["sheaths"]
    }
    for k in range(n_phases):
        name = "Release" if n_phases == 1 else f"Release-{k + 1}"
        amp = "AMP-RELEASE" if n_phases == 1 else f"AMP-RELEASE-{k + 1}"
        phases.append(dict(
            name=name, amplitude=amp, kind="release",
            r={role: per_role_phases[role][k] for role in per_role_phases},
            target_mm=max(r_release.values()),
        ))

    # displacements derived from the radii (convenience for vector users)
    for ph in phases:
        if straight:
            ph["disp"] = {role: chord_arc_displacements(geoms[role],
                                                        ph["r"][role])
                          for role in ph["r"]}
        else:
            ph["disp"] = {role: radial_displacements(frames[role],
                                                     R_sheath[role],
                                                     ph["r"][role])
                          for role in ph["r"]}

    return dict(
        case="reduced" if reduced else "standard",
        min_diameter_mm=d_min,
        threshold_mm=thr,
        r_crimp=r_crimp, r_crimp_by_role=r_crimp_by_role,
        r_crimp_clamped=r_crimp_clamped, r_crimp_floor=r_crimp_floor,
        r_pre=r_pre, r_release=r_release,
        release_phases=n_phases, release_direction=direction,
        # continuous-front release (velocity BCs only, i.e. straight
        # delivery): None = whole band with a single amplitude
        release_peel_window=(cfg.get("release_peel_window") if straight else None),
        device_prestate=prestate, precrimped=precrimped,
        r_start=r_start, R_sheath=R_sheath, frames=frames,
        straight=straight, geoms=geoms, frames_chord=frames_chord,
        phases=phases,
    )


# ═════════════════════════════════════════════════════════════════════════════
# *Boundary TEXT
# ═════════════════════════════════════════════════════════════════════════════

def continuity_groups(R_sheath, r_prev, r_new, tol=1e-9):
    """
    Group the nodes by AMPLITUDE RATIO ``a0 = (r_prev - R)/(r_new - R)``.

    It gives every step an amplitude that starts from the value of the
    previous phase. With ``*Boundary, type=DISPLACEMENT`` the imposed
    displacement is ``amplitude(t) * value``: a SMOOTH STEP 0->1 amplitude is
    ZERO at the start of the step, so it brings the node back to the INITIAL
    configuration. In the pre-crimp job this made the sheath snap from the
    crimped radius (3.49 mm) back to the nominal one (14.52 mm) at the start of
    the Hold step: kinetic energy from 2.5 to 6.7e7 in 0.6 ms, with the graft
    membrane giving way first. The same held for every release step.

    Emitting one block per group with amplitude ``a0 -> 1`` the trajectory is
    continuous by construction: at t=0 of the step it is ``a0*d_new = d_prev``.

    Returns a list of ``(a0, node_indices)`` (0-based indices in layer 1).
    """
    r_prev = np.asarray(r_prev, float)
    r_new = np.asarray(r_new, float)
    den = r_new - float(R_sheath)
    a0 = np.ones_like(den)
    moving = np.abs(den) > tol
    a0[moving] = (r_prev[moving] - float(R_sheath)) / den[moving]
    # nodes that do not move stay where they are: constant amplitude 1
    groups = {}
    for i, v in enumerate(a0):
        groups.setdefault(round(float(v), 9), []).append(i)
    return sorted(groups.items(), key=lambda kv: kv[0])


def phase_boundary_blocks(system, plan, phase, prev_r, instance="CATH-1"):
    """
    ``*Boundary`` + ``*Amplitude`` blocks of a phase, with exact continuity
    with respect to the previous phase.

    Returns ``(amp_lines, bc_lines)``: the amplitude definitions and the
    constraint blocks, already as lists of lines.
    """
    amp_lines, bc_lines = [], []
    base = phase["amplitude"]
    n_amp = 0
    straight = bool(plan.get("straight"))
    phase["continuity_residual_mm"] = 0.0
    for sh in system["sheaths"]:
        role = sh["role"]
        if role not in phase["r"]:
            continue
        R_s = plan["R_sheath"][role]
        e = plan["frames"][role]
        r_new = np.asarray(phase["r"][role], float)
        r_old = np.asarray(prev_r[role], float)
        if straight:
            # STRAIGHT crimp: radial motion around the CHORD, proportional in
            # (r - R_s) as in the arc-baked case -> group continuity stays
            # exact. Bending is a step of its own (kind="bend"), with velocity
            # BCs.
            e_ch = plan["frames_chord"][role]
            d_new = radial_displacements(e_ch, R_s, r_new)
            groups = continuity_groups(R_s, r_old, r_new)
        else:
            d_new = radial_displacements(e, R_s, r_new)
            groups = continuity_groups(R_s, r_old, r_new)
        M = int(sh["n_per_layer"])
        off = int(sh["node_offset"])
        for a0, idx in groups:
            n_amp += 1
            amp = f"{base}-{n_amp}" if (n_amp > 1 or len(system["sheaths"]) > 1) \
                else base
            amp_lines.append(f"*Amplitude, name={amp}, definition=SMOOTH STEP")
            amp_lines.append(f"0., {a0:.6f}, __TTOT__, 1.")
            bc_lines.append(f"*Boundary, type=DISPLACEMENT, op=NEW, "
                            f"amplitude={amp}")
            for i in idx:
                dx, dy, dz = d_new[i]
                for lay in (0, M):
                    nid = off + lay + i + 1
                    bc_lines.append(f"{instance}.{nid}, 1, 1, {dx:.6f}")
                    bc_lines.append(f"{instance}.{nid}, 2, 2, {dy:.6f}")
                    bc_lines.append(f"{instance}.{nid}, 3, 3, {dz:.6f}")
    return amp_lines, bc_lines


#: Fraction of the step used for the ramp up/down of the velocity. With a
#: trapezoid the integral of the amplitude is exactly t_tot, so the net
#: displacement is exactly the intended one; the ramps avoid the acceleration
#: jump at the start/end of the step.
VEL_RAMP_FRAC = 0.10


def velocity_amplitude_lines(name, t_tot, ramp=VEL_RAMP_FRAC):
    """
    Trapezoidal ``*Amplitude`` with UNIT MEAN over the step of length ``t_tot``.

    With height ``A = 1/(1-ramp)`` and ramps of length ``ramp*t``:
        integral = A * (1-ramp) * t = t
    so ``v = delta/t`` integrated gives exactly ``delta``.
    """
    A = 1.0 / (1.0 - float(ramp))
    t = float(t_tot)
    t1, t2 = float(ramp) * t, (1.0 - float(ramp)) * t
    return [
        f"*Amplitude, name={name}, definition=TABULAR",
        f"0., 0., {t1:.8g}, {A:.6f}, {t2:.8g}, {A:.6f}, {t:.8g}, 0.",
    ]


def phase_velocity_blocks(system, plan, phase, prev_r, t_tot,
                          instance="CATH-1", amp_name=None):
    """
    ``*Boundary, type=VELOCITY`` blocks of a phase.

    Why velocity and not displacement
    ---------------------------------
    With STRAIGHT delivery the total displacement is ``d(r) = (Cs - P0) + r*e``:
    affine in ``r``, so two phases are not parallel vectors and no scalar
    amplitude can blend them (measured: ~13 mm jump imposed at the start of
    every release step).

    VELOCITY BCs do not reference the initial configuration: the sheath starts
    from where it is and moves radially. No position jump, by construction.
    The bending term no longer appears: after the first step the sheath is
    already on the arc and the residual motion is purely radial.

        v_i = (r_new_i - r_prev_i) / t * e_i

    Nodes that must not open in this phase get v = 0 and stay still. A single
    amplitude (unit-mean trapezoid) is enough for all of them: the differences
    are in the values.
    """
    amp = amp_name or phase["amplitude"]
    t = float(t_tot)
    peel = plan.get("release_peel_window")
    if phase.get("kind") == "release" and peel:
        return _peel_velocity_blocks(system, plan, phase, prev_r, t, float(peel),
                                     instance=instance, amp=amp)
    amp_lines = velocity_amplitude_lines(amp, t)
    bc_lines = [f"*Boundary, type=VELOCITY, op=NEW, amplitude={amp}"]

    straight = bool(plan.get("straight"))
    for sh in system["sheaths"]:
        role = sh["role"]
        if role not in phase["r"]:
            continue
        r_new = np.asarray(phase["r"][role], float)
        r_old = np.asarray(prev_r[role], float)
        if phase.get("kind") == "bend":
            # BEND: the radius does not change, the POSITION does - from the
            # chord (where the straight crimp left the sheath) to the arc of the
            # centerline, with the radius unchanged.
            geom = plan["geoms"][role]
            P_arc = chord_arc_displacements(geom, r_new)          # from the chord P0
            e_ch = plan["frames_chord"][role]
            P_chord = radial_displacements(e_ch, float(sh["radius"]), r_new)
            D = P_arc - P_chord
        else:
            # v = delta_r / t * e  (the trapezoidal amplitude has mean 1, so the
            # time integral gives back exactly delta_r)
            e = (plan["geoms"][role][2] if straight else plan["frames"][role])
            D = (r_new - r_old)[:, None] * np.asarray(e, float)
        V = D / t
        M = int(sh["n_per_layer"])
        off = int(sh["node_offset"])
        for i in range(M):
            vx, vy, vz = V[i]
            for lay in (0, M):
                nid = off + lay + i + 1
                bc_lines.append(f"{instance}.{nid}, 1, 1, {vx:.6f}")
                bc_lines.append(f"{instance}.{nid}, 2, 2, {vy:.6f}")
                bc_lines.append(f"{instance}.{nid}, 3, 3, {vz:.6f}")
    return amp_lines, bc_lines


def peel_ring_windows(rings, t_tot, window_frac, direction="distal"):
    """
    Opening time window ``(t_start, t_end)`` for every ring.

    Rings open one after the other in release order (``distal``: decreasing
    ring index, i.e. from the local +Z end), each one in
    ``window_frac * t_tot``; the starts are evenly spaced over
    ``(1 - window_frac) * t_tot``. With ``window_frac`` larger than the step
    between two starts the windows overlap: at any instant several rings are
    half open and the sheath radius decreases continuously from the open
    stretch to the closed one, instead of the step of a whole band.
    """
    rings = sorted(set(int(r) for r in rings), reverse=(direction != "proximal"))
    tw = float(window_frac) * float(t_tot)
    n = len(rings)
    starts = (np.linspace(0.0, float(t_tot) - tw, n) if n > 1 else np.zeros(1))
    return {r: (float(s), float(s) + tw) for r, s in zip(rings, starts)}


def peel_amplitude_lines(name, t0, t1, t_tot, ramp=VEL_RAMP_FRAC):
    """UNIT-MEAN trapezoid on the window ``[t0, t1]``, zero outside."""
    w = t1 - t0
    A = 1.0 / (1.0 - float(ramp))
    pts = []
    if t0 > 0.0:
        pts += [(0.0, 0.0)]
    pts += [(t0, 0.0), (t0 + ramp * w, A), (t1 - ramp * w, A), (t1, 0.0)]
    if t1 < t_tot * (1.0 - 1e-12):
        pts += [(float(t_tot), 0.0)]
    # Abaqus accepts at most 8 values (4 time, amplitude pairs) per line of
    # *Amplitude, definition=TABULAR: with 5-6 pairs on a line the
    # case A v7 deck was rejected by the pre-processor (41 errors)
    lines = [f"*Amplitude, name={name}, definition=TABULAR"]
    for k in range(0, len(pts), 4):
        lines.append(", ".join(f"{a:.8g}, {b:.6f}" for a, b in pts[k:k + 4]))
    return lines


def _peel_velocity_blocks(system, plan, phase, prev_r, t, window_frac,
                          instance="CATH-1", amp="AMP-RELEASE"):
    """
    CONTINUOUS-FRONT release: like ``phase_velocity_blocks`` but every ring of
    the band opening in this phase has its own amplitude, shifted in time (see
    ``peel_ring_windows``).

    Why: with a single amplitude the whole band (a third of the sheath,
    ~55 mm on the GORE 40-40-150) went from 8.5 to 24 mm of radius in one go,
    with a sharp step at the boundary with the closed band. That is the
    instant in which the device, already at the limit of the true lumen,
    receives the most abrupt load (patient case A v6: failure at 1.5 ms of
    the first release). Here the sheath peels off ring by ring, as in the real
    device.

    The final displacement of every node is the same: the velocity is
    ``delta_r / t_window`` and the amplitude has unit mean over the window.
    """
    direction = plan.get("release_direction", "distal")
    straight = bool(plan.get("straight"))
    amp_lines = []
    hold_lines = [f"*Boundary, type=VELOCITY, op=NEW, amplitude={amp}-HOLD"]
    amp_lines += [f"*Amplitude, name={amp}-HOLD, definition=TABULAR",
                  f"0., 0., {t:.8g}, 0."]
    ring_blocks = []
    for sh in system["sheaths"]:
        role = sh["role"]
        if role not in phase["r"]:
            continue
        r_new = np.asarray(phase["r"][role], float)
        r_old = np.asarray(prev_r[role], float)
        e = (plan["geoms"][role][2] if straight else plan["frames"][role])
        D = (r_new - r_old)[:, None] * np.asarray(e, float)
        ring = np.asarray(sh["ring1"], int)
        M = int(sh["n_per_layer"])
        off = int(sh["node_offset"])
        moving = np.abs(r_new - r_old) > 1e-9
        windows = peel_ring_windows(ring[moving], t, window_frac, direction)

        def node_lines(i, V):
            out = []
            for lay in (0, M):
                nid = off + lay + i + 1
                out += [f"{instance}.{nid}, 1, 1, {V[0]:.6f}",
                        f"{instance}.{nid}, 2, 2, {V[1]:.6f}",
                        f"{instance}.{nid}, 3, 3, {V[2]:.6f}"]
            return out

        for i in np.where(~moving)[0]:
            hold_lines += node_lines(i, (0.0, 0.0, 0.0))
        for r, (t0, t1) in windows.items():
            name = f"{amp}-{role.upper()}-R{r}"
            amp_lines += peel_amplitude_lines(name, t0, t1, t)
            lines = [f"*Boundary, type=VELOCITY, op=NEW, amplitude={name}"]
            for i in np.where(moving & (ring == r))[0]:
                lines += node_lines(i, D[i] / (t1 - t0))
            ring_blocks += lines
    bc_lines = (hold_lines if len(hold_lines) > 1 else []) + ring_blocks
    return amp_lines, bc_lines


def boundary_block(system, disp_by_role, instance="CATH-1",
                   amplitude="AMP-CRIMP", op="NEW"):
    """
    ``*Boundary`` block with 3 DOFs per node, for all the sheaths present in
    ``disp_by_role``. The two layers of every sheath receive the same value.

    The node ids are those of the Part (``node_offset`` included), qualified
    with the instance name.
    """
    L = [f"*Boundary, type=DISPLACEMENT, op={op}, amplitude={amplitude}"]
    for sh in system["sheaths"]:
        role = sh["role"]
        if role not in disp_by_role:
            continue
        disp = np.asarray(disp_by_role[role], float)
        M = sh["n_per_layer"]
        off = sh["node_offset"]
        for i in range(M):
            dx, dy, dz = disp[i]
            for lay in (0, M):
                nid = off + lay + i + 1
                L.append(f"{instance}.{nid}, 1, 1, {dx:.6f}")
                L.append(f"{instance}.{nid}, 2, 2, {dy:.6f}")
                L.append(f"{instance}.{nid}, 3, 3, {dz:.6f}")
    return "\n".join(L)


# ═════════════════════════════════════════════════════════════════════════════
# NON-REGRESSION
# ═════════════════════════════════════════════════════════════════════════════

def verify_bend_regression(sheath, R, mid, tol_mm=1e-6):
    """
    On a STRAIGHT centerline aligned with the landing-zone axis, the
    bend-aware displacements must coincide with the radial ones around the
    chord within ``tol_mm``. Returns ``(ok, max_diff_mm)``.
    """
    R = np.asarray(R, float)
    mid = np.asarray(mid, float)
    axis = R[:, 2]
    z_loc = np.asarray(sheath["coords1"], float)[:, 2]
    L_cath = float(z_loc.max() - z_loc.min())
    s = np.linspace(-0.75 * L_cath, 0.75 * L_cath, 200)
    cl_pts = mid[None, :] + s[:, None] * axis[None, :]

    r_crimp = 0.6 * sheath["radius"]
    r_release = 1.2 * sheath["radius"]
    d_bend = compute_node_displacements(sheath, R, mid, cl_pts,
                                        [r_crimp, r_release])

    theta = np.asarray(sheath["theta1"], float)
    radial = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    legacy = [(R @ ((r - sheath["radius"]) * radial).T).T
              for r in (r_crimp, r_release)]

    max_diff = float(max(np.abs(d_bend[i] - legacy[i]).max() for i in range(2)))
    return max_diff <= tol_mm, max_diff


if __name__ == "__main__":
    import catheter_py as cp

    sysd = cp.build_catheter_system(r_inner=10.0, length=90.0,
                                    n_circ=16, n_long=10)
    R = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    from lz_geometry import rotation_z_to_axis
    R = rotation_z_to_axis(np.array([0.3, -0.2, 0.9]))
    mid = np.array([12.0, -5.0, 40.0])
    ok, diff = verify_bend_regression(sysd["sheaths"][0], R, mid)
    print(f"[crimp_bc] non-regression on a straight centerline: "
          f"{'OK' if ok else 'FAIL'} (max diff {diff:.3e} mm)")
