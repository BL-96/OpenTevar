#!/usr/bin/env python3
"""
lz_geometry.py
==============
Geometry of the LANDING ZONE for the TEVAR deployment *without* a Fortran
subroutine.

Takes over the role that, together, had:
  * ``module_01_compute_transform``  (tthz/tthy rotation that brought the mesh
    frame into the frame of the catheter built at the origin)
  * ``vdisp_generator``              (P/A/C/B/K path rebuilt in Fortran)

New logic (ported from ``ANEURYSM/Python_LB/aneurysm_pipe/transforms.py``,
points 1-3 of the NEW_TASK specification):

  1. read the TRUE LUMEN centerline (with the inscribed-sphere radii);
  2. the user/GUI picks the PROXIMAL and the DISTAL implant point;
  3. the proximal->distal segment defines AXIS and POSITION of the catheter:
     the catheter is built locally (axis +Z, centred on the origin) and
     "baked" into global coordinates with ``bake_points``.

No transformation is applied to the aorta any more: the patient mesh stays in
its CT frame and catheter/device are brought onto it. This is what makes the
flow multi-patient (there is no "special" frame left to match between mesh and
path).
"""

from pathlib import Path

import numpy as np

RADIUS_ARRAY_NAMES = (
    "MaximumInscribedSphereRadius",
    "MaximumInscribedSphereRadius_",
    "Radius",
    "radius",
)


# ═════════════════════════════════════════════════════════════════════════════
# I/O CENTERLINE
# ═════════════════════════════════════════════════════════════════════════════

def load_centerline_with_radii(path):
    """
    Read a centerline and return ``(pts[N,3], radii[N] | None)``.

    Supports .vtp (VMTK PolyData), .csv (x,y,z[,r]) and .npy.
    For the .vtp the points are reordered following the LINES connectivity:
    a clip in ParaView can leave the point array shuffled, and without the
    reordering the landing-zone axis would be random.
    (Same fix already present in ``module_01_compute_transform``.)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Centerline not found: {path}")
    ext = p.suffix.lower()

    if ext == ".vtp":
        import pyvista as pv
        cl = pv.read(str(p))
        pts = np.asarray(cl.points, float)
        radii = None
        for nm in RADIUS_ARRAY_NAMES:
            if nm in cl.point_data:
                radii = np.asarray(cl.point_data[nm], float).ravel()
                break
        order = _line_order(cl, len(pts))
        if order is not None:
            # keep the original direction of the array: index 0 stays on the
            # proximal ostium, as the GUI expects.
            if (np.linalg.norm(pts[order][0] - pts[0])
                    > np.linalg.norm(pts[order][-1] - pts[0])):
                order = order[::-1]
            pts = pts[order]
            if radii is not None:
                radii = radii[order]
    elif ext == ".csv":
        arr = np.genfromtxt(str(p), delimiter=",")
        arr = arr.reshape(-1, arr.shape[-1] if arr.ndim > 1 else 3)
        pts = arr[:, :3].astype(float)
        radii = arr[:, 3].astype(float) if arr.shape[1] >= 4 else None
    elif ext in (".npy", ".npz"):
        arr = np.load(str(p))
        arr = arr.reshape(-1, arr.shape[-1] if arr.ndim > 1 else 3)
        pts = arr[:, :3].astype(float)
        radii = arr[:, 3].astype(float) if arr.shape[1] >= 4 else None
    else:
        raise ValueError(f"Unsupported centerline format: {ext}")

    pts, radii = _drop_duplicate_points(pts, radii)
    return pts, radii


def _line_order(polydata, n_pts):
    """Point indices in the order given by LINES (None if not applicable)."""
    try:
        ln = np.asarray(polydata.lines).ravel()
    except Exception:
        return None
    if ln.size == 0:
        return None
    # a single polyline covering all the points: [n, i0, i1, ... i(n-1)]
    if polydata.n_lines == 1 and ln.size == n_pts + 1 and int(ln[0]) == n_pts:
        return ln[1:].astype(int)
    return None


def _drop_duplicate_points(pts, radii):
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0.0, axis=1)]
    return pts[keep], (radii[keep] if radii is not None else None)


def arclength(pts):
    """Cumulative arc length (mm) of the polyline points."""
    seg = np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


# ═════════════════════════════════════════════════════════════════════════════
# LOCAL -> GLOBAL FRAME
# ═════════════════════════════════════════════════════════════════════════════

def rotation_z_to_axis(axis):
    """
    3x3 matrix mapping the local unit vector +Z onto the global unit vector
    ``axis``. Builds an orthonormal triad (e1, e2, axis) as columns.
    """
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, a) * a
    e1 /= max(np.linalg.norm(e1), 1e-12)
    e2 = np.cross(a, e1)
    return np.column_stack([e1, e2, a])


def bake_points(coords_local, R, translation):
    """p_glob = R @ p_loc + t on an (N,3) array."""
    coords_local = np.asarray(coords_local, float)
    return (R @ coords_local.T).T + np.asarray(translation, float)


def bake_vectors(vecs_local, R):
    """v_glob = R @ v_loc (no translation: these are displacements)."""
    vecs_local = np.asarray(vecs_local, float)
    return (R @ vecs_local.T).T


# ═════════════════════════════════════════════════════════════════════════════
# LANDING ZONE
# ═════════════════════════════════════════════════════════════════════════════

def landing_zone(centerline, radii, id_start, id_end, delta=3):
    """
    Landing-zone parameters from the two chosen indices.

    Returns a dict with:
        p_start, p_end : proximal and distal points (3,)
        mid            : midpoint (3,)
        axis           : unit vector p_start -> p_end
        seg_length     : Euclidean distance between the two points (mm)
        min_radius     : minimum lumen radius on the segment widened by +-delta
        min_diameter   : 2 * min_radius (None if the centerline has no radii)
        i1, i2         : widened indices used for min_radius
        R              : 3x3 matrix (+Z -> axis)
    """
    centerline = np.asarray(centerline, float)
    N = len(centerline)
    if not (0 <= id_start < N and 0 <= id_end < N):
        raise ValueError(f"id_start/id_end out of range (0..{N - 1})")
    if id_start > id_end:
        id_start, id_end = id_end, id_start

    p_start = centerline[id_start]
    p_end = centerline[id_end]
    axis = p_end - p_start
    seg_length = float(np.linalg.norm(axis))
    if seg_length < 1e-9:
        raise ValueError("The two implant points coincide: pick distinct ones.")
    axis = axis / seg_length
    mid = 0.5 * (p_start + p_end)

    i1 = max(0, id_start - delta)
    i2 = min(N - 1, id_end + delta)
    if radii is not None:
        min_radius = float(np.min(np.asarray(radii, float)[i1:i2 + 1]))
        min_diameter = 2.0 * min_radius
    else:
        min_radius = None
        min_diameter = None

    return dict(
        id_start=int(id_start), id_end=int(id_end),
        p_start=p_start, p_end=p_end, mid=mid, axis=axis,
        seg_length=seg_length,
        min_radius=min_radius, min_diameter=min_diameter,
        i1=int(i1), i2=int(i2), R=rotation_z_to_axis(axis),
    )


def auto_landing_zone(centerline, radii, device_length_mm,
                      device_diameter_mm=None, oversizing_range=(0.05, 0.30),
                      stride=10):
    """
    Automatic landing zone chosen on COMPATIBILITY WITH THE DEVICE, not on
    geometric position.

    Why it exists: the previous rule simply centred on the centerline a
    window as long as the device. On a dissection that is a poor rule - the
    middle of the true-lumen centerline is typically the stretch COLLAPSED by
    the flap. On case A it picked s=188-302 mm, where the true lumen drops
    to 3.89 mm of diameter: the 27.9 mm device was built inside a 3.9 mm
    lumen, at t=0 it penetrated the wall by 6-14 mm over the whole landing
    zone and the run blew up in Step-1.

    Now the centerline is scanned with a window as long as the device and the
    window whose MEDIAN diameter gives an oversizing inside
    ``oversizing_range`` (device/lumen - 1) is chosen, preferring the value
    closest to the centre of the range and discarding the windows whose
    MINIMUM diameter would not accept the device.

    Returns ``(i0, i1, info)``; ``info["ok"]`` says whether a valid candidate
    was found (otherwise it falls back to the widest window available).
    """
    pts = np.asarray(centerline, float)
    s = arclength(pts)
    if radii is None or device_length_mm is None:
        i0 = int(round(0.05 * (len(pts) - 1)))
        return i0, len(pts) - 1, dict(ok=False, reason="radii or device length missing")

    d = 2.0 * np.asarray(radii, float)
    lo, hi = oversizing_range
    target = 0.5 * (lo + hi)

    cands = []
    for i0 in range(0, len(s) - 1, max(1, int(stride))):
        i1 = int(np.searchsorted(s, s[i0] + device_length_mm))
        if i1 >= len(s):
            break
        seg = d[i0:i1 + 1]
        d_med = float(np.median(seg))
        d_min = float(seg.min())
        ovs = (device_diameter_mm / d_med - 1.0) if device_diameter_mm else 0.0
        cands.append((i0, i1, d_min, d_med, ovs))

    if not cands:
        return 0, len(pts) - 1, dict(ok=False, reason="centerline shorter than the device")

    if device_diameter_mm:
        good = [c for c in cands
                if lo <= c[4] <= hi and c[2] >= 0.75 * device_diameter_mm]
        if good:
            best = min(good, key=lambda c: abs(c[4] - target))
            return best[0], best[1], dict(ok=True, d_min=best[2], d_median=best[3],
                                          oversizing=best[4])
    # no compatible stretch: take the widest and flag it
    best = max(cands, key=lambda c: c[2])
    return best[0], best[1], dict(
        ok=False, d_min=best[2], d_median=best[3], oversizing=best[4],
        reason="no stretch with oversizing in the requested range")


def resolve_landing_zone(centerline, radii, spec=None, device_length_mm=None,
                         device_diameter_mm=None, margin_frac=0.05):
    """
    Translate the user's choice into a pair of indices ``(id_start, id_end)``.

    ``spec`` accepts:
        None                      -> automatic (see below)
        (i0, i1)   int            -> direct indices on the centerline
        {"indices": (i0, i1)}     -> same
        {"mm": (s0, s1)}          -> arc lengths in mm from the start
        {"points": (p0, p1)}      -> two 3D points, projected on the centerline

    Automatic: if ``device_length_mm`` is known, ``auto_landing_zone`` picks
    the window; otherwise the whole centerline is used, dropping
    ``margin_frac`` per side (the ends of a VMTK centerline are often noisy).
    """
    pts = np.asarray(centerline, float)
    N = len(pts)
    s = arclength(pts)

    if isinstance(spec, dict):
        if "indices" in spec and spec["indices"] is not None:
            i0, i1 = spec["indices"]
            return int(i0), int(i1)
        if "mm" in spec and spec["mm"] is not None:
            s0, s1 = spec["mm"]
            return int(np.argmin(np.abs(s - s0))), int(np.argmin(np.abs(s - s1)))
        if "points" in spec and spec["points"] is not None:
            p0, p1 = np.asarray(spec["points"], float)
            i0 = int(np.argmin(np.linalg.norm(pts - p0, axis=1)))
            i1 = int(np.argmin(np.linalg.norm(pts - p1, axis=1)))
            return i0, i1
        spec = None

    if spec is not None:
        i0, i1 = spec
        return int(i0), int(i1)

    if device_length_mm and s[-1] > device_length_mm and radii is not None:
        i0, i1, _info = auto_landing_zone(pts, radii, device_length_mm,
                                          device_diameter_mm)
        return i0, i1

    i0 = int(round(margin_frac * (N - 1)))
    i1 = int(round((1.0 - margin_frac) * (N - 1)))
    return i0, max(i1, i0 + 1)


def min_diameter_along(centerline, radii, id_start, id_end, delta=3):
    """Minimum lumen diameter (mm) on the stretch [id_start-delta, id_end+delta]."""
    lz = landing_zone(centerline, radii, id_start, id_end, delta=delta)
    return lz["min_diameter"]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        pts, rad = load_centerline_with_radii(sys.argv[1])
        print(f"points  : {len(pts)}")
        print(f"length  : {arclength(pts)[-1]:.1f} mm")
        if rad is not None:
            print(f"diameter: min {2 * rad.min():.2f} / max {2 * rad.max():.2f} mm")
        else:
            print("WARNING: no radius array in the centerline.")
