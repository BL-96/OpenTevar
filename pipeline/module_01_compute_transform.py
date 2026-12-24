#!/usr/bin/env python3
"""
01_compute_transform.py
=======================
Computes the rigid transform (translation + Z+Y rotations) from the file
of the centerline, following exactly the logic of Deployment_VDISP_path.py.

Reference point: centerline[ref_index] (default=3, as in the original script)

Returns:
    transl  : (3,) translation vector
    tthz    : float rotation angle about Z [degrees]
    tthy    : float rotation angle about Y [degrees]
    R       : (3,3) combined rotation matrix
"""

import numpy as np
from pathlib import Path


def load_centerline(centerline_path: str) -> np.ndarray:
    """
    Loads the centerline from a .vtp (PyVista) or .csv file.
    Returns an (N,3) array of points.
    """
    p = Path(centerline_path)
    if not p.exists():
        raise FileNotFoundError(f"Centerline not found: {centerline_path}")

    ext = p.suffix.lower()

    if ext == ".vtp":
        try:
            import pyvista as pv
            cl = pv.read(str(p))
            pts = np.array(cl.points)
            # [P1-c fix 2026-06-19] order by LINES connectivity (see
            # vdisp_generator note): raw array order can be shuffled by a clip.
            ln = np.asarray(cl.lines)
            if cl.n_lines == 1 and ln.size == len(pts) + 1 and int(ln[0]) == len(pts):
                ordered = pts[ln[1:]]
                # [P1-d] preserve original array direction so ref_idx lands at
                # the same inlet (see vdisp_generator note).
                if (np.linalg.norm(ordered[0] - pts[0])
                        > np.linalg.norm(ordered[-1] - pts[0])):
                    ordered = ordered[::-1]
                pts = ordered
        except ImportError:
            raise ImportError(
                "pyvista not installed. Install with: pip install pyvista\n"
                "Or use a .csv file with x,y,z columns"
            )

    elif ext == ".csv":
        pts = np.genfromtxt(str(p), delimiter=",")
        if pts.ndim == 1:
            pts = pts.reshape(-1, 3)

    elif ext in (".npy", ".npz"):
        pts = np.load(str(p))
        if pts.ndim == 1:
            pts = pts.reshape(-1, 3)

    else:
        raise ValueError(f"Unsupported centerline format: {ext}. Use .vtp, .csv or .npy")

    pts = pts.reshape(-1, 3)
    print(f"  Centerline loaded: {len(pts):,} points from '{p.name}'")
    return pts


def compute_transform(
    centerline_pts: np.ndarray,
    ref_index:           int   = 3,
    direction:           str   = "forward",
    sample_offset:       int   = 1,
    flip_tangent:        bool  = False,
) -> dict:
    """
    Replicates the logic of Deployment_VDISP_path.py to bring the point
    `centerline_pts[ref_index]` at the origin and the local tangent of the
    centerline along +Z.

        transl_to_center_tl = centerline_pts[ref_index]
        centerline_pts -= transl_to_center_tl

        pt1 = centerline point AFTER ref_pt (direction='forward')
              or BEFORE ref_pt (direction='backward')

        tthz = arctan2(pt1.y, pt1.x)
        rotate Z by -tthz   -> zero out the y component

        tthy = arctan2(pt1.x, pt1.z)
        rotate Y by -tthy   -> zero out the x component

    Result: pt1_final = (0, 0, +|pt1|) with the vessel tangent on +Z.

    Parameters:
        ref_index     : index of the centerline point chosen as origin
                        (same as the [3] of Deployment_VDISP_path)
        direction     : 'forward'  -> use centerline_pts[ref_index + sample_offset]
                        'backward' -> use centerline_pts[ref_index - sample_offset]
                        In the original script the centerline 'starts' at point 3
                        and goes forward: 'forward' direction (DEFAULT) replicates the
                        original logic.
        sample_offset : distance in indices between ref_pt and pt1 (default 1).
                        Increase if the centerline is very dense or noisy.
        flip_tangent  : if True, applies an additional 180° rotation about
                        X (flips Y and Z). Use it when, despite the correct
                        correct one of the centerline, the catheter ends up on the
                        opposite: it means the template convention has the
                        tangent toward -Z and the vessel must follow the same.

    Returns a dict with: transl, tthz_deg, tthy_deg, R, T, ref_point
    """
    pii80 = np.pi / 180.0
    i80pi = 180.0 / np.pi

    if ref_index < 0 or ref_index >= len(centerline_pts):
        raise ValueError(
            f"ref_index={ref_index} out of range (centerline has {len(centerline_pts)} points)"
        )

    # ── Step 1: translation (bring ref_pt to the origin) ─────────────────
    ref_pt = centerline_pts[ref_index].copy()
    pts    = centerline_pts.copy() - ref_pt

    print(f"  Reference point [idx={ref_index}]: {ref_pt}")
    print(f"  Translation (-ref_pt): {-ref_pt}")

    # ── Step 2: choice of 'pt1' to compute the rotations ────────────────
    # In the original script: next centerline pt (idx 4, 5, ...)
    direction = direction.lower()
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be 'forward' or 'backward'")

    if direction == "forward":
        pt1_idx = ref_index + sample_offset
        if pt1_idx >= len(pts):
            pt1_idx = len(pts) - 1
            print(f"  ⚠ ref_index+offset out of range, using idx={pt1_idx}")
    else:
        pt1_idx = ref_index - sample_offset
        if pt1_idx < 0:
            pt1_idx = 0
            print(f"  ⚠ ref_index-offset out of range, using idx={pt1_idx}")
    if pt1_idx == ref_index:
        # fallback: take the first point not coincident with ref_pt
        for k in range(1, len(pts)):
            cand = ref_index + (k if direction == "forward" else -k)
            if 0 <= cand < len(pts) and np.linalg.norm(pts[cand]) > 1e-9:
                pt1_idx = cand
                break

    pt1 = pts[pt1_idx]
    print(f"  Point pt1 [idx={pt1_idx}, direction={direction}]: {pt1}  "
          f"(|pt1|={np.linalg.norm(pt1):.3f})")

    # ── Step 3: rotation about Z (zero out pt1's y) ─────────────────────
    if abs(pt1[0]) < 1e-10 and abs(pt1[1]) < 1e-10:
        tthz = 0.0
    else:
        tthz = np.arctan2(pt1[1], pt1[0]) * i80pi
    Rz = _rot_z(-tthz * pii80)
    pts_rz = (Rz @ pts.T).T
    pt1_rz = pts_rz[pt1_idx]

    # ── Step 4: rotation about Y (zero out pt1's x left after Rz) ───────
    if abs(pt1_rz[2]) < 1e-10 and abs(pt1_rz[0]) < 1e-10:
        tthy = 0.0
    else:
        tthy = np.arctan2(pt1_rz[0], pt1_rz[2]) * i80pi
    Ry = _rot_y(-tthy * pii80)

    # ── Combined matrix: first Rz, then Ry ───────────────────────────────
    R = Ry @ Rz

    # ── Step 5 (optional): flip the tangent if requested ────────────────
    if flip_tangent:
        # 180° rotation about X: (x,y,z) -> (x,-y,-z)
        R_flip = np.array([[1, 0, 0],
                           [0, -1, 0],
                           [0, 0, -1]], dtype=float)
        R = R_flip @ R
        print("  ⚠ flip_tangent=True: applied 180° rotation about X")

    # ── Check: transformed pt1 should lie on +Z (or -Z if flipped) ──────
    pt1_final = R @ pt1
    print(f"  tthz = {tthz:.4f}°   tthy = {tthy:.4f}°")
    print(f"  pt1 after transformation: {pt1_final}  "
          f"(expected ~ (0, 0, {'-' if flip_tangent else '+'}{np.linalg.norm(pt1):.3f}))")

    # Homogeneous 4x4 matrix: p_final = R(p - ref_pt) = R·p - R·ref_pt
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = R @ (-ref_pt)

    return dict(
        transl    = -ref_pt,
        tthz_deg  = tthz,
        tthy_deg  = tthy,
        R         = R,
        T         = T,
        ref_point = ref_pt,
        pt1_idx   = pt1_idx,
        pt1_final = pt1_final,
    )


def apply_transform(pts: np.ndarray, transform: dict) -> np.ndarray:
    """
    Apply the rigid transform to an (N,3) array of points.
    Equivalent to: rotate_z(-tthz) then rotate_y(-tthy) then translate.
    """
    T = transform["T"]
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])   # homogeneous coords
    return (T @ pts_h.T).T[:, :3]


# ── Rotation matrices ─────────────────────────────────────────────────────────

def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


# ── Utility: convert rotation matrix to Abaqus Instance format ───────────────

def rotation_to_abaqus(R: np.ndarray, origin: np.ndarray = None) -> tuple:
    """
    Convert a 3x3 rotation matrix to Abaqus Instance format:
        (p1, p2, angle_deg)
    where p1 is the axis origin, p2 = p1 + unit_axis, angle = rotation angle.

    Uses axis-angle decomposition.
    """
    if origin is None:
        origin = np.zeros(3)

    # Angle: cos(θ) = (tr(R)-1)/2
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if abs(theta) < 1e-10:
        # No rotation
        return origin, origin + np.array([0., 0., 1.]), 0.0

    # Axis: antisymmetric vector of (R - R^T) / (2 sin θ)
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * np.sin(theta))
    axis /= np.linalg.norm(axis)

    p1 = origin
    p2 = origin + axis
    return p1, p2, np.degrees(theta)


if __name__ == "__main__":
    # Test standalone
    import sys
    cl_file = sys.argv[1] if len(sys.argv) > 1 else "TL_coll_clip_CL.vtp"
    pts = load_centerline(cl_file)
    tr  = compute_transform(pts, ref_index=3)
    print(f"\nTraslazione: {tr['transl']}")
    print(f"tthz={tr['tthz_deg']:.4f}°  tthy={tr['tthy_deg']:.4f}°")
