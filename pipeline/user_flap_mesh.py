"""
build_flap_mesh_v11.py
======================
Version 11: v10 + quality-aware SAFE SNAP.

Strategy: before applying a TIP snap onto the vessel nodes,
SIMULATE the displacement, compute the Abaqus J of the hex that share
that node, and apply the snap only if no hex degenerates (J does not drop
below a threshold).

In practice:
  1. Build the "candidate" mesh starting from the VTP sections without snap
  2. Compute the quality (Abaqus J) of each hex as a reference (J_ref)
  3. For each proposed snap:
       - Identify the impacted hex (4-8 hex per interior node)
       - Move the node temporarily to the snap position
       - Compute the new J for those hex
       - If min(J_new) >= safe_J_min * min(J_ref) -> apply the snap
       - Otherwise -> ATTENUATE the snap: try at half distance, then at
         a third... until tolerable or cancel
  4. For the continuous snaps (intermediate sections), same logic

The 2 phases of v10 remain (keypoint snap + continuous snap) but each
is gated by the quality check.
"""

import os
import re
import numpy as np
import vtk
from scipy.interpolate import PchipInterpolator, CubicSpline, splprep, splev
from scipy.spatial import cKDTree


_HERE = os.path.dirname(os.path.abspath(__file__))


CFG = dict(
    input_sections    = os.path.join(_HERE, "flap_sections_smooth.vtp"),
    input_centerline  = os.path.join(_HERE, "flap_centerline.vtp"),
    input_aorta_inp   = os.path.join(_HERE, "output", "aorta_hex.inp"),
    output_inp        = os.path.join(_HERE, "output", "flap_hex.inp"),
    output_vtu        = os.path.join(_HERE, "output", "flap_hex.vtu"),

    aorta_inner_surface_candidates = [
        "INNER_SURF", "INNERSURFACE", "INNER", "SURF_INNER", "SURF-INNER",
    ],
    aorta_inner_elset_candidates = [
        "_INNER_S6", "_INNER_S1", "EFLAP_INNER", "_EFLAP_INNER",
    ],
    aorta_inner_face_id = 6,

    keypoint_indices  = [0,30,78,128,179,228,274,228,274,324,371,420],
    n_trans            = 24,
    n_thick            = 3,
    long_density       = 1.0,
    M_min              = 40,
    M_max              = 300,
    cl_smoothing       = None,

    fourier_modes_per_arc = 4,
    lateral_smooth_iters  = 2,
    lateral_smooth_alpha  = 0.3,
    preloft_smooth_iters  = 4,
    preloft_smooth_alpha  = 0.3,

    tip_snap_distance       = 0.5,
    continuous_snap         = True,
    continuous_snap_distance = 2.0,
    enforce_tip_monotonic   = True,

    # ── [NEW v11] SAFE SNAP ──────────────────────────────────────────────
    # For each snap, evaluate the Abaqus J of the impacted hex.
    # If min(J_new) < safe_J_abs_min  -> cancel the snap
    # If min(J_new)/min(J_ref) < safe_J_ratio -> attenuate the snap
    safe_J_abs_min          = 0.05,    # minimum absolute threshold for J
    safe_J_ratio            = 0.4,     # min ratio J_post/J_pre
    safe_snap_attempts      = 4,       # number of attempts: 1.0, 0.75, 0.5, 0.25, 0.0
    safe_snap_verbose       = True,    # detailed log of the rejected snaps

    min_edge_abs          = 1e-4,
    local_repair_iters    = 10,
    local_repair_alpha    = 0.5,
    local_repair_neighborhood = 2,

    # ── [FIX ERR-002/ERR-006] Minimum flap thickness in the TL→FL blend ──
    # Root cause of the "18 degenerate hex" (zero/negative volume) and of the
    # degenerate contact faces (ERR-006): where the lofted sections have TL and FL
    # (almost) coincident — typically at the tips/free edge forced to coincide
    # in [6] and in adjacent columns after smoothing/snap — the linear blend
    # grid=(1-t)*P_TL+t*P_FL collapses the through-thickness edges to length
    # ~0. Result: wedge hex with min(J_gauss)<=0 (unrepairable) or a degenerate
    # S4/S6 face. By imposing a minimum TL-FL separation (along the local
    # membrane normal) NO layer collapses. Value in mm; 0 = disabled.
    flap_min_thickness_mm = 0.10,

    # ── [FIX slivers/inverted hex at the flap edge] ──────────────────────
    # `split_strip_aligned` makes TL and FL share the two end points of the
    # profile: the two lateral columns of the grid are born with coincident
    # corners and are INVERTED (scaled Jacobian <= -0.5), not merely thin.
    # On case A they were ~1167 elements (8.5% of the flap), independent of
    # `flap_min_thickness_mm`, and `local_repair_smoothing` cannot repair them
    # because it marks them as `boundary`.
    # With `trim_edge_columns=k` the arcs are sampled with n_trans+2k columns
    # and the k outermost per side are discarded: n_trans columns remain, all
    # healthy. 0 = historical behaviour.
    #
    # Measured on case A (n_trans=24, n_thick=2, flap_min_thickness=0.10):
    #   trim=0 -> 1163 inverted hex, 25 degenerate, J min +7.3e-4  (historical)
    #   trim=1 ->    0 inverted hex,  0 degenerate, J min +4.0e-3
    #   trim=2 ->    0 inverted hex,  0 degenerate, J min +5.0e-3, 0 slivers
    trim_edge_columns     = 2,

    # ── [FIX vol-check] Volume threshold for the final check ──────────────
    # Abaqus discards hex with "zero, small, OR negative" volume: it is NOT enough
    # to check J<0, the positive-volume "slivers"
    # that are almost zero (typical at the flap tip where TL and FL almost touch) must also be caught.
    # bad_mask = J < max(min_volume_abs, min_volume_rel * median(|J|))
    min_volume_abs        = 1e-3,   # minimum absolute J accepted
    min_volume_rel        = 0.02,   # fraction of the median J below which it repairs
    strict_volume_check   = False,  # True -> raise if degenerate hex remain

    # ── [FAIL-SOFT] Mark-and-continue on the residual degenerate hex ──────
    # The quality guard (flap_quality_guard.enforce_flap_quality) must NO
    # longer abort the .inp writing: it repairs what it can (flip / wedge /
    # node micro-perturbation) and the still-degenerate hex are collected
    # in an elset *Elset=ERR_FLAP_DEGENERATE (1-based) and excluded from the
    # flap contact surfaces (avoids ERR-006), but they REMAIN in the mesh and
    # in the section. The .inp is written anyway.
    #   flap_mark_degenerate = True  -> fail-soft (default, mark and write)
    #   flap_mark_degenerate = False -> legacy hard-fail (raise, .inp not written)
    flap_mark_degenerate  = True,

    part_name         = "FLAP",
    elset_name        = "EFLAP",
    nset_name         = "NFLAP",
    element_type      = "C3D8R",
    material_name     = "FLAP_MAT",
)


# ─────────────────────────────────────────────────────────────────────────────
# I/O (same as v10)
# ─────────────────────────────────────────────────────────────────────────────

def read_sections_vtp(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f".vtp file not found: {path}")
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path); r.Update()
    poly = r.GetOutput()
    out = []
    for ci in range(poly.GetNumberOfCells()):
        cell = poly.GetCell(ci)
        n = cell.GetNumberOfPoints()
        if n < 6: continue
        pts = np.array([poly.GetPoint(cell.GetPointId(j)) for j in range(n)])
        if np.allclose(pts[0], pts[-1]): pts = pts[:-1]
        per = np.linalg.norm(np.diff(np.vstack([pts, pts[0:1]]), axis=0), axis=1).sum()
        if per < 1e-3: continue
        out.append(pts)
    return out


def read_centerline_vtp(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Centerline .vtp not found: {path}")
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path); r.Update()
    poly = r.GetOutput()
    pts = np.array([poly.GetPoint(i) for i in range(poly.GetNumberOfPoints())])
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
    return pts[keep]


def smooth_centerline(cl_pts, n_target, smoothing=None):
    L_total = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1).sum()
    if smoothing is None:
        smoothing = (0.01 * L_total) ** 2 * len(cl_pts)
    tck, _u = splprep(cl_pts.T, s=smoothing, k=3)
    u_dense = np.linspace(0.0, 1.0, 5 * max(len(cl_pts), n_target))
    P_dense = np.asarray(splev(u_dense, tck)).T
    seg = np.linalg.norm(np.diff(P_dense, axis=0), axis=1)
    s_dense = np.concatenate([[0.0], np.cumsum(seg)])
    s_unif = np.linspace(0.0, s_dense[-1], n_target)
    u_unif = np.interp(s_unif, s_dense, u_dense)
    pts = np.asarray(splev(u_unif, tck)).T
    dP = np.asarray(splev(u_unif, tck, der=1)).T
    T = dP / (np.linalg.norm(dP, axis=1, keepdims=True) + 1e-30)
    return pts, T


# ─────────────────────────────────────────────────────────────────────────────
# Aorta INP parser (same as v10)
# ─────────────────────────────────────────────────────────────────────────────

C3D8_FACE_NODES = {
    1: [0, 1, 2, 3], 2: [4, 5, 6, 7],
    3: [0, 1, 5, 4], 4: [1, 2, 6, 5],
    5: [2, 3, 7, 6], 6: [3, 0, 4, 7],
}


def parse_aorta_inp_inner_nodes(path, surface_candidates, elset_candidates,
                                  default_face_id=6):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Aorta INP not found: {path}")
    nodes = {}; elements = {}; elsets = {}; surfaces = {}
    with open(path, "r") as f: lines = f.readlines()
    mode = None
    elem_type_current = None
    current_name = None
    is_generate = False
    elset_inline = None
    elset_buffer = []

    def _flush_generate(buf):
        ids = []
        for ln in buf:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) == 3:
                try:
                    a, b, s = int(parts[0]), int(parts[1]), int(parts[2])
                    ids.extend(range(a, b + 1, s))
                except ValueError: pass
        return ids

    def _flush_list(buf):
        ids = []
        for ln in buf:
            for t in ln.split(","):
                t = t.strip()
                if t:
                    try: ids.append(int(t))
                    except ValueError: pass
        return ids

    for raw in lines:
        line = raw.rstrip("\r\n").strip()
        if not line or line.startswith("**"): continue
        if line.startswith("*"):
            if mode == "elset" and current_name is not None:
                ids = _flush_generate(elset_buffer) if is_generate else _flush_list(elset_buffer)
                elsets.setdefault(current_name, []).extend(ids)
                elset_buffer = []
            kw_parts = [p.strip() for p in line.lstrip("*").split(",")]
            kw = kw_parts[0].split()[0].lower()
            opts = {}
            for p in kw_parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    opts[k.strip().lower()] = v.strip()
                else:
                    opts[p.strip().lower()] = None
            if kw == "node": mode = "node"
            elif kw == "element":
                t = opts.get("type", "").upper()
                if t in ("C3D8", "C3D8R", "C3D8H", "C3D8I"):
                    mode = "elem"
                    elem_type_current = t
                    elset_inline = opts.get("elset")
                else: mode = None
            elif kw == "elset":
                mode = "elset"
                current_name = opts.get("elset")
                is_generate = "generate" in opts
                elset_buffer = []
            elif kw == "surface":
                mode = "surface"
                current_name = opts.get("name")
                surfaces[current_name] = []
            else: mode = None
            continue
        if mode == "node":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    nid = int(parts[0])
                    xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                    nodes[nid] = xyz
                except ValueError: pass
        elif mode == "elem":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 9:
                try:
                    eid = int(parts[0])
                    conn = [int(p) for p in parts[1:9]]
                    elements[eid] = (elem_type_current, conn)
                    if elset_inline:
                        elsets.setdefault(elset_inline, []).append(eid)
                except ValueError: pass
        elif mode == "elset":
            elset_buffer.append(line)
        elif mode == "surface":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                surfaces[current_name].append((parts[0], parts[1]))
    if mode == "elset" and current_name is not None:
        ids = _flush_generate(elset_buffer) if is_generate else _flush_list(elset_buffer)
        elsets.setdefault(current_name, []).extend(ids)

    print(f"     INP parsed: {len(nodes)} nodes, {len(elements)} elements, "
          f"{len(elsets)} elset, {len(surfaces)} surface")

    target_elset = None
    target_face_id = default_face_id
    found_via = None
    surfaces_upper = {k.upper(): k for k in surfaces.keys() if k}
    for cand in surface_candidates:
        if cand.upper() in surfaces_upper:
            real_name = surfaces_upper[cand.upper()]
            refs = surfaces[real_name]
            if refs:
                target_elset, face_label = refs[0]
                m = re.match(r"S(\d+)", face_label, re.I)
                if m: target_face_id = int(m.group(1))
                found_via = f"surface '{real_name}' -> elset '{target_elset}', face S{target_face_id}"
                break
    if target_elset is None:
        elsets_upper = {k.upper(): k for k in elsets.keys() if k}
        for cand in elset_candidates:
            if cand.upper() in elsets_upper:
                target_elset = elsets_upper[cand.upper()]
                m = re.search(r"_S(\d+)", target_elset, re.I)
                if m: target_face_id = int(m.group(1))
                found_via = f"elset '{target_elset}', face S{target_face_id}"
                break
    if target_elset is None:
        raise RuntimeError("Unable to identify the vessel inner wall.")
    print(f"     Inner wall: {found_via}")
    face_local = C3D8_FACE_NODES[target_face_id]
    eids = elsets.get(target_elset, [])
    inner_node_ids = set()
    for eid in eids:
        if eid not in elements: continue
        _t, conn = elements[eid]
        for li in face_local:
            inner_node_ids.add(conn[li])
    print(f"     Inner-wall nodes: {len(inner_node_ids):,}")
    return nodes, inner_node_ids


# ─────────────────────────────────────────────────────────────────────────────
# Section analysis + sign coherence (same as v10)
# ─────────────────────────────────────────────────────────────────────────────

def section_pca_frame(profile):
    centroid = profile.mean(axis=0)
    X = profile - centroid
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    normal = vh[-1]; normal /= np.linalg.norm(normal)
    Xp = X - (X @ normal)[:, None] * normal
    cov = Xp.T @ Xp
    eigvals, eigvecs = np.linalg.eigh(cov)
    e1 = eigvecs[:, -1]
    e1 -= (e1 @ normal) * normal; e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    return centroid, normal, e1, e2, eigvals


def split_strip_aligned(profile, centroid, normal, e1, e2):
    X = profile - centroid
    Xp = X - (X @ normal)[:, None] * normal
    proj_e1 = Xp @ e1
    idx_R = int(np.argmax(proj_e1))
    idx_L = int(np.argmin(proj_e1))
    n = len(profile)
    if idx_R < idx_L:
        arc1_idx = list(range(idx_R, idx_L + 1))
        arc2_idx = list(range(idx_L, n)) + list(range(0, idx_R + 1))
    else:
        arc1_idx = list(range(idx_R, n)) + list(range(0, idx_L + 1))
        arc2_idx = list(range(idx_L, idx_R + 1))
    arc1 = profile[arc1_idx]; arc2 = profile[arc2_idx]
    a1m = np.dot((arc1 - centroid).mean(axis=0), e2)
    a2m = np.dot((arc2 - centroid).mean(axis=0), e2)
    if a1m > a2m: TL, FL = arc1, arc2
    else: TL, FL = arc2, arc1
    if np.linalg.norm(TL[0] - FL[0]) > np.linalg.norm(TL[0] - FL[-1]):
        FL = FL[::-1]
    return TL, FL


def coherent_frame_chain(frames, cl_T_at_kp):
    if not frames: return frames
    K = len(frames)
    for i in range(K):
        if np.dot(frames[i]['normal'], cl_T_at_kp[i]) < 0:
            frames[i]['normal'] = -frames[i]['normal']
            frames[i]['e2'] = np.cross(frames[i]['normal'], frames[i]['e1'])
    for i in range(1, K):
        if np.dot(frames[i]['e1'], frames[i-1]['e1']) < 0:
            frames[i]['e1'] = -frames[i]['e1']
            frames[i]['e2'] = np.cross(frames[i]['normal'], frames[i]['e1'])
    return frames


def split_strip_with_frame(profile, frame_dict):
    return split_strip_aligned(
        profile,
        frame_dict['centroid'], frame_dict['normal'],
        frame_dict['e1'], frame_dict['e2'],
    )


def snap_point_to_inner(p, tree, inner_pts, max_dist):
    d, idx = tree.query(p, k=1)
    if d <= max_dist:
        return inner_pts[idx].copy(), True, float(d)
    return p.copy(), False, float(d)


def column_snap_targets(P, tree, inner_pts, max_dist):
    """Snap targets for one through-thickness edge column, never the same wall
    node twice: ``[(row, target, primary), ...]``, the node closest to the
    wall first (``primary``), then each other node onto its nearest wall node
    still free within ``max_dist``.

    Snapping every node of the column to its own nearest wall node sent the TL,
    mid and FL nodes of a thin flap onto the SAME wall node: the through-
    thickness edges became 0 mm long and the merge could fuse only one of the
    coincident nodes. On case C 434 flap hexes along the attachment were
    left with a zero-length edge and a free node sitting on the wall node; the
    Release of runs L, LF, 6609 and A failed on those hexes. The secondary
    targets often lie along the vessel rather than across the flap (all of them
    applied inverted 273 corners on case C): the caller accepts them only if the
    corners of the hexes stay sound (``_corner_ok``).
    """
    k = min(len(P) + 1, len(inner_pts))
    d, idx = tree.query(P, k=k)
    d = np.asarray(d).reshape(len(P), k)
    idx = np.asarray(idx).reshape(len(P), k)
    used, out = set(), []
    for i in np.argsort(d[:, 0]):
        for dj, j in zip(d[i], idx[i]):
            if dj > max_dist:
                break
            if j not in used:
                used.add(j)
                out.append((int(i), inner_pts[j].copy(), not out))
                break
    return out


def _corner_ok(nodes, elems, affected, cj_pre, ratio=0.5):
    """Corners of the affected hexes still sound: min corner det(J) positive
    and at least `ratio` of its value before the move."""
    from pipeline.flap_quality_guard import hex_quality
    _gv, cj = hex_quality(nodes, elems[affected])
    return cj.min() > 0 and cj.min() >= ratio * cj_pre


def smooth_arc_lateral(arc, iters, alpha, preserve_endpoints=True):
    if iters <= 0 or alpha <= 0 or len(arc) < 5: return arc
    out = arc.copy()
    for _ in range(iters):
        new = out.copy()
        new[1:-1] = (1 - alpha) * out[1:-1] + alpha * 0.5 * (out[:-2] + out[2:])
        out = new
        if preserve_endpoints:
            out[0] = arc[0]; out[-1] = arc[-1]
    return out


def fourier_smooth_open(arc, n_modes):
    if n_modes <= 0 or len(arc) < 8: return arc
    n = len(arc)
    refl = np.vstack([arc, arc[-2:0:-1]])
    F = np.fft.rfft(refl, axis=0)
    if n_modes + 1 < F.shape[0]:
        F[n_modes + 1:] = 0
    smoothed = np.fft.irfft(F, n=len(refl), axis=0)
    return smoothed[:n]


def resample_open_arc_pchip(arc, n_target):
    if len(arc) < 2: return None
    seg = np.linalg.norm(np.diff(arc, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9: return None
    s_new = np.linspace(0.0, s[-1], n_target)
    out = np.empty((n_target, 3))
    for d in range(3):
        pchip = PchipInterpolator(s, arc[:, d], extrapolate=False)
        out[:, d] = pchip(s_new)
    return out


def smooth_sections_longitudinal(P, iters, alpha, preserve_endpoints=True):
    if iters <= 0 or alpha <= 0 or len(P) < 5: return P
    out = P.copy()
    for _ in range(iters):
        new = out.copy()
        new[1:-1] = (1 - alpha) * out[1:-1] + alpha * 0.5 * (out[:-2] + out[2:])
        out = new
        if preserve_endpoints:
            out[0] = P[0]; out[-1] = P[-1]
    return out


def loft_keypoints_to_M(P_keypoints, s_keypoints, M):
    K, C, _ = P_keypoints.shape
    s_new = np.linspace(s_keypoints[0], s_keypoints[-1], M)
    out = np.empty((M, C, 3))
    for k in range(C):
        for d in range(3):
            cs = CubicSpline(s_keypoints, P_keypoints[:, k, d], bc_type="natural")
            out[:, k, d] = cs(s_new)
    return out, s_new


def enforce_min_flap_thickness(P_TL, P_FL, t_min):
    """Push apart TL/FL points whose separation is below `t_min` so the blend
    can't collapse a through-thickness edge to length ~0.

    Root-cause fix for the flap "sliver" hexes (ERR-002 volume zero/negative)
    and the degenerate contact faces (ERR-006). At the flap tips / free edge the
    loft forces P_TL[m,n] == P_FL[m,n] (see step [6]); near-tip columns can also
    coincide after lateral smoothing / safe-snap. Where the TL-FL gap is < t_min
    the two coincident points are separated symmetrically about their midpoint,
    along the local membrane normal (circumferential tangent x longitudinal
    tangent). Falls back to the existing TL->FL direction, then to +z, when the
    normal is undefined (fully pinched tip). Returns corrected (P_TL, P_FL);
    points already thicker than t_min are left untouched (geometry preserved).
    """
    if t_min <= 0.0:
        return P_TL, P_FL
    sep = P_FL - P_TL
    dist = np.linalg.norm(sep, axis=2)                       # (M,N) TL-FL gap
    too_thin = dist < t_min
    if not too_thin.any():
        return P_TL, P_FL
    P_TL = P_TL.copy(); P_FL = P_FL.copy()
    # local in-plane membrane normal = circumferential tangent x longitudinal tangent
    dC = np.gradient(P_TL, axis=1)                           # along n (circumf.)
    dL = np.gradient(P_TL, axis=0)                           # along m (longit.)
    nrm = np.cross(dC, dL)
    ln = np.linalg.norm(nrm, axis=2, keepdims=True)
    nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 1e-12)
    # fallbacks where the surface normal is degenerate (pinched corner)
    sep_n = np.linalg.norm(sep, axis=2, keepdims=True)
    sep_dir = np.divide(sep, sep_n, out=np.zeros_like(sep), where=sep_n > 1e-12)
    use_dir = np.where(ln > 1e-12, nrm, sep_dir)
    fb = np.zeros_like(use_dir); fb[..., 2] = 1.0
    udn = np.linalg.norm(use_dir, axis=2, keepdims=True)
    use_dir = np.where(udn > 1e-12, use_dir, fb)
    mid = 0.5 * (P_TL + P_FL)
    half = 0.5 * t_min
    new_TL = mid - half * use_dir
    new_FL = mid + half * use_dir
    tm = too_thin[..., None]
    P_TL = np.where(tm, new_TL, P_TL)
    P_FL = np.where(tm, new_FL, P_FL)
    print(f"     [min-thickness] {int(too_thin.sum())} TL/FL columns below "
          f"{t_min:.3f} mm apart (min gap was {dist.min():.3e} mm)")
    return P_TL, P_FL


def build_flap_grid(P_TL, P_FL, n_thick, flap_min_thickness_mm=0.0):
    M, N, _ = P_TL.shape
    R = n_thick + 1
    # [FIX ERR-002/ERR-006] separate the coincident TL/FL points BEFORE the blend,
    # so no through-thickness layer collapses to ~0 thickness.
    P_TL, P_FL = enforce_min_flap_thickness(P_TL, P_FL, flap_min_thickness_mm)
    grid = np.empty((M, R, N, 3))
    for r in range(R):
        t = r / (R - 1) if R > 1 else 0.0
        grid[:, r, :, :] = (1.0 - t) * P_TL + t * P_FL
    return grid


def grid_to_hex(grid):
    M, R, N, _ = grid.shape
    nodes = grid.reshape(-1, 3)
    nid = lambda m, r, n: m * R * N + r * N + n
    elems = []
    for m in range(M - 1):
        for r in range(R - 1):
            for n in range(N - 1):
                elems.append([
                    nid(m,     r,     n),
                    nid(m,     r + 1, n),
                    nid(m,     r + 1, n + 1),
                    nid(m,     r,     n + 1),
                    nid(m + 1, r,     n),
                    nid(m + 1, r + 1, n),
                    nid(m + 1, r + 1, n + 1),
                    nid(m + 1, r,     n + 1),
                ])
    return nodes, np.array(elems, dtype=int)


ABQ_XI   = np.array([-1, +1, +1, -1, -1, +1, +1, -1], dtype=float)
ABQ_ETA  = np.array([-1, -1, +1, +1, -1, -1, +1, +1], dtype=float)
ABQ_ZETA = np.array([-1, -1, -1, -1, +1, +1, +1, +1], dtype=float)

def signed_jacobian_abaqus_center(nodes_xyz, elems):
    e = np.asarray(elems, dtype=int)
    P = nodes_xyz[e]
    dxi   = np.einsum('i,nij->nj', ABQ_XI   / 8.0, P)
    deta  = np.einsum('i,nij->nj', ABQ_ETA  / 8.0, P)
    dzeta = np.einsum('i,nij->nj', ABQ_ZETA / 8.0, P)
    return np.einsum('ij,ij->i', np.cross(dxi, deta), dzeta)


def signed_jacobian_subset(nodes_xyz, elems, elem_indices):
    """Fast version of Abaqus J on a subset of elements."""
    if len(elem_indices) == 0:
        return np.array([])
    e = np.asarray(elems[elem_indices], dtype=int)
    P = nodes_xyz[e]
    dxi   = np.einsum('i,nij->nj', ABQ_XI   / 8.0, P)
    deta  = np.einsum('i,nij->nj', ABQ_ETA  / 8.0, P)
    dzeta = np.einsum('i,nij->nj', ABQ_ZETA / 8.0, P)
    return np.einsum('ij,ij->i', np.cross(dxi, deta), dzeta)


def flip_hex_connectivity_global(elems):
    e = np.asarray(elems, dtype=int).copy()
    e[:, [1, 3]] = e[:, [3, 1]]
    e[:, [5, 7]] = e[:, [7, 5]]
    return e


# ─────────────────────────────────────────────────────────────────────────────
# [NEW V11] SAFE SNAP: snap with quality check
# ─────────────────────────────────────────────────────────────────────────────

def build_node_to_elem_map(elems, n_nodes):
    """
    For each node, the list of elements that contain it.
    Returns a list of lists: node_to_elems[nid] = [eid1, eid2, ...]
    """
    mapping = [[] for _ in range(n_nodes)]
    for eid, conn in enumerate(elems):
        for n in conn:
            mapping[n].append(eid)
    return mapping


def safe_apply_snap(nodes, elems, node_to_elem, node_id, target_pos,
                    safe_J_abs_min, safe_J_ratio, n_attempts=4, verbose=False,
                    guard_contact=True, gauss_tol=1e-9):
    """
    Tries to move node 'node_id' to 'target_pos', progressively
    reducing the displacement magnitude if quality degrades.

    For each attempt:
        new_pos = current + alpha * (target - current)
        with alpha going 1.0, 0.75, 0.5, 0.25 (and then 0.0 = no snap)

    Computes J for the impacted hex (those containing node_id) before
    and after. If min(J_post) >= max(safe_J_abs_min, safe_J_ratio * min(J_pre)):
        apply the displacement
    Otherwise reduces alpha.

    Modifies `nodes` in-place if accepted. Returns (applied, alpha, J_pre_min, J_post_min).
    """
    if not node_to_elem[node_id]:
        # orphan node, snapping makes no sense
        return False, 0.0, np.nan, np.nan

    affected_elems = np.array(node_to_elem[node_id], dtype=int)
    current = nodes[node_id].copy()
    # if the target is practically the same, do nothing
    if np.linalg.norm(target_pos - current) < 1e-9:
        return True, 1.0, np.nan, np.nan

    J_pre = signed_jacobian_subset(nodes, elems, affected_elems)
    J_pre_min = float(J_pre.min())

    target_min = max(safe_J_abs_min, safe_J_ratio * J_pre_min)

    # decreasing attempts
    _g = None
    if guard_contact:
        from pipeline import flap_quality_guard as _g
    alphas = np.linspace(1.0, 0.0, n_attempts + 1)[:-1]   # [1.0, 0.75, 0.5, 0.25] typical
    for alpha in alphas:
        new_pos = current + alpha * (target_pos - current)
        nodes[node_id] = new_pos
        J_post = signed_jacobian_subset(nodes, elems, affected_elems)
        J_post_min = float(J_post.min())
        if J_post_min >= target_min:
            ok_guard = True
            if guard_contact:
                sub = elems[affected_elems]
                gv, _cj = _g.hex_quality(nodes, sub)
                if gv.min() <= gauss_tol or _g.find_degenerate_contact_faces(nodes, sub):
                    ok_guard = False
            if ok_guard:
                if verbose and alpha < 1.0:
                    print(f"     [safe-snap] node {node_id}: alpha={alpha:.2f}, "
                          f"J_pre_min={J_pre_min:.3e} -> J_post_min={J_post_min:.3e}")
                return True, float(alpha), J_pre_min, J_post_min
        # otherwise reject and try a smaller alpha
    nodes[node_id] = current
    if verbose:
        print(f"     [safe-snap REJECT] node {node_id}: all alphas degrade "
              f"({J_pre_min:.3e} -> sub-threshold or degenerate face)")
    return False, 0.0, J_pre_min, float('nan')


# ─────────────────────────────────────────────────────────────────────────────
# Local repair, VTK, export (same as v10)
# ─────────────────────────────────────────────────────────────────────────────

def local_repair_smoothing(nodes, elems, M, R, N, bad_elem_mask,
                           neighborhood=2, iters=10, alpha=0.5, verbose=True,
                           J_tol=0.0):
    """Local Laplacian smoothing on the nodes around the degenerate hex.

    [FIX regression] The previous version applied the smoothing
    unconditionally and could WORSEN the count (24->25 J<0, 58 sub-tol):
    moving nodes at the edge of the neighborhood could create new hex with J<0.
    Now the redistribution is NON-REGRESSIVE:
      - at each iteration the update is accepted only if it does NOT create new
        hex with J<0 and does not increase the number of hex below threshold (J<J_tol);
      - otherwise the iteration is reverted and the loop stops.
    It always returns the node configuration with the lowest "bad" count
    seen (never worse than the starting point).
    """
    if not bad_elem_mask.any() or iters <= 0: return nodes, 0
    bad_idx = np.where(bad_elem_mask)[0]
    R_el, N_el = R - 1, N - 1
    bad_mrn = np.array([
        [i // (R_el * N_el), (i // N_el) % R_el, i % N_el]
        for i in bad_idx
    ])
    node_mask = np.zeros(len(nodes), dtype=bool)
    for (me, r_e, ne) in bad_mrn:
        for dm in range(-neighborhood, neighborhood + 2):
            for dr in range(-neighborhood, neighborhood + 2):
                for dn in range(-neighborhood, neighborhood + 2):
                    m_n = me + dm; r_n = r_e + dr; n_n = ne + dn
                    if 0 <= m_n < M and 0 <= r_n < R and 0 <= n_n < N:
                        node_mask[m_n * R * N + r_n * N + n_n] = True
    if verbose:
        print(f"     Local repair: {int(bad_elem_mask.sum())} hex bad")
    grid_idx = np.arange(M * R * N).reshape(M, R, N)
    boundary = np.zeros_like(node_mask)
    boundary[grid_idx[:, :, 0].ravel()] = True
    boundary[grid_idx[:, :, -1].ravel()] = True
    boundary[grid_idx[0, :, :].ravel()] = True
    boundary[grid_idx[-1, :, :].ravel()] = True
    movable = node_mask & ~boundary

    # set of potentially-impacted hex = those that touch a movable node
    # (evaluating J on these is enough to decide accept/reject, much
    #  faster than recomputing J over the whole mesh at each iteration).
    movable_nodes = np.where(movable)[0]
    movable_set = set(int(x) for x in movable_nodes)
    touched = [ei for ei, conn in enumerate(elems)
               if any(int(c) in movable_set for c in conn)]
    touched = np.array(touched, dtype=int)

    def _bad_counts(flat_nodes):
        if len(touched) == 0:
            return 0, 0
        J = signed_jacobian_subset(flat_nodes, elems, touched)
        return int((J < 0.0).sum()), int((J < J_tol).sum())

    grid_pts = nodes.reshape(M, R, N, 3).copy()
    best_flat = grid_pts.reshape(-1, 3).copy()
    neg0, sub0 = _bad_counts(best_flat)
    best_neg, best_sub = neg0, sub0

    for _ in range(iters):
        new = grid_pts.copy()
        for m in range(M):
            for r in range(R):
                for n in range(N):
                    if not movable[m * R * N + r * N + n]: continue
                    acc = np.zeros(3); cnt = 0
                    for (dm, dr, dn) in [(-1,0,0),(1,0,0),(0,-1,0),
                                          (0,1,0),(0,0,-1),(0,0,1)]:
                        mm = m + dm; rr = r + dr; nn = n + dn
                        if 0 <= mm < M and 0 <= rr < R and 0 <= nn < N:
                            acc += grid_pts[mm, rr, nn]; cnt += 1
                    if cnt > 0:
                        new[m, r, n] = (1 - alpha) * grid_pts[m, r, n] + alpha * (acc / cnt)
        flat_new = new.reshape(-1, 3)
        neg_n, sub_n = _bad_counts(flat_new)
        # NON-REGRESSION: accept only if it does not create new J<0 and does not increase the
        # below threshold relative to the BEST so far.
        if neg_n <= best_neg and sub_n <= best_sub:
            grid_pts = new
            best_flat = flat_new.copy()
            best_neg, best_sub = neg_n, sub_n
        else:
            # this iteration gets worse -> discard it and stop (further
            # smoothing only tends to spread the distortion).
            break
    if verbose and (best_neg != neg0 or best_sub != sub0):
        print(f"     Local repair (non-regress): J<0 {neg0}->{best_neg}, "
              f"J<tol {sub0}->{best_sub} (over {len(touched)} neighbor hex)")
    return best_flat, int(node_mask.sum())


def hex_to_vtk_grid(nodes, elems):
    pts = vtk.vtkPoints()
    for p in nodes:
        pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
    g = vtk.vtkUnstructuredGrid()
    g.SetPoints(pts)
    for e in elems:
        h = vtk.vtkHexahedron()
        for j in range(8):
            h.GetPointIds().SetId(j, int(e[j]))
        g.InsertNextCell(h.GetCellType(), h.GetPointIds())
    return g


def scaled_jacobian(grid):
    q = vtk.vtkMeshQuality()
    q.SetInputData(grid); q.SetHexQualityMeasureToScaledJacobian(); q.Update()
    arr = q.GetOutput().GetCellData().GetArray("Quality")
    sj = np.array([arr.GetValue(i) for i in range(arr.GetNumberOfTuples())])
    return np.where(np.isfinite(sj), sj, 0.0)


def sj_histogram(sj, bins=(-1.0, -0.5, 0.0, 0.2, 0.4, 0.6, 0.8, 1.01)):
    counts, edges = np.histogram(sj, bins=bins)
    total = len(sj)
    lines = []
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        pct = 100.0 * c / total if total else 0.0
        bar = "#" * int(round(pct / 2))
        lines.append(f"     [{lo:+.2f},{hi:+.2f})  {c:6d} ({pct:5.1f}%) {bar}")
    return "\n".join(lines)


def write_flap_inp(path, nodes, elems, M, R, N, cfg, marked_degenerate=None):
    # [FAIL-SOFT] residual degenerate hex (0-based) to mark and exclude from
    # contact; the .inp is written anyway.
    marked_set = set(int(i) for i in (marked_degenerate or []))
    nid = lambda m, r, n: m * R * N + r * N + n + 1
    eid = lambda m, r, n: m * (R - 1) * (N - 1) + r * (N - 1) + n + 1
    # r=0 = P_TL layer (geometrically FL side); r=R-2 = P_FL layer (geometrically TL side)
    inner_elems = [eid(m, R - 2, n) for m in range(M - 1) for n in range(N - 1)]  # TL-facing layer
    outer_elems = [eid(m, 0,     n) for m in range(M - 1) for n in range(N - 1)]  # FL-facing layer
    edge_TL = [nid(m, r, 0)     for m in range(M) for r in range(R)]
    edge_FL = [nid(m, r, N - 1) for m in range(M) for r in range(R)]
    edge_START = [nid(0,     r, n) for r in range(R) for n in range(N)]
    edge_END   = [nid(M - 1, r, n) for r in range(R) for n in range(N)]
    def _chunked(ids, k=8):
        for i in range(0, len(ids), k): yield ids[i:i + k]
    pn, en, nn = cfg["part_name"], cfg["elset_name"], cfg["nset_name"]
    mat = cfg["material_name"]; et = cfg["element_type"]
    with open(path, "w") as f:
        f.write("*Heading\n")
        f.write(f"** {pn} hex part (v11 - safe-snap) - {et}\n")
        f.write(f"*Part, name={pn}\n")
        f.write(f"*Node, nset={nn}\n")
        for i, p in enumerate(nodes, start=1):
            f.write(f"{i:8d}, {p[0]:14.6f}, {p[1]:14.6f}, {p[2]:14.6f}\n")
        f.write(f"*Element, type={et}, elset={en}\n")
        for i, e in enumerate(elems, start=1):
            ids = ", ".join(f"{int(x) + 1:8d}" for x in e)
            f.write(f"{i:8d}, {ids}\n")
        for name, ids in [("FLAPedge_TL", edge_TL),
                          ("FLAPedge_FL", edge_FL),
                          ("FLAPedge_START", edge_START),
                          ("FLAPedge_END",   edge_END)]:
            f.write(f"*Nset, nset={name}\n")
            for ch in _chunked(ids):
                f.write(", ".join(f"{n:8d}" for n in ch) + "\n")
        # [contact-facet guard] Drop flap elements whose CONTACT face has
        # coincident nodes (zero-thickness pinch). A collapsed facet makes
        # Abaqus/Explicit general contact abort at packaging:
        #   "A facet that is part of a general contact surface has coincident nodes".
        # The element stays in the mesh and its solid section; only its degenerate
        # contact facet is excluded from the surface elset.
        # Abaqus C3D8 faces (0-based local connectivity):
        #   S4 = (n2,n3,n7,n6) = (1,2,6,5)   used by _EFLAP_INNER / SURF-FL-INNER
        #   S6 = (n4,n1,n5,n8) = (3,0,4,7)   used by _EFLAP_OUTER / SURF-FL-OUTER
        def _facet_collapsed(eid, fidx, tol=1e-9):
            conn = elems[eid - 1]
            pts = [nodes[conn[j]] for j in fidx]
            for a in range(4):
                for b in range(a + 1, 4):
                    if (abs(pts[a][0] - pts[b][0]) <= tol and
                        abs(pts[a][1] - pts[b][1]) <= tol and
                        abs(pts[a][2] - pts[b][2]) <= tol):
                        return True
            return False
        _S4, _S6 = (1, 2, 6, 5), (3, 0, 4, 7)
        # [FAIL-SOFT] the hex marked as degenerate (1-based) must NEVER
        # expose a contact face: they stay in the mesh/section but are
        # excluded from _EFLAP_INNER/_EFLAP_OUTER to avoid ERR-006.
        marked_1b = set(i + 1 for i in marked_set)
        _n0i, _n0o = len(inner_elems), len(outer_elems)
        inner_elems = [e for e in inner_elems
                       if e not in marked_1b and not _facet_collapsed(e, _S4)]
        outer_elems = [e for e in outer_elems
                       if e not in marked_1b and not _facet_collapsed(e, _S6)]
        if (_n0i - len(inner_elems)) or (_n0o - len(outer_elems)):
            print(f"  [contact-facet guard] excluded {_n0i - len(inner_elems)} inner (S4) "
                  f"+ {_n0o - len(outer_elems)} outer (S6) collapsed/marked facets "
                  f"from flap contact surfaces")
        for name, ids in [("_EFLAP_INNER", inner_elems),
                          ("_EFLAP_OUTER", outer_elems)]:
            f.write(f"*Elset, elset={name}, internal\n")
            for ch in _chunked(ids):
                f.write(", ".join(f"{n:8d}" for n in ch) + "\n")
        f.write("*Surface, type=ELEMENT, name=SURF-FL-INNER\n")
        f.write("_EFLAP_INNER, S4\n")   # r=R-2 elements, S4 = face at r+1=R-1 = TL side
        f.write("*Surface, type=ELEMENT, name=SURF-FL-OUTER\n")
        f.write("_EFLAP_OUTER, S6\n")   # r=0 elements, S6 = face at r=0 = FL side
        # [FAIL-SOFT] elset of the residual degenerate hex (diagnostic). They stay
        # in the mesh/section (so the deck is complete) but are out of
        # contact. Abaqus accepts a C3D8 collapsed as a wedge; this elset
        # is used to inspect them / assign them a soft material if needed.
        if marked_set:
            ids_1b = sorted(i + 1 for i in marked_set)
            f.write("*Elset, elset=ERR_FLAP_DEGENERATE\n")
            for ch in _chunked(ids_1b):
                f.write(", ".join(f"{n:8d}" for n in ch) + "\n")
            print(f"  [ERR_FLAP_DEGENERATE] {len(ids_1b)} degenerate hex marked "
                  f"in the .inp (1-based): {ids_1b[:20]}"
                  f"{' ...' if len(ids_1b) > 20 else ''}")
        f.write(f"*Solid Section, elset={en}, material={mat}\n,\n")
        f.write("*End Part\n")


def write_vtu(path, grid, sj, J_abq=None):
    arr = vtk.vtkDoubleArray(); arr.SetName("scaled_jacobian")
    arr.SetNumberOfValues(len(sj))
    for i, v in enumerate(sj): arr.SetValue(i, float(v))
    grid.GetCellData().AddArray(arr)
    if J_abq is not None:
        a = vtk.vtkDoubleArray(); a.SetName("J_abaqus_center")
        a.SetNumberOfValues(len(J_abq))
        for i, v in enumerate(J_abq): a.SetValue(i, float(v))
        grid.GetCellData().AddArray(a)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path); w.SetInputData(grid); w.SetDataModeToBinary(); w.Write()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN: with integrated SAFE SNAP
# ─────────────────────────────────────────────────────────────────────────────

def build_flap_hex(cfg=None):
    if cfg is None: cfg = CFG

    print(f"[1] Sections: {cfg['input_sections']}")
    all_sections = read_sections_vtp(cfg['input_sections'])
    print(f"     {len(all_sections)} total sections")

    idx_kp = cfg.get("keypoint_indices")
    if idx_kp is None:
        idx_kp = np.linspace(0, len(all_sections) - 1, 8).round().astype(int).tolist()
        print(f"[2] keypoint_indices=None -> auto: {idx_kp}")
    else:
        idx_kp = sorted(set(int(i) for i in idx_kp
                            if 0 <= int(i) < len(all_sections)))
        print(f"[2] keypoint_indices: {idx_kp}")
    if len(idx_kp) < 2:
        raise RuntimeError("At least 2 keypoint sections are required.")
    profiles_kp = [all_sections[i] for i in idx_kp]

    print(f"[3] INP aorta: {cfg['input_aorta_inp']}")
    aorta_nodes_dict, inner_node_ids = parse_aorta_inp_inner_nodes(
        cfg['input_aorta_inp'],
        surface_candidates=cfg['aorta_inner_surface_candidates'],
        elset_candidates=cfg['aorta_inner_elset_candidates'],
        default_face_id=cfg['aorta_inner_face_id'],
    )
    inner_pts = np.array([aorta_nodes_dict[nid] for nid in inner_node_ids])
    tree = cKDTree(inner_pts)

    print(f"[4] Centerline: {cfg['input_centerline']}")
    cl_raw = read_centerline_vtp(cfg['input_centerline'])
    cl_pts, cl_T = smooth_centerline(cl_raw, n_target=400,
                                     smoothing=cfg.get("cl_smoothing"))
    L_total = float(np.linalg.norm(np.diff(cl_pts, axis=0), axis=1).sum())
    print(f"     L = {L_total:.2f} mm")
    seg_cl = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1)
    s_cl = np.concatenate([[0.0], np.cumsum(seg_cl)])

    print("[5a] Frame PCA raw + arclength")
    frames_raw = []
    s_kp_list = []
    cl_T_at_kp = []
    for prof in profiles_kp:
        centroid, normal, e1, e2, eigvals = section_pca_frame(prof)
        idx_cl = int(np.argmin(np.linalg.norm(cl_pts - centroid, axis=1)))
        s_kp_list.append(s_cl[idx_cl])
        cl_T_at_kp.append(cl_T[idx_cl])
        frames_raw.append(dict(centroid=centroid, normal=normal,
                                e1=e1, e2=e2, eigvals=eigvals,
                                aniso=np.sqrt(eigvals[-1]/max(eigvals[-2], 1e-12))))
    order = np.argsort(s_kp_list)
    s_kp = np.array([s_kp_list[i] for i in order])
    frames_ordered = [frames_raw[i] for i in order]
    profiles_ordered = [profiles_kp[i] for i in order]
    idx_kp_ordered = [idx_kp[i] for i in order]
    cl_T_at_kp_ord = np.array([cl_T_at_kp[i] for i in order])

    print("[5b] Sign-coherence fix")
    n_pre = sum(1 for k in range(1, len(frames_ordered))
                if np.dot(frames_ordered[k]['e1'], frames_ordered[k-1]['e1']) < 0)
    frames_ordered = coherent_frame_chain(frames_ordered, cl_T_at_kp_ord)
    n_post = sum(1 for k in range(1, len(frames_ordered))
                 if np.dot(frames_ordered[k]['e1'], frames_ordered[k-1]['e1']) < 0)
    print(f"     flip pre={n_pre}, post={n_post}")

    print("[6] Split TL/FL at the keypoints")
    N = cfg['n_trans']
    N_s = N + 2 * int(cfg.get("trim_edge_columns", 0))   # sampled columns
    TL_kp = []; FL_kp = []
    tip_R_target = []; tip_L_target = []  # targets (for safe snap later)
    tip_R_in_range = []; tip_L_in_range = []  # bool, True if within snap_distance
    for i, (prof, fr) in enumerate(zip(profiles_ordered, frames_ordered)):
        TL_raw, FL_raw = split_strip_with_frame(prof, fr)
        TIP_R = 0.5 * (TL_raw[0]  + FL_raw[0])
        TIP_L = 0.5 * (TL_raw[-1] + FL_raw[-1])
        # in v11 we do NOT apply the snap immediately. We only store the targets.
        TIP_R_aorta, in_range_R, dR = snap_point_to_inner(
            TIP_R, tree, inner_pts, cfg['tip_snap_distance'])
        TIP_L_aorta, in_range_L, dL = snap_point_to_inner(
            TIP_L, tree, inner_pts, cfg['tip_snap_distance'])
        # force the two arcs to coincide at the tips (TIP_R and TIP_L are original, NOT snapped)
        TL_raw[0]  = TIP_R; TL_raw[-1] = TIP_L
        FL_raw[0]  = TIP_R; FL_raw[-1] = TIP_L

        TL_sm = smooth_arc_lateral(TL_raw, cfg["lateral_smooth_iters"], cfg["lateral_smooth_alpha"])
        FL_sm = smooth_arc_lateral(FL_raw, cfg["lateral_smooth_iters"], cfg["lateral_smooth_alpha"])
        if cfg["fourier_modes_per_arc"] > 0:
            TL_sm = fourier_smooth_open(TL_sm, cfg["fourier_modes_per_arc"])
            FL_sm = fourier_smooth_open(FL_sm, cfg["fourier_modes_per_arc"])
        TL_sm[0] = TIP_R; TL_sm[-1] = TIP_L
        FL_sm[0] = TIP_R; FL_sm[-1] = TIP_L
        # `N_s` columns = n_trans + 2*trim: the extra columns at the two ends
        # are the structurally degenerate ones (TL/FL coincident) and are
        # discarded in [8b], leaving exactly n_trans healthy columns.
        TL_rs = resample_open_arc_pchip(TL_sm, N_s)
        FL_rs = resample_open_arc_pchip(FL_sm, N_s)
        TL_rs[0] = TIP_R; TL_rs[-1] = TIP_L
        FL_rs[0] = TIP_R; FL_rs[-1] = TIP_L

        TL_kp.append(TL_rs); FL_kp.append(FL_rs)
        tip_R_target.append(TIP_R_aorta); tip_L_target.append(TIP_L_aorta)
        tip_R_in_range.append(in_range_R); tip_L_in_range.append(in_range_L)
        marker_R = "✓" if in_range_R else " "; marker_L = "✓" if in_range_L else " "
        print(f"     kp {idx_kp_ordered[i]:>4}: TIP_R {marker_R} (d={dR:6.3f})  "
              f"TIP_L {marker_L} (d={dL:6.3f})")

    TL_kp = np.array(TL_kp); FL_kp = np.array(FL_kp)
    tip_R_target = np.array(tip_R_target); tip_L_target = np.array(tip_L_target)
    print(f"     snap candidates: TIP_R {sum(tip_R_in_range)}/{len(TL_kp)} "
          f"TIP_L {sum(tip_L_in_range)}/{len(TL_kp)}")

    # ── [7] Loft (without snap, yet) ─────────────────────────────────────
    M = max(int(round(L_total * cfg["long_density"])) + 1, cfg["M_min"])
    M = min(M, cfg["M_max"])
    print(f"[7] Loft to M={M} sections")
    TL_loft, s_loft = loft_keypoints_to_M(TL_kp, s_kp, M)
    FL_loft, _      = loft_keypoints_to_M(FL_kp, s_kp, M)
    if cfg["preloft_smooth_iters"] > 0:
        TL_loft = smooth_sections_longitudinal(
            TL_loft, cfg["preloft_smooth_iters"], cfg["preloft_smooth_alpha"])
        FL_loft = smooth_sections_longitudinal(
            FL_loft, cfg["preloft_smooth_iters"], cfg["preloft_smooth_alpha"])

    # ── [8] Build the "candidate" mesh (without snap) ─────────────────────
    R = cfg["n_thick"] + 1
    print(f"[8] Base grid (without snap) M={M}, R={R}, N={N}")
    grid = build_flap_grid(TL_loft, FL_loft, n_thick=cfg["n_thick"],
                           flap_min_thickness_mm=cfg.get("flap_min_thickness_mm", 0.0))

    # ── [8b] Removal of the STRUCTURALLY degenerate lateral columns ──────
    # `split_strip_aligned` splits the closed section profile into a TL arc and
    # an FL arc that SHARE the two end points (idx_R and idx_L belong to
    # both). At the two lateral columns TL and FL therefore coincide and the
    # hexes are born with coincident corners: they are not "thin" elements,
    # they are INVERTED. Measured on case A: ~1167 elements with scaled
    # Jacobian <= -0.5, a number that does NOT change with
    # flap_min_thickness_mm (0.10 -> 0.80 always leaves ~1167). Thickening
    # them does not straighten them, and `local_repair_smoothing` cannot touch
    # them because it marks n=0 and n=N-1 as `boundary` (non-movable nodes).
    #
    # Here the arcs were sampled with `n_trans + 2*k` columns and the `k`
    # outermost columns per side are discarded: the flap is left with exactly
    # `n_trans` columns, none degenerate. The lateral edge moves back by one
    # spacing (~0.8 mm) but the following snap phases bring the NEW edge
    # columns back onto the aortic wall, so the anchoring for the merge is not
    # lost.
    k_trim = int(cfg.get("trim_edge_columns", 0))
    if k_trim > 0:
        if grid.shape[2] <= 2 * k_trim + 1:
            print(f"     [trim] skipped: only {grid.shape[2]} columns available")
        else:
            grid = grid[:, :, k_trim:-k_trim, :]
            N = grid.shape[2]
            print(f"     [trim] discarded {k_trim} columns per side "
                  f"(degenerate by construction) -> N={N}")

    nodes, elems = grid_to_hex(grid)
    print(f"     {len(nodes):,} nodes, {len(elems):,} elements")

    # ── [9] Pre-snap J check + global flip if needed ──────────────────────
    J = signed_jacobian_abaqus_center(nodes, elems)
    n_neg = int((J < 0).sum()); n_pos = int((J > 0).sum())
    print(f"[9] J Abaqus pre-snap: pos={n_pos}  neg={n_neg}")
    if n_neg > n_pos:
        print("     global swap (1<->3, 5<->7)")
        elems = flip_hex_connectivity_global(elems)
        J = signed_jacobian_abaqus_center(nodes, elems)
        print(f"     after flip: pos={int((J>0).sum())} neg={int((J<0).sum())}")
    print(f"     J pre-snap: min={J.min():+.3e} mean={J.mean():+.3e}")

    # ── [10] SAFE SNAP keypoints (for each kp, snap TIP_R and/or TIP_L) ───
    print(f"[10] SAFE SNAP keypoints (J_abs_min={cfg['safe_J_abs_min']}, "
          f"J_ratio={cfg['safe_J_ratio']})")
    # build node-to-elem map (efficient)
    node_to_elem = build_node_to_elem_map(elems, len(nodes))

    # the local indices of the TIP nodes in the grid:
    # TIP_R on a section m is at (m, r, 0) for each r
    # TIP_L on a section m is at (m, r, N-1) for each r
    # at the keypoints, m_kp = mapping index between kp_index and the loft index
    # For each keypoint, we find the m_loft index closest to its s
    n_snapped_R_kp = 0; n_snapped_L_kp = 0; n_attenuated = 0; n_rejected = 0
    for k in range(len(s_kp)):
        m_loft = int(np.argmin(np.abs(s_loft - s_kp[k])))
        for in_range, target, n_col, side in ((tip_R_in_range[k], tip_R_target[k], 0, "R"),
                                              (tip_L_in_range[k], tip_L_target[k], N - 1, "L")):
            if not in_range:
                continue
            # only the column node closest to the tip target goes onto it: all R
            # nodes on one wall node collapse the through-thickness edges
            # (see column_snap_targets); the others are snapped in [11]
            col = [m_loft * R * N + r * N + n_col for r in range(R)]
            nid = col[int(np.argmin(np.linalg.norm(nodes[col] - target, axis=1)))]
            applied, alpha, _, _ = safe_apply_snap(
                nodes, elems, node_to_elem, nid, target,
                safe_J_abs_min=cfg['safe_J_abs_min'],
                safe_J_ratio=cfg['safe_J_ratio'],
                n_attempts=cfg['safe_snap_attempts'],
                verbose=cfg['safe_snap_verbose'])
            if applied and alpha >= 0.99:
                if side == "R": n_snapped_R_kp += 1
                else: n_snapped_L_kp += 1
            elif applied: n_attenuated += 1
            else: n_rejected += 1
    print(f"     keypoints: TIP_R snapped={n_snapped_R_kp}, TIP_L snapped={n_snapped_L_kp}")
    print(f"     attenuated: {n_attenuated}   rejected: {n_rejected}")

    # ── [11] Continuous SAFE SNAP (intermediate sections) ─────────────────
    if cfg.get("continuous_snap", True):
        print(f"[11] Continuous SAFE SNAP (max dist = {cfg['continuous_snap_distance']} mm)")
        n_R_int = 0; n_L_int = 0; n_rej_int = 0; n_att_int = 0
        for m_loft in range(M):
            # find the keypoint interval
            k = np.searchsorted(s_kp, s_loft[m_loft]) - 1
            k = max(0, min(k, len(s_kp) - 2))
            # snap TIP_R if both adjacent kps are in_range_R
            for ok_side, n_col, side in (
                    (tip_R_in_range[k] and tip_R_in_range[k+1], 0, "R"),
                    (tip_L_in_range[k] and tip_L_in_range[k+1], N - 1, "L")):
                if not ok_side:
                    continue
                col = [m_loft * R * N + r * N + n_col for r in range(R)]
                for i, target, primary in column_snap_targets(
                        nodes[col], tree, inner_pts, cfg['continuous_snap_distance']):
                    nid = col[i]
                    if not primary:
                        from pipeline.flap_quality_guard import hex_quality
                        aff = np.array(node_to_elem[nid], dtype=int)
                        cj_pre = hex_quality(nodes, elems[aff])[1].min()
                        old = nodes[nid].copy()
                        nodes[nid] = target
                        ok = _corner_ok(nodes, elems, aff, cj_pre)
                        nodes[nid] = old
                        if not ok:
                            n_rej_int += 1
                            continue
                    applied, alpha, _, _ = safe_apply_snap(
                        nodes, elems, node_to_elem, nid, target,
                        safe_J_abs_min=cfg['safe_J_abs_min'],
                        safe_J_ratio=cfg['safe_J_ratio'],
                        n_attempts=cfg['safe_snap_attempts'],
                        verbose=False)
                    if applied and alpha >= 0.99:
                        if side == "R": n_R_int += 1
                        else: n_L_int += 1
                    elif applied: n_att_int += 1
                    else: n_rej_int += 1
        print(f"     int. TIP_R snapped={n_R_int}, TIP_L snapped={n_L_int}, "
              f"attenuated={n_att_int}, rejected={n_rej_int}")

    # ── [12] Final local repair on the residuals ─────────────────────────
    # FIX: the criterion is no longer just J<0 but a volume threshold that
    # also catches the "sliver" hex with almost-zero positive volume, which
    # Abaqus discards as "zero, small, or negative volume" in pre-processing.
    J = signed_jacobian_abaqus_center(nodes, elems)
    J_med   = float(np.median(np.abs(J))) if len(J) else 1.0
    J_tol   = max(cfg.get("min_volume_abs", 1e-3),
                  cfg.get("min_volume_rel", 0.02) * J_med)
    n_neg   = int((J < 0).sum())
    n_bad   = int((J < J_tol).sum())
    print(f"[12] J post-snap: min={J.min():+.3e} J<0: {n_neg}  "
          f"J<tol({J_tol:.3e}): {n_bad}")
    if n_bad > 0 and cfg.get('local_repair_iters', 0) > 0:
        print(f"     local repair su {n_bad} hex (J<0 o sliver)")
        bad_mask = J < J_tol
        nodes, _ = local_repair_smoothing(
            nodes, elems, M, R, N, bad_mask,
            neighborhood=cfg["local_repair_neighborhood"],
            iters=cfg["local_repair_iters"],
            alpha=cfg["local_repair_alpha"],
            J_tol=J_tol,
        )
        J = signed_jacobian_abaqus_center(nodes, elems)
        print(f"     after repair: J<0 = {int((J<0).sum())}  "
              f"J<tol = {int((J < J_tol).sum())}")

    # ── [12b] Final self-check: no hex must remain below threshold ────────
    # (the "18 elements with zero/negative volume" bug must not be able to come back
    #  silently into the .inp; better to fail/warn here than in Abaqus.)
    n_resid = int((J < J_tol).sum())
    if n_resid > 0:
        bad_ids = (np.where(J < J_tol)[0] + 1).tolist()  # 1-based, as in the .inp
        msg = (f"[12b] WARNING: {n_resid} flap hex remain below the volume "
               f"threshold (J<{J_tol:.3e}); Abaqus will discard them as "
               f"'zero/small/negative volume'. Elements (1-based): "
               f"{bad_ids[:30]}{' ...' if n_resid > 30 else ''}")
        print(msg)
        print("       Suggestions: increase local_repair_iters/neighborhood, "
              "reduce continuous_snap_distance, or n_thick>=2 on the tip.")
        if cfg.get("strict_volume_check", False):
            raise RuntimeError(msg)
    else:
        print(f"[12b] OK: all flap hex have J >= {J_tol:.3e}")

    # ── [12c] GUARD: Abaqus volume criterion (Gauss 2x2x2), not centroid ──
    # ERR-002: hex with J-centroid>0 but integrated volume <=0 pass the check
    # [12b] and fail the datacheck (ErrElemVolSmallNegZero). Here we replicate
    # the FATAL Abaqus criterion; repair (flip-eta / wedge collapse in the style
    # of the manual fix) or raise RuntimeError: never write a degenerate deck.
    from pipeline.flap_quality_guard import enforce_flap_quality
    mark_mode = cfg.get("flap_mark_degenerate", True)
    elems, marked_degenerate = enforce_flap_quality(
        nodes, elems,
        raise_on_residual=not mark_mode,   # mark_mode=True -> fail-soft
        return_marked=True,
    )
    if marked_degenerate:
        ids_1b = [int(i) + 1 for i in marked_degenerate]   # 1-based per .inp
        print(f"[12c] FAIL-SOFT: {len(marked_degenerate)} flap hex remain "
              f"degenerate after the repairs -> marked in *Elset=ERR_FLAP_DEGENERATE "
              f"and excluded from contact. .inp written anyway.")
        print(f"       ID (1-based): {ids_1b[:30]}"
              f"{' ...' if len(ids_1b) > 30 else ''}")
    J = signed_jacobian_abaqus_center(nodes, elems)

    # ── [13] Quality ──────────────────────────────────────────────────────
    vtk_grid = hex_to_vtk_grid(nodes, elems)
    sj = scaled_jacobian(vtk_grid)
    print("[13] Final quality:")
    print(f"     J Abaqus: min={J.min():+.3e} mean={J.mean():+.3e} max={J.max():+.3e}")
    print(f"     J<0: {int((J<0).sum())}")
    print(f"     VTK SJ: min={sj.min():+.3f} mean={sj.mean():+.3f} max={sj.max():+.3f}")
    print(sj_histogram(sj))

    # ── [14] Output ───────────────────────────────────────────────────────
    out_dir = os.path.dirname(cfg["output_inp"])
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    print(f"[14] INP: {cfg['output_inp']}")
    write_flap_inp(cfg["output_inp"], nodes, elems, M=M, R=R, N=N, cfg=cfg,
                   marked_degenerate=marked_degenerate)
    if cfg.get("output_vtu"):
        print(f"[15] VTU: {cfg['output_vtu']}")
        write_vtu(cfg["output_vtu"], vtk_grid, sj, J_abq=J)
    print("Done.")
    return dict(nodes=nodes, elems=elems, J=J, sj=sj, M=M, R=R, N=N)


if __name__ == "__main__":
    build_flap_hex(CFG)