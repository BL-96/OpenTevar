"""
flap_section_analyzer_v2.py
===========================
Version 2 of the flap section analyser.

Changes from v1:
  - BALANCED greedy selection: clusters of nearby keypoints are
    consolidated. Added constraints:
      * min_spacing_mm     : minimum arclength between keypoints
      * min_spacing_idx    : minimum section-index distance between keypoints
  - Pathological keypoint filter: discard keypoints where BOTH flap TIPs
    are further than max_tip_dist_mm from the inner aortic wall
  - COHERENT TL/FL identification: once TIP_R is decided for the first
    keypoint, the classification is propagated along the sweep using
    spatial proximity (avoids random flips)
  - Diagnostics: detailed log for each keypoint with all metrics

Usage:
    python flap_section_analyzer_v2.py                 # auto + report
    python flap_section_analyzer_v2.py --interactive   # open PyVista viewer
"""

import os
import re
import sys
import numpy as np
import vtk
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree


_HERE = os.path.dirname(os.path.abspath(__file__))


CFG = dict(
    input_sections    = os.path.join(_HERE, "flap_sections_smooth.vtp"),
    input_centerline  = os.path.join(_HERE, "flap_centerline.vtp"),
    input_aorta_inp   = os.path.join(_HERE, "output", "aorta_hex.inp"),
    cl_smoothing      = None,

    # Surface candidates for the inner aortic wall
    aorta_inner_surface_candidates = [
        "INNER_SURF", "INNERSURFACE", "INNER", "SURF_INNER", "SURF-INNER",
    ],
    aorta_inner_elset_candidates = [
        "_INNER_S6", "_INNER_S1", "EFLAP_INNER", "_EFLAP_INNER",
    ],
    aorta_inner_face_id = 6,

    # ── Keypoint selection ───────────────────────────────────────────────
    n_keypoints_target    = 13,
    twist_threshold_rad   = 0.25,    # accumulated twist threshold between keypoints
    pca_anisotropy_min    = 1.5,

    # spacing constraints
    min_spacing_mm        = 25.0,    # no keypoint pair closer than X mm
    min_spacing_idx       = 18,      # no keypoint pair closer than X sections

    # pathological keypoint filter
    use_tip_distance_filter = True,
    max_tip_dist_mm       = 5.0,     # discard section if BOTH tips > X mm from wall

    # wall-proximity weight for keypoint scoring (0 = pure twist, 1 = balanced)
    tip_proximity_weight  = 1.0,

    # ── Output ────────────────────────────────────────────────────────────
    output_proposed_indices = os.path.join(_HERE, "proposed_keypoints.txt"),
)


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def read_sections_vtp(path):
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
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path); r.Update()
    poly = r.GetOutput()
    pts = np.array([poly.GetPoint(i) for i in range(poly.GetNumberOfPoints())])
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
    return pts[keep]


def smooth_centerline(cl_pts, n_target=400, smoothing=None):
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
# Parse aorta INP -> inner wall nodes
# ─────────────────────────────────────────────────────────────────────────────

C3D8_FACE_NODES = {
    1: [0, 1, 2, 3], 2: [4, 5, 6, 7],
    3: [0, 1, 5, 4], 4: [1, 2, 6, 5],
    5: [2, 3, 7, 6], 6: [3, 0, 4, 7],
}


def parse_aorta_inp_inner_nodes(path, surface_candidates, elset_candidates,
                                  default_face_id=6):
    if not os.path.isfile(path):
        print(f"     [warn] aorta INP not found: {path}")
        return None, None
    nodes = {}; elements = {}; elsets = {}; surfaces = {}
    with open(path, "r") as f:
        lines = f.readlines()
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
          f"{len(elsets)} elsets, {len(surfaces)} surfaces")

    target_elset = None
    target_face_id = default_face_id
    surfaces_upper = {k.upper(): k for k in surfaces.keys() if k}
    for cand in surface_candidates:
        if cand.upper() in surfaces_upper:
            real_name = surfaces_upper[cand.upper()]
            refs = surfaces[real_name]
            if refs:
                target_elset, face_label = refs[0]
                m = re.match(r"S(\d+)", face_label, re.I)
                if m: target_face_id = int(m.group(1))
                print(f"     Inner wall via surface '{real_name}' "
                      f"-> elset '{target_elset}', face S{target_face_id}")
                break
    if target_elset is None:
        elsets_upper = {k.upper(): k for k in elsets.keys() if k}
        for cand in elset_candidates:
            if cand.upper() in elsets_upper:
                target_elset = elsets_upper[cand.upper()]
                m = re.search(r"_S(\d+)", target_elset, re.I)
                if m: target_face_id = int(m.group(1))
                print(f"     Inner wall via elset '{target_elset}', "
                      f"face S{target_face_id}")
                break
    if target_elset is None:
        return None, None
    face_local = C3D8_FACE_NODES[target_face_id]
    eids = elsets.get(target_elset, [])
    inner_node_ids = set()
    for eid in eids:
        if eid not in elements: continue
        _t, conn = elements[eid]
        for li in face_local:
            inner_node_ids.add(conn[li])
    inner_pts = np.array([nodes[nid] for nid in inner_node_ids])
    print(f"     {len(inner_pts):,} inner wall nodes")
    return nodes, inner_pts


# ─────────────────────────────────────────────────────────────────────────────
# Section analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_section(profile):
    centroid = profile.mean(axis=0)
    X = profile - centroid
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    normal = vh[-1]; normal /= np.linalg.norm(normal)
    Xp = X - (X @ normal)[:, None] * normal
    cov = Xp.T @ Xp
    eigvals, eigvecs = np.linalg.eigh(cov)
    e1 = eigvecs[:, -1]
    e1 -= (e1 @ normal) * normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    # TIP_R = max(+e1) of the profile in the plane
    proj_e1 = Xp @ e1
    idx_R_local = int(np.argmax(proj_e1))
    idx_L_local = int(np.argmin(proj_e1))
    TIP_R = profile[idx_R_local]
    TIP_L = profile[idx_L_local]
    return dict(
        centroid=centroid, normal=normal, e1=e1, e2=e2,
        eigvals=eigvals,
        TIP_R=TIP_R, TIP_L=TIP_L,
        idx_R_local=idx_R_local, idx_L_local=idx_L_local,
    )


def propagate_TL_FL_classification(infos, order):
    """
    [FIX A]
    Propagate TIP_R/TIP_L classification across sections using spatial
    proximity, NOT via PCA of each section (which can flip arbitrarily).

    First section (by arclength): TIP_R = max(+e1), TIP_L = min(+e1).
    Subsequent sections: TIP_candidate_A and B are the two PCA max/min points;
    A or B is assigned to TIP_R based on distance from the previous TIP_R.

    Modifies infos in-place: adds TIP_R_coherent and TIP_L_coherent.
    """
    if not order: return infos
    first_idx = order[0]
    infos[first_idx]['TIP_R_coherent'] = infos[first_idx]['TIP_R'].copy()
    infos[first_idx]['TIP_L_coherent'] = infos[first_idx]['TIP_L'].copy()
    n_swaps = 0
    for k in range(1, len(order)):
        cur = order[k]
        prev = order[k-1]
        prev_TIP_R = infos[prev]['TIP_R_coherent']
        # the 2 candidates = TIP_R and TIP_L (as defined by PCA of the current section)
        A = infos[cur]['TIP_R']
        B = infos[cur]['TIP_L']
        d_A_R = np.linalg.norm(A - prev_TIP_R)
        d_B_R = np.linalg.norm(B - prev_TIP_R)
        if d_A_R <= d_B_R:
            infos[cur]['TIP_R_coherent'] = A.copy()
            infos[cur]['TIP_L_coherent'] = B.copy()
        else:
            # swap: the PCA "logical" TIP_R is actually TIP_L
            # relative to the propagated classification
            infos[cur]['TIP_R_coherent'] = B.copy()
            infos[cur]['TIP_L_coherent'] = A.copy()
            n_swaps += 1
    return infos, n_swaps


def project_centerline(centroids, cl_pts):
    seg = np.linalg.norm(np.diff(cl_pts, axis=0), axis=1)
    s_cl = np.concatenate([[0.0], np.cumsum(seg)])
    s = []
    for c in centroids:
        d = np.linalg.norm(cl_pts - c, axis=1)
        s.append(s_cl[int(np.argmin(d))])
    return np.array(s), s_cl


def angle_between(u, v):
    return float(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0)))


def compute_metrics_all_sections(sections, cl_pts, inner_pts=None):
    print(f"     Analysing {len(sections)} sections...")
    infos = [analyze_section(p) for p in sections]
    centroids = np.array([info['centroid'] for info in infos])
    s_kp, s_cl = project_centerline(centroids, cl_pts)

    # sort by increasing arclength
    order = list(np.argsort(s_kp))

    # [FIX A] coherent propagation of TIP_R/TIP_L
    infos, n_swaps = propagate_TL_FL_classification(infos, order)
    print(f"     TL/FL propagation: {n_swaps} swaps for coherence")

    # metrics
    eigvals = np.array([info['eigvals'] for info in infos])
    aniso = np.sqrt(eigvals[:, -1] / np.maximum(eigvals[:, -2], 1e-12))

    # distance of coherent TIPs from the vessel wall
    if inner_pts is not None:
        tree = cKDTree(inner_pts)
        dist_R = np.zeros(len(infos))
        dist_L = np.zeros(len(infos))
        for i, info in enumerate(infos):
            dR, _ = tree.query(info['TIP_R_coherent'], k=1)
            dL, _ = tree.query(info['TIP_L_coherent'], k=1)
            dist_R[i] = float(dR); dist_L[i] = float(dL)
    else:
        dist_R = np.full(len(infos), np.nan)
        dist_L = np.full(len(infos), np.nan)

    # twist_rate (using TIP_R_coherent as reference)
    twist_rate = np.zeros(len(infos))
    # use normalised TIP_R - TIP_L vector as "flap sweep direction"
    # and compute twist as the angle between adjacent directions
    crescent_dir = np.zeros((len(infos), 3))
    for i, info in enumerate(infos):
        v = info['TIP_R_coherent'] - info['TIP_L_coherent']
        n = np.linalg.norm(v)
        crescent_dir[i] = v / n if n > 1e-9 else info['e1']
    for ord_i in range(1, len(order)):
        a = order[ord_i - 1]; b = order[ord_i]
        ds = s_kp[b] - s_kp[a]
        if ds < 1e-6: continue
        ang = angle_between(crescent_dir[a], crescent_dir[b])
        twist_rate[b] = ang / ds

    return dict(
        infos=infos,
        centroids=centroids,
        s_kp=s_kp, s_cl=s_cl, order=order,
        anisotropy=aniso,
        twist_rate=twist_rate,
        dist_R=dist_R, dist_L=dist_L,
        crescent_dir=crescent_dir,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Automatic BALANCED keypoint selection
# ─────────────────────────────────────────────────────────────────────────────

def select_keypoints_balanced(metrics, N_target, twist_threshold_rad,
                              pca_aniso_min, min_spacing_mm, min_spacing_idx,
                              max_tip_dist_mm=None, use_tip_filter=True,
                              tip_proximity_weight=1.0):
    """
    Greedy keypoint selection with spacing constraints and wall-proximity bias.

    The algorithm favours sections where the flap tips are close to the aortic
    inner wall, which promotes physical contact between the dissection flap and
    the vessel in the FEM simulation.

    Pipeline:
      1. Compute candidates: sections with anisotropy >= pca_aniso_min AND
         (if use_tip_filter) at least one TIP within max_tip_dist_mm from wall.
      2. Force first and last candidates.
      3. While accumulated twist in any interval exceeds threshold, insert the
         candidate with highest combined score (twist x proximity bonus) in
         that interval, subject to spacing constraints.
      4. If fewer than N_target: fill the longest gaps by picking the candidate
         with the best combined arc-position / wall-proximity score.
      5. If more than N_target: drop the keypoint with the lowest
         twist * proximity score (expendable = low twist AND far from wall).

    Parameters
    ----------
    tip_proximity_weight : float
        Weight for the wall-proximity bonus relative to twist.
        0 = pure twist criterion (original behaviour).
        1 = equal weighting (default).
        >1 = wall proximity dominates.

    Returns sorted list of section indices (by arclength).
    """
    s_kp = metrics['s_kp']
    twist_rate = metrics['twist_rate']
    aniso = metrics['anisotropy']
    dist_R = metrics['dist_R']
    dist_L = metrics['dist_L']
    order = metrics['order']
    n = len(s_kp)

    # Proximity bonus: 1 / (min_wall_dist + 1).  0 when distances are NaN.
    def _prox(i):
        dR, dL = dist_R[i], dist_L[i]
        if np.isnan(dR) or np.isnan(dL):
            return 0.0
        return 1.0 / (min(dR, dL) + 1.0)

    # Candidates: stable PCA + (optional) at least one tip near wall
    cand_mask = aniso >= pca_aniso_min
    if use_tip_filter and max_tip_dist_mm is not None and not np.all(np.isnan(dist_R)):
        both_far = (dist_R > max_tip_dist_mm) & (dist_L > max_tip_dist_mm)
        cand_mask = cand_mask & ~both_far
    n_cand = int(cand_mask.sum())
    print(f"     Candidates: {n_cand}/{n} "
          f"(aniso>={pca_aniso_min}, tip_filter={'on' if use_tip_filter else 'off'}, "
          f"proximity_weight={tip_proximity_weight})")
    if n_cand < 2:
        print("     [warn] Too few candidates — relaxing constraints")
        cand_mask = aniso >= pca_aniso_min
        n_cand = int(cand_mask.sum())
        if n_cand < 2:
            cand_mask = np.ones(n, dtype=bool)
            n_cand = n

    candidates_ordered = [i for i in order if cand_mask[i]]

    def _too_close(idx_a, idx_b):
        ds = abs(s_kp[idx_a] - s_kp[idx_b])
        di = abs(idx_a - idx_b)
        return ds < min_spacing_mm or di < min_spacing_idx

    # Step 0: anchor first and last candidates
    selected = [candidates_ordered[0], candidates_ordered[-1]]

    # Step 1: greedy twist + proximity pass
    def _best_in_interval(a, b):
        """
        Scan candidates in (a, b). Return (accumulated_twist, best_idx) where
        best_idx maximises twist_contribution * (1 + w * proximity_bonus).
        """
        sa, sb = s_kp[a], s_kp[b]
        if sa > sb:
            sa, sb = sb, sa
        in_range = [i for i in candidates_ordered if sa < s_kp[i] < sb]
        if not in_range:
            return 0.0, None
        total_twist = 0.0
        best_score = -np.inf
        best_idx = None
        prev_s = sa
        for i in in_range:
            ds = s_kp[i] - prev_s
            twist_contrib = twist_rate[i] * ds
            total_twist += twist_contrib
            score = twist_contrib * (1.0 + tip_proximity_weight * _prox(i))
            if score > best_score:
                best_score = score
                best_idx = i
            prev_s = s_kp[i]
        return total_twist, best_idx

    for _ in range(50):
        sel_sorted = sorted(selected, key=lambda i: s_kp[i])
        added = False
        for k in range(len(sel_sorted) - 1):
            a, b = sel_sorted[k], sel_sorted[k + 1]
            twist_total, mid_idx = _best_in_interval(a, b)
            if twist_total > twist_threshold_rad and mid_idx is not None:
                if any(_too_close(mid_idx, s) for s in selected):
                    continue
                selected.append(mid_idx)
                added = True
        if not added:
            break

    # Step 2: fill largest gaps — prefer candidates close to wall AND to gap centre
    while len(selected) < N_target:
        sel_sorted = sorted(selected, key=lambda i: s_kp[i])
        gaps = [(s_kp[b] - s_kp[a], a, b)
                for a, b in zip(sel_sorted, sel_sorted[1:])]
        gaps.sort(reverse=True)
        added = False
        for gap_len, a, b in gaps:
            if gap_len < min_spacing_mm * 2:
                continue
            s_mid = 0.5 * (s_kp[a] + s_kp[b])
            in_range = [i for i in candidates_ordered
                        if i not in selected
                        and s_kp[a] < s_kp[i] < s_kp[b]
                        and not any(_too_close(i, s) for s in selected)]
            if not in_range:
                continue
            # Combined score: arc-position balance + wall proximity
            norm = max(gap_len, 1.0)
            def _gap_score(i, _s_mid=s_mid, _norm=norm):
                arc = 1.0 - abs(s_kp[i] - _s_mid) / _norm
                return arc + tip_proximity_weight * _prox(i)
            best = max(in_range, key=_gap_score)
            selected.append(best)
            added = True
            break
        if not added:
            break

    # Step 3: prune excess — remove the section with lowest twist * proximity
    # (= low geometric significance AND far from wall = most expendable)
    while len(selected) > N_target:
        sel_sorted = sorted(selected, key=lambda i: s_kp[i])
        # Interior sections only (never remove anchors)
        candidates_to_drop = {sel_sorted[k]: twist_rate[sel_sorted[k]]
                               for k in range(1, len(sel_sorted) - 1)}
        if not candidates_to_drop:
            break
        def _keep_score(k):
            return candidates_to_drop[k] * (_prox(k) + 1e-9)
        worst = min(candidates_to_drop, key=_keep_score)
        selected.remove(worst)

    return sorted(selected, key=lambda i: s_kp[i])


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics_table(metrics, selected_indices=None, show_all=False):
    s_kp = metrics['s_kp']
    aniso = metrics['anisotropy']
    twist = metrics['twist_rate']
    dist_R = metrics['dist_R']
    dist_L = metrics['dist_L']
    order = metrics['order']

    print(f"\n{'idx':>5} {'s [mm]':>8} {'aniso':>7} {'twist':>10} "
          f"{'d_R':>7} {'d_L':>7} sel")
    print("-" * 65)
    selected_set = set(selected_indices) if selected_indices else set()
    for ord_i, i in enumerate(order):
        if not show_all and i not in selected_set: continue
        marker = " ★ " if i in selected_set else "   "
        warns = []
        if aniso[i] < 1.5: warns.append("aniso!")
        if twist[i] > 0.10: warns.append("twist!")
        if not np.isnan(dist_R[i]) and dist_R[i] > 5 and dist_L[i] > 5:
            warns.append("far!")
        warn_str = " " + " ".join(warns) if warns else ""
        print(f"{i:>5} {s_kp[i]:>8.2f} {aniso[i]:>7.2f} {twist[i]:>10.4f} "
              f"{dist_R[i]:>7.2f} {dist_L[i]:>7.2f}{marker}{warn_str}")


# ─────────────────────────────────────────────────────────────────────────────
# VIEWER PYVISTA
# ─────────────────────────────────────────────────────────────────────────────

def launch_interactive_viewer(sections, cl_pts, metrics, inner_pts=None,
                              initial_selection=None):
    try:
        import pyvista as pv
    except ImportError:
        print("WARNING: pyvista not installed. Run: pip install pyvista")
        return None

    selected = set(initial_selection) if initial_selection else set()
    plotter = pv.Plotter(window_size=(1500, 950))
    plotter.set_background("white")

    cl_poly = pv.lines_from_points(cl_pts)
    plotter.add_mesh(cl_poly, color="black", line_width=3)

    # inner vessel wall (if available)
    if inner_pts is not None and len(inner_pts) > 0:
        inner_cloud = pv.PolyData(inner_pts)
        plotter.add_mesh(inner_cloud, color="lightblue", point_size=2,
                         opacity=0.3, render_points_as_spheres=False)

    import matplotlib
    cmap = matplotlib.colormaps['RdYlBu_r']
    twist = metrics['twist_rate']
    twist_max = max(np.percentile(twist[twist > 0], 95) if (twist > 0).any() else 0.1,
                    1e-3)

    actor_by_index = {}

    def _section_to_polyline(pts):
        n = len(pts)
        lines = np.hstack([[n + 1], list(range(n)), [0]])
        return pv.PolyData(pts, lines=lines)

    def _color_for(i):
        if i in selected:
            return (0.0, 0.85, 0.0), 6
        t_norm = min(twist[i] / twist_max, 1.0)
        c = cmap(t_norm)[:3]
        return c, 2

    for i, sec in enumerate(sections):
        poly = _section_to_polyline(sec)
        color, lw = _color_for(i)
        actor = plotter.add_mesh(poly, color=color, line_width=lw,
                                  pickable=True, name=f"sec_{i}")
        actor_by_index[i] = (actor, poly)

    # e1 arrows (PCA direction) and flap sweep direction (TIP_R - TIP_L)
    infos = metrics['infos']
    centroids = metrics['centroids']
    for i in range(0, len(sections), 8):  # every 8 sections
        info = infos[i]
        e1_arrow = pv.Arrow(start=centroids[i],
                             direction=info['e1'] * 3.0,
                             tip_length=0.2, tip_radius=0.1, scale=3.0)
        plotter.add_mesh(e1_arrow, color="darkred", opacity=0.5)

    def _redraw(i):
        actor, poly = actor_by_index[i]
        color, lw = _color_for(i)
        plotter.remove_actor(actor)
        new_actor = plotter.add_mesh(poly, color=color, line_width=lw,
                                      pickable=True, name=f"sec_{i}")
        actor_by_index[i] = (new_actor, poly)

    def _on_pick(picked_mesh):
        for i, (actor, poly) in actor_by_index.items():
            if poly is picked_mesh:
                if i in selected:
                    selected.remove(i)
                    print(f"  - removed section {i}")
                else:
                    selected.add(i)
                    print(f"  + added section {i}")
                _redraw(i)
                print(f"  selection ({len(selected)}): {sorted(selected)}")
                return

    plotter.enable_mesh_picking(callback=_on_pick, show_message=False, color="green")

    def _print_selection():
        sel = sorted(selected)
        print(f"\n=== Current selection ({len(sel)}): ===")
        print(f"keypoint_indices = {sel}\n")

    def _save_selection():
        sel = sorted(selected)
        with open(CFG['output_proposed_indices'], "w") as f:
            f.write(f"# {len(sel)} keypoints selected via viewer\n")
            f.write(f"keypoint_indices = {sel}\n")
        print(f"\nSaved to: {CFG['output_proposed_indices']}\n")

    plotter.add_key_event("p", _print_selection)
    plotter.add_key_event("s", _save_selection)
    plotter.add_text(
        "Click section = add/remove  |  p=print  |  s=save  |  q=quit\n"
        "Green = selected | Red/Blue = twist hi/lo | Light blue = vessel wall",
        position="upper_left", font_size=10, color="black"
    )
    plotter.show()
    return sorted(selected)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    mode_interactive = "--interactive" in args or "-i" in args

    print("[1] Loading data")
    print(f"    sections:   {CFG['input_sections']}")
    sections = read_sections_vtp(CFG['input_sections'])
    print(f"    {len(sections)} sections total")
    print(f"    centreline: {CFG['input_centerline']}")
    cl_raw = read_centerline_vtp(CFG['input_centerline'])
    cl_pts, _T = smooth_centerline(cl_raw, n_target=400,
                                    smoothing=CFG.get("cl_smoothing"))
    L = float(np.linalg.norm(np.diff(cl_pts, axis=0), axis=1).sum())
    print(f"    L centerline = {L:.2f} mm")

    print("[2] Aorta INP (for TIP <-> wall distances)")
    _aorta_nodes, inner_pts = parse_aorta_inp_inner_nodes(
        CFG['input_aorta_inp'],
        surface_candidates=CFG['aorta_inner_surface_candidates'],
        elset_candidates=CFG['aorta_inner_elset_candidates'],
        default_face_id=CFG['aorta_inner_face_id'],
    )
    if inner_pts is None:
        print("    [warn] Aorta not available — TIP filter disabled")
        use_tip_filter = False
    else:
        use_tip_filter = CFG['use_tip_distance_filter']

    print("\n[3] Computing metrics for all sections")
    metrics = compute_metrics_all_sections(sections, cl_pts, inner_pts)

    print("\n[4] Automatic BALANCED keypoint selection")
    print(f"    target: {CFG['n_keypoints_target']} keypoints")
    print(f"    twist threshold: {CFG['twist_threshold_rad']} rad")
    print(f"    min spacing: {CFG['min_spacing_mm']} mm / {CFG['min_spacing_idx']} idx")
    print(f"    max tip dist (filter): {CFG['max_tip_dist_mm']} mm "
          f"({'active' if use_tip_filter else 'inactive'})")
    proposed = select_keypoints_balanced(
        metrics,

        N_target=CFG['n_keypoints_target'],
        twist_threshold_rad=CFG['twist_threshold_rad'],
        pca_aniso_min=CFG['pca_anisotropy_min'],
        min_spacing_mm=CFG['min_spacing_mm'],
        min_spacing_idx=CFG['min_spacing_idx'],
        max_tip_dist_mm=CFG['max_tip_dist_mm'],
        use_tip_filter=use_tip_filter,
        tip_proximity_weight=CFG.get('tip_proximity_weight', 1.0),
    )
    print(f"\n    Proposed {len(proposed)} keypoints:")
    print(f"    keypoint_indices = {proposed}")

    print_metrics_table(metrics, selected_indices=set(proposed))

    out_path = CFG['output_proposed_indices']
    with open(out_path, "w") as f:
        f.write(f"# {len(proposed)} keypoints proposed by analyser v2\n")
        f.write(f"# centreline L = {L:.2f} mm\n")
        f.write(f"keypoint_indices = {proposed}\n")
    print(f"\n[5] Saved to: {out_path}")

    if mode_interactive:
        print("\n[6] Viewer PyVista...")
        final = launch_interactive_viewer(sections, cl_pts, metrics, inner_pts,
                                           initial_selection=proposed)
        if final is not None:
            print(f"\nFinal selection: {final}")

    return proposed


def run_interactive():
    sys.argv = [sys.argv[0], "--interactive"]
    main()


if __name__ == "__main__":
    #main()
    run_interactive()
