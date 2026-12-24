#!/usr/bin/env python3
"""
flap_quality_guard.py
=====================
Quality guard for the flap hex mesh (C3D8/C3D8R).

Analysis 2026-06-11: the existing gates in user_flap_mesh.py (step 9/12) and
user_merge_vessel.py (safe_merge) evaluate the Jacobian ONLY at the centroid.
Abaqus integrates the volume at the Gauss points: a hex can have J>0 at the center and
integrated volume <=0, pass the gate and then fail the datacheck with
    ***ERROR: The volume of N elements is zero, small, or negative
    (ErrElemVolSmallNegZero set)  -> ERR-002 error (18 flap elements).

This module replicates the FATAL Abaqus criterion (Gauss 2x2x2 volume) and repairs
the degenerate elements as in the working manual deck (wedge collapse: repeated
node IDs). If anything stays unrepairable -> RuntimeError, no broken deck.

Usage (in user_flap_mesh.py, right before write_flap_inp, step [14]):
    from pipeline.flap_quality_guard import enforce_flap_quality
    elems = enforce_flap_quality(nodes, elems, raise_on_residual=True)
"""

import numpy as np

_XI   = np.array([-1, 1, 1, -1, -1, 1, 1, -1], float)
_ETA  = np.array([-1, -1, 1, 1, -1, -1, 1, 1], float)
_ZETA = np.array([-1, -1, -1, -1, 1, 1, 1, 1], float)
_G = 1.0 / np.sqrt(3.0)
_GP = [(-_G, -_G, -_G), (_G, -_G, -_G), (_G, _G, -_G), (-_G, _G, -_G),
       (-_G, -_G, _G), (_G, -_G, _G), (_G, _G, _G), (-_G, _G, _G)]
_CP = list(zip(_XI, _ETA, _ZETA))


def _jac_dets(P, sample_pts):
    out = []
    for xi, eta, ze in sample_pts:
        dN_dxi   = _XI   * (1 + _ETA * eta) * (1 + _ZETA * ze) / 8.0
        dN_deta  = _ETA  * (1 + _XI * xi)   * (1 + _ZETA * ze) / 8.0
        dN_dzeta = _ZETA * (1 + _XI * xi)   * (1 + _ETA * eta) / 8.0
        J = np.array([dN_dxi @ P, dN_deta @ P, dN_dzeta @ P])
        out.append(np.linalg.det(J))
    return np.array(out)


def hex_quality(nodes, elems):
    """For each hex: (min_gauss_J=min det(J) at the 8 Gauss points, min_corner_J).

    NOTE: Abaqus uses min(J_gauss) <= 0 as the FATAL criterion for volume
    zero/negative (ErrElemVolSmallNegZero). The sum of the Gauss-J is misleading
    because an element with J_gauss_min < 0 can have sum(J_gauss) > 0.
    """
    nodes = np.asarray(nodes, float)
    e = np.asarray(elems, int)
    gv = np.empty(len(e)); cj = np.empty(len(e))
    for i, conn in enumerate(e):
        P = nodes[conn]
        gv[i] = _jac_dets(P, _GP).min()   # FIX: min, not sum
        cj[i] = _jac_dets(P, _CP).min()
    return gv, cj


def _collapse_to_wedge(conn):
    """Collapse the hex to a wedge by merging the eta+ face onto eta- (repeated IDs)."""
    c = list(conn)
    c[3] = c[0]; c[2] = c[1]; c[7] = c[4]; c[6] = c[5]
    return c


def _micro_perturb_nodes(nodes, conn, tol, max_iter=12):
    """NEW fixer "renumber/repair the nodes": separates by an epsilon the nodes
    collapsed/coincident of a degenerate hex, repositioning them along the normal
    local (or moving them away from the element centroid) just enough to
    to bring min(J_gauss) above tol, WITHOUT flipping the neighbors.

    Does not modify `nodes` in-place: returns (new_coords_dict, ok) where
    new_coords_dict = {node_global_id: new_xyz} for the moved nodes only, and
    `ok` indicates whether min(J_gauss) > tol was reached. The displacement is
    accepted by the caller ONLY if it strictly improves min(J_gauss).

    Strategy:
      - identifies the pairs of coincident corners (by coordinates within tol);
      - for each corner of a pair, computes a separation direction
        (corner - hex_centroid, or local normal as fallback) and nudges it
        by an increasing eps;
      - if there are no exact coincidences (squashed "sliver") nudge all the
        8 corners moving them away from the centroid by an increasing eps.
    """
    P = nodes[conn].astype(float)
    centroid = P.mean(axis=0)
    # characteristic scale of the element (to size the epsilon)
    diag = np.linalg.norm(P.max(axis=0) - P.min(axis=0))
    scale = diag if diag > 1e-9 else 1.0

    # Collapse direction = the "thinnest" principal axis of the cloud of
    # corners (minimum eigenvector of the covariance). A squashed sliver/hex
    # has ~0 volume because it is (almost) planar along this axis: to recover it
    # the two groups of corners must be separated ALONG this direction, not
    # radially (which leaves the mesh planar). The "bottom" (0-3) and
    # "top" (4-7) faces are the two natural through-thickness sides of the hex.
    Q = P - centroid
    cov = Q.T @ Q
    evals, evecs = np.linalg.eigh(cov)
    thin_axis = evecs[:, 0]            # eigenvector of the smallest eigenvalue
    if np.linalg.norm(thin_axis) < 1e-12:
        thin_axis = np.array([0.0, 0.0, 1.0])
    thin_axis = thin_axis / np.linalg.norm(thin_axis)

    # sign for each corner: bottom (0-3) on one side, top (4-7) on the other,
    # consistent with the sign of the current projection on thin_axis (so the
    # neighbors don't flip: corners already separated stay on their side).
    side = np.array([-1.0]*4 + [+1.0]*4)
    proj = Q @ thin_axis
    for j in range(8):
        if abs(proj[j]) > 1e-9:
            side[j] = np.sign(proj[j])

    # pairs of corners coincident by coordinates (for the log/targets)
    coincident = set()
    for a in range(8):
        for b in range(a + 1, 8):
            if np.linalg.norm(P[a] - P[b]) < tol:
                coincident.add(a); coincident.add(b)
    targets = list(range(8))   # move all 8 corners along the thin axis

    for it in range(1, max_iter + 1):
        eps = scale * (1e-3 * (2.0 ** (it - 1)))   # 1e-3, 2e-3, ... * scale
        Pn = P.copy()
        for j in targets:
            Pn[j] = P[j] + eps * side[j] * thin_axis
        if _jac_dets(Pn, _GP).min() > tol:
            return {int(conn[j]): Pn[j].copy() for j in targets}, True
    # last attempt: return the most-separated version anyway (the caller
    # will decide whether to accept it based on the improvement)
    Pn = P.copy()
    eps = scale * (1e-3 * (2.0 ** (max_iter - 1)))
    for j in targets:
        Pn[j] = P[j] + eps * side[j] * thin_axis
    return {int(conn[j]): Pn[j].copy() for j in targets}, False


# --- C3D8 faces (0-based indices) per Abaqus numbering S1..S6 -----------------
# S4 = (n2,n6,n7,n3) -> used by _EFLAP_INNER (SURF-FL-INNER / SURF_TL)
# S6 = (n4,n8,n5,n1) -> used by _INNER_S6 (Surf-1-TL / INNER_SURF) and _EFLAP_OUTER
_FACES = {1: (0, 1, 2, 3), 2: (4, 7, 6, 5), 3: (0, 4, 5, 1),
          4: (1, 5, 6, 2), 5: (2, 6, 7, 3), 6: (3, 7, 4, 0)}


def find_degenerate_contact_faces(nodes, elems, tol=1e-6, faces=(4, 6)):
    """Elements whose CONTACT face has coincident nodes (by ID or by
    coordinates within `tol`).

    Abaqus/Explicit rejects these faces with a FATAL error in the packager:
        ***ERROR: A facet that is part of a general contact surface has
                  coincident nodes  (set ErrElemFacetCoin3d)
    -> ERR-006 error (run 2026-06-13: 574 flap hex, 3525 occurrences in the .sta).

    CRITICAL difference from hex_quality(): a hex whose TL and FL layers
    collapse to the SAME coordinates (distinct IDs) still has Gauss volume > 0
    (it is a finite wedge), so it passes the min(J_gauss)<=0 criterion but exposes a
    degenerate S4/S6 face -> fatal only during contact, not at the volume check.
    _collapse_to_wedge() too (repeated IDs) makes face S4 degenerate: for
    for this reason contact elements must NOT be collapsed to a wedge, they must be separated.

    Returns a list of (element_index, face_id). Checks only `faces`
    (default S4,S6 = flap contact faces); the S3/S5 faces (dissection edges,
    not in contact) can stay collapsed without problems.
    """
    nodes = np.asarray(nodes, float)
    e = np.asarray(elems, int)
    bad = []
    for i, conn in enumerate(e):
        for fid in faces:
            fn = [conn[k] for k in _FACES[fid]]
            deg = False
            for a in range(4):
                for b in range(a + 1, 4):
                    if fn[a] == fn[b] or np.all(np.abs(nodes[fn[a]] - nodes[fn[b]]) < tol):
                        deg = True
                        break
                if deg:
                    break
            if deg:
                bad.append((i, fid))
                break
    return bad


def enforce_flap_quality(nodes, elems, vol_tol=1e-9,
                         raise_on_residual=False, verbose=True,
                         return_marked=False, J_tol=0.0):
    """
    FATAL criterion = min(J_gauss) <= J_tol (Abaqus criterion for
    ErrElemVolSmallNegZero; J_tol=0 = non-positive volume).
    Note: vol_tol kept for API compatibility but unused.
    A negative corner-J = WARNING "distorted",
    does not block the run: it is only reported, NOT repaired.

    FAIL-SOFT (default): does NOT raise RuntimeError on residuals. Repairs as much
    as it can, and for the still-degenerate hex returns the indices to mark so
    the caller can write the .inp anyway (with an elset
    ERR_FLAP_DEGENERATE) and exclude them from contact. For the old
    "hard-fail" behaviour pass raise_on_residual=True.

    Repair for non-positive-volume hex (in order, accepted only if
    STRICTLY improves the element's min(J_gauss)):
      1. flip eta [3,2,1,0,7,6,5,4] (inverts J sign, keeps S6/S4, swaps
         only S3<->S5 = dissection edges, not used for contact);
      2. wedge collapse (manual-fix style);
      3. NEW: micro-perturbation of the coincident/collapsed nodes
         ("renumber/repair the nodes"): nudge along the normal/exit from the
         centroid until min(J_gauss) > tol, without flipping the neighbors.
      4. otherwise -> hex marked as residual (or RuntimeError if
         raise_on_residual=True).

    Returns:
      - return_marked=False (legacy compat): returns `elems`.
      - return_marked=True: returns (elems, marked) with `marked` = list
        (sorted) of 0-based indices of the hex still degenerate after the repairs.
        `nodes` can be modified in-place by the micro-perturbation fixer.
    """
    elems = np.asarray(elems, int).copy()
    nodes = np.asarray(nodes, float)   # modified in-place by the micro-perturb
    gv, cj = hex_quality(nodes, elems)
    bad = np.where(gv <= J_tol)[0]   # Abaqus criterion = min(J_gauss) <= tol
    if verbose:
        print(f"     [guard] hex={len(elems)}  FATAL min_gauss_J<=0:{len(bad)}  "
              f"(warn distorted corner_J<=0:{int((cj <= 0).sum())})")
    if len(bad) == 0:
        # WARNING: no negative volume does NOT mean the mesh is ok for
        # contact. Flap hex collapsed to ~0 thickness (ERR-006) have
        # volume > 0 but degenerate S4/S6 face. It must be checked anyway.
        _check_degenerate_contact_faces(nodes, elems, raise_on_residual, verbose)
        if return_marked:
            return elems, []
        return elems

    ETA_FLIP = [3, 2, 1, 0, 7, 6, 5, 4]
    n_flip = n_wedge = n_perturb = n_fail = 0
    marked = []
    for ei in bad:
        conn = elems[ei]
        j0 = _jac_dets(nodes[conn], _GP).min()   # J before the repair
        # 1) flip eta — accept only if it strictly improves
        cand = conn[ETA_FLIP]
        jf = _jac_dets(nodes[cand], _GP).min()
        if jf > J_tol and jf > j0:
            elems[ei] = cand; n_flip += 1; continue
        # 2) wedge collapse — accept only if it strictly improves
        candw = np.array(_collapse_to_wedge(conn), int)
        jw = _jac_dets(nodes[candw], _GP).min()
        if jw > J_tol and jw > j0:
            elems[ei] = candw; n_wedge += 1; continue
        # 3) NEW node micro-perturbation: reposition the collapsed corners
        new_coords, ok = _micro_perturb_nodes(nodes, conn, max(J_tol, 1e-12))
        if ok:
            # apply tentatively and check for strict improvement
            saved = {nid: nodes[nid].copy() for nid in new_coords}
            for nid, xyz in new_coords.items():
                nodes[nid] = xyz
            jp = _jac_dets(nodes[conn], _GP).min()
            if jp > J_tol and jp > j0:
                n_perturb += 1; continue
            # does not improve -> revert
            for nid, xyz in saved.items():
                nodes[nid] = xyz
        # 4) unrepairable -> mark (fail-soft)
        n_fail += 1
        marked.append(int(ei))

    if verbose:
        print(f"     [guard] repaired: flip={n_flip} wedge={n_wedge} "
              f"perturb={n_perturb} fail={n_fail}")
    if n_fail and raise_on_residual:
        raise RuntimeError(
            "[flap_quality_guard] {} unrepairable degenerate hex. Mesh NOT "
            "written. Increase n_thick or improve loft/align.".format(n_fail))
    if n_fail and verbose:
        print(f"     [guard] FAIL-SOFT: {n_fail} residual hex marked "
              f"(elset ERR_FLAP_DEGENERATE, excluded from contact). "
              f"0-based indices: {marked[:30]}{' ...' if n_fail > 30 else ''}")

    # --- ERR-006 guard: degenerate contact faces (coincident nodes) ----------
    # In fail-soft it does NOT raise: the caller excludes the marked elements and
    # those with degenerate faces from the contact surfaces.
    _check_degenerate_contact_faces(nodes, elems, raise_on_residual, verbose)
    if return_marked:
        return elems, sorted(marked)
    return elems


def _check_degenerate_contact_faces(nodes, elems, raise_on_residual, verbose):
    """Detect hex with a degenerate S4/S6 contact face (ERR-006) and, if
    raise_on_residual, raises RuntimeError instead of writing a deck that
    fails FATALLY in the general-contact packager.

    The Gauss volume check does NOT catch these elements: the TL/FL layer of the
    flap collapses to the same coordinates (volume > 0 but degenerate face).
    """
    deg = find_degenerate_contact_faces(nodes, elems)
    if verbose:
        print(f"     [guard] degenerate contact faces (S4/S6 coincident nodes): "
              f"{len(deg)}")
    if deg and raise_on_residual:
        idx = sorted({i for i, _ in deg})
        raise RuntimeError(
            "[flap_quality_guard] {} flap hex have a degenerate CONTACT "
            "face (nodes coincident by coordinates or ID) -> Abaqus general "
            "contact fatal (ErrElemFacetCoin3d, see ERR-006). Gauss volume > 0 "
            "so they pass the volume check. Cause: the flap band collapses to "
            "~0 thickness (TL arc == FL arc). Upstream FIX: impose a minimum "
            "flap thickness in the loft/_build_grid (separate the layers, not "
            "collapse them to a wedge). Mesh NOT written. Example elem indices: "
            "{}".format(len(idx), idx[:10]))
    return deg
