"""
merge_aorta_flap_v2.py
======================
Merge conforming aorta + flap into a single INP with a SINGLE Part 'AORTA-1'.

Differences from v1:
  - DETAILED post-merge REPORT: lists all problematic hex (J<=0,
    min_edge too small, low SJ), with centroid coordinates,
    owning elset (vessel or flap), and the state of the nodes (which ones
    have been merged).
  - Safe-merge filter: before merging, checks that the fusion does not
    degenerate the impacted hex. If fusing a flap node with the
    aorta worsens J beyond the threshold, it leaves it unmerged (with a warning).
  - .vtu output of the merged INP for inspection in ParaView.

Strategy:
  1. Parse INP aorta + flap
  2. KDTree of the aorta nodes
  3. For each flap node "candidate for merge" (in the specified nsets):
       - Find the nearest aorta node
       - If distance < tolerance:
           - Simulate the fusion (move the flap node onto the aorta node)
           - Compute the Abaqus J of the impacted flap hex
           - If quality stays acceptable -> register the merge
           - Otherwise -> do not merge, warn
  4. Rebuilds the unified part
  5. Final check: Abaqus J and SJ of ALL hex (vessel + flap)
  6. Print a report of the problematic elements
"""

import numpy as np
from scipy.spatial import cKDTree


CFG = dict(
    input_aorta_inp   = "output/aorta_hex.inp",
    input_flap_inp    = "output/flap_hex.inp",
    output_merged_inp = "output/dissected_aorta.inp",
    output_merged_vtu = "output/dissected_aorta.vtu",  # for ParaView

    merge_tolerance_mm = 0.15,
    flap_edge_nsets   = ["FLAPedge_TL", "FLAPedge_FL"],
    aorta_target_nsets = [],

    part_name        = "AORTA-1",
    instance_name    = "AORTA-1-1",

    write_solid_section = True,
    material_name_artery = "ARTERY_MAT",
    material_name_flap   = "FLAP_MAT",
    use_single_material  = False,

    # ── safe merge ────────────────────────────────────────────────────────
    safe_merge          = True,
    safe_J_abs_min      = 0.05,    # minimum acceptable J post-merge
    safe_J_ratio        = 0.5,     # minimum ratio J_post/J_pre
    safe_merge_verbose  = False,

    # ── report ────────────────────────────────────────────────────────────
    report_sj_threshold     = 0.2,   # report hex with SJ < this threshold
    report_min_edge_thresh  = 0.05,  # mm
    report_max_lines        = 50,    # maximum number of hex listed
)


# ─────────────────────────────────────────────────────────────────────────────
# Parser INP
# ─────────────────────────────────────────────────────────────────────────────

def _parse_keyword_line(line):
    parts = [p.strip() for p in line.lstrip("*").split(",")]
    kw = parts[0].split()[0]
    opts = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            opts[k.strip().lower()] = v.strip()
        else:
            opts[p.strip().lower()] = None
    return kw, opts


def _expand_generate(line):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 3:
        try:
            a, b, s = int(parts[0]), int(parts[1]), int(parts[2])
            return list(range(a, b + 1, s))
        except ValueError:
            return None
    return None


def parse_inp(path):
    with open(path, "r") as f:
        raw_lines = f.readlines()
    nodes = {}; elements = {}; nsets = {}; elsets = {}; surfaces = {}
    part_name = None
    mode = None
    current_name = None
    current_etype = None
    is_generate = False
    current_buffer = []
    nset_inline = None

    def _flush_buffer():
        nonlocal current_buffer, is_generate
        if not current_buffer: return
        ids = []
        for line in current_buffer:
            if is_generate:
                gen = _expand_generate(line)
                if gen is not None: ids.extend(gen)
            else:
                for tok in line.split(","):
                    tok = tok.strip()
                    if tok:
                        try: ids.append(int(tok))
                        except ValueError: pass
        if mode == "nset":
            nsets.setdefault(current_name, []).extend(ids)
        elif mode == "elset":
            elsets.setdefault(current_name, []).extend(ids)
        current_buffer = []
        is_generate = False

    for raw_line in raw_lines:
        line = raw_line.rstrip("\r\n").strip()
        if not line: continue
        if line.startswith("**"): continue
        if line.startswith("*"):
            if mode in ("nset", "elset"):
                _flush_buffer()
            kw, opts = _parse_keyword_line(line)
            kw_lower = kw.lower()
            if kw_lower == "part":
                part_name = opts.get("name")
                mode = None
            elif kw_lower == "node":
                mode = "node"
                nset_inline = opts.get("nset")
                current_name = nset_inline
            elif kw_lower == "element":
                mode = "elem"
                current_etype = opts.get("type", "UNKNOWN").upper()
                if "elset" in opts:
                    elsets.setdefault(opts["elset"], [])
                    current_name = opts["elset"]
                else:
                    current_name = None
            elif kw_lower == "nset":
                mode = "nset"
                current_name = opts.get("nset")
                is_generate = "generate" in opts
            elif kw_lower == "elset":
                mode = "elset"
                current_name = opts.get("elset")
                is_generate = "generate" in opts
            elif kw_lower == "surface":
                mode = "surface"
                current_name = opts.get("name")
                surfaces[current_name] = []
            else:
                mode = None
            continue
        if mode == "node":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                nid = int(parts[0])
                xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                nodes[nid] = xyz
                if current_name:
                    nsets.setdefault(current_name, []).append(nid)
        elif mode == "elem":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 9:
                eid = int(parts[0])
                conn = [int(p) for p in parts[1:9]]
                elements[eid] = {"type": current_etype, "conn": conn}
                if current_name:
                    elsets.setdefault(current_name, []).append(eid)
        elif mode in ("nset", "elset"):
            current_buffer.append(line)
        elif mode == "surface":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                surfaces[current_name].append((parts[0], parts[1]))
    if mode in ("nset", "elset"):
        _flush_buffer()
    return dict(nodes=nodes, elements=elements, nsets=nsets,
                elsets=elsets, surfaces=surfaces, part_name=part_name)


# ─────────────────────────────────────────────────────────────────────────────
# J Abaqus
# ─────────────────────────────────────────────────────────────────────────────

ABQ_XI   = np.array([-1, +1, +1, -1, -1, +1, +1, -1], dtype=float)
ABQ_ETA  = np.array([-1, -1, +1, +1, -1, -1, +1, +1], dtype=float)
ABQ_ZETA = np.array([-1, -1, -1, -1, +1, +1, +1, +1], dtype=float)

HEX_EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
             (0,4),(1,5),(2,6),(3,7)]


def jacobian_subset(nodes_array, elems_array, indices):
    if len(indices) == 0: return np.array([])
    P = nodes_array[elems_array[indices]]
    dxi   = np.einsum('i,nij->nj', ABQ_XI   / 8.0, P)
    deta  = np.einsum('i,nij->nj', ABQ_ETA  / 8.0, P)
    dzeta = np.einsum('i,nij->nj', ABQ_ZETA / 8.0, P)
    return np.einsum('ij,ij->i', np.cross(dxi, deta), dzeta)


def jacobian_all(nodes_array, elems_array):
    P = nodes_array[elems_array]
    dxi   = np.einsum('i,nij->nj', ABQ_XI   / 8.0, P)
    deta  = np.einsum('i,nij->nj', ABQ_ETA  / 8.0, P)
    dzeta = np.einsum('i,nij->nj', ABQ_ZETA / 8.0, P)
    return np.einsum('ij,ij->i', np.cross(dxi, deta), dzeta)


def min_edge_lengths(nodes_array, elems_array):
    P = nodes_array[elems_array]
    eds = np.empty((len(elems_array), len(HEX_EDGES)))
    for k, (a, b) in enumerate(HEX_EDGES):
        eds[:, k] = np.linalg.norm(P[:, a] - P[:, b], axis=1)
    return eds.min(axis=1)


def scaled_jacobian_safe(nodes_array, elems_array):
    """Approximate in-house SJ (without depending on VTK) to avoid overflow."""
    P = nodes_array[elems_array]
    # for each hex node, compute |xi|, |eta|, |zeta| edge lengths
    # SJ_local_i = (xi_i x eta_i . zeta_i) / (|xi_i|*|eta_i|*|zeta_i|)
    # and then SJ = min_i SJ_local_i
    # Definitions:
    # vert 0: xi=v01, eta=v03, zeta=v04
    # vert 1: xi=v12, eta=v10, zeta=v15  (negation of 01)
    # ... for simplicity we use only the centroid:
    dxi   = np.einsum('i,nij->nj', ABQ_XI   / 8.0, P)
    deta  = np.einsum('i,nij->nj', ABQ_ETA  / 8.0, P)
    dzeta = np.einsum('i,nij->nj', ABQ_ZETA / 8.0, P)
    norm_xi = np.linalg.norm(dxi, axis=1)
    norm_eta = np.linalg.norm(deta, axis=1)
    norm_zeta = np.linalg.norm(dzeta, axis=1)
    den = norm_xi * norm_eta * norm_zeta
    J = np.einsum('ij,ij->i', np.cross(dxi, deta), dzeta)
    sj = np.where(den > 1e-30, J / den, 0.0)
    sj = np.clip(sj, -1.5, 1.5)  # in practice it must be in [-1, 1]
    return sj


# ─────────────────────────────────────────────────────────────────────────────
# SAFE MERGE
# ─────────────────────────────────────────────────────────────────────────────

def find_merge_candidates(part_aorta, part_flap, flap_edge_nsets,
                          aorta_target_nsets, tol_mm):
    """
    Finds the candidate pairs (flap_nid, aorta_nid, distance) within
    tolerance. Does NOT apply the merge: report only.
    """
    if aorta_target_nsets:
        aorta_target_ids = set()
        for nset in aorta_target_nsets:
            if nset in part_aorta["nsets"]:
                aorta_target_ids.update(part_aorta["nsets"][nset])
            else:
                print(f"     WARN: nset '{nset}' not found in the vessel")
    else:
        aorta_target_ids = set(part_aorta["nodes"].keys())
    if not aorta_target_ids:
        return [], dict(n_candidates=0)
    aorta_target_list = sorted(aorta_target_ids)
    aorta_coords = np.array([part_aorta["nodes"][nid] for nid in aorta_target_list])
    tree = cKDTree(aorta_coords)

    flap_candidate_ids = set()
    for nset in flap_edge_nsets:
        if nset in part_flap["nsets"]:
            flap_candidate_ids.update(part_flap["nsets"][nset])
        else:
            print(f"     WARN: nset '{nset}' not found in the flap")
    if not flap_candidate_ids:
        return [], dict(n_candidates=0)
    flap_candidate_list = sorted(flap_candidate_ids)
    flap_coords = np.array([part_flap["nodes"][nid] for nid in flap_candidate_list])

    dists, idxs = tree.query(flap_coords, k=1)
    candidates = []
    for fcid, d, aidx in zip(flap_candidate_list, dists, idxs):
        if d <= tol_mm:
            candidates.append((fcid, aorta_target_list[aidx], float(d)))
    return candidates, dict(
        n_candidates=len(candidates),
        n_flap_total=len(flap_candidate_list),
        max_dist=max((d for _, _, d in candidates), default=0.0),
        mean_dist=np.mean([d for _, _, d in candidates]) if candidates else 0.0,
    )


def safe_filter_merges(candidates, part_aorta, part_flap, cfg):
    """
    For each candidate (fnid, anid, dist), simulate the fusion and check
    that the flap hex containing fnid do not degenerate.
    Returns the ACCEPTED pairs.
    """
    if not cfg.get("safe_merge", True):
        return [(fnid, anid) for fnid, anid, _ in candidates], []

    # numpy array of the flap elements (in order: eid sorted)
    flap_eids = sorted(part_flap["elements"].keys())
    # map flap nodes -> array index
    flap_nids = sorted(part_flap["nodes"].keys())
    flap_nid_to_idx = {n: i for i, n in enumerate(flap_nids)}
    flap_nodes_arr = np.array([part_flap["nodes"][n] for n in flap_nids])
    flap_elems_arr = np.array([
        [flap_nid_to_idx[part_flap["elements"][e]["conn"][k]] for k in range(8)]
        for e in flap_eids
    ], dtype=int)

    # map flap node -> indices of elements containing it
    node_to_elem = [[] for _ in range(len(flap_nids))]
    for ei, conn in enumerate(flap_elems_arr):
        for n in conn:
            node_to_elem[n].append(ei)

    accepted = []
    rejected = []
    for fnid, anid, dist in candidates:
        if fnid not in flap_nid_to_idx:
            continue
        f_idx = flap_nid_to_idx[fnid]
        aorta_pos = part_aorta["nodes"][anid]
        affected = node_to_elem[f_idx]
        if not affected:
            accepted.append((fnid, anid))
            continue
        affected_arr = np.array(affected, dtype=int)
        # J pre
        J_pre = jacobian_subset(flap_nodes_arr, flap_elems_arr, affected_arr)
        J_pre_min = float(J_pre.min())
        # simulate displacement
        old_pos = flap_nodes_arr[f_idx].copy()
        flap_nodes_arr[f_idx] = aorta_pos
        J_post = jacobian_subset(flap_nodes_arr, flap_elems_arr, affected_arr)
        J_post_min = float(J_post.min())
        # accept if: J_post_min >= safe_J_abs_min AND J_post_min >= safe_J_ratio * J_pre_min
        threshold = max(cfg["safe_J_abs_min"], cfg["safe_J_ratio"] * J_pre_min)
        if J_post_min >= threshold:
            accepted.append((fnid, anid))
            # keep the displacement
        else:
            flap_nodes_arr[f_idx] = old_pos
            rejected.append((fnid, anid, dist, J_pre_min, J_post_min))
            if cfg["safe_merge_verbose"]:
                print(f"     [reject] flap_nid {fnid}: J_pre={J_pre_min:.3e} "
                      f"-> J_post={J_post_min:.3e} < {threshold:.3e}")

    return accepted, rejected


def build_merged_part(part_aorta, part_flap, merge_pairs):
    aorta_nodes = part_aorta["nodes"]
    flap_nodes  = part_flap["nodes"]
    aorta_elements = part_aorta["elements"]
    flap_elements  = part_flap["elements"]
    merge_map = {fnid: anid for fnid, anid in merge_pairs}

    max_aorta_nid = max(aorta_nodes.keys())
    flap_node_map = {}
    new_nodes = dict(aorta_nodes)
    next_nid = max_aorta_nid + 1
    flap_only_nids = []
    for fnid in sorted(flap_nodes.keys()):
        if fnid in merge_map:
            flap_node_map[fnid] = merge_map[fnid]
        else:
            flap_node_map[fnid] = next_nid
            new_nodes[next_nid] = flap_nodes[fnid]
            flap_only_nids.append(next_nid)
            next_nid += 1

    max_aorta_eid = max(aorta_elements.keys())
    flap_elem_map = {}
    new_elements = dict(aorta_elements)
    next_eid = max_aorta_eid + 1
    flap_only_eids = []
    for feid in sorted(flap_elements.keys()):
        new_conn = [flap_node_map[n] for n in flap_elements[feid]["conn"]]
        new_elements[next_eid] = {"type": flap_elements[feid]["type"], "conn": new_conn}
        flap_elem_map[feid] = next_eid
        flap_only_eids.append(next_eid)
        next_eid += 1

    new_nsets = {}
    for name, ids in part_aorta["nsets"].items():
        new_nsets[name] = sorted(set(ids))
    for name, ids in part_flap["nsets"].items():
        remapped = sorted({flap_node_map[i] for i in ids if i in flap_node_map})
        new_name = f"FLAP_{name}" if name in new_nsets else name
        new_nsets[new_name] = remapped
    new_nsets["NARTERY"] = sorted(aorta_nodes.keys())
    new_nsets["FLNODES"] = sorted(flap_only_nids)
    new_nsets["MEMBRANENODES"] = sorted(flap_only_nids)
    new_nsets["NALL"] = sorted(new_nodes.keys())

    new_elsets = {}
    for name, ids in part_aorta["elsets"].items():
        new_elsets[name] = sorted(set(ids))
    for name, ids in part_flap["elsets"].items():
        remapped = sorted({flap_elem_map[i] for i in ids if i in flap_elem_map})
        new_name = f"FLAP_{name}" if name in new_elsets else name
        new_elsets[new_name] = remapped
    new_elsets["EARTERY"] = sorted(aorta_elements.keys())
    new_elsets["MEMBRANEELEMENTSFL"] = sorted(flap_only_eids)
    new_elsets["EALL"] = sorted(new_elements.keys())

    new_surfaces = {}
    for name, refs in part_aorta["surfaces"].items():
        new_surfaces[name] = list(refs)
    for name, refs in part_flap["surfaces"].items():
        new_refs = []
        for elset_ref, face_label in refs:
            if elset_ref in part_flap["elsets"] and elset_ref in part_aorta["elsets"]:
                new_refs.append((f"FLAP_{elset_ref}", face_label))
            else:
                new_refs.append((elset_ref, face_label))
        if name in new_surfaces:
            new_surfaces[f"FLAP_{name}"] = new_refs
        else:
            new_surfaces[name] = new_refs

    return dict(nodes=new_nodes, elements=new_elements, nsets=new_nsets,
                elsets=new_elsets, surfaces=new_surfaces,
                flap_node_map=flap_node_map, flap_elem_map=flap_elem_map,
                flap_only_nids=flap_only_nids, flap_only_eids=flap_only_eids,
                aorta_eids=set(aorta_elements.keys()),
                flap_eids_new=set(flap_only_eids))


# ─────────────────────────────────────────────────────────────────────────────
# POST-MERGE QUALITY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def diagnose_quality(merged, cfg):
    """Compute J, SJ, min_edge for each hex of the merged mesh. Prints a report."""
    nodes_dict = merged["nodes"]
    elements_dict = merged["elements"]
    eids_sorted = sorted(elements_dict.keys())
    nids_sorted = sorted(nodes_dict.keys())
    nid_to_idx = {n: i for i, n in enumerate(nids_sorted)}
    nodes_arr = np.array([nodes_dict[n] for n in nids_sorted])
    # only C3D8/C3D8R hex
    hex_eids = [e for e in eids_sorted
                if elements_dict[e]["type"] in ("C3D8", "C3D8R", "C3D8H")]
    elems_arr = np.array([
        [nid_to_idx[elements_dict[e]["conn"][k]] for k in range(8)]
        for e in hex_eids
    ], dtype=int)

    J = jacobian_all(nodes_arr, elems_arr)
    sj = scaled_jacobian_safe(nodes_arr, elems_arr)
    minedge = min_edge_lengths(nodes_arr, elems_arr)

    aorta_eid_set = merged["aorta_eids"]
    flap_eid_set = merged["flap_eids_new"]

    # bad mask
    bad_J = J < 0
    bad_sj = sj < cfg["report_sj_threshold"]
    bad_edge = minedge < cfg["report_min_edge_thresh"]
    bad_any = bad_J | bad_sj | bad_edge

    n_bad_J = int(bad_J.sum())
    n_bad_sj = int(bad_sj.sum())
    n_bad_edge = int(bad_edge.sum())
    n_bad_any = int(bad_any.sum())

    n_aorta_bad = 0; n_flap_bad = 0
    for i in np.where(bad_any)[0]:
        eid = hex_eids[i]
        if eid in aorta_eid_set: n_aorta_bad += 1
        elif eid in flap_eid_set: n_flap_bad += 1

    print("\n     ── POST-MERGE QUALITY REPORT ──")
    print(f"     total elements   : {len(hex_eids):,}")
    print(f"     J<0              : {n_bad_J}")
    print(f"     SJ<{cfg['report_sj_threshold']}         : {n_bad_sj}")
    print(f"     min_edge<{cfg['report_min_edge_thresh']}mm  : {n_bad_edge}")
    print(f"     BAD total        : {n_bad_any}  "
          f"(aorta: {n_aorta_bad}, flap: {n_flap_bad})")
    print(f"     J range          : [{J.min():+.3e}, {J.max():+.3e}]")
    print(f"     SJ range         : [{sj.min():+.3f}, {sj.max():+.3f}]")
    print(f"     min_edge global  : {minedge.min():.3e} mm")

    # detail of the first N problematic elements
    if n_bad_any > 0:
        print(f"\n     ── Detail of the first {min(n_bad_any, cfg['report_max_lines'])} bad hexes ──")
        print(f"     {'eid':>8} {'where':>6} {'J':>12} {'SJ':>7} {'minE[mm]':>10}"
              f"  {'centroid [mm]':<30}  flags")
        bad_indices = np.where(bad_any)[0]
        # sort by ascending J (worst first)
        bad_indices = sorted(bad_indices, key=lambda i: J[i])
        for i in bad_indices[:cfg['report_max_lines']]:
            eid = hex_eids[i]
            origin = "aorta" if eid in aorta_eid_set else \
                     ("flap" if eid in flap_eid_set else "?")
            centroid = nodes_arr[elems_arr[i]].mean(axis=0)
            flags = []
            if J[i] < 0: flags.append("J<0")
            if sj[i] < cfg["report_sj_threshold"]: flags.append(f"SJ={sj[i]:.2f}")
            if minedge[i] < cfg["report_min_edge_thresh"]:
                flags.append(f"E={minedge[i]:.1e}")
            print(f"     {eid:>8} {origin:>6} {J[i]:>12.3e} {sj[i]:>7.3f} "
                  f"{minedge[i]:>10.3e}  ({centroid[0]:+7.2f},{centroid[1]:+7.2f},"
                  f"{centroid[2]:+7.2f})  {', '.join(flags)}")

    return dict(J=J, sj=sj, minedge=minedge,
                hex_eids=hex_eids, elems_arr=elems_arr,
                nodes_arr=nodes_arr, bad_any=bad_any,
                aorta_eid_set=aorta_eid_set, flap_eid_set=flap_eid_set)


def write_merged_vtu(path, diag):
    import vtk
    nodes_arr = diag["nodes_arr"]
    elems_arr = diag["elems_arr"]
    pts = vtk.vtkPoints()
    for p in nodes_arr:
        pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
    g = vtk.vtkUnstructuredGrid()
    g.SetPoints(pts)
    for e in elems_arr:
        h = vtk.vtkHexahedron()
        for j in range(8):
            h.GetPointIds().SetId(j, int(e[j]))
        g.InsertNextCell(h.GetCellType(), h.GetPointIds())
    # cell data
    arr_J = vtk.vtkDoubleArray(); arr_J.SetName("J_abaqus")
    arr_J.SetNumberOfValues(len(diag["J"]))
    for i, v in enumerate(diag["J"]): arr_J.SetValue(i, float(v))
    g.GetCellData().AddArray(arr_J)
    arr_sj = vtk.vtkDoubleArray(); arr_sj.SetName("SJ")
    arr_sj.SetNumberOfValues(len(diag["sj"]))
    for i, v in enumerate(diag["sj"]): arr_sj.SetValue(i, float(v))
    g.GetCellData().AddArray(arr_sj)
    arr_origin = vtk.vtkIntArray(); arr_origin.SetName("origin")  # 0=aorta, 1=flap
    arr_origin.SetNumberOfValues(len(diag["hex_eids"]))
    for i, eid in enumerate(diag["hex_eids"]):
        arr_origin.SetValue(i, 0 if eid in diag["aorta_eid_set"] else 1)
    g.GetCellData().AddArray(arr_origin)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path); w.SetInputData(g); w.SetDataModeToBinary(); w.Write()


# ─────────────────────────────────────────────────────────────────────────────
# Merged INP writing
# ─────────────────────────────────────────────────────────────────────────────

def write_merged_inp(path, merged, cfg):
    nodes = merged["nodes"]; elements = merged["elements"]
    nsets = merged["nsets"]; elsets = merged["elsets"]; surfaces = merged["surfaces"]

    def _chunked(ids, k=8):
        for i in range(0, len(ids), k):
            yield ids[i:i + k]

    elems_by_type = {}
    for eid in sorted(elements.keys()):
        elems_by_type.setdefault(elements[eid]["type"], []).append(eid)

    with open(path, "w") as f:
        f.write("*Heading\n")
        f.write("** Generated by merge_aorta_flap_v2.py\n")
        f.write("*Preprint, echo=NO, model=NO, history=NO, contact=NO\n")
        f.write(f"*Part, name={cfg['part_name']}\n")
        f.write("*Node\n")
        for nid in sorted(nodes.keys()):
            p = nodes[nid]
            f.write(f"{nid:8d}, {p[0]:14.6f}, {p[1]:14.6f}, {p[2]:14.6f}\n")
        for etype, eids in elems_by_type.items():
            f.write(f"*Element, type={etype}\n")
            for eid in eids:
                conn = elements[eid]["conn"]
                ids = ", ".join(f"{x:8d}" for x in conn)
                f.write(f"{eid:8d}, {ids}\n")

        nset_priority = ["AORTICROOT", "BCA", "LCCA", "LSA", "DESCENDINGAORTA",
                         "ARTERYinlet", "ARTERYoutlet", "ARTERYend",
                         "FLNODES", "MEMBRANENODES", "NARTERY", "NALL"]
        written = set()
        for name in nset_priority:
            if name in nsets:
                _write_nset(f, name, nsets[name], _chunked); written.add(name)
        for name in sorted(nsets.keys()):
            if name not in written:
                _write_nset(f, name, nsets[name], _chunked)

        # [FAIL-SOFT] hex marked degenerate: they stay in mesh + solid section (EALL,
        # MEMBRANEELEMENTSFL) but are excluded from the internal elsets (_*) used
        # by the *Surfaces, so they don't create degenerate contact faces (ERR-006).
        marked_deg = set(merged.get("err_flap_degenerate", set()))
        def _elset_ids(name):
            ids = elsets[name]
            if marked_deg and name.startswith("_"):
                ids = [e for e in ids if e not in marked_deg]
            return ids

        elset_priority = ["EARTERY", "MEMBRANEELEMENTSFL", "EALL"]
        written = set()
        for name in elset_priority:
            if name in elsets:
                _write_elset(f, name, _elset_ids(name), _chunked); written.add(name)
        for name in sorted(elsets.keys()):
            if name not in written:
                _write_elset(f, name, _elset_ids(name), _chunked)
        # Diagnostic elset of the residual degenerate hex (1 = .inp element number).
        if marked_deg:
            _write_elset(f, "ERR_FLAP_DEGENERATE", sorted(marked_deg), _chunked)
            print(f"     [ERR_FLAP_DEGENERATE] {len(marked_deg)} hex marked in the "
                  f"merged .inp and excluded from contact")

        for name in sorted(surfaces.keys()):
            refs = surfaces[name]
            if not refs: continue
            f.write(f"*Surface, type=ELEMENT, name={name}\n")
            for elset_ref, face_label in refs:
                f.write(f"{elset_ref}, {face_label}\n")

        if cfg.get("write_solid_section", True):
            if cfg.get("use_single_material", False):
                f.write(f"*Solid Section, elset=EALL, material={cfg['material_name_artery']}\n,\n")
            else:
                if "EARTERY" in elsets:
                    f.write(f"*Solid Section, elset=EARTERY, material={cfg['material_name_artery']}\n,\n")
                if "MEMBRANEELEMENTSFL" in elsets and elsets["MEMBRANEELEMENTSFL"]:
                    f.write(f"*Solid Section, elset=MEMBRANEELEMENTSFL, material={cfg['material_name_flap']}\n,\n")
        f.write("*End Part\n")
        f.write("*Assembly, name=Assembly\n")
        f.write(f"*Instance, name={cfg['instance_name']}, part={cfg['part_name']}\n")
        f.write("*End Instance\n")
        f.write("*End Assembly\n")


def _write_nset(f, name, ids, chunker):
    if not ids: return
    f.write(f"*Nset, nset={name}\n")
    for ch in chunker(ids, 8):
        f.write(", ".join(f"{n:8d}" for n in ch) + "\n")


def _write_elset(f, name, ids, chunker):
    if not ids: return
    line = f"*Elset, elset={name}"
    if name.startswith("_"): line += ", internal"
    f.write(line + "\n")
    for ch in chunker(ids, 8):
        f.write(", ".join(f"{n:8d}" for n in ch) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _drop_element_collapsing_merges(accepted, part_flap, dist_by_fnid=None):
    """
    Discard the merges that would bring TWO nodes of the SAME flap element
    onto the same aorta node.

    The existing safe-merge filter evaluates the Jacobian of each merge taken
    alone, but two merges, each acceptable, can together map two corners of
    the same hex onto the same node: the element collapses and is left with an
    edge of length 0. On case A there were 4 elements with
    `min_edge = 0.000` and 4 degenerate contact faces.

    Between two conflicting merges the closer one (smaller distance) is kept.
    Returns ``(filtered_accepted, dropped)``.
    """
    if not accepted:
        return accepted, []
    dist_by_fnid = dist_by_fnid or {}
    # map flap_nid -> (index in accepted, merge distance)
    by_fnid = {}
    for i, cand in enumerate(accepted):
        by_fnid[cand[0]] = (i, float(dist_by_fnid.get(cand[0], 0.0)))

    drop = set()
    for el in part_flap["elements"].values():
        conn = el["conn"] if isinstance(el, dict) else el
        # nodes of the element that would be merged, grouped by aorta node
        per_target = {}
        for nid in conn:
            hit = by_fnid.get(nid)
            if hit is None or hit[0] in drop:
                continue
            per_target.setdefault(accepted[hit[0]][1], []).append(hit)
        for tgt, hits in per_target.items():
            if len(hits) < 2:
                continue
            hits.sort(key=lambda h: h[1])       # keep the closest merge
            for idx, _d in hits[1:]:
                drop.add(idx)

    kept = [c for i, c in enumerate(accepted) if i not in drop]
    dropped = [accepted[i] for i in sorted(drop)]
    return kept, dropped


def merge_aorta_flap(cfg=None):
    if cfg is None: cfg = CFG

    print(f"[1] INP aorta: {cfg['input_aorta_inp']}")
    part_aorta = parse_inp(cfg["input_aorta_inp"])
    print(f"     {len(part_aorta['nodes']):,} nodes, {len(part_aorta['elements']):,} elements")

    print(f"[2] INP flap: {cfg['input_flap_inp']}")
    part_flap = parse_inp(cfg["input_flap_inp"])
    print(f"     {len(part_flap['nodes']):,} nodes, {len(part_flap['elements']):,} elements")

    print(f"[3] Looking for merge candidates (tol={cfg['merge_tolerance_mm']} mm)")
    candidates, stats = find_merge_candidates(
        part_aorta, part_flap,
        flap_edge_nsets=cfg["flap_edge_nsets"],
        aorta_target_nsets=cfg["aorta_target_nsets"],
        tol_mm=cfg["merge_tolerance_mm"],
    )
    print(f"     candidates: {stats['n_candidates']}/{stats['n_flap_total']}")
    if stats['n_candidates']:
        print(f"     dist max={stats['max_dist']:.4f}, mean={stats['mean_dist']:.4f} mm")

    print(f"[4] Safe-merge filter "
          f"(J_abs_min={cfg['safe_J_abs_min']}, J_ratio={cfg['safe_J_ratio']})")
    accepted, rejected = safe_filter_merges(candidates, part_aorta, part_flap, cfg)
    accepted, collapsing = _drop_element_collapsing_merges(
        accepted, part_flap, {c[0]: c[2] for c in candidates})
    if collapsing:
        rejected = list(rejected) + collapsing
        print(f"     dropped {len(collapsing)} merges that collapsed a "
              f"flap element (two of its nodes on the same aorta node)")
    print(f"     accepted: {len(accepted)} / {len(candidates)}")
    print(f"     rejected: {len(rejected)}")
    if rejected:
        print(f"     [warn] {len(rejected)} candidates degraded the mesh "
              f"and were left unmerged")
        if cfg["safe_merge_verbose"]:
            for fnid, anid, dist, jp, jq in rejected[:10]:
                print(f"        flap_nid {fnid} -> aorta_nid {anid}: "
                      f"d={dist:.3f}, J_pre={jp:.2e} J_post={jq:.2e}")

    print("[5] Rebuilding unified part")
    merged = build_merged_part(part_aorta, part_flap, accepted)
    print(f"     total: {len(merged['nodes']):,} nodes, "
          f"{len(merged['elements']):,} elements")
    print(f"     new flap nodes (unmerged): {len(merged['flap_only_nids']):,}")

    print("[6] Post-merge quality diagnosis")
    diag = diagnose_quality(merged, cfg)

    # ── [6bis] GUARD: Abaqus volume (Gauss 2x2x2) on the flap hex ─────────
    # ERR-002: fusing the edge nodes can invert thin hex on the
    # dissection line that centroid checks (safe_merge) don't see. Here we
    # replicate the FATAL datacheck criterion; repair (flip-eta / wedge
    # collapse in the style of the manual fix) or raise RuntimeError before writing.
    from pipeline.flap_quality_guard import enforce_flap_quality
    merged["err_flap_degenerate"] = set()
    flap_eids = [e for e in merged["flap_only_eids"]
                 if merged["elements"][e]["type"].upper().startswith("C3D8")
                 and len(merged["elements"][e]["conn"]) == 8]
    if flap_eids:
        nid_list = sorted(merged["nodes"])
        nidx = {n: i for i, n in enumerate(nid_list)}
        nodes_arr = np.array([merged["nodes"][n] for n in nid_list], float)
        elems_arr = np.array([[nidx[n] for n in merged["elements"][e]["conn"]]
                              for e in flap_eids], int)
        # [FAIL-SOFT] as in user_flap_mesh: repair what's possible, mark the rest
        # and continue (do NOT block the merge). Strict mode with flap_mark_degenerate=False.
        mark_mode = cfg.get("flap_mark_degenerate", True)
        fixed, marked = enforce_flap_quality(nodes_arr, elems_arr,
                                             raise_on_residual=not mark_mode,
                                             return_marked=True)
        n_changed = 0
        for k, e in enumerate(flap_eids):
            if not np.array_equal(fixed[k], elems_arr[k]):
                merged["elements"][e]["conn"] = [int(nid_list[i])
                                                 for i in fixed[k]]
                n_changed += 1
        if n_changed:
            print(f"     [guard] {n_changed} flap hex repaired in the merged part")
        # global IDs (= element numbers of the merged .inp) of the still-degenerate hex
        merged["err_flap_degenerate"] = {flap_eids[k] for k in marked}
        if merged["err_flap_degenerate"]:
            _ids = sorted(merged["err_flap_degenerate"])
            print(f"     [6bis] FAIL-SOFT: {len(_ids)} flap hex remain degenerate "
                  f"after the repairs -> *Elset=ERR_FLAP_DEGENERATE, excluded from "
                  f"contact. Merged INP written anyway.")
            print(f"            ID (merged): {_ids[:30]}"
                  f"{' ...' if len(_ids) > 30 else ''}")

    print(f"\n[7] Writing INP: {cfg['output_merged_inp']}")
    write_merged_inp(cfg["output_merged_inp"], merged, cfg)

    if cfg.get("output_merged_vtu"):
        print(f"[8] Writing VTU: {cfg['output_merged_vtu']}")
        write_merged_vtu(cfg["output_merged_vtu"], diag)

    print("Done.")
    return merged, diag


if __name__ == "__main__":
    merge_aorta_flap(CFG)