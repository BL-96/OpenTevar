#!/usr/bin/env python3
"""
classify_lumen.py  (v3 — geometric)
=====================================
Classifies the elements of the artery inner surface into:
  - TRUE_LUMEN   : facing the true lumen (where the catheter/stent travels)
  - FALSE_LUMEN  : complementary (false-lumen side)

Primary strategy (v3, geometric — DEFAULT):
  Used when MEMBRANEELEMENTSFL is present in the INP file.
  Does not require a conforming mesh at the flap/artery boundary.

  1. Compute centroids of _INNER_S6 elements (artery) → E_i
  2. Compute centroids of MEMBRANEELEMENTSFL elements (flap) → F_j
  3. Load TL centerline points
  4. For each element i:
       - F_near  = nearest flap centroid to E_i
       - CL_near = nearest TL centerline point to E_i
       - v_elem  = E_i - F_near   (from flap toward element)
       - v_cl    = CL_near - F_near  (from flap toward TL centerline)
       - If dot(v_elem, v_cl) > 0 → same side as CL → TRUE_LUMEN
       - Otherwise                → FALSE_LUMEN
  Robust: works with NON-conforming meshes (flap nodes do not coincide
  with artery nodes), no distance thresholds, no adjacency graph.

Fallback strategy (v2, topological flood-fill):
  Used only when MEMBRANEELEMENTSFL is unavailable.
  Requires conforming mesh (FLAPedge_TL/FL share nodes with _INNER_S6).

Output appended to Part AORTA-1:
  *Elset ETRUE_LUMEN, EFALSE_LUMEN
  *Surface SURF_TRUE_LUMEN (S6), SURF_FALSE_LUMEN (S6)
  *Nset TRUE_LUMEN (nodes of TL elements)
"""

import re
import base64
import zlib
import struct
import numpy as np
from pathlib import Path
from collections import deque


# ═════════════════════════════════════════════════════════════════════════════
# PARSING .inp
# ═════════════════════════════════════════════════════════════════════════════

def _parse_nodes(text):
    nodes = {}
    in_node = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            in_node = s.lstrip("*").split(",", 1)[0].strip().lower() == "node"
            continue
        if in_node:
            parts = [p.strip() for p in s.split(",")]
            if len(parts) >= 4:
                try:
                    nodes[int(parts[0])] = np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])]
                    )
                except ValueError:
                    pass
    return nodes


def _parse_elements(text):
    elements = {}
    in_elem = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            in_elem = s.lstrip("*").split(",", 1)[0].strip().lower() == "element"
            continue
        if in_elem:
            parts = [p.strip() for p in s.split(",") if p.strip()]
            if len(parts) >= 2:
                try:
                    elements[int(parts[0])] = [int(x) for x in parts[1:]]
                except ValueError:
                    pass
    return elements


def _parse_set(text, set_type, set_name):
    """
    Extract IDs from a *Nset or *Elset block in the text.
    set_type: 'nset' or 'elset'
    """
    ids = []
    lines = text.splitlines()
    i = 0
    n = len(lines)
    attr = set_type
    while i < n:
        s = lines[i].strip()
        if s.startswith("*") and not s.startswith("**"):
            m = re.search(rf"{attr}\s*=\s*([^,\s]+)", s, re.IGNORECASE)
            if m and m.group(1).strip().upper() == set_name.upper():
                is_gen = "generate" in s.lower()
                i += 1
                while i < n:
                    dl = lines[i].strip()
                    if not dl or dl.startswith("*"):
                        break
                    parts = [p.strip() for p in dl.split(",") if p.strip()]
                    try:
                        vals = [int(x) for x in parts]
                    except ValueError:
                        break
                    if is_gen and len(vals) == 3:
                        ids.extend(range(vals[0], vals[1] + 1, vals[2]))
                    else:
                        ids.extend(vals)
                    i += 1
                continue
        i += 1
    return ids


def _load_centerline(path):
    """
    Load a centerline from a .vtp file and return the points as an array.

    Supports:
      - PyVista (if installed) — any VTK format
      - VTP binary+zlib inline (standard VMTK format, no PyVista required)
      - VTP ASCII
      - CSV
    """
    p = Path(path)
    if p.suffix.lower() == ".vtp":
        try:
            import pyvista as pv
            return np.array(pv.read(str(p)).points)
        except ImportError:
            pass
        # Fallback: direct VTP parsing (binary zlib or ASCII)
        return _load_vtp_points(str(p))
    elif p.suffix.lower() == ".csv":
        return np.loadtxt(str(p), delimiter=",")
    raise ValueError(f"Unsupported format: {p.suffix}")


def _load_vtp_points(path):
    """
    Extract the Points DataArray from a VTP file.
    Handles:
      - format='binary' with vtkZLibDataCompressor (standard VMTK output)
      - format='ascii'
    Does not require PyVista.
    """
    with open(path, "r", errors="replace") as f:
        text = f.read()

    # Find the Points DataArray
    m = re.search(
        r'<DataArray[^>]*Name=["\']Points["\'][^>]*>\s*(.*?)\s*</DataArray>',
        text, re.DOTALL,
    )
    if not m:
        raise ValueError(f"DataArray 'Points' not found in {path}")

    content = m.group(1).strip()
    da_attrs = m.group(0).split(">")[0]
    fmt = "binary" if 'format="binary"' in da_attrs or "format='binary'" in da_attrs else "ascii"
    dtype_str = "float32" if "Float32" in da_attrs else "float64"

    if fmt == "ascii":
        vals = [float(x) for x in content.split()]
        return np.array(vals).reshape(-1, 3)

    # Binary: base64 header + base64 zlib data concatenated.
    # Separator is the end of the header's base64 padding ('==').
    eq_pos = content.find("==")
    if eq_pos == -1:
        raise ValueError(f"base64 header not found in Points DataArray of {path}")

    header_b64 = content[: eq_pos + 2]
    data_b64   = content[eq_pos + 2 :]

    header = base64.b64decode(header_b64)
    n_blocks  = struct.unpack_from("<I", header, 0)[0]
    comp_sizes = [struct.unpack_from("<I", header, 12 + 4 * i)[0] for i in range(n_blocks)]

    padding  = (4 - len(data_b64) % 4) % 4
    compressed = base64.b64decode(data_b64 + "=" * padding)

    raw = b""
    offset = 0
    for cs in comp_sizes:
        raw += zlib.decompress(compressed[offset : offset + cs])
        offset += cs

    pts = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(-1, 3)
    return pts.astype(np.float64)


# ═════════════════════════════════════════════════════════════════════════════
# ADJACENCY GRAPH + FLOOD-FILL
# ═════════════════════════════════════════════════════════════════════════════

def _build_adjacency(elements, elem_ids):
    """
    Build an adjacency graph for elements whose IDs are in elem_ids.
    Two elements are adjacent if they share >= 2 nodes (one face edge).

    Returns: dict {eid: set of adjacent eids}
    """
    # Reverse map: for each node, which elements contain it?
    node_to_elems = {}
    for eid in elem_ids:
        if eid not in elements:
            continue
        for nid in elements[eid]:
            node_to_elems.setdefault(nid, set()).add(eid)

    # Any two elements sharing >= 2 nodes → adjacent
    adj = {eid: set() for eid in elem_ids if eid in elements}
    for eid in elem_ids:
        if eid not in elements:
            continue
        neighbor_count = {}
        for nid in elements[eid]:
            for other in node_to_elems.get(nid, set()):
                if other != eid:
                    neighbor_count[other] = neighbor_count.get(other, 0) + 1
        for other, count in neighbor_count.items():
            if count >= 2:
                adj[eid].add(other)
                adj.setdefault(other, set()).add(eid)
    return adj


def _flood_fill(adj, seed, blocked):
    """
    BFS flood-fill from seed. Does not traverse elements in `blocked`.
    Returns: set of reached element IDs.
    """
    reached = set()
    queue = deque()
    if seed in blocked:
        return reached
    queue.append(seed)
    reached.add(seed)
    while queue:
        current = queue.popleft()
        for neighbor in adj.get(current, set()):
            if neighbor not in reached and neighbor not in blocked:
                reached.add(neighbor)
                queue.append(neighbor)
    return reached


# ═════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═════════════════════════════════════════════════════════════════════════════

def classify_lumen(
    nodes: dict,
    elements: dict,
    inner_ids: list,
    flap_edge_nodes: set,
    centerline_pts: np.ndarray = None,
    seed_element: int = None,
):
    """
    Classify _INNER_S6 elements into TRUE_LUMEN vs FALSE_LUMEN.

    Parameters:
      nodes, elements       : from Part AORTA-1
      inner_ids             : list of element IDs in elset _INNER_S6
      flap_edge_nodes       : set of node IDs at the flap boundary (TIP_L + TIP_R)
      centerline_pts        : TL centerline points (used for seed detection)
      seed_element          : if provided, use as flood-fill seed (skip auto-detect)

    Returns:
      (true_ids, false_ids, border_ids)
    """
    inner_set = set(inner_ids)

    # 1. Adjacency graph
    print(f"    Building adjacency graph ({len(inner_ids)} elements)...")
    adj = _build_adjacency(elements, inner_ids)

    # 2. Border elements: at least one node on the flap edge
    border = set()
    for eid in inner_ids:
        if eid not in elements:
            continue
        elem_nodes = set(elements[eid])
        if elem_nodes & flap_edge_nodes:
            border.add(eid)
    print(f"    Border elements (dissection line): {len(border)}")

    # 3. Seed: non-border element closest to the TL centerline
    if seed_element is None and centerline_pts is not None:
        # Use the midpoint of the centerline as the reference
        ref = centerline_pts[len(centerline_pts) // 2]
        best_dist = float("inf")
        best_eid = None
        for eid in inner_ids:
            if eid in border or eid not in elements:
                continue
            nids = elements[eid]
            coords = [nodes[n] for n in nids if n in nodes]
            if not coords:
                continue
            centroid = np.mean(coords, axis=0)
            d = np.linalg.norm(centroid - ref)
            if d < best_dist:
                best_dist = d
                best_eid = eid
        seed_element = best_eid
        if seed_element:
            print(f"    Seed element: {seed_element} (dist={best_dist:.2f} mm)")

    if seed_element is None:
        print("    ⚠ No seed found — classification not possible.")
        return inner_ids, [], []

    # 4. Flood-fill from seed, blocked by border elements
    print(f"    Flood-fill from seed {seed_element}...")
    reached = _flood_fill(adj, seed_element, blocked=border)

    true_ids = sorted(reached)
    # FALSE = inner_set - reached - border
    false_ids = sorted(inner_set - reached - border)
    border_ids = sorted(border)

    # 5. Border: assign by majority vote of neighbours
    tl_set = set(true_ids)
    fl_set = set(false_ids)
    border_tl = []
    border_fl = []
    for eid in border_ids:
        n_tl = len(adj.get(eid, set()) & tl_set)
        n_fl = len(adj.get(eid, set()) & fl_set)
        if n_tl >= n_fl:
            border_tl.append(eid)
        else:
            border_fl.append(eid)
    true_ids = sorted(set(true_ids) | set(border_tl))
    false_ids = sorted(set(false_ids) | set(border_fl))

    return true_ids, false_ids, border_ids


# ═════════════════════════════════════════════════════════════════════════════
# GEOMETRIC CLASSIFIER (v3 — DEFAULT)
# ═════════════════════════════════════════════════════════════════════════════

def _elem_centroid(eid, elements, nodes):
    """Return the centroid of an element, or None if any nodes are missing."""
    nids = [n for n in elements.get(eid, []) if n in nodes]
    if not nids:
        return None
    return np.mean([nodes[n] for n in nids], axis=0)


def classify_lumen_geometric(
    nodes: dict,
    elements: dict,
    inner_ids: list,
    flap_ids: list,
    centerline_pts: np.ndarray,
):
    """
    Direct geometric classification of _INNER_S6 elements into TRUE/FALSE LUMEN.

    Works on NON-conforming meshes (flap and artery do not share nodes at
    the boundary): uses centroids and dot-product, no adjacency graph.

    Algorithm for each element E in _INNER_S6:
      1. F  = nearest flap centroid to E
      2. CL = nearest TL centerline point to E
      3. v_elem = centroid(E) - F   (from flap toward element)
      4. v_cl   = CL - F            (from flap toward TL centerline)
      5. dot(v_elem, v_cl) > 0  →  TRUE_LUMEN (same side as CL)
      6. otherwise               →  FALSE_LUMEN

    Parameters:
      nodes          : dict {nid: np.array([x,y,z])} — Part AORTA-1
      elements       : dict {eid: [nid, ...]}
      inner_ids      : list of element IDs in elset _INNER_S6
      flap_ids       : list of element IDs in elset MEMBRANEELEMENTSFL
      centerline_pts : array (N, 3) of the TL centerline

    Returns:
      (true_ids, false_ids)  — lists of element IDs
    """
    from scipy.spatial import KDTree

    # Compute centroids
    print("    Computing _INNER_S6 centroids...")
    inner_cents = []
    inner_valid = []
    for eid in inner_ids:
        c = _elem_centroid(eid, elements, nodes)
        if c is not None:
            inner_cents.append(c)
            inner_valid.append(eid)
    inner_cents = np.array(inner_cents)  # (N_inner, 3)

    print("    Computing MEMBRANEELEMENTSFL centroids...")
    flap_cents = []
    for eid in flap_ids:
        c = _elem_centroid(eid, elements, nodes)
        if c is not None:
            flap_cents.append(c)
    flap_cents = np.array(flap_cents)    # (N_flap, 3)

    if len(flap_cents) == 0:
        print("    ⚠ No flap centroids computed — classification not possible.")
        return inner_ids, []

    cl_pts = centerline_pts.astype(np.float64)

    # KDTree
    tree_flap = KDTree(flap_cents)
    tree_cl   = KDTree(cl_pts)

    _, fidxs = tree_flap.query(inner_cents)   # nearest flap per element
    _, cidxs = tree_cl.query(inner_cents)     # nearest CL point per element

    F  = flap_cents[fidxs]    # (N, 3)
    CL = cl_pts[cidxs]        # (N, 3)
    E  = inner_cents          # (N, 3)

    v_elem = E  - F    # from flap toward element
    v_cl   = CL - F   # from flap toward TL centerline

    dot = np.einsum("ij,ij->i", v_elem, v_cl)

    tl_mask = dot > 0
    fl_mask = ~tl_mask

    true_ids  = [inner_valid[i] for i in range(len(inner_valid)) if tl_mask[i]]
    false_ids = [inner_valid[i] for i in range(len(inner_valid)) if fl_mask[i]]

    # Elements without a valid centroid → assigned to FALSE_LUMEN for safety
    missing = set(inner_ids) - set(inner_valid)
    if missing:
        print(f"    ⚠ {len(missing)} elements with no valid centroid → assigned to FALSE_LUMEN")
        false_ids.extend(sorted(missing))

    return sorted(true_ids), sorted(false_ids)


_FLAP_FACES = {"S4": (1, 2, 6, 5), "S6": (3, 0, 4, 7)}   # as in user_flap_mesh


def flap_surface(part_text, name):
    """(elset, face) of a one-line element surface, or None."""
    m = re.search(rf"\*Surface, type=ELEMENT, name={re.escape(name)}\n"
                  r"\s*([^,\s]+)\s*,\s*(S\d)\s*\n", part_text)
    return (m.group(1), m.group(2)) if m else None


def flap_faces_swapped(part_text, nodes, elements, centerline_pts):
    """True when the flap surface SURF-FL-INNER (TL side) is farther from the TL.

    ``user_flap_mesh.write_flap_inp`` names the faces by layer index
    (``r=R-2`` -> SURF-FL-INNER, ``r=0`` -> SURF-FL-OUTER) and assumes which
    layer lands on the TL side; it only has the flap centerline, so it cannot
    check. On case C (vessel rebuilt with PR #4, 26 Nov 2026) the layers came
    out the other way round: SURF-FL-INNER faced the false lumen for 99.9 % of
    its nodes (0.7 % on the old case C vessel), so dilator, stent and graft contacted
    the flap's back face, went through it and jobs 6603-6605 blew up at the
    start of Release in flap elements. Here the TL centerline is known: the
    face whose centroids are nearer to it (median) is the TL face. The faces
    are read from the two surface definitions, so a file already fixed reads
    False. Returns None when the flap surfaces are missing.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(centerline_pts, float))

    def median_dist(elset, face):
        ids = _parse_set(part_text, "elset", elset)
        loc = _FLAP_FACES[face]
        cents = [np.mean([nodes[elements[e][j]] for j in loc], axis=0)
                 for e in ids if e in elements and len(elements[e]) >= 8
                 and all(elements[e][j] in nodes for j in loc)]
        return float(np.median(tree.query(np.array(cents))[0])) if cents else None

    inner = flap_surface(part_text, "SURF-FL-INNER")
    outer = flap_surface(part_text, "SURF-FL-OUTER")
    if not (inner and outer):
        return None
    d_in, d_out = median_dist(*inner), median_dist(*outer)
    if d_in is None or d_out is None:
        return None
    print(f"    flap faces: median distance to the TL centerline "
          f"INNER {d_in:.2f} mm, OUTER {d_out:.2f} mm")
    return d_in > d_out


def swap_flap_surfaces(part_text):
    """Exchange the definitions of SURF-FL-INNER and SURF-FL-OUTER."""
    pat = (r"(\*Surface, type=ELEMENT, name=SURF-FL-{}\n)[^\n]*\n")
    a = re.search(pat.format("INNER"), part_text)
    b = re.search(pat.format("OUTER"), part_text)
    if not (a and b):
        raise ValueError("SURF-FL-INNER / SURF-FL-OUTER not found in the part")
    body_a = part_text[a.end(1):a.end()]
    body_b = part_text[b.end(1):b.end()]
    spans = sorted([(a.end(1), a.end(), body_b), (b.end(1), b.end(), body_a)])
    for s, e, body in reversed(spans):
        part_text = part_text[:s] + body + part_text[e:]
    return part_text


# ═════════════════════════════════════════════════════════════════════════════
# INJECTION INTO THE PART
# ═════════════════════════════════════════════════════════════════════════════

def _format_ids(ids, per_line=8):
    lines = []
    for i in range(0, len(ids), per_line):
        lines.append(", ".join(f"{x}" for x in ids[i:i + per_line]))
    return "\n".join(lines)


def inject_lumen_sets(
    part_text, elements, true_ids, false_ids,
    face_id="S6",
    tl_elset="ETRUE_LUMEN",        fl_elset="EFALSE_LUMEN",
    tl_surf_artery="SURF_TRUE_LUMEN_ARTERY",
    fl_surf_artery="SURF_FALSE_LUMEN_ARTERY",
    tl_nset="TRUE_LUMEN",
    flap_tl_elset="_EFLAP_INNER",   # r=R-2 layer (TL-facing); S4 = face at r+1=R-1 = TL side
    flap_tl_face="S4",
    flap_fl_elset="_EFLAP_OUTER",   # r=0 layer (FL-facing); S6 = face at r=0 = FL side
    flap_fl_face="S6",
    tl_surf_combined="SURF_TL",
    fl_surf_combined="SURF_FL",
):
    """
    Inject into Part AORTA-1 the following sets:
      ETRUE_LUMEN, EFALSE_LUMEN          — artery elsets
      SURF_TRUE_LUMEN_ARTERY (S6)        — artery TL surface
      SURF_FALSE_LUMEN_ARTERY (S6)       — artery FL surface
      SURF_TL = artery_TL + flap_TL     — combined surface for stent/catheter contacts
      SURF_FL = artery_FL + flap_FL     — combined surface for endograft apposition
      TRUE_LUMEN                         — nset of TL nodes
    """
    blocks = ["**", "** Lumen classification (auto-generated, geometric v3)", "**"]

    # Artery elsets
    if true_ids:
        blocks.append(f"*Elset, elset={tl_elset}")
        blocks.append(_format_ids(true_ids))
    if false_ids:
        blocks.append(f"*Elset, elset={fl_elset}")
        blocks.append(_format_ids(false_ids))

    # Pure artery surfaces (S6 only)
    if true_ids:
        blocks.append(f"*Surface, type=ELEMENT, name={tl_surf_artery}")
        blocks.append(f"{tl_elset}, {face_id}")
    if false_ids:
        blocks.append(f"*Surface, type=ELEMENT, name={fl_surf_artery}")
        blocks.append(f"{fl_elset}, {face_id}")

    # Combined TL surface = artery_TL (S6) + flap_TL (S1)
    # Use as slave surface in *Contact Pair for stent/catheter
    if true_ids:
        lines_tl = [f"*Surface, type=ELEMENT, name={tl_surf_combined}"]
        lines_tl.append(f"{tl_elset}, {face_id}")
        # If the flap elsets are present in part_text, we add them
        if flap_tl_elset and re.search(
            rf"\*Elset.*elset\s*=\s*{re.escape(flap_tl_elset)}\b",
            part_text, re.IGNORECASE,
        ):
            lines_tl.append(f"{flap_tl_elset}, {flap_tl_face}")
        blocks.extend(lines_tl)

    if false_ids:
        lines_fl = [f"*Surface, type=ELEMENT, name={fl_surf_combined}"]
        lines_fl.append(f"{fl_elset}, {face_id}")
        if flap_fl_elset and re.search(
            rf"\*Elset.*elset\s*=\s*{re.escape(flap_fl_elset)}\b",
            part_text, re.IGNORECASE,
        ):
            lines_fl.append(f"{flap_fl_elset}, {flap_fl_face}")
        blocks.extend(lines_fl)

    # Nset: unique nodes of TRUE_LUMEN elements
    if true_ids:
        nids = set()
        for eid in true_ids:
            if eid in elements:
                nids.update(elements[eid])
        if nids:
            blocks.append(f"*Nset, nset={tl_nset}")
            blocks.append(_format_ids(sorted(nids)))

    insert = "\n".join(blocks) + "\n"
    return part_text.replace("*End Part", insert + "*End Part", 1)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def classify_and_inject(
    dissected_inp: str,
    centerline_tl: str = None,
    part_name: str = "AORTA-1",
    inner_elset_name: str = "_INNER_S6",
    flap_elset_name: str = "MEMBRANEELEMENTSFL",
    flap_edge_nsets: list = None,
    face_id: str = "S6",
    output_inp: str = None,
):
    """
    Main entry point. Classify _INNER_S6 into TRUE/FALSE LUMEN and inject
    the required sets for TEVAR contacts into the INP file.

    Automatic strategy selection:
      - If MEMBRANEELEMENTSFL is present → geometric classifier v3
        (robust, no conforming mesh required, no distance thresholds).
      - Otherwise → topological flood-fill v2 (fallback; requires FLAPedge_TL/FL
        nodes to coincide with _INNER_S6 nodes).

    Parameters:
      dissected_inp    : path to the .inp file containing Part AORTA-1
      centerline_tl    : path to the TL centerline (.vtp or .csv).
                         Required for the geometric classifier.
      part_name        : Part name (default "AORTA-1")
      inner_elset_name : inner-surface elset (default "_INNER_S6")
      flap_elset_name  : flap element elset (default "MEMBRANEELEMENTSFL")
      flap_edge_nsets  : flap boundary nsets for the flood-fill fallback
                         (default ["FLAPedge_TL", "FLAPedge_FL"])
      output_inp       : if specified, save the file with the new sets
    """
    if flap_edge_nsets is None:
        flap_edge_nsets = ["FLAPedge_TL", "FLAPedge_FL"]

    print("\n  TEVAR lumen classification")
    print(f"    Vessel: {dissected_inp}")
    if centerline_tl:
        print(f"    CL TL:  {centerline_tl}")

    # 1. Read Part
    text = Path(dissected_inp).read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"\*Part\s*,\s*name\s*=\s*" + re.escape(part_name) + r"\b.*?\*End Part",
        text, flags=re.DOTALL | re.IGNORECASE,
    )
    if not m:
        raise ValueError(f"Part '{part_name}' not found in {dissected_inp}")
    part_text = m.group(0)

    nodes    = _parse_nodes(part_text)
    elements = _parse_elements(part_text)
    print(f"    Part: {len(nodes)} nodes, {len(elements)} elements")

    # 2. Elset _INNER_S6
    inner_ids = _parse_set(part_text, "elset", inner_elset_name)
    if not inner_ids:
        inner_ids = _parse_set(part_text, "elset", inner_elset_name.lstrip("_"))
    print(f"    Elset '{inner_elset_name}': {len(inner_ids)} elements")
    if not inner_ids:
        print("    ⚠ Elset is empty! Available elsets:")
        for line in part_text.splitlines():
            if re.match(r"\*Elset", line, re.IGNORECASE):
                print(f"      {line.strip()}")
        return text

    # 3. TL centerline
    cl_pts = None
    if centerline_tl and Path(centerline_tl).exists():
        cl_pts = _load_centerline(centerline_tl)
        print(f"    TL centerline: {len(cl_pts)} points")
    elif centerline_tl:
        print(f"    ⚠ Centerline file not found: {centerline_tl}")

    # 4. Choose classification strategy
    flap_ids = _parse_set(part_text, "elset", flap_elset_name)

    if flap_ids and cl_pts is not None:
        # ── STRATEGY v3: geometric (DEFAULT) ───────────────────────────────
        print(f"\n    → Geometric strategy v3 "
              f"(MEMBRANEELEMENTSFL: {len(flap_ids)} elem)")
        true_ids, false_ids = classify_lumen_geometric(
            nodes, elements, inner_ids, flap_ids, cl_pts,
        )
        border_count = 0

    elif flap_ids and cl_pts is None:
        print("    ⚠ MEMBRANEELEMENTSFL found but centerline is missing.")
        print("      Provide centerline_tl to use the geometric classifier.")
        print("      Falling back to flood-fill (may fail on non-conforming mesh).")
        flap_ids = []  # force fallback

    if not flap_ids:
        # ── FALLBACK v2: topological flood-fill ────────────────────────────
        print("\n    → Flood-fill fallback v2 (MEMBRANEELEMENTSFL not available)")
        flap_edge = set()
        for nset_name in flap_edge_nsets:
            ids = _parse_set(part_text, "nset", nset_name)
            flap_edge.update(ids)
            print(f"    Nset '{nset_name}': {len(ids)} nodes")
        print(f"    Total flap edge nodes: {len(flap_edge)}")

        if not flap_edge:
            print("    ⚠ No flap edge nodes found! Available nsets:")
            for line in part_text.splitlines():
                if re.match(r"\*Nset", line, re.IGNORECASE):
                    print(f"      {line.strip()}")
            return text

        true_ids, false_ids, border_ids = classify_lumen(
            nodes, elements, inner_ids, flap_edge, cl_pts,
        )
        border_count = len(border_ids)

    n_tl  = len(true_ids)
    n_fl  = len(false_ids)
    n_tot = n_tl + n_fl
    print(f"\n    TRUE_LUMEN:  {n_tl:6d} elem ({100*n_tl/max(n_tot,1):.1f}%)")
    print(f"    FALSE_LUMEN: {n_fl:6d} elem ({100*n_fl/max(n_tot,1):.1f}%)")
    if border_count:
        print(f"    (border: {border_count} elem, assigned by neighbour majority)")

    if n_tl == 0 or n_fl == 0:
        print("    ⚠ WARNING: one class is empty — classification failed!")
        print("      Verify that centerline_tl points to the true lumen.")

    # 5. Flap faces on the right side (see flap_faces_swapped), then inject
    flap_kw = {}
    if cl_pts is not None and flap_faces_swapped(part_text, nodes, elements, cl_pts):
        print("    ⚠ SURF-FL-INNER faces the false lumen: INNER/OUTER swapped")
        part_text = swap_flap_surfaces(part_text)
    tl, fl = (flap_surface(part_text, "SURF-FL-INNER"),
              flap_surface(part_text, "SURF-FL-OUTER"))
    if tl and fl:   # SURF_TL / SURF_FL take the flap faces the surfaces now name
        flap_kw = dict(flap_tl_elset=tl[0], flap_tl_face=tl[1],
                       flap_fl_elset=fl[0], flap_fl_face=fl[1])
    part_text = inject_lumen_sets(
        part_text, elements, true_ids, false_ids, face_id=face_id, **flap_kw,
    )
    new_text = text[: m.start()] + part_text + text[m.end() :]

    if output_inp:
        Path(output_inp).write_text(new_text, encoding="utf-8")
        print(f"    Saved: {output_inp}")

    return new_text


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python classify_lumen.py <dissected_aorta.inp> [centerline_TL.vtp]")
        sys.exit(1)
    cl = sys.argv[2] if len(sys.argv) > 2 else None
    classify_and_inject(
        dissected_inp=sys.argv[1],
        centerline_tl=cl,
        output_inp=sys.argv[1].replace(".inp", "_classified.inp"),
    )
