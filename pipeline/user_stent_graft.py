#!/usr/bin/env python3
"""
user_stent_graft.py
====================
Adds a GRAFT membrane (ePTFE fabric) to the nitinol STENT, generating the
"augmented" STENT Part (struts + graft) from the original STENT file (left
unmodified).

The STENT file (e.g. stent.inp, from endograft_GORE.cae) contains only the
nitinol struts (Part STENT, C3D8R elements, elset ELSET_STRUTS). The wire is
a single continuous helix: the wire cross-section is meshed as a 16-node
O-grid (4 "stations" of 4 nodes = 4 nested radial layers) for every "ring"
along the wire path. Analysing the ring centroids gives the axial turning
points (peaks/valleys of the helical zigzag) = the "crowns", which in the
real device are the natural suture points between wire and fabric.

Strategy:
    1. Rebuild the wire centerline (centroid of every 16-node ring) and find
       the crowns (local extrema of Z along the sequence).
    2. Exclude the crowns in the "bare spring" stretch (bare, uncovered
       stent) near one end.
    3. Generate a cylindrical membrane mesh (M3D4R) covering the remaining
       stretch, with the same axis/radius as the stent.
    4. At the grid points closest to a crown, reuse the real strut node (the
       node with the largest radius in the ring, i.e. on the outer surface of
       the wire) instead of creating a new one: the membrane thus shares the
       node with the strut (real suture), with no *Tie between separate
       Parts.
    5. Write a new STENT Part (same name) with struts + graft in the output
       file, leaving the original input intact.
"""

import math
import re
from pathlib import Path

import numpy as np


CFG = dict(
    input_stent_inp   = "stent.inp",
    stent_part_name   = "STENT",
    output_stent_inp  = "stent_graft.inp",

    # ── Graft coverage ──────────────────────────────────────────────────
    # Stretch of bare stent (bare spring) NOT to cover, at the two ends (min/
    # max Z of the Part, not necessarily anatomically proximal/distal: it
    # depends on how the file is oriented).
    bare_z_min_mm      = 10.0,   # mm left uncovered starting from min Z
    bare_z_max_mm      = 0.0,    # mm left uncovered starting from max Z

    # ── Graft material / section ────────────────────────────────────────
    graft_material_name = "EPFTE",
    graft_thickness_mm   = 0.10,
    graft_elset_name     = "ELSET_GRAFT",
    graft_surface_name   = "SURF-GRAFT",

    # ── Mesh graft ───────────────────────────────────────────────────────
    graft_n_circ          = 64,    # aligned with n_circ of the vessel (preprocess)
    graft_axial_spacing_mm = 1.0,  # target axial spacing -> gives n_axial
    graft_standoff_mm      = 0.10, # radial offset beyond the outer envelope of the wire

    attach_to_crowns = True,       # suture nodes shared with the real crowns

    # ── Struts <-> graft sutures (node-to-node constraints) ─────────────
    # Sharing nodes at the crowns alone constrained ~2.9% of the graft nodes
    # (190 of 6656 on the patient case A device): the rest of the membrane was free.
    # An M3D4R has no bending stiffness, so unconstrained fabric flaps and
    # hourglasses during crimping - and that is where the device mesh becomes
    # critical.
    #
    # suture_mode:
    #   "crowns" : sutures at the crowns only (closest to the real device)
    #   "wire"   : sutures along the WHOLE wire (stiffer but very stable)
    #   "none"   : no node-to-node constraint (historical behaviour)
    suture_mode        = "crowns",
    sutures_per_crown  = 3,      # graft nodes tied to each crown (>1 spreads the
                                 # load: a point constraint on a membrane
                                 # concentrates the strain and inverts it)
    suture_radius_mm   = 1.5,    # search radius of the graft node around the crown
    suture_wire_stride = 4,      # in "wire" mode: 1 suture every N rings

    # Robust crown detection: the wire centerline is densely sampled (4000
    # rings) and a plain sign change of dz also found the maxima/minima of
    # the noise.
    crown_smooth_window   = 9,     # moving average on the centroid Z
    crown_min_prominence_mm = 0.5, # minimum excursion to be a real crown
    crown_min_spacing     = 20,    # minimum rings between two crowns
)


# ═════════════════════════════════════════════════════════════════════════
# PARSING STENT
# ═════════════════════════════════════════════════════════════════════════

def _extract_part(content: str, part_name: str) -> str:
    pat = (r"\*Part\s*,\s*name\s*=\s*" + re.escape(part_name)
           + r"\b.*?\*End Part")
    m = re.search(pat, content, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        raise ValueError(f"Part '{part_name}' not found")
    return m.group(0)


def _parse_nodes(part_text: str) -> dict:
    """Return {node_id: (x,y,z)}."""
    nodes = {}
    in_node = False
    for line in part_text.splitlines():
        ls = line.strip()
        if re.match(r"^\*Node\b", ls, re.IGNORECASE):
            in_node = True
            continue
        if ls.startswith("*") and not ls.startswith("**"):
            in_node = False
            continue
        if in_node:
            p = [x.strip() for x in ls.split(",")]
            if len(p) >= 4:
                try:
                    nodes[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
                except ValueError:
                    pass
    return nodes


def _max_element_id(part_text: str) -> int:
    """Find the largest element ID already used in the Part (any *Element block)."""
    max_id = 0
    in_elem = False
    for line in part_text.splitlines():
        ls = line.strip()
        if re.match(r"^\*Element\b", ls, re.IGNORECASE):
            in_elem = True
            continue
        if ls.startswith("*") and not ls.startswith("**"):
            in_elem = False
            continue
        if in_elem and ls:
            first = ls.split(",", 1)[0].strip()
            try:
                max_id = max(max_id, int(first))
            except ValueError:
                pass
    return max_id


# ═════════════════════════════════════════════════════════════════════════
# WIRE CENTERLINE RECONSTRUCTION + CROWN DETECTION
# ═════════════════════════════════════════════════════════════════════════

def _build_rings(nodes: dict):
    """
    Group the nodes into "stations" (4 consecutive nodes = local section of
    the wire) and "rings" (4 stations = 16 consecutive nodes = O-grid of the
    wire section at one point of the path).

    Valid for meshes generated as an O-grid sweep of a continuous wire with
    sequential node numbering along the path (checked on stent.inp: 4000
    rings, nearly constant radius, periodic crowns).

    Returns: ring_centroids [ (x,y,z), ... ], ring_outer_node [node_id, ...]
    (node with the largest radius in the ring, on the outer wire surface).
    """
    n = len(nodes)
    if n % 16 != 0:
        raise ValueError(
            f"The number of nodes ({n}) is not a multiple of 16: the expected "
            f"O-grid structure (4 stations x 4 nodes per ring) does not hold "
            f"for this file. Check the mesh by hand."
        )
    n_rings = n // 16
    ring_centroids = []
    ring_outer_node = []
    for r in range(n_rings):
        base = 16 * r
        pts = [(nid, nodes[nid]) for nid in range(base + 1, base + 17)]
        cx = sum(p[1][0] for p in pts) / 16
        cy = sum(p[1][1] for p in pts) / 16
        cz = sum(p[1][2] for p in pts) / 16
        ring_centroids.append((cx, cy, cz))
        outer = max(pts, key=lambda p: math.hypot(p[1][0], p[1][1]))
        ring_outer_node.append(outer[0])
    return ring_centroids, ring_outer_node


def _detect_crowns(ring_centroids, smooth_window=9, min_prominence_mm=0.5,
                   min_spacing=20):
    """
    Find the local extrema of Z along the centroid sequence (peaks =
    proximal crowns of the zigzag, valleys = distal crowns).
    Returns a list of ring indices.

    The naive criterion (sign change of dz between consecutive rings) on a
    densely sampled centerline - 4000 rings for 114 mm of device - also
    accepts the extrema of the discretisation NOISE: it gives crowns spaced
    0.55 mm, i.e. far more points than the real crowns, scattered along the
    helix instead of at the apices. Here Z is first smoothed with a moving
    average, then every candidate must have a minimum PROMINENCE (excursion
    with respect to the surrounding window) and a minimum SPACING from the
    previous crown.
    """
    z = np.array([c[2] for c in ring_centroids], float)
    n = len(z)
    if n < 5:
        return []

    w = max(1, int(smooth_window))
    if w > 1 and n > 2 * w:
        zs = np.convolve(z, np.ones(w) / w, mode="same")
        h = w // 2
        zs[:h] = z[:h]          # 'same' convolution pollutes the ends
        zs[n - h:] = z[n - h:]
    else:
        zs = z

    cand = [i for i in range(1, n - 1)
            if (zs[i] - zs[i - 1]) * (zs[i + 1] - zs[i]) < 0]

    crowns = []
    half = max(1, int(min_spacing))
    for i in cand:
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = zs[lo:hi]
        prominence = max(zs[i] - win.min(), win.max() - zs[i])
        if prominence < float(min_prominence_mm):
            continue
        if crowns and (i - crowns[-1]) < half:
            # of two candidates that are too close, keep the more prominent
            j = crowns[-1]
            lo2, hi2 = max(0, j - half), min(n, j + half + 1)
            win2 = zs[lo2:hi2]
            prom_j = max(zs[j] - win2.min(), win2.max() - zs[j])
            if prominence > prom_j:
                crowns[-1] = i
            continue
        crowns.append(i)
    return crowns


# ═════════════════════════════════════════════════════════════════════════
# STRUTS <-> GRAFT SUTURES (node-to-node constraints)
# ═════════════════════════════════════════════════════════════════════════

def _build_sutures(grid_xyz, strut_targets, cfg):
    """
    Pair GRAFT nodes with STRUT nodes, node to node.

    Parameters
    ----------
    grid_xyz      : {graft_node_id: (x,y,z)} available membrane nodes
                    (excluding those already merged with the strut)
    strut_targets : [(strut_node_id, (x,y,z)), ...] suture points on the wire
    cfg           : uses ``sutures_per_crown`` and ``suture_radius_mm``

    Returns
    -------
    list of ``(graft_node_id, strut_node_id, distance_mm)``.

    Every graft node appears AT MOST ONCE: in Abaqus a node cannot be the
    dependent term of more than one *Equation on the same DOF.
    """
    if not grid_xyz or not strut_targets:
        return []
    k = max(1, int(cfg.get("sutures_per_crown", 3)))
    rmax = float(cfg.get("suture_radius_mm", 1.5))

    gids = np.array(sorted(grid_xyz))
    G = np.array([grid_xyz[i] for i in gids], float)
    used = set()
    pairs = []
    for snid, sxyz in strut_targets:
        d = np.linalg.norm(G - np.asarray(sxyz, float), axis=1)
        order = np.argsort(d)[:k * 4]           # candidates, then filter
        taken = 0
        for idx in order:
            if taken >= k or d[idx] > rmax:
                break
            gid = int(gids[idx])
            if gid in used:
                continue
            used.add(gid)
            pairs.append((gid, int(snid), float(d[idx])))
            taken += 1
    return pairs


def equation_block(pairs, instance=None, comment=True):
    """
    ``*Equation`` text for the node-to-node suture constraints.

    For every pair and every DOF ``u_graft - u_strut = 0`` is imposed, i.e. the
    fabric node follows the wire node exactly. *Equation is used instead of
    *MPC because *MPC is not supported in Abaqus/Explicit, and instead of
    *Tie because the specification asks for explicit NODE-TO-NODE constraints
    (and because a surface-to-surface tie would also bind the fabric between
    one wire turn and the next, which in the real device must be able to
    collapse).

    ``instance``: if given, the nodes are qualified (``STENT-1.1234``) and the
    block goes at assembly level; if None it stays at Part level.
    """
    if not pairs:
        return ""
    q = (lambda n: f"{instance}.{n}") if instance else (lambda n: str(n))
    L = []
    if comment:
        L += ["**",
              f"** STRUTS <-> GRAFT SUTURES: {len(pairs)} node-to-node "
              f"constraints ({3 * len(pairs)} equations)",
              "**"]
    for gid, sid, _d in pairs:
        for dof in (1, 2, 3):
            L.append("*Equation")
            L.append("2")
            L.append(f"{q(gid)}, {dof}, 1.0, {q(sid)}, {dof}, -1.0")
    return "\n".join(L) + "\n"


# ═════════════════════════════════════════════════════════════════════════
# GRAFT MEMBRANE GENERATION
# ═════════════════════════════════════════════════════════════════════════

def _build_graft_mesh(nodes, ring_centroids, ring_outer_node, cfg, elem_id_start=1):
    zs = [c[2] for c in ring_centroids]
    z_min, z_max = min(zs), max(zs)
    z_lo = z_min + cfg["bare_z_min_mm"]
    z_hi = z_max - cfg["bare_z_max_mm"]
    if z_hi <= z_lo:
        raise ValueError(
            f"bare_z_min_mm + bare_z_max_mm too large: "
            f"z_lo={z_lo:.2f} >= z_hi={z_hi:.2f} (z_min={z_min:.2f}, z_max={z_max:.2f})"
        )

    # real outer radius of the wire (to place the membrane just outside)
    outer_radius = max(math.hypot(x, y) for x, y, z in nodes.values())
    r_graft = outer_radius + cfg["graft_standoff_mm"]

    n_circ = int(cfg["graft_n_circ"])
    n_axial = max(4, round((z_hi - z_lo) / cfg["graft_axial_spacing_mm"]))
    z_grid = [z_lo + i * (z_hi - z_lo) / n_axial for i in range(n_axial + 1)]
    theta_grid = [j * 2.0 * math.pi / n_circ for j in range(n_circ)]

    # ── suture points on the wire ───────────────────────────────────────
    crown_rings = _detect_crowns(
        ring_centroids,
        smooth_window=cfg.get("crown_smooth_window", 9),
        min_prominence_mm=cfg.get("crown_min_prominence_mm", 0.5),
        min_spacing=cfg.get("crown_min_spacing", 20),
    )
    mode = cfg.get("suture_mode", "crowns")
    if mode == "wire":
        # sutures along the whole wire: one ring every `suture_wire_stride`
        stride = max(1, int(cfg.get("suture_wire_stride", 4)))
        ring_idx = list(range(0, len(ring_centroids), stride))
    else:
        ring_idx = crown_rings

    crowns = []
    for ridx in ring_idx:
        cz = ring_centroids[ridx][2]
        if z_lo <= cz <= z_hi:
            node_id = ring_outer_node[ridx]
            nx, ny, nz = nodes[node_id]
            theta = math.atan2(ny, nx) % (2.0 * math.pi)
            crowns.append((node_id, theta, nz))

    # map grid (i,j) -> existing node_id to reuse (MERGED node)
    #
    # Merging is the strongest possible constraint, but it must be used
    # sparingly: if two ADJACENT grid slots ended up on the same wire node, or
    # two wire nodes too close together collapsed two corners of the same
    # M3D4R, a degenerate membrane element would result - exactly the kind of
    # defect that makes the device mesh critical. Hence:
    #   * a slot can be assigned only once,
    #   * a wire node can be used only once,
    #   * two merged slots cannot be adjacent on the grid.
    grid_override = {}
    used_strut_nodes = set()
    skipped_adjacent = 0
    if cfg.get("attach_to_crowns", True):
        for node_id, theta, z in crowns:
            j = min(range(n_circ), key=lambda jj: min(
                abs(theta_grid[jj] - theta),
                2 * math.pi - abs(theta_grid[jj] - theta),
            ))
            i = min(range(n_axial + 1), key=lambda ii: abs(z_grid[ii] - z))
            if (i, j) in grid_override or node_id in used_strut_nodes:
                continue
            neighbours = [((i + di), (j + dj) % n_circ)
                          for di in (-1, 0, 1) for dj in (-1, 0, 1)
                          if (di, dj) != (0, 0)]
            if any(nb in grid_override for nb in neighbours):
                skipped_adjacent += 1
                continue
            grid_override[(i, j)] = node_id
            used_strut_nodes.add(node_id)

    # ── grid nodes ───────────────────────────────────────────────────────
    next_id = max(nodes.keys()) + 1
    grid_node_id = {}   # (i,j) -> node_id
    new_node_lines = []
    for i, z in enumerate(z_grid):
        for j, theta in enumerate(theta_grid):
            if (i, j) in grid_override:
                grid_node_id[(i, j)] = grid_override[(i, j)]
                continue
            nid = next_id
            next_id += 1
            x = r_graft * math.cos(theta)
            y = r_graft * math.sin(theta)
            grid_node_id[(i, j)] = nid
            new_node_lines.append(f"{nid:7d}, {x:14.6f}, {y:14.6f}, {z:14.6f}")

    # ── M3D4R membrane elements (circumferential wrap, axially open) ──────
    elem_lines = []
    eid = elem_id_start
    for i in range(n_axial):
        for j in range(n_circ):
            j2 = (j + 1) % n_circ
            n1 = grid_node_id[(i, j)]
            n2 = grid_node_id[(i, j2)]
            n3 = grid_node_id[(i + 1, j2)]
            n4 = grid_node_id[(i + 1, j)]
            elem_lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}")
            eid += 1

    # ── node-to-node sutures on the NON-merged graft nodes ───────────────
    # Merged nodes are already constrained in the strongest way; for all the
    # others *Equation constraints towards the closest strut node are
    # generated, so the membrane is anchored to the wire over its whole
    # footprint and not only at a handful of points.
    sutures = []
    if cfg.get("suture_mode", "crowns") != "none":
        free_graft = {}
        for (i, j), nid in grid_node_id.items():
            if (i, j) in grid_override:
                continue    # already merged: stronger constraint, no equation
            free_graft[nid] = (r_graft * math.cos(theta_grid[j]),
                               r_graft * math.sin(theta_grid[j]),
                               z_grid[i])
        # The targets are ALL the suture points of the wire, including those
        # already merged: around every crown `sutures_per_crown` more free
        # nodes are tied, so the attachment is a PATCH and not a single point
        # (a point constraint on a membrane with no bending stiffness
        # concentrates the strain and inverts the element).
        targets = [(nid, nodes[nid]) for nid, _t, _z in crowns]
        sutures = _build_sutures(free_graft, targets, cfg)

    n_graft_nodes = len(grid_node_id)
    n_constrained = len(grid_override) + len(sutures)
    stats = dict(
        z_lo=z_lo, z_hi=z_hi, r_graft=r_graft,
        n_axial=n_axial, n_circ=n_circ,
        n_crowns_detected=len(crowns), n_crowns_merged=len(grid_override),
        n_skipped_adjacent=skipped_adjacent,
        n_sutures=len(sutures), sutures=sutures,
        n_graft_nodes=n_graft_nodes, n_constrained=n_constrained,
        constrained_frac=n_constrained / max(n_graft_nodes, 1),
        n_new_nodes=len(new_node_lines), n_elements=len(elem_lines),
        # compatibility with historical callers
        n_crowns_total=len(crowns), n_crowns_attached=len(grid_override),
    )
    return new_node_lines, elem_lines, stats


# ═════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════

def add_graft_to_stent(cfg=None) -> dict:
    if cfg is None:
        cfg = CFG

    content = Path(cfg["input_stent_inp"]).read_text(encoding="utf-8", errors="replace")
    part_text = _extract_part(content, cfg["stent_part_name"])
    nodes = _parse_nodes(part_text)
    print(f"  STENT: {len(nodes)} nodes read from '{cfg['input_stent_inp']}'")

    ring_centroids, ring_outer_node = _build_rings(nodes)
    print(f"  Rebuilt {len(ring_centroids)} rings along the wire "
          f"(continuous helical wire)")

    max_elem_id = _max_element_id(part_text)
    new_node_lines, elem_lines, stats = _build_graft_mesh(
        nodes, ring_centroids, ring_outer_node, cfg,
        elem_id_start=max_elem_id + 1,
    )

    print(f"  GRAFT: coverage Z=[{stats['z_lo']:.2f}, {stats['z_hi']:.2f}] mm "
          f"(bare {cfg['bare_z_min_mm']}/{cfg['bare_z_max_mm']} mm excluded)")
    print(f"  GRAFT: mesh {stats['n_axial']} x {stats['n_circ']} "
          f"(axial x circumferential), radius {stats['r_graft']:.3f} mm")
    print(f"  GRAFT: {stats['n_crowns_detected']} suture points on the wire "
          f"(mode '{cfg.get('suture_mode', 'crowns')}')")
    print(f"  GRAFT: {stats['n_crowns_merged']} nodes MERGED with the strut"
          + (f", {stats['n_skipped_adjacent']} skipped because adjacent "
             f"(they would create a degenerate M3D4R)"
             if stats["n_skipped_adjacent"] else ""))
    print(f"  GRAFT: {stats['n_sutures']} node-to-node *Equation constraints "
          f"({3 * stats['n_sutures']} equations)")
    print(f"  GRAFT: {stats['n_constrained']}/{stats['n_graft_nodes']} nodes "
          f"constrained = {100 * stats['constrained_frac']:.1f}% of the membrane")
    print(f"  GRAFT: {stats['n_new_nodes']} new nodes, {stats['n_elements']} "
          f"M3D4R elements (elset={cfg['graft_elset_name']})")

    # The new nodes are merged into the ORIGINAL *Node block (not a separate
    # *Node block): module_02_transform_part.translate_part_nodes /
    # transform_part_nodes only work on the first *Node block of the Part,
    # so the graft nodes must be in it to be moved together with the struts
    # (e.g. stent_z_offset_mm).
    node_insert = "\n".join(new_node_lines) + "\n"
    m_elem = re.search(r"^\*Element\b", part_text, flags=re.MULTILINE | re.IGNORECASE)
    if not m_elem:
        raise ValueError("*Element block not found in the STENT Part")
    new_part_text = (
        part_text[:m_elem.start()] + node_insert + part_text[m_elem.start():]
    )

    addition = []
    addition.append("**")
    addition.append("** GRAFT (ePTFE fabric membrane, generated by user_stent_graft.py)")
    addition.append("**")
    # M3D4R = true membrane element (4 nodes, reduced integration), valid in
    # Abaqus/Explicit, with real stiffness via *Membrane Section + material
    # (EPFTE). Do NOT confuse it with SFM3D4R (a "surface" element, used for
    # CATH, which only carries mass via *Surface Section and has no
    # structural stiffness: wrong for a load-bearing fabric).
    addition.append(f"*Element, type=M3D4R, elset={cfg['graft_elset_name']}")
    addition.extend(elem_lines)
    addition.append(
        f"*Membrane Section, elset={cfg['graft_elset_name']}, "
        f"material={cfg['graft_material_name']}"
    )
    addition.append(f" {cfg['graft_thickness_mm']},")
    addition.append(f"*Surface, type=ELEMENT, name={cfg['graft_surface_name']}")
    addition.append(f"{cfg['graft_elset_name']}, SPOS")
    addition_text = "\n".join(addition) + "\n"

    new_part_text = new_part_text.replace("*End Part", addition_text + "*End Part", 1)
    new_content = content.replace(part_text, new_part_text, 1)

    out_path = Path(cfg["output_stent_inp"])
    out_path.write_text(new_content, encoding="utf-8")
    print(f"  Saved: {out_path}")

    return stats


def main(cfg=None):
    return add_graft_to_stent(cfg)


if __name__ == "__main__":
    main(CFG)
