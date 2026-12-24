"""
build_hex_mesh.py
Generates a C3D8 hex mesh from smooth VMTK sections.
"""

import numpy as np
import vtk
from scipy.interpolate import CubicSpline


CFG = dict(
    input_sections    = r"sections_smooth.vtp",
    output_inp        = r"output/aorta_hex.inp",
    output_vtu        = r"output/aorta_hex.vtu",

    wall_thickness_mm = 2.0,
    n_wall            = 4,
    n_circ            = 64,
    long_density      = 0.8,
    target_input_sec  = 200,
    jump_factor       = 4.0,
    fourier_modes     = 8,
    seam_max_shift    = 4,
    elset_name        = "ARTERY",
    # Part and material names. In a dissection they stay ARTERY: it is
    # user_merge_vessel that fuses wall and flap into Part AORTA-1 with
    # ARTERY_MAT. In an aneurysm there is no merge and this Part goes straight
    # into the deck: case_pipeline writes it as AORTA-1 / ARTERY_MAT.
    part_name         = "ARTERY",
    material_name     = "ARTERY",
)


# ── SECTION READING ───────────────────────────────────────────────────
def read_sections(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path); r.Update()
    poly = r.GetOutput()
    out = []
    for ci in range(poly.GetNumberOfCells()):
        cell = poly.GetCell(ci)
        n = cell.GetNumberOfPoints()
        if n < 6:
            continue
        pts = np.array([poly.GetPoint(cell.GetPointId(j)) for j in range(n)])
        if np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        per = np.linalg.norm(np.diff(np.vstack([pts, pts[0:1]]), axis=0), axis=1).sum()
        if per < 1e-3:
            continue
        out.append(pts)
    return out


# ── SORTING + FILTERS ─────────────────────────────────────────────────
def sort_sections(sections):
    """Greedy nearest-neighbour walk over the section centroids.

    The walk must start at an END of the vessel. The historical start, the
    section farthest from its nearest neighbour, is kept when it is an end
    (a leaf of the centroid minimum spanning tree), so ordered gap-free sets
    give exactly the order they always gave. Otherwise it is moved to the
    nearer end of the tree diameter: on CASE0 (2026-11-13) it fell at 38-46
    mm of 260, the walk went to one end and jumped back, and
    ``keep_longest_path`` kept 124 of 195 sections; uniformly spaced sets
    (50 ellipses on the synthetic axis) lost 8 sections the same way.
    """
    from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

    centroids = np.array([s.mean(axis=0) for s in sections])
    n = len(sections)
    D = np.linalg.norm(centroids[:, None] - centroids[None, :], axis=2)
    Dnn = D.copy(); np.fill_diagonal(Dnn, np.inf)
    start = int(np.argmax(Dnn.min(axis=1)))
    if n > 2:
        T = minimum_spanning_tree(D).toarray()
        T = T + T.T
        if np.count_nonzero(T[start]) > 1:
            d = dijkstra(T, indices=start)
            a = int(np.argmax(d))
            b = int(np.argmax(dijkstra(T, indices=a)))
            start = a if d[a] <= d[b] else b
    visited = [start]; remaining = set(range(n)) - {start}
    while remaining:
        nxt = min(remaining, key=lambda i: D[visited[-1], i])
        visited.append(nxt); remaining.remove(nxt)
    return [sections[i] for i in visited], centroids[visited]

#: A step between consecutive sections is a discontinuity only if it is also
#: longer than this fraction of the local ring radius. The holes left by
#: ``geom_frontend.drop_outlier_sections`` are bridged by the cubic loft:
#: rings removed on purpose and rebuilt by the loft stay within the 0.8-0.9 mm
#: noise of the wall for holes up to ~1 radius (CASE0, 2026-11-13). CASE0's
#: 6.6 mm hole at 91-98 mm is 0.41 r and is kept; the isolated first patient case A
#: section, 61 mm (~3.5 r) before the rest, is still cut.
HOLE_RADII = 0.75


def keep_longest_path(sections, centroids, jump_factor=3.0):
    """Keep the longest run of sections without a discontinuity.

    A step is a discontinuity when it exceeds both ``jump_factor`` times the
    median step and ``HOLE_RADII`` times the mean radius of its two rings.
    The second condition can only remove breaks, so a set that was not cut
    before is not cut now.
    """
    if len(sections) < 4:
        return sections, centroids
    steps = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    med = np.median(steps)
    r = np.array([np.linalg.norm(s - c, axis=1).mean()
                  for s, c in zip(sections, centroids)])
    limit = np.maximum(jump_factor * med, HOLE_RADII * 0.5 * (r[:-1] + r[1:]))
    breaks = [0] + (np.where(steps > limit)[0] + 1).tolist() + [len(sections)]
    lengths = [breaks[i+1] - breaks[i] for i in range(len(breaks)-1)]
    best = int(np.argmax(lengths))
    s0, s1 = breaks[best], breaks[best+1]
    if s1 - s0 == len(sections):
        return sections, centroids
    print(f"     Discontinuity: keeping segment {s0}:{s1} "
          f"({s1-s0}/{len(sections)} sections, jumps = {len(breaks)-2})")
    return sections[s0:s1], centroids[s0:s1]

def subsample_sections(sections, centroids, target_n=200):
    if len(sections) <= target_n:
        return sections, centroids
    arclen_cum = np.concatenate([[0.0],
        np.cumsum(np.linalg.norm(np.diff(centroids, axis=0), axis=1))])
    s_target = np.linspace(0.0, arclen_cum[-1], target_n)
    idx = np.searchsorted(arclen_cum, s_target)
    idx = np.clip(idx, 0, len(sections) - 1)
    idx = np.unique(idx)
    print(f"     Subsample: {len(sections)} → {len(idx)} input sections")
    return [sections[i] for i in idx], centroids[idx]


# ── CONSISTENT FRAMES ─────────────────────────────────────────────────
def section_normal(pts):
    P = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(P, full_matrices=False)
    n = vh[-1]; n /= np.linalg.norm(n)
    return n

def orient_normals(centroids, raws):
    out = []
    for i, n in enumerate(raws):
        t = centroids[i+1]-centroids[i] if i < len(centroids)-1 else centroids[i]-centroids[i-1]
        if np.dot(n, t) < 0: n = -n
        out.append(n / np.linalg.norm(n))
    return out

def transport_seam(normals, seam0):
    seams = [seam0 / np.linalg.norm(seam0)]
    for i in range(1, len(normals)):
        n0, n1 = normals[i-1], normals[i]
        ax = np.cross(n0, n1); an = np.linalg.norm(ax); s = seams[-1]
        if an < 1e-9:
            sn = s.copy()
        else:
            ax /= an
            ang = np.arctan2(an, np.clip(np.dot(n0, n1), -1, 1))
            ca, sa = np.cos(ang), np.sin(ang)
            sn = s*ca + np.cross(ax, s)*sa + ax*np.dot(ax, s)*(1-ca)
        sn -= np.dot(sn, n1) * n1
        sn /= np.linalg.norm(sn)
        seams.append(sn)
    return seams


# ── RESAMPLING + ALIGNMENT ──────────────────────────────────────────
def resample_section(pts, n_target, seam, normal):
    centroid = pts.mean(axis=0)
    radii = pts - centroid
    rip = radii - (radii @ normal)[:, None] * normal
    i0 = int(np.argmax(rip @ seam))
    pts_r = np.roll(pts, -i0, axis=0)
    e1 = pts_r[1] - pts_r[0]; e2 = pts_r[2] - pts_r[1]
    if np.dot(np.cross(e1, e2), normal) < 0:
        pts_r = np.concatenate([pts_r[0:1], pts_r[1:][::-1]], axis=0)
    closed = np.vstack([pts_r, pts_r[0:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    s_new = np.linspace(0.0, L, n_target, endpoint=False)
    new = np.empty((n_target, 3))
    for k, sk in enumerate(s_new):
        j = min(max(np.searchsorted(s, sk, side='right')-1, 0), len(seg)-1)
        t = (sk - s[j]) / max(seg[j], 1e-12)
        new[k] = (1-t)*closed[j] + t*closed[j+1]
    return new

def align_seams_bruteforce(P, max_shift=4):
    """Seam alignment refinement: only shift ±max_shift, not the full turn."""
    P_aligned = [P[0].copy()]
    for i in range(1, len(P)):
        prev = P_aligned[-1]
        best_shift, best_d = 0, np.inf
        for shift in range(-max_shift, max_shift + 1):
            d = np.linalg.norm(np.roll(P[i], -shift, axis=0) - prev, axis=1).sum()
            if d < best_d:
                best_d, best_shift = d, shift
        P_aligned.append(np.roll(P[i], -best_shift, axis=0))
    return np.array(P_aligned)

def fourier_smooth(pts, n_modes):
    if n_modes == 0: return pts
    F = np.fft.rfft(pts, axis=0)
    if n_modes + 1 < F.shape[0]:
        F[n_modes+1:] = 0
    return np.fft.irfft(F, n=len(pts), axis=0)


# ── LOFT + ORIENTATION CHECK ────────────────────────────────────────
def loft_spline(P, M):
    centroids = P.mean(axis=1)
    seg = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.linspace(0.0, s[-1], M)
    out = np.empty((M, P.shape[1], 3))
    for k in range(P.shape[1]):
        for d in range(3):
            cs = CubicSpline(s, P[:, k, d], bc_type='natural')
            out[:, k, d] = cs(s_new)
    return out

def enforce_ccw(P_loft, tangents):
    n_flip = 0
    for i in range(len(P_loft)):
        e1 = P_loft[i, 1] - P_loft[i, 0]
        e2 = P_loft[i, 2] - P_loft[i, 1]
        if np.dot(np.cross(e1, e2), tangents[i]) < 0:
            P_loft[i] = np.concatenate([P_loft[i, 0:1], P_loft[i, 1:][::-1]], axis=0)
            n_flip += 1
    if n_flip:
        print(f"     {n_flip} sections flipped for CCW after loft")
    return P_loft


# ── NODE GRID AND HEX CONSTRUCTION ───────────────────────────────────
def build_node_grid(P_outer, tangents, thickness, n_wall):
    M, C, _ = P_outer.shape
    R = n_wall + 1
    grid = np.empty((M, R, C, 3))
    for m in range(M):
        outer = P_outer[m]
        cen = outer.mean(axis=0)
        radii = outer - cen
        rip = radii - (radii @ tangents[m])[:, None] * tangents[m]
        rn = np.linalg.norm(rip, axis=1, keepdims=True)
        runit = rip / np.where(rn > 1e-12, rn, 1.0)
        for r in range(R):
            offset = thickness * (R-1-r) / (R-1) if R > 1 else 0.0
            grid[m, r, :, :] = outer - runit * offset
    return grid

def grid_to_hex(grid):
    """
    C3D8 / vtk hex8 ordering (positive Jacobian):
      ξ = +r (radial outward), η = +c (circumferential CCW), ζ = +m (axial)
    """
    M, R, C, _ = grid.shape
    nodes = grid.reshape(-1, 3)
    nid = lambda m, r, c: m * R * C + r * C + (c % C)
    elems = []
    for m in range(M-1):
        for r in range(R-1):
            for c in range(C):
                cn = (c + 1) % C
                elems.append([
                    nid(m,   r,   c),    # 0
                    nid(m,   r+1, c),    # 1: +ξ (+r)
                    nid(m,   r+1, cn),   # 2: +η (+c)
                    nid(m,   r,   cn),   # 3
                    nid(m+1, r,   c),    # 4: +ζ (+m)
                    nid(m+1, r+1, c),    # 5
                    nid(m+1, r+1, cn),   # 6
                    nid(m+1, r,   cn),   # 7
                ])
    return nodes, np.array(elems, dtype=int)


# ── QUALITY ──────────────────────────────────────────────────────────
def hex_to_vtk_grid(nodes, elems):
    pts = vtk.vtkPoints()
    for p in nodes: pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(pts)
    for e in elems:
        hexa = vtk.vtkHexahedron()
        for j in range(8):
            hexa.GetPointIds().SetId(j, int(e[j]))
        grid.InsertNextCell(hexa.GetCellType(), hexa.GetPointIds())
    return grid

def scaled_jacobian(grid):
    qual = vtk.vtkMeshQuality()
    qual.SetInputData(grid)
    qual.SetHexQualityMeasureToScaledJacobian()
    qual.Update()
    arr = qual.GetOutput().GetCellData().GetArray("Quality")
    return np.array([arr.GetValue(i) for i in range(arr.GetNumberOfTuples())])


# ── EXPORT ───────────────────────────────────────────────────────────
def write_abaqus_inp(path, nodes, elems, M, R, C,
                     part_name="ARTERY",
                     elset_name="EARTERY",
                     nset_name="NARTERY",
                     material_name="ARTERY",
                     element_type="C3D8R"):
    """
    Writes an Abaqus Part ready to replace the ARTERY shell of the existing assembly.

    Part content:
      *Node      → nset=NARTERY (all nodes)
      *Element   → type=C3D8, elset=EARTERY
      *Nset      → ARTERYinlet, ARTERYoutlet, ARTERYend (inlet+outlet)
      *Elset     → _INNER_S6, _OUTER_S4 (internal, for the surfaces)
      *Surface   → Surf-1-TL  (inner, drop-in of the existing name)
                   INNER_SURF (alias)
                   OUTER_SURF (outer, adventitial wall)
      *Solid Section → EARTERY with material=ARTERY
    """
    nid = lambda m, r, c: m * R * C + r * C + (c % C) + 1
    eid = lambda m, r, c: m * (R - 1) * C + r * C + c + 1

    inlet_nodes = [nid(0, r, c) for r in range(R) for c in range(C)]
    outlet_nodes = [nid(M - 1, r, c) for r in range(R) for c in range(C)]
    end_nodes = inlet_nodes + outlet_nodes

    inner_elems = [eid(m, 0, c) for m in range(M - 1) for c in range(C)]
    outer_elems = [eid(m, R - 2, c) for m in range(M - 1) for c in range(C)]

    def _chunked(ids, n=8):
        for k in range(0, len(ids), n):
            yield ids[k:k + n]

    with open(path, 'w') as f:
        f.write("*Heading\n")
        f.write("** Hex C3D8 ARTERY part — drop-in replacement for the shell ARTERY\n")
        f.write("** Generated from VMTK cross-sections\n")
        f.write(f"*Part, name={part_name}\n")

        # Nodes
        f.write(f"*Node, nset={nset_name}\n")
        for i, p in enumerate(nodes, start=1):
            f.write(f"{i:8d}, {p[0]:14.6f}, {p[1]:14.6f}, {p[2]:14.6f}\n")

        # Elements
        # NB: default C3D8R (reduced integration) — consistent with the flap and with the
        # *Section Controls hourglass=ENHANCED / distortioncontrol=YES used
        # in the assembly. Full-integration C3D8 caused shear-locking
        # (wall too stiff in the explicit deployment) and two *WARNING about
        # "irrelevant section controls". Can be overridden via element_type.
        f.write(f"*Element, type={element_type}, elset={elset_name}\n")
        for i, e in enumerate(elems, start=1):
            ids = ", ".join(f"{int(x) + 1:8d}" for x in e)
            f.write(f"{i:8d}, {ids}\n")

        # Edge nset
        for name, ids in [("ARTERYinlet", inlet_nodes),
                          ("ARTERYoutlet", outlet_nodes),
                          ("ARTERYend", end_nodes)]:
            f.write(f"*Nset, nset={name}\n")
            for ch in _chunked(ids):
                f.write(", ".join(f"{n:8d}" for n in ch) + "\n")

        # Internal elsets for the surfaces
        for name, ids in [("_INNER_S6", inner_elems),
                          ("_OUTER_S4", outer_elems)]:
            f.write(f"*Elset, elset={name}, internal\n")
            for ch in _chunked(ids):
                f.write(", ".join(f"{n:8d}" for n in ch) + "\n")

        # Surface (Surf-1-TL = same existing name, points to the inner wall)
        f.write("*Surface, type=ELEMENT, name=Surf-1-TL\n")
        f.write("_INNER_S6, S6\n")
        f.write("*Surface, type=ELEMENT, name=INNER_SURF\n")
        f.write("_INNER_S6, S6\n")
        f.write("*Surface, type=ELEMENT, name=OUTER_SURF\n")
        f.write("_OUTER_S4, S4\n")

        # Section: solid instead of the original *Shell Section
        f.write(f"*Solid Section, elset={elset_name}, material={material_name}\n,\n")

        f.write("*End Part\n")

def write_vtu(path, grid, sj):
    arr = vtk.vtkDoubleArray(); arr.SetName("scaled_jacobian")
    arr.SetNumberOfValues(len(sj))
    for i, v in enumerate(sj): arr.SetValue(i, float(v))
    grid.GetCellData().AddArray(arr)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path); w.SetInputData(grid); w.SetDataModeToBinary(); w.Write()


# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    print(f"[1] Reading sections: {CFG['input_sections']}")
    sections = read_sections(CFG['input_sections'])
    print(f"     {len(sections)} valid sections")
    if len(sections) < 3:
        raise RuntimeError("At least 3 sections are required.")

    print("[2] Sorting + main-path filter + subsample")
    sections, centroids = sort_sections(sections)
    sections, centroids = keep_longest_path(sections, centroids,
                                            jump_factor=CFG['jump_factor'])
    sections, centroids = subsample_sections(sections, centroids,
                                             target_n=CFG['target_input_sec'])

    print("[3] Consistent frames (parallel transport)")
    raws = [section_normal(s) for s in sections]
    normals = orient_normals(centroids, raws)

    ref = np.array([1.0, 0.0, 0.0])
    seam0 = ref - np.dot(ref, normals[0]) * normals[0]
    if np.linalg.norm(seam0) < 1e-6:
        seam0 = np.array([0.0, 1.0, 0.0])
        seam0 -= np.dot(seam0, normals[0]) * normals[0]
    seam0 /= np.linalg.norm(seam0)
    seams = transport_seam(normals, seam0)

    print(f"[4] Resampling to {CFG['n_circ']} pt/section + brute-force seam (±{CFG['seam_max_shift']})")
    P = np.array([resample_section(s, CFG['n_circ'], seams[i], normals[i])
                  for i, s in enumerate(sections)])
    P = align_seams_bruteforce(P, max_shift=CFG['seam_max_shift'])
    if CFG['fourier_modes'] > 0:
        P = np.array([fourier_smooth(p, CFG['fourier_modes']) for p in P])

    print("[5] Loft with cubic spline")
    seg = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    arclen = float(seg.sum())
    M = max(int(round(arclen * CFG['long_density'])) + 1, 3 * len(P))
    print(f"     {len(P)} → {M} lofted sections ({arclen:.1f} mm)")
    P_loft = loft_spline(P, M)

    centroids_loft = P_loft.mean(axis=1)
    tangents = np.gradient(centroids_loft, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    P_loft = enforce_ccw(P_loft, tangents)

    print(f"[6] Grid (M={M}, R={CFG['n_wall']+1}, C={CFG['n_circ']}) → hex C3D8")
    grid = build_node_grid(P_loft, tangents, CFG['wall_thickness_mm'], CFG['n_wall'])
    nodes, elems = grid_to_hex(grid)
    print(f"     {len(nodes)} nodes, {len(elems)} elements")

    print("[7] Scaled Jacobian")
    vtk_grid = hex_to_vtk_grid(nodes, elems)
    sj = scaled_jacobian(vtk_grid)
    print(f"     SJ: min={sj.min():.3f}  mean={sj.mean():.3f}  max={sj.max():.3f}")
    if sj.min() < 0.2:
        # The wall is offset inwards in the plane normal to the gradient of
        # the ring centroids. Where the outer-surface centroid wiggles (CASE0,
        # end of the branch ostia at 47 mm: 2 mm off the centerline, then
        # back within 3 mm) that direction turns by 10 degrees per ring and
        # the inner layers fold: 32 hexes with SJ<=0 on the whole 195-section
        # aorta. The ring's own plane comes from the smooth cut planes and
        # does not wiggle: same rings, 0 inverted, SJ min 0.42. Only as a
        # retry, so that walls that were already good (patient case A of 2026-09-18,
        # SJ min 0.95; the synthetic case) are byte-identical.
        planes = np.array([section_normal(q) for q in P_loft])
        planes *= np.where((planes * tangents).sum(axis=1) < 0, -1.0, 1.0)[:, None]
        nodes2, elems2 = grid_to_hex(build_node_grid(
            P_loft, planes, CFG['wall_thickness_mm'], CFG['n_wall']))
        vtk_grid2 = hex_to_vtk_grid(nodes2, elems2)
        sj2 = scaled_jacobian(vtk_grid2)
        print(f"     retry with the ring-plane normals: SJ min={sj2.min():.3f}")
        if sj2.min() > sj.min():
            nodes, elems, vtk_grid, sj = nodes2, elems2, vtk_grid2, sj2
    bad = int((sj < 0.2).sum())
    if bad:
        print(f"     WARNING: {bad} elements with SJ < 0.2")

    print(f"[8] INP: {CFG['output_inp']}")
    write_abaqus_inp(
        CFG['output_inp'], nodes, elems,
        M=M, R=CFG['n_wall'] + 1, C=CFG['n_circ'],
        part_name=CFG.get('part_name', "ARTERY"),
        elset_name="EARTERY",
        nset_name="NARTERY",
        material_name=CFG.get('material_name', "ARTERY"),
    )
    print(f"[9] VTU: {CFG['output_vtu']}")
    write_vtu(CFG['output_vtu'], vtk_grid, sj)
    print("\n✔ Done.")


if __name__ == "__main__":
    main()