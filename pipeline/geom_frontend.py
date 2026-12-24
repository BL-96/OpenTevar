"""
pipeline/geom_frontend.py
=========================
The missing bridge: from the **case STLs** to the ``.vtp`` files the
Preprocess tab expects, without opening VMTK by hand.

Division of labour, decided on 2026-09-11 on measurements, not taste:

===============  ==========  =================================================
what             who         why
===============  ==========  =================================================
centerline       **VMTK**    The pyvista fallback, measured on the true lumen
                             of the porcine case, deviates from the VMTK curve
                             by 1.8 mm median and 13.5 mm at the 90th
                             percentile, and underestimates the radius by
                             0.53 mm — one millimetre of diameter on the
                             crimping target. On the flap it is worse:
                             6.3-6.5 mm median, and the gap does not improve
                             with refinement, because VMTK traces the
                             maximum-inscribed-sphere path, not the centroid
                             of the sections.
sections         pyvista     Cutting a surface along a given curve is a
                             simple geometric operation: ``pipeline/sections``
                             (it replaced ``stl_extract``, a module of a
                             private repository imported by path, so that a
                             fresh clone can run this phase).
===============  ==========  =================================================

The centerline **must** carry ``MaximumInscribedSphereRadius``: it decides
standard vs reduced case and the crimping target, and ``deployment_core``
stops if it is missing. For the flap ``ParallelTransportNormals`` is also
needed, which ``user_flap_sections_ideal`` uses as the membrane direction —
that is why ``vmtk_runner.centerline`` applies the attributes by default.

**The flap sections are not generated here.** They depend on
``output/aorta_hex.inp`` (the tips are attached to the inner wall of the
aorta), which is created halfway through the Preprocess. The right order is:

    geom_frontend  ->  aorta sections + TL centerline + flap centerline
    Preprocess 1-2 ->  smooth + aorta_hex.inp
    user_flap_sections_ideal  ->  flap_sections_ideal.vtp
    Preprocess 4-6 ->  flap mesh, merge, classify

*Ideal* sections are the right default, not a fallback: on the real sections
the flap mesher produces 92% of hexes rejected by the Abaqus vol-check, on the
ideal ones 0.45%.
"""

from pathlib import Path

import numpy as np

from . import sections as _sections
from . import vmtk_runner

__all__ = [
    "centerline_of", "sections_along_centerline",
    "read_centerline", "build_case_geometry", "DEFAULT_CFG", "GeomError",
    "as_surface", "SURFACE_SUFFIXES", "boundary_loops", "propose_seeds",
    "flap_centerline_from_sections", "drop_outlier_sections",
]

#: Accepted input formats. ``.vtu`` is there because the flap often arrives as
#: an unstructured grid (volume mesh, not a surface): the use case requested
#: on 2026-09-11.
SURFACE_SUFFIXES = (".stl", ".vtp", ".vtu", ".vtk", ".ply", ".obj")

#: Formats that ``vmtkSurfaceReader`` reads by itself. Everything else must be
#: converted first, otherwise VMTK fails with an unhelpful error.
_VMTK_NATIVE = (".stl", ".vtp")


class GeomError(RuntimeError):
    pass


#: Parameters exposed in the GUI. The same names end up in the tab fields.
DEFAULT_CFG = dict(
    # centerline (VMTK)
    resampling_step_mm=1.0,     # vmtkCenterlineResampling -length
    smoothing=True,             # vmtkCenterlineSmoothing
    # sections (pyvista)
    n_sections=200,             # sections along the centerline
    n_circ=64,                  # points per section (= n_circ of the aorta mesher)
    # misc
    vmtk_python=None,           # None = autodetect, see vmtk_runner
    strict=True,                # degenerate centerline -> error, not a result
    flap_centerline_method="auto",  # "auto" | "sections" | "vmtk"
)


# --------------------------------------------------------------------------- #
# input normalisation: .vtu and friends -> triangulated surface
# --------------------------------------------------------------------------- #

def as_surface(path, work_dir=None, log=None, force=False):
    """Any geometric format -> surface file readable by VMTK.

    The flap does not always arrive as an STL: it is often an **unstructured
    grid** (``.vtu``), i.e. a volume mesh — for example
    ``output/flap_hex.vtu``, C3D8R hexahedra, which the pipeline itself writes
    for ParaView. VMTK cannot read it: its ``vmtkSurfaceReader`` stops at
    ``.stl``/``.vtp``.

    Here the boundary is extracted (``extract_surface``), triangulated and
    cleaned, and an ``.stl`` is written next to the original (or in
    ``work_dir``). The converted file is reused if it is newer than the
    source, so restarting the GUI does not pay the conversion every time.

    For ``.stl`` and ``.vtp`` it does nothing: they are returned as they were.

    Returns (surface Path, diagnostics dict). The diagnostics include
    ``n_open_edges``: if it is high the surface is open or non-manifold, and
    the VMTK centerline may come out crooked — worth checking before blaming
    the seeds.
    """
    import pyvista as pv

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Geometry does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix not in SURFACE_SUFFIXES:
        raise GeomError(
            "Unsupported format: %s. Accepted: %s"
            % (suffix, ", ".join(SURFACE_SUFFIXES)))

    if suffix in _VMTK_NATIVE:
        return path, dict(converted=False, source=str(path))

    out_dir = Path(work_dir) if work_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (path.stem + "_surface.stl")

    if out.is_file() and not force and out.stat().st_mtime >= path.stat().st_mtime:
        if log:
            log("  surface already converted, reusing %s" % out.name)
        mesh = pv.read(str(out))
        return out, dict(converted=False, cached=True, source=str(path),
                         n_points=mesh.n_points, n_cells=mesh.n_cells,
                         n_open_edges=int(mesh.n_open_edges))

    mesh = pv.read(str(path))
    surf = mesh.extract_surface(algorithm="dataset_surface") \
        if hasattr(mesh, "extract_surface") else mesh
    surf = surf.triangulate().clean()
    surf.save(str(out))
    info = dict(converted=True, cached=False, source=str(path),
                n_points=int(surf.n_points), n_cells=int(surf.n_cells),
                n_open_edges=int(surf.n_open_edges))
    if log:
        log("  %s -> %s: %d points, %d faces, %d open edges"
            % (path.name, out.name, info["n_points"], info["n_cells"],
               info["n_open_edges"]))
        if info["n_open_edges"]:
            log("  note: the surface has open edges. VMTK closes it by "
                "itself for the tessellation, but if the centerline comes out "
                "crooked this is the first place to look.")
    return out, info


# --------------------------------------------------------------------------- #
# reading centerlines
# --------------------------------------------------------------------------- #

_RADIUS_KEYS = ("MaximumInscribedSphereRadius", "Radius", "radius")


def read_centerline(path, require_radii=True):
    """Read a centerline .vtp -> (points Nx3, radii N, dict of arrays).

    The points are reordered following the ``LINES`` connectivity when the
    file has a single line: the same precaution as
    ``lz_geometry.load_centerline_with_radii``, born from bug P1-c, in which
    the order of the point array was not the order of the curve and the
    centerline was stitched back together shuffled.
    """
    import pyvista as pv
    poly = pv.read(str(path))
    pts = np.asarray(poly.points, dtype=float)
    data = {k: np.asarray(poly.point_data[k]) for k in poly.point_data.keys()}

    lines = np.asarray(poly.lines).ravel() if poly.lines is not None else np.array([])
    if lines.size and poly.n_lines == 1 and lines.size == len(pts) + 1 \
            and int(lines[0]) == len(pts):
        order = lines[1:].astype(int)
        pts = pts[order]
        data = {k: v[order] for k, v in data.items()}

    radii = None
    for k in _RADIUS_KEYS:
        if k in data:
            radii = np.asarray(data[k], dtype=float).ravel()
            break
    if radii is None and require_radii:
        raise GeomError(
            "The centerline %s does not carry %s. Without radii the crimping "
            "target cannot be decided: deployment_core would stop anyway, "
            "better to stop here." % (path, _RADIUS_KEYS[0])
        )
    return pts, radii, data


# --------------------------------------------------------------------------- #
# single steps
# --------------------------------------------------------------------------- #

def validate_centerline(pts, radii, bbox_diag, strict=True, log=None):
    """Check that what came out of VMTK really is a centerline.

    Needed because VMTK **can fail while returning a well-formed result**: on
    a surface it cannot digest, the Delaunay tessellation degenerates and what
    it writes is a straight line with a constant radius equal to half the
    bounding-box diameter. No error, no warning, a valid ``.vtp`` with all
    nine arrays in place.

    Actually seen on 2026-09-11 on the boundary of ``flap_hex.vtu``: 614
    points, 611.8 mm, **constant radius of 518.732 mm** on a 2 mm thick flap.
    Without this check that number would have ended up in the crimping target
    and in the standard/reduced choice, and the error would have surfaced much
    further downstream and been much harder to attribute.

    Returns the list of problems found; if ``strict`` raises ``GeomError``.
    """
    problems = []

    if len(pts) < 5:
        problems.append(
            "the centerline has %d points: the path between the two seeds "
            "collapsed (often the seeds are too close, or the surface cannot "
            "be traversed)" % len(pts))

    if radii is not None and len(radii):
        spread = float(np.max(radii) - np.min(radii))
        if spread < 1e-6 * max(float(np.mean(radii)), 1e-9):
            problems.append(
                "the radius is constant (%.3f mm): the signature of a "
                "degenerate tessellation, not of a vessel" % float(radii[0]))
        if bbox_diag and float(np.max(radii)) > 0.25 * bbox_diag:
            problems.append(
                "maximum radius %.1f mm against a bounding-box diagonal of "
                "%.1f mm: a vessel does not have a radius of a quarter of "
                "itself" % (float(np.max(radii)), bbox_diag))

    if len(pts) >= 2 and bbox_diag:
        length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if length > 1.6 * bbox_diag:
            problems.append(
                "length %.1f mm against a diagonal of %.1f mm: the curve "
                "leaves the geometry or runs back over itself"
                % (length, bbox_diag))

    if problems and log:
        for p in problems:
            log("  ✗ " + p)
    if problems and strict:
        raise GeomError(
            "The centerline produced by VMTK is not valid:\n  - "
            + "\n  - ".join(problems)
            + "\n\nTypical causes, most likely first:\n"
              "  1. the surface is not a segmentation but the BOUNDARY of a "
              "volume mesh (.vtu of hexahedra): faceted, thin and coarse, VMTK "
              "cannot digest it. Use the surface that mesh was made from.\n"
              "  2. the two seeds are not at the two opposite ends.\n"
              "  3. the surface has separate components and the seeds are on "
              "different components.")
    return problems


def centerline_of(surface, out_vtp, seed_source, seed_target, cfg=None,
                  log=None, work_dir=None):
    """VMTK centerline of a surface, between two seeds (coordinates).

    ``surface`` can be ``.stl``, ``.vtp`` or ``.vtu`` (and ``.vtk``/``.ply``/
    ``.obj``): formats VMTK cannot read are converted by ``as_surface``.

    The result goes through ``validate_centerline``: if it is degenerate an
    error is raised rather than returning it (see ``cfg['strict']`` to disable
    that, but think twice).
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    surface_stl, _ = as_surface(surface, work_dir or Path(out_vtp).parent,
                                log=log)
    out = vmtk_runner.centerline(
        surface_stl, out_vtp, seed_source, seed_target,
        resampling_step=cfg["resampling_step_mm"],
        smoothing=cfg["smoothing"],
        attributes=True,
        vmtk_py=cfg["vmtk_python"],
        log=log,
    )
    pts, radii, _ = read_centerline(out)
    if log:
        length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        log("  centerline: %d points, %.1f mm, radius %.2f-%.2f mm"
            % (len(pts), length, radii.min(), radii.max()))

    import pyvista as pv
    b = np.asarray(pv.read(str(surface_stl)).bounds, dtype=float).reshape(3, 2)
    bbox_diag = float(np.linalg.norm(b[:, 1] - b[:, 0]))
    validate_centerline(pts, radii, bbox_diag,
                        strict=cfg.get("strict", True), log=log)
    return out


def sections_along_centerline(surface, centerline_vtp, out_sections_vtp,
                              out_centerline_vtp=None, cfg=None, log=None,
                              work_dir=None):
    """Sections of a surface along an already computed centerline.

    Delegates to ``sections.extract_along_centerline``, which writes the
    format that ``user_smooth_sections`` and the Preprocess expect.
    ``surface`` accepts the same formats as ``centerline_of``, ``.vtu``
    included.
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    surface_stl, _ = as_surface(
        surface, work_dir or Path(out_sections_vtp).parent, log=log)
    pts, radii, _ = read_centerline(centerline_vtp)
    if out_centerline_vtp is None:
        out_centerline_vtp = str(Path(out_sections_vtp).with_name(
            Path(out_sections_vtp).stem + "_CL.vtp"))
    info = _sections.extract_along_centerline(
        str(surface_stl), pts, radii,
        str(out_sections_vtp), str(out_centerline_vtp),
        n_sections=cfg["n_sections"], n_circ=cfg["n_circ"], log=log)
    dropped = drop_outlier_sections(out_sections_vtp, log=log)
    info["n_sections"] -= dropped
    if log:
        log("  sections: %d, %d points each -> %s"
            % (info["n_sections"], cfg["n_circ"], out_sections_vtp))
    return info


def _read_section_rings(path):
    """Rings of a sections .vtp (one closed polyline per cell)."""
    import pyvista as pv
    poly = pv.read(str(path))
    rings = []
    for i in range(poly.n_cells):
        ids = np.asarray(poly.get_cell(i).point_ids)
        if len(ids) > 1 and ids[0] == ids[-1]:
            ids = ids[:-1]
        rings.append(np.asarray(poly.points[ids], dtype=float))
    return rings


def drop_outlier_sections(sections_vtp, ratio=1.5, window=5, log=None):
    """Remove the sections whose mean radius is not that of their neighbours.

    **Why.** VMTK starts the centerline from the seed, i.e. from the edge of
    the open end. In the first millimetres the normal plane partly leaves the
    surface and the cut is no longer the vessel section: on patient case A
    (``AORTA.stl``, 2026-09-18) the first two sections had a 108 mm radius
    against the 17 of the vessel, and the aorta mesher produced 1958
    hexahedra with negative Jacobian from them, all outside the bounding box
    of the aorta.

    The comparison is with the median of the ``window`` neighbours per side,
    not with a global value: the true radius changes by 50% between arch and
    abdomen. The file is rewritten only if something is removed. Returns how
    many were removed.
    """
    rings = _read_section_rings(sections_vtp)
    if len(rings) < 2 * window + 1:
        return 0
    r = np.array([np.linalg.norm(q - q.mean(0), axis=1).mean() for q in rings])
    keep = np.ones(len(rings), dtype=bool)
    for i in range(len(rings)):
        lo, hi = max(0, i - window), min(len(rings), i + window + 1)
        med = float(np.median(np.delete(r[lo:hi], i - lo)))
        if med > 0 and not (1.0 / ratio <= r[i] / med <= ratio):
            keep[i] = False

    # Second cause of negative hexahedra: a section tilted with respect to its
    # neighbours crosses them, and the loft between the two rings flips. On
    # patient case A section 195 of 198 was rotated by 16 degrees (2.5 mm spacing on a
    # radius of 14: tilting it by 10 degrees is enough) and alone gave 446
    # hexes with J<0 at the distal outlet. Of the two crossing sections the one
    # more skewed relative to its own neighbours is removed, and repeat.
    idx = list(np.where(keep)[0])
    while len(idx) > 3:
        c = [rings[i].mean(0) for i in idx]
        nrm = []
        for i, ci in zip(idx, c):
            _, vec = np.linalg.eigh((rings[i] - ci).T @ (rings[i] - ci))
            nrm.append(vec[:, 0])
        # The sign of the eigenvector is arbitrary: it must be oriented along
        # the direction of travel (next centroid), not just made consistent
        # with the previous one. With consistency alone, if the first normal
        # pointed backwards every pair looked "crossed" and the loop removed
        # sections in cascade: in the GUI run of 2026-09-18 on patient case A, 126 of
        # 200 remained and the arch disappeared from the aorta mesh.
        for k in range(len(nrm)):
            fwd = (c[k + 1] - c[k]) if k + 1 < len(c) else (c[k] - c[k - 1])
            if nrm[k] @ fwd < 0:
                nrm[k] = -nrm[k]
        bad = None
        for k in range(len(idx) - 1):
            # in both directions: with the last section rotated by 29 degrees
            # (patient case A, hand-picked seeds) the next ring was entirely in front
            # of the current plane, but the current ring crossed the plane of
            # the next one, and the loft gave 96 hexes with J<0
            d = (rings[idx[k + 1]] - c[k]) @ nrm[k]
            d_back = (rings[idx[k]] - c[k + 1]) @ nrm[k + 1]
            # and the direct geometric criterion: two planes at distance s,
            # rotated by an angle a, touch at the wall (radius r) when
            # r*tan(a) > s. The point test misses it if the cut ring is
            # irregular, and the mesher, which interpolates between sections,
            # flips anyway. Margin 0.8: neighbours on the good curve in the
            # patient case A arch reach 0.56; removing a section doubles s, so removals
            # do not cascade.
            s_k = float(np.linalg.norm(c[k + 1] - c[k]))
            r_k = 0.5 * (r[idx[k]] + r[idx[k + 1]])
            a_k = float(np.arccos(np.clip(nrm[k] @ nrm[k + 1], -1.0, 1.0)))
            if d.min() < 0.0 or d_back.max() > 0.0 or \
                    r_k * np.tan(a_k) > 0.8 * s_k:
                bad = k
                break
        if bad is None:
            break

        def tilt(k):
            nb = [j for j in (k - 1, k + 1) if 0 <= j < len(nrm)]
            return sum(np.arccos(np.clip(nrm[k] @ nrm[j], -1, 1)) for j in nb)

        victim = bad if tilt(bad) >= tilt(bad + 1) else bad + 1
        keep[idx[victim]] = False
        del idx[victim]

    n_drop = int((~keep).sum())
    if n_drop:
        _sections.write_sections(sections_vtp, [q for q, k in zip(rings, keep) if k])
        if log:
            log("  removed %d spurious sections (radius out of scale or "
                "crossing their neighbours), indices %s"
                % (n_drop, np.where(~keep)[0].tolist()))
    return n_drop


# --------------------------------------------------------------------------- #
# automatic seeds
# --------------------------------------------------------------------------- #

def boundary_loops(surface):
    """Open boundaries of a surface, from the longest to the shortest.

    Returns a list of dicts ``{centroid, perimeter, n_points}``. On aortic
    segmentations the two longest loops are the inlet and outlet cuts of the
    vessel; the others are holes in the triangulation.
    """
    import pyvista as pv
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    mesh = surface if hasattr(surface, "extract_feature_edges") \
        else pv.read(str(surface))
    edges = mesh.extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False,
        non_manifold_edges=False).clean()
    if edges.n_points == 0 or edges.n_lines == 0:
        return []
    seg = np.asarray(edges.lines).reshape(-1, 3)[:, 1:]
    n = edges.n_points
    graph = coo_matrix((np.ones(len(seg)), (seg[:, 0], seg[:, 1])), shape=(n, n))
    n_comp, label = connected_components(graph, directed=False)
    loops = []
    for k in range(n_comp):
        idx = np.where(label == k)[0]
        s = seg[label[seg[:, 0]] == k]
        per = float(np.linalg.norm(edges.points[s[:, 0]] - edges.points[s[:, 1]],
                                   axis=1).sum())
        loops.append(dict(centroid=np.asarray(edges.points[idx].mean(0), float),
                          perimeter=per, n_points=int(len(idx))))
    return sorted(loops, key=lambda d: -d["perimeter"])


def propose_seeds(surface, log=None):
    """(proximal, distal) for a vessel open at both ends.

    The seeds are the centroids of the two longest open boundaries: the
    points one clicks by hand in VMTK, and ``vmtk_runner`` moves them to the
    closest surface point. The **distal** one is the lower one in z: in DICOM
    patient coordinates (LPS and RAS) z grows towards the head, so the
    abdominal outlet has the minimum z and the ascending inlet does not.

    Raises ``GeomError`` if the surface does not have two open boundaries: a
    closed surface does not tell where its ends are, and guessing would give a
    wrong but plausible centerline. There the seeds are picked by hand.
    """
    loops = [l for l in boundary_loops(surface) if l["n_points"] >= 6]
    if len(loops) < 2:
        raise GeomError(
            "%s: %d open boundaries, 2 are needed (vessel inlet and outlet) "
            "to propose the seeds. Pick them by hand in the viewport."
            % (Path(str(surface)).name if not hasattr(surface, "n_points")
               else "surface", len(loops)))
    a, b = loops[0]["centroid"], loops[1]["centroid"]
    prox, dist = (a, b) if a[2] >= b[2] else (b, a)
    if log:
        log("  proposed seeds: proximal (%.1f, %.1f, %.1f), distal "
            "(%.1f, %.1f, %.1f)" % (tuple(prox) + tuple(dist)))
    return prox, dist


# --------------------------------------------------------------------------- #
# flap centerline from sections
# --------------------------------------------------------------------------- #

def flap_centerline_from_sections(flap_surface, ref_centerline_vtp, out_vtp,
                                  step_mm=1.0, max_offset_mm=40.0, log=None):
    """Median curve of the flap obtained by cutting it along the aorta centerline.

    **Why not VMTK.** The flap is a 2 mm thick lens: the Delaunay tessellation
    on which VMTK computes the inscribed sphere degenerates. On patient case A
    (``dissection_flap.stl``, 2026-09-18) VMTK returned 11 points and 10 mm of
    curve **outside** the surface; the file of 11-09 was a straight line from
    the origin with a constant 8.46 mm radius, and the flap mesh built on it
    had 418 hexahedra with negative volume.

    Here every plane normal to the reference centerline cuts the flap into a
    thin ring. For every cut: centroid (point of the curve) and principal axis
    in the plane (**chord** direction, tip to tip). The chord goes into
    ``ParallelTransportNormals``, the array from which
    ``user_flap_sections_ideal`` takes the membrane direction to look for the
    two tips on the wall: the measured chord is exactly that direction, which
    VMTK's parallel transport only approximated.
    ``MaximumInscribedSphereRadius`` is half the transverse extent of the cut.

    Returns ``out_vtp``.
    """
    import pyvista as pv

    flap = pv.read(str(as_surface(flap_surface, Path(out_vtp).parent)[0]))
    ref, _, _ = read_centerline(ref_centerline_vtp, require_radii=False)
    n = len(ref)
    cen, chord, half = [], [], []
    for i in range(n):
        a, b = max(i - 3, 0), min(i + 3, n - 1)
        t = ref[b] - ref[a]
        t /= np.linalg.norm(t)
        cut = flap.slice(normal=t, origin=ref[i])
        if cut.n_points < 6:
            continue
        # the plane can hit the flap elsewhere too (in the arch it cuts it
        # twice): keep the piece closest to the centerline point
        con = cut.connectivity()
        reg = np.asarray(con.point_data["RegionId"])
        best = None
        for r in np.unique(reg):
            q = np.asarray(con.points[reg == r], float)
            d = float(np.linalg.norm(q.mean(0) - ref[i]))
            if best is None or d < best[0]:
                best = (d, q)
        if best[0] > max_offset_mm:
            continue
        q = best[1]
        c = q.mean(0)
        x = q - c
        x -= np.outer(x @ t, t)
        _, vec = np.linalg.eigh(x.T @ x)
        u, w = vec[:, -1], vec[:, -2]
        cen.append(c)
        chord.append(u)
        half.append(0.5 * float(np.ptp(x @ w)))
    if len(cen) < 10:
        raise GeomError(
            "The flap intersects the reference centerline in only %d planes: "
            "check that %s lies inside the vessel of %s."
            % (len(cen), Path(str(flap_surface)).name,
               Path(str(ref_centerline_vtp)).name))

    cen, chord, half = np.array(cen), np.array(chord), np.array(half)
    # the eigenvector has an arbitrary sign: without this the chord flips from
    # one cut to the next and the ideal sections twist by 180 degrees
    for k in range(1, len(chord)):
        if chord[k] @ chord[k - 1] < 0:
            chord[k] = -chord[k]

    def _smooth(p, win=5, iters=3):
        p = np.array(p, float)
        for _ in range(iters):
            q = p.copy()
            for k in range(len(p)):
                q[k] = p[max(0, k - win):k + win + 1].mean(0)
            p = q
        return p

    cen, chord = _smooth(cen), _smooth(chord)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cen, axis=0), axis=1))]
    s_new = np.arange(0.0, s[-1], float(step_mm))
    pts = np.column_stack([np.interp(s_new, s, cen[:, j]) for j in range(3)])
    nrm = np.column_stack([np.interp(s_new, s, chord[:, j]) for j in range(3)])
    tan = np.gradient(pts, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    nrm -= np.einsum("ij,ij->i", nrm, tan)[:, None] * tan
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rad = np.clip(np.interp(s_new, s, half), 0.5, 5.0)

    poly = pv.lines_from_points(pts)
    poly["MaximumInscribedSphereRadius"] = rad
    poly["ParallelTransportNormals"] = nrm
    poly["Abscissas"] = s_new
    poly.save(str(out_vtp))
    if log:
        log("  flap centerline from sections: %d points, %.1f mm (from %d cuts)"
            % (len(pts), s_new[-1], len(cen)))
    return Path(out_vtp)


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #

def build_case_geometry(roles, seeds, out_dir, cfg=None, log=None,
                        progress=None):
    """From the case STLs to the input .vtp files of the Preprocess.

    ``roles``  : dict like the one of ``case_inputs.scan_case_dir``, with the
                 keys of the pathology (``aorta``; for a dissection also
                 ``flap`` and ``true_lumen``).
    ``seeds``  : dict role -> (source_point, target_point), coordinates of the
                 two seeds picked in the GUI. For aorta and true lumen, if
                 missing, ``propose_seeds`` proposes them from the open
                 boundaries; the flap does not need them (see
                 ``flap_centerline_method``).
    ``out_dir``: output folder.

    ``cfg['flap_centerline_method']``:
      ``"auto"``     VMTK if the flap seeds exist and the curve is valid,
                     otherwise from sections (default);
      ``"sections"`` always ``flap_centerline_from_sections``;
      ``"vmtk"``     always VMTK, error if it degenerates.

    Returns a dict with the produced paths. It does not generate the flap
    sections: see the note at the top of the module.
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = log or (lambda s: None)
    seeds = dict(seeds or {})
    produced = {}

    steps = []
    if roles.get("aorta"):
        steps.append("aorta")
    if roles.get("true_lumen"):
        steps.append("true_lumen")
    if roles.get("flap"):
        steps.append("flap")

    for i, role in enumerate(steps):
        if progress:
            progress(i, len(steps), role)
        surf = roles[role]

        if role == "flap":
            produced["flap_centerline"] = str(
                _flap_centerline(surf, seeds.get("flap"), produced, out_dir,
                                 cfg, log))
            continue

        if role not in seeds:
            log("[%s] no seeds picked: proposing them from the open boundaries" % role)
            seeds[role] = propose_seeds(surf, log=log)
        src, tgt = seeds[role]

        log("[%s] VMTK centerline on %s" % (role, Path(surf).name))
        cl = centerline_of(surf, out_dir / ("%s_CL.vtp" % role), src, tgt,
                           cfg=cfg, log=log)
        produced["%s_centerline" % role] = str(cl)

        # sections are only needed where a tubular hexahedral mesh is then
        # built: the aorta. The true lumen is needed as a curve (landing zone,
        # crimping), the flap as curve + normals for the ideal sections.
        if role == "aorta":
            log("[%s] sections along the centerline (pyvista)" % role)
            info = sections_along_centerline(
                surf, cl, out_dir / "ALL_section_raw.vtp",
                out_dir / "aorta_CL_resampled.vtp", cfg=cfg, log=log)
            produced["aorta_sections"] = info["sections_vtp"]

    if progress:
        progress(len(steps), len(steps), "done")
    produced["seeds"] = {k: (np.asarray(a).tolist(), np.asarray(b).tolist())
                         for k, (a, b) in seeds.items()}
    return produced


def _flap_centerline(surf, flap_seeds, produced, out_dir, cfg, log):
    """Flap centerline according to ``cfg['flap_centerline_method']``."""
    method = cfg.get("flap_centerline_method", "auto")
    out = out_dir / "flap_CL.vtp"
    ref = produced.get("aorta_centerline") or produced.get("true_lumen_centerline")

    if method in ("auto", "vmtk") and flap_seeds is not None:
        log("[flap] VMTK centerline on %s" % Path(surf).name)
        try:
            cl = centerline_of(surf, out, flap_seeds[0], flap_seeds[1],
                               cfg=cfg, log=log)
            pts, _, _ = read_centerline(cl)
            span = float(np.linalg.norm(np.asarray(flap_seeds[0], float)
                                        - np.asarray(flap_seeds[1], float)))
            length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            # a curve much shorter than the distance between the seeds does not
            # join them: it is the degenerate tessellation, even if it has more
            # than 5 points and a varying radius
            if length < 0.5 * span:
                raise GeomError("%.1f mm curve between seeds %.1f mm apart"
                                % (length, span))
            return cl
        except GeomError as exc:
            if method == "vmtk":
                raise
            log("[flap] VMTK not valid (%s): switching to cutting by sections"
                % str(exc).splitlines()[0])
    if method == "vmtk":
        raise GeomError("flap_centerline_method='vmtk' needs the two flap seeds")
    if not ref:
        raise GeomError(
            "The flap centerline from sections needs the aorta or true-lumen "
            "centerline as reference: compute those first.")
    log("[flap] centerline from sections along %s" % Path(ref).name)
    return flap_centerline_from_sections(surf, ref, out, log=log)
