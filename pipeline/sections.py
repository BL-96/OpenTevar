"""
pipeline/sections.py
====================
Cross-sections of a vessel surface along its centerline: the input of the
wall mesher (``user_smooth_sections`` -> ``user_artery_mesh``).

Why it is here. The sections used to come from ``stl_extract``, a module of a
separate private repository imported by path (``ANEURYSM_PIPE``): a fresh
clone could not run the geometry phase at all. Cutting a surface with planes
normal to a curve is a short geometric operation on top of VTK (``vtkCutter``
through ``pyvista.slice`` and ``vtkStripper`` through ``strip``), so it is
implemented here, with no dependency beyond pyvista.

Output format (what ``user_smooth_sections.section_polydata_to_arrays`` and
``geom_frontend.drop_outlier_sections`` read): one closed polyline per
section, ``n_circ`` points, the first point repeated at the end, sections
ordered along the centerline. The mesher re-sorts the sections, transports
the seam and enforces the winding by itself (``user_artery_mesh``), so the
start point and orientation chosen here are a courtesy, not a contract: the
start is a parallel-transported reference direction and the winding is
counter-clockwise around the centerline tangent.

Which loop is the section. A plane normal to the centerline can cut the
surface more than once (in the arch it also cuts the descending aorta
behind): the section is the **closed** loop that encloses the centerline
point. Near an end cut obliquely the loop around the point does not close:
the open pieces near the point are joined in angular order if they leave a
gap of at most ``MAX_GAP_DEG`` (``_close_open_ring``), otherwise the plane
gives no section. Loops far from the point (another stretch of the vessel
cut by the same plane) are never taken. The
remaining outliers (planes that leave the vessel near the seeds, tilted
neighbours) are removed afterwards by ``geom_frontend.drop_outlier_sections``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["extract_along_centerline", "write_sections", "read_sections"]

#: Half-width of the window, in mm of arc length, of the tangent estimate:
#: wide enough to filter the 1 mm VMTK resampling, narrow enough to follow
#: the arch (radius of curvature ~30 mm).
TANGENT_HALF_WINDOW_MM = 2.0
#: Two loop ends closer than this are the same point (the loop is closed).
CLOSE_TOL_MM = 1e-3
#: Open pieces farther than this many local radii from the centerline point
#: belong to another stretch of the vessel.
NEAR_FACTOR = 2.0
#: Largest angular gap (degrees) an open ring may have to be closed by a chord.
MAX_GAP_DEG = 60.0


def _arc_length(p: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _tangents(pts: np.ndarray, s: np.ndarray, s_q: np.ndarray) -> np.ndarray:
    """Unit tangents at abscissae ``s_q`` by a central difference over the window."""
    lo = np.clip(s_q - TANGENT_HALF_WINDOW_MM, s[0], s[-1])
    hi = np.clip(s_q + TANGENT_HALF_WINDOW_MM, s[0], s[-1])
    a = np.column_stack([np.interp(lo, s, pts[:, k]) for k in range(3)])
    b = np.column_stack([np.interp(hi, s, pts[:, k]) for k in range(3)])
    t = b - a
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def _transported_refs(tan: np.ndarray) -> np.ndarray:
    """Reference direction normal to every tangent, parallel-transported.

    Started from the global axis least aligned with the first tangent, then
    carried from station to station by removing its tangential part: no
    twist between neighbours, whatever the shape of the arch.
    """
    e = np.eye(3)[int(np.argmin(np.abs(tan[0])))]
    refs = np.empty_like(tan)
    r = e - (e @ tan[0]) * tan[0]
    for i, t in enumerate(tan):
        r = r - (r @ t) * t
        r /= np.linalg.norm(r)
        refs[i] = r
    return refs


def _pieces(cut) -> list[tuple[np.ndarray, bool]]:
    """Polylines of a planar cut: ``(points, closed)``, closed ones without the repeat."""
    strips = cut.strip()
    lines = np.asarray(strips.lines)
    out, i = [], 0
    pts = np.asarray(strips.points, float)
    while i < len(lines):
        n = int(lines[i])
        ids = lines[i + 1:i + 1 + n]
        i += n + 1
        if n < 2:
            continue
        q = pts[ids]
        closed = n >= 4 and np.linalg.norm(q[0] - q[-1]) <= CLOSE_TOL_MM
        out.append((q[:-1] if closed else q, bool(closed)))
    return out


def _winding(loop2d: np.ndarray, p2d: np.ndarray) -> float:
    """Winding number of the polygon ``loop2d`` around ``p2d`` (0 = outside)."""
    d = loop2d - p2d
    ang = np.arctan2(d[:, 1], d[:, 0])
    dang = np.diff(np.r_[ang, ang[0]])
    dang = (dang + np.pi) % (2 * np.pi) - np.pi
    return float(dang.sum() / (2 * np.pi))


def _resample_closed(q: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([q, q[:1]])
    s = _arc_length(closed)
    s_new = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(s_new, s, closed[:, k]) for k in range(3)])


def _section(surf, p: np.ndarray, t: np.ndarray, ref: np.ndarray, n_circ: int,
             r_loc: float):
    """The section ring at centerline point ``p`` (local radius ``r_loc``), or None."""
    cut = surf.slice(normal=t, origin=p)
    if cut.n_points < 4:
        return None
    pieces = _pieces(cut)
    b = np.cross(t, ref)
    to2d = lambda q: np.column_stack([(q - p) @ ref, (q - p) @ b])  # noqa: E731
    inside = [q for q, closed in pieces
              if closed and abs(_winding(to2d(q), np.zeros(2))) > 0.5]
    if inside:
        q = min(inside, key=lambda q: float(np.linalg.norm(q.mean(0) - p)))
    else:
        q = _close_open_ring(pieces, p, to2d, r_loc)
        if q is None:
            return None
    ring = _resample_closed(q, 4 * n_circ)
    # counter-clockwise around t, then start where the reference direction
    # points: resample again from there so that the seam is a real point
    xy = to2d(ring)
    # signed (shoelace) area: positive = counter-clockwise around t
    area = 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1)
                              - np.roll(xy[:, 0], -1) * xy[:, 1]))
    if area < 0:
        ring, xy = ring[::-1], xy[::-1]
    c = xy - xy.mean(0)
    k0 = int(np.argmax(c[:, 0] / np.maximum(np.linalg.norm(c, axis=1), 1e-12)))
    ring = np.roll(ring, -k0, axis=0)
    return _resample_closed(ring, n_circ)


def _close_open_ring(pieces, p, to2d, r_loc):
    """Ring from the open pieces around ``p`` near an open end, or None.

    Near an end cut obliquely to the centerline, the plane leaves the surface
    on one side and the loop around the centerline does not close (CASE0:
    the first 16 mm of the ascending aorta, 12 planes). The pieces within
    ``NEAR_FACTOR`` local radii of ``p`` are joined in angular order around
    it; the result is accepted only if the largest angular gap is at most
    ``MAX_GAP_DEG`` (the straight chord across a small gap) - otherwise the
    plane is at the open end itself and there is no section. Angular order
    is valid because an aortic section is star-shaped around its
    centerline point; far pieces (the other stretch of the vessel cut by the
    same plane) are excluded by the distance limit.
    """
    near = [q for q, _ in pieces
            if np.median(np.linalg.norm(q - p, axis=1)) < NEAR_FACTOR * max(r_loc, 1e-6)]
    if not near:
        return None
    q = np.vstack(near)
    xy = to2d(q)
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    order = np.argsort(ang)
    gaps = np.diff(np.r_[ang[order], ang[order][0] + 2 * np.pi])
    if np.degrees(gaps.max()) > MAX_GAP_DEG:
        return None
    return q[order]


def write_sections(path, rings) -> Path:
    """Write ``rings`` (list of (n,3) arrays) as closed polylines in a ``.vtp``."""
    import pyvista as pv
    pts, lines, off = [], [], 0
    for r in rings:
        r = np.asarray(r, float)
        pts.append(r)
        lines.append(np.r_[len(r) + 1, np.arange(off, off + len(r)), off])
        off += len(r)
    poly = pv.PolyData(np.vstack(pts) if pts else np.zeros((0, 3)),
                       lines=np.concatenate(lines) if lines else None)
    poly.save(str(path))
    return Path(path)


def read_sections(path) -> list[np.ndarray]:
    """Rings of a sections ``.vtp`` (one closed polyline per cell)."""
    import pyvista as pv
    poly = pv.read(str(path))
    rings = []
    for i in range(poly.n_cells):
        ids = np.asarray(poly.get_cell(i).point_ids)
        if len(ids) > 1 and ids[0] == ids[-1]:
            ids = ids[:-1]
        rings.append(np.asarray(poly.points[ids], dtype=float))
    return rings


def extract_along_centerline(surface, cl_pts, cl_radii, out_sections_vtp,
                             out_centerline_vtp, n_sections=200, n_circ=64,
                             log=None) -> dict:
    """Cut ``surface`` with ``n_sections`` planes normal to the centerline.

    ``cl_pts``/``cl_radii``: centerline points (ordered) and their
    ``MaximumInscribedSphereRadius``. The stations are equally spaced in arc
    length over the whole curve. Writes the sections (``write_sections``) and
    the centerline resampled at the stations that gave a section, with the
    radius interpolated and the abscissa, and returns
    ``dict(sections_vtp, centerline_vtp, n_sections, n_skipped)``.
    """
    import pyvista as pv
    surf = pv.read(str(surface)).extract_surface(algorithm="dataset_surface").triangulate()
    pts = np.asarray(cl_pts, float)
    rad = np.asarray(cl_radii, float).ravel()
    s = _arc_length(pts)
    s_q = np.linspace(s[0], s[-1], int(n_sections))
    st = np.column_stack([np.interp(s_q, s, pts[:, k]) for k in range(3)])
    tan = _tangents(pts, s, s_q)
    refs = _transported_refs(tan)
    r_st = np.interp(s_q, s, rad)

    rings, keep = [], []
    for i in range(len(s_q)):
        ring = _section(surf, st[i], tan[i], refs[i], int(n_circ), r_st[i])
        if ring is not None:
            rings.append(ring)
            keep.append(i)
    if len(rings) < 2:
        raise RuntimeError(
            f"{Path(str(surface)).name}: only {len(rings)} closed sections along "
            "the centerline; is the centerline inside this surface?")
    write_sections(out_sections_vtp, rings)

    keep = np.asarray(keep)
    cl = pv.lines_from_points(st[keep])
    cl["MaximumInscribedSphereRadius"] = np.interp(s_q[keep], s, rad)
    cl["Abscissas"] = s_q[keep]
    cl.save(str(out_centerline_vtp))
    n_skip = len(s_q) - len(keep)
    if log and n_skip:
        log(f"  {n_skip} planes gave no closed section (open ends of the surface)")
    return dict(sections_vtp=str(out_sections_vtp),
                centerline_vtp=str(out_centerline_vtp),
                n_sections=len(rings), n_skipped=int(n_skip))
