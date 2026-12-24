#!/usr/bin/env python3
"""Derive the CASE0 case surfaces from the idealised dissected-aorta solid.

    python examples/CASE0/build_inputs.py [<source.stl>] [<case_dir>]

Defaults: ``examples/CASE0/source/CASE0_source_geometry.stl``
and ``examples/CASE0/case``. Writes there the four surfaces with the canonical
names of ``pipeline/case_inputs.py``: ``Aorta.stl``, ``TL.stl``, ``FL.stl``,
``FLAP.stl``. The repository already ships them: this script only documents
(and reproduces) how they were made. It needs VMTK for one centerline.

**Why it is needed.** The source is ONE closed solid: aortic wall + flap,
open at five ends (ascending inlet, descending outlet, three supra-aortic
branches; each end is a flat annulus). The pipeline wants instead, as from a
CT segmentation, separate surfaces:

=========  ===============================================================
role       derived as
=========  ===============================================================
Aorta      OUTER wall surface (``user_artery_mesh`` builds the wall inwards
           from it), branches removed by a morphological opening, open at
           inlet and outlet
FLAP       the solid deeper than the wall (distance from the exterior >
           ``WALL_CUT_MM``): a closed lens
TL, FL     the lumen split by the flap; the smaller channel is the true
           lumen (same rule as the geometric fallback of ``case_inputs``).
           TL is open at inlet and outlet, FL is closed.
=========  ===============================================================

Everything goes through a voxel grid (``VOXEL_MM``): the end annuli are
plugged with disks, so the lumen becomes a cavity separate from the exterior,
then the masks are contoured, smoothed and decimated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import geom_frontend as gf  # noqa: E402

SOURCE = HERE / "source" / "CASE0_source_geometry.stl"

#: Voxel size. The flap is ~1.0 mm thick and the wall 1.1-2.0 mm: 0.35 mm
#: keeps three voxels across the flap with a grid of ~45 M voxels.
VOXEL_MM = 0.35
#: Solid deeper than this from the exterior is flap, not wall (thickest wall
#: measured on the source: 2.0 mm).
WALL_CUT_MM = 2.4
#: Radius of the opening that removes the branches: larger than the branch
#: outer radius (~7 mm), smaller than the aortic one (~14 mm).
OPENING_MM = 8.0
#: Inlet and outlet are cut this far inside the source ends: the opening
#: rounds the last OPENING_MM of each end.
END_CLIP_MM = OPENING_MM + 1.0
#: Flap ends: the lumen is split this far inside the flap extent.
FLAP_END_MM = 3.0
#: Radius of the closing that seals the flap tears for the TL/FL labelling.
TEAR_MM = 4.0


def end_caps(solid: pv.PolyData) -> list[dict]:
    """The flat annuli that close the ends of the solid, largest first.

    A cap is a region bounded by sharp edges, nearly planar, with two
    boundary loops (annulus). "Nearly": on the source the triangle normals of
    the inlet annulus spread over 25 degrees, those of the branch tubes (also
    two loops) over more than 100. Each: centroid, outward normal, outer
    radius.
    """
    split = solid.compute_normals(split_vertices=True, feature_angle=30.0,
                                  cell_normals=True, point_normals=True,
                                  auto_orient_normals=True)
    con = split.connectivity("all")
    caps = []
    for rid in np.unique(con.cell_data["RegionId"]):
        reg = con.extract_cells(con.cell_data["RegionId"] == rid).extract_surface(
            algorithm="dataset_surface")
        nrm = np.asarray(reg.cell_data["Normals"])
        mean = nrm.mean(0)
        mean /= np.linalg.norm(mean)
        if np.degrees(np.arccos(np.clip(nrm @ mean, -1, 1))).max() > 35.0:
            continue
        if len([lp for lp in gf.boundary_loops(reg) if lp["n_points"] >= 6]) != 2:
            continue
        c = np.asarray(reg.points).mean(0)
        caps.append(dict(centroid=c, normal=mean,
                         radius=float(np.linalg.norm(reg.points - c, axis=1).max())))
    return sorted(caps, key=lambda d: -d["radius"])


class Grid:
    """Voxel grid around the source, with mask <-> surface conversions."""

    def __init__(self, bounds, h):
        b = np.asarray(bounds, float).reshape(3, 2)
        self.origin = b[:, 0] - 3.0
        self.dims = np.ceil((b[:, 1] - b[:, 0] + 6.0) / h).astype(int) + 1
        self.h = h
        self.img = pv.ImageData(dimensions=self.dims, spacing=(h, h, h),
                                origin=self.origin)

    def mask(self, surf) -> np.ndarray:
        m = surf.voxelize_binary_mask(reference_volume=self.img)
        return np.asarray(m.point_data["mask"]).reshape(self.dims, order="F") > 0

    def coords(self, idx) -> np.ndarray:
        return self.origin + np.asarray(idx).T * self.h

    def disk(self, c, n, r, t) -> np.ndarray:
        """Voxels within t of the plane (c, n) and within r of c."""
        out = np.zeros(self.dims, bool)
        lo = np.maximum(((c - r - t - self.origin) / self.h).astype(int), 0)
        hi = np.minimum(((c + r + t - self.origin) / self.h).astype(int) + 1,
                        self.dims)
        ax = [np.arange(lo[k], hi[k]) for k in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1) * self.h + self.origin - c
        d = g @ n
        rad = np.linalg.norm(g - d[..., None] * n, axis=-1)
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = (np.abs(d) <= t) & (rad <= r)
        return out

    def surface(self, mask, n_cells=40000) -> pv.PolyData:
        img = self.img.copy()
        img.point_data["m"] = mask.ravel(order="F").astype(np.float32)
        s = img.contour([0.5], scalars="m").extract_surface(
            algorithm="dataset_surface").triangulate().clean()
        s = s.smooth_taubin(n_iter=40, pass_band=0.05)
        if s.n_cells > n_cells:
            s = s.decimate_pro(1.0 - n_cells / s.n_cells, preserve_topology=True)
        return s.clean()


def open_ends(surf: pv.PolyData, caps) -> pv.PolyData:
    """Cut the surface with the plane of each cap, END_CLIP_MM inside.

    The plane is infinite, so only the cells near the cap are clipped: the
    inlet plane of the ascending aorta also crosses the descending one.
    """
    for cap in caps:
        o = cap["centroid"] - END_CLIP_MM * cap["normal"]
        near = np.linalg.norm(surf.cell_centers().points - o, axis=1) \
            < 1.5 * cap["radius"] + END_CLIP_MM
        local = surf.extract_cells(near).extract_surface(algorithm="dataset_surface")
        rest = surf.extract_cells(~near).extract_surface(algorithm="dataset_surface")
        local = local.clip(normal=cap["normal"], origin=o, invert=True)
        surf = rest.merge(local).clean()
        surf = surf.connectivity("largest")
    return surf.extract_surface(algorithm="dataset_surface")


def build(source: Path, case: Path, log=print) -> dict[str, Path]:
    solid = pv.read(str(source)).triangulate().clean()
    caps = end_caps(solid)
    log(f"end caps: {len(caps)} (radii "
        + ", ".join(f"{c['radius']:.1f}" for c in caps) + " mm)")
    if len(caps) < 2:
        raise SystemExit("inlet and outlet annuli not found")
    ends = caps[:2]                                 # inlet and outlet: the largest

    g = Grid(solid.bounds, VOXEL_MM)
    log(f"grid {tuple(g.dims)}")
    wall_flap = g.mask(solid)
    plugged = wall_flap.copy()
    for c in caps:
        # 3 mm each side: the annuli are not flat (normals spread up to 25
        # deg), and a one-voxel disk left gaps through which the lumen
        # joined the exterior
        plugged |= g.disk(c["centroid"], c["normal"], c["radius"] + 2.0, 3.0)
    lab, _ = ndimage.label(~plugged)
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
                                       lab[:, -1].ravel(), lab[:, :, 0].ravel(),
                                       lab[:, :, -1].ravel()]))
    outside = np.isin(lab, border[border > 0])
    filled = ~outside
    lumen = filled & ~plugged

    # branches off: opening of the filled vessel
    depth = ndimage.distance_transform_edt(filled, sampling=VOXEL_MM)
    aorta = ndimage.distance_transform_edt(~(depth > OPENING_MM),
                                           sampling=VOXEL_MM) <= OPENING_MM
    aorta &= filled
    lumen &= aorta

    flap = wall_flap & (depth > WALL_CUT_MM)
    lab, n = ndimage.label(flap)
    flap = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    del depth

    out = {}
    case.mkdir(parents=True, exist_ok=True)
    s = open_ends(g.surface(aorta), ends)
    s.save(str(case / "Aorta.stl"))
    out["aorta"] = case / "Aorta.stl"
    g.surface(flap, 20000).save(str(case / "FLAP.stl"))
    out["flap"] = case / "FLAP.stl"

    # true/false lumen: cut the lumen across the flap near its two ends,
    # the two channels in between are TL (smaller) and FL
    work = case / "_build"
    work.mkdir(exist_ok=True)
    cl = gf.centerline_of(out["aorta"], work / "aorta_CL.vtp",
                          *gf.propose_seeds(out["aorta"]), log=log)
    pts, _, _ = gf.read_centerline(cl)
    s_cl = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    tree = cKDTree(pts)

    def station(mask):
        idx = np.nonzero(mask)
        d, i = tree.query(g.coords(idx))
        return idx, d, i

    _, _, k_flap = station(flap)
    s_flap = s_cl[k_flap]
    k0 = int(np.argmin(np.abs(s_cl - s_flap.min() - FLAP_END_MM)))
    k1 = int(np.argmin(np.abs(s_cl - s_flap.max() + FLAP_END_MM)))
    s0, s1 = s_cl[k0], s_cl[k1]
    log(f"flap along the aorta centerline: s = {s_flap.min():.1f}-"
        f"{s_flap.max():.1f} mm")
    idx, d, k_l = station(lumen)
    s_l = s_cl[k_l]
    # The flap has two fenestrations (entry and re-entry tears) through which
    # TL and FL are one cavity: for the labelling only, the solid is closed
    # over them; the tear voxels are then given to the nearest channel.
    closed = ndimage.distance_transform_edt(
        ndimage.distance_transform_edt(~wall_flap, sampling=VOXEL_MM) <= TEAR_MM,
        sampling=VOXEL_MM) > TEAR_MM
    cut = lumen & ~closed
    del closed
    # the cut is the lumen closest to ONE centerline station (a ~1 mm slab):
    # a band |s - s0| < h is empty when the stations are 1 mm apart
    slab = (d < 40.0) & ((k_l == k0) | (k_l == k1))
    cut[tuple(i[slab] for i in idx)] = False
    lab, _ = ndimage.label(cut)
    mid = (s_l > s0) & (s_l < s1) & (d < 40.0)
    sizes = np.bincount(lab[tuple(i[mid] for i in idx)])
    sizes[0] = 0
    chans = np.argsort(sizes)[::-1][:2]
    if sizes[chans[1]] == 0:
        raise SystemExit("the flap does not split the lumen in two channels")
    tl_c, fl_c = sorted(chans, key=lambda k: sizes[k])
    log(f"channels between the flap ends: {sizes[tl_c]} / {sizes[fl_c]} voxels "
        f"(TL / FL)")
    # within the flap extent each lumen voxel goes to the nearest channel
    d_tl = ndimage.distance_transform_edt(lab != tl_c)
    d_fl = ndimage.distance_transform_edt(lab != fl_c)
    in_range = np.zeros_like(lumen)
    in_range[tuple(i[(s_l >= s_flap.min()) & (s_l <= s_flap.max()) & (d < 40.0)]
                   for i in idx)] = True
    fl = lumen & in_range & (d_fl < d_tl)
    tl = lumen & ~fl
    open_ends(g.surface(tl), ends).save(str(case / "TL.stl"))
    out["true_lumen"] = case / "TL.stl"
    g.surface(fl).save(str(case / "FL.stl"))
    out["false_lumen"] = case / "FL.stl"
    for f in work.iterdir():
        f.unlink()
    work.rmdir()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", nargs="?", default=str(SOURCE))
    ap.add_argument("case_dir", nargs="?", default=str(HERE / "case"))
    a = ap.parse_args(argv)
    for role, p in build(Path(a.source), Path(a.case_dir)).items():
        m = pv.read(str(p))
        print(f"{role:12s} {p.name:10s} {m.n_cells:7d} faces, "
              f"{m.n_open_edges:4d} open edges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
