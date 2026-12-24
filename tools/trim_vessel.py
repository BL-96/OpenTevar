#!/usr/bin/env python3
"""
trim_vessel.py
==============
Cut a vessel mesh (``.inp`` Part) down to the segment around the device.

**Why it exists.** The full vessel of a dissection (patient case A: arch to iliacs) is
mostly far from the endograft, and every element of it costs stable
increments and licence time. On patient case A v_easy3 (2026-10-08, the first
completed run) the vessel was cut to s in [-40, 210] mm along the true-lumen
centerline and within 60 mm of it: an approximation, declared as such, that
keeps the deck runnable on a local licence.

What it does:

- every element is placed along the centerline by its centroid: abscissa
  ``s`` of the nearest centerline point (negative before the first point,
  along the initial tangent) and distance ``d`` from it;
- it keeps the elements with ``s_min <= s <= s_max`` and ``d <= d_max``,
  then only the largest connected piece (a far loop of the arch can fall in
  the window without touching the rest);
- nodes, elements, nsets and elsets are filtered; sets left empty are
  dropped; the nodes on the cut are added to the ``ARTERYend`` nset, so the
  anchoring BC holds the new ends too.

Usage::

    python tools/trim_vessel.py vessel.inp trimmed.inp true_lumen_CL.vtp \\
        --s-min -40 --s-max 210 --d-max 60
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

#: The nset that ``deployment_core`` anchors (DOF 1,2,3): cut nodes join it.
END_NSET = "ARTERYEND"


def _blocks(lines):
    """[keyword line, data lines | None for comments], in file order.

    Data lines go to the last keyword even after a comment line.
    """
    blocks, cur = [], None
    for ln in lines:
        if ln.startswith("*") and not ln.startswith("**"):
            cur = [ln, []]
            blocks.append(cur)
        elif cur is not None and not ln.startswith("**"):
            cur[1].append(ln)
        else:
            blocks.append([ln, None])
    return blocks


def _kw(block) -> str:
    return block[0].split(",")[0].strip().lower()


def _ids(data, generate: bool) -> list[int]:
    v = [int(x) for ln in data for x in ln.split(",") if x.strip()]
    if not generate:
        return v
    out = []
    for a, b, st in zip(v[0::3], v[1::3], v[2::3]):
        out += range(a, b + 1, st)
    return out


def trim(src, dst, centerline, s_min=-40.0, s_max=210.0, d_max=60.0,
         log=print) -> dict:
    """Write to ``dst`` the part of ``src`` around ``centerline`` (.vtp).

    Returns the counts: elements and nodes kept, cut nodes, pieces.
    """
    from pipeline.geom_frontend import read_centerline

    X, _, _ = read_centerline(centerline, require_radii=False)
    S = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    blocks = _blocks(Path(src).read_text(encoding="utf-8").splitlines())

    nodes, elems = {}, {}
    for b in blocks:
        if b[1] is None:
            continue
        if _kw(b) == "*node":
            for ln in b[1]:
                p = ln.split(",")
                nodes[int(p[0])] = [float(v) for v in p[1:4]]
        elif _kw(b) == "*element":
            for ln in b[1]:
                p = [int(v) for v in ln.split(",") if v.strip()]
                elems[p[0]] = p[1:]
    eid = np.array(sorted(elems))
    conn = np.array([elems[e] for e in eid])
    nid = np.array(sorted(nodes))
    nidx = np.vectorize({n: i for i, n in enumerate(nid)}.get)
    xyz = np.array([nodes[n] for n in nid])
    cidx = nidx(conn)
    cen = xyz[cidx].mean(1)

    d, j = cKDTree(X).query(cen)
    s = S[j].copy()
    # before the first point: s negative along the initial tangent
    t0 = X[min(5, len(X) - 1)] - X[0]
    t0 /= np.linalg.norm(t0)
    at0 = j == 0
    s[at0] = (cen[at0] - X[0]) @ t0
    d[at0] = np.linalg.norm((cen[at0] - X[0]) - np.outer(s[at0], t0), axis=1)
    keep = (s >= s_min) & (s <= s_max) & (d <= d_max)
    if not keep.any():
        raise ValueError("no element inside the window: check s/d and the centerline")

    # only the largest connected piece (elements sharing a node)
    ki = np.where(keep)[0]
    rows = np.repeat(np.arange(len(ki)), cidx.shape[1])
    a = coo_matrix((np.ones(len(rows)), (rows, cidx[ki].ravel())),
                   shape=(len(ki), len(nid))).tocsr()
    n_pieces, lab = connected_components(a @ a.T, directed=False)
    keep[:] = False
    keep[ki[lab == np.bincount(lab).argmax()]] = True

    kept_e = set(eid[keep].tolist())
    kept_n = set(conn[keep].ravel().tolist())
    cut_n = kept_n & set(conn[~keep].ravel().tolist())

    out = []
    for b in blocks:
        if b[1] is None:
            out.append(b[0])
            continue
        k = _kw(b)
        if k == "*node":
            out += [b[0]] + [ln for ln in b[1] if int(ln.split(",")[0]) in kept_n]
        elif k == "*element":
            out += [b[0]] + [ln for ln in b[1] if int(ln.split(",")[0]) in kept_e]
        elif k in ("*nset", "*elset"):
            name = re.search(r"(?:nset|elset)\s*=\s*([^,\s]+)", b[0], re.I).group(1)
            pool = kept_n if k == "*nset" else kept_e
            v = [x for x in _ids(b[1], "generate" in b[0].lower()) if x in pool]
            if k == "*nset" and name.upper() == END_NSET:
                v = sorted(set(v) | cut_n)
            if not v:
                log(f"  set empty after the cut, dropped: {name}")
                continue
            out.append(re.sub(r",\s*generate", "", b[0], flags=re.I))
            out += [", ".join(str(x) for x in v[i:i + 16]) for i in range(0, len(v), 16)]
        else:
            out += [b[0]] + b[1]
    out.insert(1, f"** TRIMMED around the device: s in [{s_min:g}, {s_max:g}] mm along "
                  f"{Path(centerline).name}, distance <= {d_max:g} mm; cut nodes "
                  f"added to {END_NSET}")
    Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
    info = dict(elements=int(keep.sum()), elements_in=len(eid),
                nodes=len(kept_n), nodes_in=len(nid), cut_nodes=len(cut_n),
                pieces=int(n_pieces))
    log("pieces %(pieces)d; elements kept %(elements)d/%(elements_in)d, nodes "
        "%(nodes)d/%(nodes_in)d, cut nodes %(cut_nodes)d" % info)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cut a vessel mesh around the device")
    ap.add_argument("src", help="vessel .inp (e.g. output/dissected_aorta_classified.inp)")
    ap.add_argument("dst", help="trimmed .inp to write")
    ap.add_argument("centerline", help="centerline .vtp (e.g. output/geom/true_lumen_CL.vtp)")
    ap.add_argument("--s-min", type=float, default=-40.0, help="mm (default -40)")
    ap.add_argument("--s-max", type=float, default=210.0, help="mm (default 210)")
    ap.add_argument("--d-max", type=float, default=60.0, help="mm (default 60)")
    a = ap.parse_args(argv)
    trim(a.src, a.dst, a.centerline, a.s_min, a.s_max, a.d_max)
    print("written", a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
