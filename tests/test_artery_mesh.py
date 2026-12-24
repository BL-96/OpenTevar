"""Wall mesher (``pipeline/user_artery_mesh.py``): section order, holes, offset.

Fast: synthetic rings on the axis of ``tests/synthetic_case.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import user_artery_mesh as uar  # noqa: E402
from tests import synthetic_case as sc  # noqa: E402


def rings(n, a=14.0, b=14.0, n_circ=64):
    """``n`` uniformly spaced elliptic rings (semi-axes a, b) on the axis."""
    pts, tan, bn = sc.vessel_axis(n)
    th = np.linspace(0.0, 2 * np.pi, n_circ, endpoint=False)
    out = []
    for p, t in zip(pts, tan):
        n1 = np.cross(bn, t)
        n1 /= np.linalg.norm(n1)
        out.append(p + np.outer(a * np.cos(th), n1) + np.outer(b * np.sin(th), bn))
    return out


def legacy_order(sections):
    """``sort_sections`` before 2026-11-13: greedy walk from the section
    farthest from its nearest neighbour."""
    c = np.array([s.mean(axis=0) for s in sections])
    D = np.linalg.norm(c[:, None] - c[None, :], axis=2)
    Dnn = D.copy()
    np.fill_diagonal(Dnn, np.inf)
    vis = [int(np.argmax(Dnn.min(axis=1)))]
    rem = set(range(len(c))) - set(vis)
    while rem:
        nxt = min(rem, key=lambda i: D[vis[-1], i])
        vis.append(nxt)
        rem.remove(nxt)
    return vis


def order_of(sorted_secs, sections):
    return [next(i for i, s in enumerate(sections) if s is q) for q in sorted_secs]


def test_sort_starts_at_an_end():
    """Uniform ellipses: the legacy start is interior and the cut lost 8 of
    50; the walk must now start at an end and keep them all, in order."""
    secs = rings(50, a=16.0, b=12.0)
    assert legacy_order(secs)[0] not in (0, 49)
    ss, cc = uar.sort_sections(secs)
    order = order_of(ss, secs)
    assert order in (list(range(50)), list(range(49, -1, -1)))
    kept, _ = uar.keep_longest_path(ss, cc, jump_factor=4.0)
    assert len(kept) == 50


def test_hole_bridged_detached_section_cut():
    """A hole like CASE0's (4 rings removed, 6.6 mm = 0.41 r) is kept; an
    isolated end section ~3.5 r away (patient case A arch, 61 mm) is still dropped."""
    secs = rings(120)                        # step ~1.9 mm, r = 14 mm
    holed = secs[:40] + secs[44:]            # 4 removed: 9.6 mm = 0.69 r, 5 steps
    ss, cc = uar.sort_sections(holed)
    kept, _ = uar.keep_longest_path(ss, cc, jump_factor=4.0)
    assert len(kept) == len(holed)

    far = secs[:1] + secs[27:]               # 26 steps = 49 mm = 3.5 r
    ss, cc = uar.sort_sections(far)
    kept, _ = uar.keep_longest_path(ss, cc, jump_factor=4.0)
    assert len(kept) == len(far) - 1
    assert not any(k is secs[0] for k in kept)


def test_gap_free_sections_unchanged(tmp_path, capsys):
    """The validated patient case A route (dense file -> 50 gap-free sections): same
    order as the legacy sort, no cut and no offset retry, hence the same
    mesh as before 2026-11-13."""
    from pipeline import user_smooth_sections as uss
    # user_smooth_sections subsamples by index: 983 -> 50, as on patient case A
    dense = rings(983)
    secs = [dense[i] for i in np.linspace(0, 982, 50).astype(int)]
    assert legacy_order(secs)[0] in (0, 49)  # the legacy start was an end
    ss, cc = uar.sort_sections(secs)
    assert order_of(ss, secs) == legacy_order(secs)
    assert len(uar.keep_longest_path(ss, cc, jump_factor=4.0)[0]) == 50

    vtp = tmp_path / "sections.vtp"
    uss.write_polydata_vtp(uss.build_sections_polydata(secs), str(vtp))
    old = dict(uar.CFG)
    try:
        uar.CFG.update(input_sections=str(vtp),
                       output_inp=str(tmp_path / "a.inp"),
                       output_vtu=str(tmp_path / "a.vtu"))
        uar.main()
    finally:
        uar.CFG.clear()
        uar.CFG.update(old)
    out = capsys.readouterr().out
    assert "Discontinuity" not in out and "retry" not in out
