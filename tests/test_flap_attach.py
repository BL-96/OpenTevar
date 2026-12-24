"""Flap root snap: one wall node per column node, never two on the same one."""
import numpy as np
from scipy.spatial import cKDTree

from pipeline.user_flap_mesh import column_snap_targets


def test_column_nodes_get_distinct_wall_nodes():
    wall = np.array([[0.0, 0, 0], [0.4, 0, 0], [5.0, 0, 0]])
    col = np.array([[0.05, 0, 0], [0.1, 0, 0], [0.3, 0, 0]])   # all nearest to wall[0]
    out = column_snap_targets(col, cKDTree(wall), wall, max_dist=2.0)
    rows = [r for r, _t, _p in out]
    targets = {tuple(t) for _r, t, _p in out}
    assert rows[0] == 0 and out[0][2] and not any(p for _r, _t, p in out[1:])
    assert len(targets) == len(out) == 2          # wall[2] is beyond max_dist
