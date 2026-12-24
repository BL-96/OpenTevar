"""
Fast tests: the device is placed with the same end proximal whatever the sign
of the SVD axis (``pipeline/device_inp.orient_device_axis``).

The sign of an SVD singular vector depends on the BLAS/LAPACK build: on CASE0
two Linux builds placed the STENT end-to-end reversed (3936 nodes moved by up
to 62 mm). The library convention, confirmed by the maintainer, is that a
device is built along local Z with its proximal end at MAX Z: that end must
land on the proximal point of the landing zone (``p_start``, i.e. on the
``-R_lz[:, 2]`` side of the placement midpoint).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import device_inp  # noqa: E402

RADIUS, LENGTH = 12.0, 60.0
N_CIRC, N_AX = 24, 31


def _device_nodes() -> tuple[np.ndarray, np.ndarray]:
    """
    A NON-symmetric tube along local Z: the tube, plus an extra flared ring
    beyond its max-Z (proximal) end, like a proximal bare stent. Returns
    ``(xyz, is_marker)``.
    """
    th = np.linspace(0.0, 2 * np.pi, N_CIRC, endpoint=False)
    z = np.linspace(-0.5 * LENGTH, 0.5 * LENGTH, N_AX)
    T, Z = np.meshgrid(th, z)
    tube = np.column_stack([RADIUS * np.cos(T.ravel()),
                            RADIUS * np.sin(T.ravel()), Z.ravel()])
    ring = np.column_stack([RADIUS * np.cos(th), RADIUS * np.sin(th),
                            np.full(N_CIRC, 0.5 * LENGTH + 8.0)])
    xyz = np.vstack([tube, ring])
    marker = np.r_[np.zeros(len(tube), bool), np.ones(len(ring), bool)]
    return xyz, marker


def _write_device(path: Path, xyz: np.ndarray, ids: np.ndarray) -> Path:
    lines = ["*Part, name=STENT", "*Node"]
    lines += [f"{i}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in zip(ids, xyz)]
    lines += ["*Element, type=T3D2, elset=WIRE",
              f"1, {ids[0]}, {ids[1]}", "*End Part"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _landing_zone() -> tuple[np.ndarray, np.ndarray]:
    """An oblique landing-zone frame (local +Z -> proximal->distal axis)."""
    from pipeline.lz_geometry import rotation_z_to_axis
    ax = np.array([0.3, -0.5, 0.81])
    return rotation_z_to_axis(ax / np.linalg.norm(ax)), np.array([10.0, -4.0, 7.0])


def _marker_axial(placed_text: str, marker_ids: set[int],
                  R_lz: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Axial position (along proximal->distal) of the marker-ring nodes."""
    coords = device_inp.get_node_coords(placed_text)
    P = np.array([coords[i] for i in sorted(marker_ids)])
    return (P - mid) @ R_lz[:, 2]


def _place(tmp_path: Path, reverse_ids: bool, cl_pts=None):
    xyz, marker = _device_nodes()
    ids = np.arange(1, len(xyz) + 1)
    if reverse_ids:
        # same geometry, nodes written in the opposite order: the SVD sees the
        # rows permuted, and any order-dependent sign would show here
        xyz, marker = xyz[::-1], marker[::-1]
    inp = _write_device(tmp_path / "device.inp", xyz, ids)
    R_lz, mid = _landing_zone()
    res = device_inp.place_device_on_landing_zone(inp, R_lz, mid, cl_pts=cl_pts)
    return _marker_axial(res["part_text"], set(ids[marker]), R_lz, mid), res


def _flipping_svd(monkeypatch):
    """np.linalg.svd with every singular vector negated (a valid SVD too)."""
    real_svd = np.linalg.svd

    def flipped(a, *args, **kwargs):
        u, s, vh = real_svd(a, *args, **kwargs)
        return -u, s, -vh

    monkeypatch.setattr(device_inp.np.linalg, "svd", flipped)


@pytest.mark.parametrize("reverse_ids", [False, True])
@pytest.mark.parametrize("flip_svd", [False, True])
def test_proximal_end_independent_of_svd_sign(tmp_path, monkeypatch,
                                              reverse_ids, flip_svd):
    if flip_svd:
        _flipping_svd(monkeypatch)
    s, res = _place(tmp_path, reverse_ids)
    # the max-Z ring (proximal) lands on the proximal side, beyond the end of
    # the tube: centred placement, so at about -(L/2 + 8) mm
    assert np.all(s < -0.5 * LENGTH), s
    assert res["dims"]["axis"][2] < 0.0          # proximal -> distal = -Z
    assert res["dims"]["length"] == pytest.approx(LENGTH + 8.0, abs=1e-6)


@pytest.mark.parametrize("flip_svd", [False, True])
def test_proximal_end_on_arc(tmp_path, monkeypatch, flip_svd):
    """Same check on the arc mapping (``arc_mapper``), straight centerline."""
    if flip_svd:
        _flipping_svd(monkeypatch)
    R_lz, mid = _landing_zone()
    t = np.linspace(-80.0, 80.0, 161)
    cl_pts = mid + t[:, None] * R_lz[:, 2]
    s, _ = _place(tmp_path, reverse_ids=False, cl_pts=cl_pts)
    assert np.all(s < -0.5 * LENGTH), s


def test_orient_device_axis():
    assert np.allclose(device_inp.orient_device_axis([0, 0, 2.0]), [0, 0, -1])
    assert np.allclose(device_inp.orient_device_axis([0.1, 0, -1.0]),
                       np.array([0.1, 0, -1.0]) / np.linalg.norm([0.1, 0, -1.0]))


def test_orient_axis_not_along_z_warns(caplog):
    with caplog.at_level(logging.WARNING, logger=device_inp.__name__):
        a = device_inp.orient_device_axis([-1.0, 0.2, 0.1])
    assert a[0] > 0 and np.isclose(np.linalg.norm(a), 1.0)
    assert np.allclose(device_inp.orient_device_axis([1.0, -0.2, -0.1]), a)
    assert "not along the local Z" in caplog.text
