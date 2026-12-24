"""pipeline/sections.py on a curved tube whose sections are known exactly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import sections  # noqa: E402

R_ARC, R_TUBE = 60.0, 12.0


def _curved_tube(path: Path, n_arc: int = 160, n_circ: int = 72) -> np.ndarray:
    """Open tube along a 120-degree arc; returns its centerline."""
    phi = np.linspace(0.0, np.radians(120.0), n_arc)
    cl = np.column_stack([R_ARC * np.cos(phi), R_ARC * np.sin(phi), np.zeros_like(phi)])
    th = np.linspace(0.0, 2 * np.pi, n_circ, endpoint=False)
    pts = []
    for p, f in zip(cl, phi):
        er = np.array([np.cos(f), np.sin(f), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        pts += [p + R_TUBE * (np.cos(t) * er + np.sin(t) * ez) for t in th]
    faces = []
    for i in range(n_arc - 1):
        for j in range(n_circ):
            a, b = i * n_circ + j, i * n_circ + (j + 1) % n_circ
            faces += [4, a, b, b + n_circ, a + n_circ]
    pv.PolyData(np.array(pts), faces=np.array(faces)).triangulate().save(str(path))
    return cl


def test_sections_of_a_curved_tube(tmp_path):
    cl = _curved_tube(tmp_path / "tube.stl")
    info = sections.extract_along_centerline(
        tmp_path / "tube.stl", cl, np.full(len(cl), R_TUBE),
        tmp_path / "sec.vtp", tmp_path / "sec_CL.vtp", n_sections=50, n_circ=64)
    rings = sections.read_sections(tmp_path / "sec.vtp")
    assert info["n_sections"] == len(rings) >= 48      # the two end planes may be open
    for q in rings:
        assert q.shape == (64, 3)
        c = q.mean(0)
        r = np.linalg.norm(q - c, axis=1)
        # the faceted tube (72 sides) is a bit inside the circle
        assert abs(r.mean() - R_TUBE) < 0.05 and r.std() < 0.05
        # centred on the arc, in the plane normal to it
        assert abs(np.hypot(c[0], c[1]) - R_ARC) < 0.05 and abs(c[2]) < 0.05
    cl_out = pv.read(str(tmp_path / "sec_CL.vtp"))
    assert cl_out.n_points == len(rings)
    assert np.allclose(cl_out["MaximumInscribedSphereRadius"], R_TUBE)


def test_write_read_roundtrip(tmp_path):
    rings = [np.random.default_rng(i).normal(size=(10, 3)) for i in range(3)]
    sections.write_sections(tmp_path / "r.vtp", rings)
    back = sections.read_sections(tmp_path / "r.vtp")
    assert all(np.allclose(a, b) for a, b in zip(rings, back))
