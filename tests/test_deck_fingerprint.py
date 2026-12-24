"""Fast tests of tools/deck_fingerprint.py: what it must accept and reject."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from tools.deck_fingerprint import compare, fingerprint  # noqa: E402


def _deck(path: Path, xyz: np.ndarray, conn=(1, 2, 3, 4), dt="1e-07") -> Path:
    """A minimal deck: one Part with a node block, one element, one step."""
    lines = ["*Heading", "** a comment", "*Part, name=P", "*Node"]
    lines += [f"{i + 1}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in enumerate(xyz)]
    lines += ["*Element, type=SFM3D4R, elset=E", "1, " + ", ".join(map(str, conn)),
              "*End Part",
              "*Material, name=M", "*Elastic", "0.5, 0.3",
              "*Step, name=Crimp", "*Dynamic, Explicit", ", 0.02",
              f"*Fixed Mass Scaling, dt={dt}, type=below min", "*End Step"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _tube(n: int = 3000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0, 60, n)
    return np.column_stack([13 * np.cos(th), 13 * np.sin(th), z])


def test_round_off_and_renumbering_pass(tmp_path):
    xyz = _tube()
    ref = fingerprint(_deck(tmp_path / "a.inp", xyz))
    # round-off in the last printed digit, and the nodes in reverse order:
    # what another platform does to the CASE0 device
    noisy = xyz[::-1] + 2e-6
    assert compare(fingerprint(_deck(tmp_path / "b.inp", noisy)), ref) == []


def test_moved_node_fails(tmp_path):
    xyz = _tube()
    ref = fingerprint(_deck(tmp_path / "a.inp", xyz))
    moved = xyz.copy()
    moved[100, 2] += 1.0
    assert compare(fingerprint(_deck(tmp_path / "b.inp", moved)), ref)


def test_topology_and_parameters_fail(tmp_path):
    xyz = _tube()
    ref = fingerprint(_deck(tmp_path / "a.inp", xyz))
    assert compare(fingerprint(_deck(tmp_path / "b.inp", xyz, conn=(1, 2, 4, 3))), ref)
    assert compare(fingerprint(_deck(tmp_path / "c.inp", xyz, dt="2e-07")), ref)
