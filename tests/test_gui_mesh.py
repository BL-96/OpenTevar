"""
gui_mesh splits a device .inp into stent and graft for the Deploy view.
The old single-type reader drew the struts of the shipped endograft template
and dropped all 5760 graft quads; this pins the split. No Qt needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

import gui_mesh  # noqa: E402

TEMPLATE = (CODE_DIR / "examples" / "devices" / "endograft_template"
            / "device_expanded.inp")


def test_component_of_element_types():
    assert gui_mesh.component_of("C3D8R") == "stent"
    assert gui_mesh.component_of("B31") == "stent"
    assert gui_mesh.component_of("M3D4R") == "graft"
    assert gui_mesh.component_of("S4R") == "graft"
    assert gui_mesh.component_of("SFM3D4") == "graft"


def test_mixed_blocks_and_continuation_lines(tmp_path):
    inp = tmp_path / "d.inp"
    inp.write_text(
        "*Part, name=P\n*Node\n"
        + "".join(f"{i}, {i}., 0., {i % 3}.\n" for i in range(1, 11))
        + "*Element, type=C3D8R\n1, 1, 2, 3, 4,\n5, 6, 7, 8\n"
        "*Element, type=M3D4R\n2, 1, 2, 9, 10\n"
        "*Element, type=B31\n3, 9, 10\n*End Part\n")
    comps = gui_mesh.device_components(inp)
    assert comps["stent"].n_cells == 2          # hex + beam
    assert sorted(set(comps["stent"].celltypes)) == [3, 12]
    assert comps["graft"].n_cells == 1
    moved = gui_mesh.transform_components(comps, np.eye(3), [1.0, 0.0, 0.0])
    assert np.allclose(moved["graft"].points[:, 0],
                       np.asarray(comps["graft"].points)[:, 0] + 1.0)


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template not shipped")
def test_template_device_has_stent_and_graft():
    comps = gui_mesh.device_components(TEMPLATE)
    assert comps["stent"].n_cells == 12096
    assert comps["graft"].n_cells == 5760


def test_missing_file_gives_empty_components(tmp_path):
    assert gui_mesh.device_components(tmp_path / "nope.inp") == {
        "stent": None, "graft": None}
