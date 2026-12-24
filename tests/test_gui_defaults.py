"""
The deploy tab of the GUI starts from deployment_core.DEFAULT_CFG.

Regression of 2026-11-29: the tab had its own hard-coded defaults (3 release
phases, distal-first) while the CLI used DEFAULT_CFG (1, proximal-first), so
the GUI and tevar_case.py wrote different decks for the same case. Building a
tab opens an OpenGL viewport: the test needs PyQt5, pyvistaqt and a display
(e.g. ``xvfb-run``), and is skipped otherwise.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))


def test_deploy_tab_defaults_are_default_cfg():
    pytest.importorskip("PyQt5")
    pytest.importorskip("pyvistaqt")
    if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
        pytest.skip("no display: run under xvfb-run")
    from PyQt5 import QtWidgets
    import tevar_gui
    from deployment_core import DEFAULT_CFG as D

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = tevar_gui.AssemblyTab({})
    try:
        assert int(tab.nph_w.value()) == D["release_phases"]
        assert tab.dir_w.currentText() == D["release_direction"]
        assert float(tab.thr_w.value()) == pytest.approx(D["reduced_threshold_mm"])
        assert float(tab.pct_w.value()) / 100 == pytest.approx(D["crimp_pct"])
        assert float(tab.relf_w.value()) == pytest.approx(D["release_factor"])
        assert float(tab.clear_w.value()) == pytest.approx(D["cath_clearance_mm"])
        assert float(tab.gap_w.value()) == pytest.approx(D["cath_outer_gap_mm"])
        assert int(tab.nc_w.value()) == D["cath_n_circ"]
        assert int(tab.nl_w.value()) == D["cath_n_long"]
    finally:
        tab.close()
        app.processEvents()
