"""
Tests of ``gui_theme``: the widget fixes that must not change a value, and
the shell API the tabs rely on. They need PyQt5 and run on the offscreen
platform; skipped when PyQt5 is not installed (as in CI).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import gui_theme
    gui_theme.apply(app)
    yield app


def test_clean_spinbox_changes_text_not_value(qapp):
    """1.2 is shown as '1.2' but the value keeps the 4 decimals of before."""
    import gui_theme
    w = gui_theme.CleanDoubleSpinBox()
    w.setRange(-1e9, 1e9)
    w.setDecimals(4)
    for v, text in ((1.2, "1.2"), (10.0, "10"), (0.15, "0.15"),
                    (1e-4, "0.0001"), (-2.5, "-2.5")):
        w.setValue(v)
        assert w.text() == text
        assert w.value() == pytest.approx(v, abs=0)
    # rounding to `decimals` is the one of QDoubleSpinBox, unchanged
    w.setValue(1.23456)
    assert w.value() == pytest.approx(1.2346)
    assert w.valueFromText("0,5") == pytest.approx(0.5)


def test_shell_keeps_the_tabwidget_api(qapp):
    from PyQt5 import QtWidgets
    import gui_theme
    shell = gui_theme.AppShell("T", "sub")
    pages = [QtWidgets.QWidget() for _ in range(3)]
    for i, p in enumerate(pages):
        assert shell.addTab(p, f"Page {i}", f"about {i}") == i
    seen = []
    shell.currentChanged.connect(seen.append)
    assert shell.count() == 3
    assert shell.widget(1) is pages[1]
    assert shell.tabText(2) == "Page 2"
    shell.setCurrentIndex(2)
    assert shell.currentIndex() == 2
    assert shell.page_title.text() == "Page 2"
    assert shell.page_sub.text() == "about 2"
    assert seen == [2]
    shell.setCurrentIndex(99)            # out of range: ignored, like Qt
    assert shell.currentIndex() == 2
    shell.show_error("Page 0", "RuntimeError: boom\ntraceback...")
    assert "boom" in shell.banner_text.text()
    assert "traceback" not in shell.banner_text.text()
    shell.hide_error()
    assert shell.banner.isHidden()


def test_polish_form_wraps_labels_and_guards_wheel(qapp):
    from PyQt5 import QtCore, QtGui, QtWidgets
    import gui_theme
    panel = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(panel)
    row = QtWidgets.QWidget()
    rl = QtWidgets.QHBoxLayout(row)
    lbl = QtWidgets.QLabel("A rather long parameter label (mm):")
    lbl.setMinimumWidth(150)
    combo = QtWidgets.QComboBox()
    combo.addItem("a very long item " * 6)
    spin = QtWidgets.QSpinBox()
    spin.setValue(5)
    rl.addWidget(lbl)
    rl.addWidget(combo)
    rl.addWidget(spin)
    lay.addWidget(row)
    # QComboBox caches its size hint: measure an identical, unpolished one
    ref = QtWidgets.QComboBox()
    ref.addItem("a very long item " * 6)
    width_before = ref.minimumSizeHint().width()

    gui_theme.polish_form(panel)
    gui_theme.polish_form(panel)          # idempotent
    assert lbl.wordWrap()
    assert combo.minimumSizeHint().width() < width_before
    assert rl.contentsMargins().left() == 0

    # wheel without focus: ignored, the value does not move
    ev = QtGui.QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5),
                           QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                           QtCore.Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(spin, ev)
    assert spin.value() == 5


def test_stylesheet_is_fully_resolved(qapp):
    import gui_theme
    qss = gui_theme.stylesheet(images=gui_theme._glyph_images())
    assert "%(" not in qss
    assert "url(" in qss
    for path in gui_theme._glyph_images().values():
        assert Path(path).is_file()
