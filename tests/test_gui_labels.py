"""
docs/GUI_LABELS.md maps every GUI label to the code variable it feeds. The
labels were spelled out in full on 2026-12-09 (``n_circ`` -> "Nodes around
the circumference") while the code kept its names, so the table is the only
link between the two: this test fails as soon as a label is renamed in
``tevar_gui.py`` without updating the table. Text-only: no Qt needed.
"""

from __future__ import annotations

import re
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]


def _documented_labels() -> list[str]:
    text = (CODE_DIR / "docs" / "GUI_LABELS.md").read_text(encoding="utf-8")
    # first cell of every table row: | `label` | ...
    return re.findall(r"^\| `([^`]+)` \|", text, flags=re.M)


def test_table_is_not_empty():
    assert len(_documented_labels()) > 50


def test_every_documented_label_exists_in_the_gui():
    src = (CODE_DIR / "tevar_gui.py").read_text(encoding="utf-8")
    missing = [lbl for lbl in _documented_labels() if lbl not in src]
    assert not missing, ("labels in docs/GUI_LABELS.md not found in "
                         f"tevar_gui.py: {missing}")


def test_no_bare_variable_names_left_as_labels():
    """The labels that started this: short code names shown to the user."""
    src = (CODE_DIR / "tevar_gui.py").read_text(encoding="utf-8")
    for bare in ('"n_circ:"', '"n_wall:"', '"n_long:"', '"CL TL (.vtp):"',
                 '"Long density:"',
                 'QCheckBox("vmtkCenterlineSmoothing")'):
        assert bare not in src, bare
