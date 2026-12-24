#!/usr/bin/env python3
"""
gui_theme.py
============
Look and shell of the TEVAR GUI: palette, stylesheet, application shell
(sidebar + header + pages) and a few widget fixes. No pipeline logic lives
here, and nothing here changes a value that ends up in the deck.

**Why it exists.** Until November 2026 the GUI style was a 30-line stylesheet
inside ``MainWindow`` and every tab hard-coded pixel widths. Three things
followed from that, all reported as "the GUI is almost unusable":

* sentences cut on the right: the parameter panel had a fixed maximum width
  (460 px) with the horizontal scroll bar off, and combo boxes sized to their
  longest item plus 150 px labels made the content wider than the panel;
* on Windows at 125-150 % display scaling Qt5 scales fonts but not pixel
  sizes unless high-DPI scaling is enabled, so the same labels clipped worse;
* styling ``QSpinBox`` without its sub-controls removes the arrows, and the
  ``QGroupBox`` margins cut the descenders of the viewer titles.

The fixes live in one module so that the tabs in ``tevar_gui.py`` keep only
their logic. Qt is imported here; the module is not used by the CLI.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

#: Colour tokens. One place, so a widget never carries its own hex colour.
PALETTE = dict(
    window="#0f1217",       # behind everything
    panel="#151a21",        # sidebar, parameter panel, header
    card="#1b212a",         # viewers, inputs, log
    card_hi="#232a35",      # hover
    border="#2a323e",
    border_hi="#3a4554",
    text="#e6e9ef",
    muted="#8d97a7",
    accent="#2f81f7",
    accent_hi="#4c93f9",
    accent_lo="#1f4f96",
    success="#3fb950",
    warning="#d29922",
    danger="#f85149",
    viewer_bottom="#12161c",
    viewer_top="#262e3b",
)


def enable_high_dpi() -> None:
    """Turn on Qt5 high-DPI scaling. Call it BEFORE creating QApplication.

    Without it, on a Windows laptop at 150 % scaling the fonts grow but every
    ``setMinimumWidth``/``setMaximumWidth`` stays in physical pixels, which is
    the main reason labels and fields were cut. ``QT_ENABLE_HIGHDPI_SCALING=0``
    in the environment keeps the old behaviour, in case a graphics driver
    renders the VTK viewports badly with scaling on.
    """
    if os.environ.get("QT_ENABLE_HIGHDPI_SCALING") == "0":
        return
    QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


def _glyph_images() -> dict:
    """Draw the arrow and check-mark images the stylesheet needs.

    Qt stylesheets can only show sub-control glyphs as image files; the CSS
    border-triangle trick renders as a flat dash with the Fusion style. The
    images are drawn here with QPainter (nothing binary in the repo) into the
    temporary folder, at 2x for HiDPI screens. Returns name -> path with
    forward slashes, as ``url()`` wants on Windows too.
    """
    out_dir = Path(tempfile.gettempdir()) / "tevar_gui_theme"
    out_dir.mkdir(parents=True, exist_ok=True)

    def draw(name, color, painter_fn, size=(10, 10)):
        path = out_dir / f"{name}.png"
        pm = QtGui.QPixmap(size[0] * 2, size[1] * 2)
        pm.fill(Qt.transparent)
        qp = QtGui.QPainter(pm)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        qp.scale(2, 2)
        painter_fn(qp, QtGui.QColor(color))
        qp.end()
        pm.save(str(path), "PNG")
        return path.as_posix()

    def tri(points):
        def fn(qp, c):
            qp.setPen(Qt.NoPen)
            qp.setBrush(c)
            qp.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*xy)
                                            for xy in points]))
        return fn

    def check(qp, c):
        pen = QtGui.QPen(c, 1.8)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        qp.setPen(pen)
        qp.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(2.0, 5.2),
                                         QtCore.QPointF(4.2, 7.4),
                                         QtCore.QPointF(8.2, 2.8)]))

    up = [(1.5, 7), (8.5, 7), (5, 3)]
    down = [(1.5, 3.5), (8.5, 3.5), (5, 7.5)]
    return dict(
        up=draw("up", PALETTE["muted"], tri(up)),
        up_hi=draw("up_hi", PALETTE["text"], tri(up)),
        down=draw("down", PALETTE["muted"], tri(down)),
        down_hi=draw("down_hi", PALETTE["text"], tri(down)),
        check=draw("check", "#ffffff", check),
    )


def stylesheet(p: dict | None = None, images: dict | None = None) -> str:
    """Application stylesheet built from the colour tokens.

    ``images`` are the glyph paths of ``_glyph_images``; without them (e.g.
    before a QApplication exists) the arrows fall back to Qt's defaults.
    """
    p = dict(PALETTE, **(p or {}))
    img = images or {}
    glyphs = ""
    if img:
        glyphs = """
QAbstractSpinBox::up-arrow { image: url(%(up)s); width: 10px; height: 10px; }
QAbstractSpinBox::up-arrow:hover { image: url(%(up_hi)s); }
QAbstractSpinBox::down-arrow { image: url(%(down)s); width: 10px;
                               height: 10px; }
QAbstractSpinBox::down-arrow:hover { image: url(%(down_hi)s); }
QComboBox::down-arrow { image: url(%(down)s); width: 10px; height: 10px; }
QComboBox::down-arrow:hover { image: url(%(down_hi)s); }
QCheckBox::indicator:checked { image: url(%(check)s); }
""" % img
    base = """
* { outline: none; }
QWidget { color: %(text)s; background: transparent; }
QMainWindow, QStackedWidget, #page { background: %(window)s; }
QToolTip { color: %(text)s; background: %(card)s;
           border: 1px solid %(border_hi)s; padding: 4px 6px; }

/* ---------- shell ---------- */
#sidebar { background: %(panel)s; border-right: 1px solid %(border)s; }
#brand { font-size: 15pt; font-weight: 600; padding: 2px 0 0 2px; }
#brandSub { color: %(muted)s; font-size: 8.5pt; padding-left: 2px; }
#nav { background: transparent; border: none; }
#nav::item { color: %(muted)s; padding: 9px 10px; margin: 2px 0;
             border-radius: 8px; }
#nav::item:hover { background: %(card)s; color: %(text)s; }
#nav::item:selected { background: %(card_hi)s; color: %(text)s; }
#sidebarFoot { color: %(muted)s; font-size: 8pt; }
#header { background: %(panel)s; border-bottom: 1px solid %(border)s; }
#pageTitle { font-size: 14pt; font-weight: 600; }
#pageSub { color: %(muted)s; }
#busyLabel { color: %(muted)s; }
#banner { background: #3a1d20; color: #ffd7d5; border: 1px solid %(danger)s;
          border-radius: 8px; padding: 6px 10px; }
#bannerClose { background: transparent; border: none; color: #ffd7d5;
               padding: 0 4px; font-weight: 600; }
QProgressBar { background: %(card)s; border: none; border-radius: 3px;
               max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }

/* ---------- parameter panel ---------- */
#paramsScroll, #paramsPanel { background: %(panel)s; }
#paramsScroll { border: 1px solid %(border)s; border-radius: 10px; }
#sectionTitle { color: %(accent_hi)s; font-size: 9pt; font-weight: 700;
                letter-spacing: 0.5px; padding-top: 6px; }
#separator { background: %(border)s; max-height: 1px; min-height: 1px;
             border: none; margin: 4px 0; }
#subTitle { font-weight: 600; padding-top: 4px; }
QLabel[role="hint"] { color: #b3bccb; }
QLabel[role="info"] { color: %(muted)s; font-size: 9pt; }
QLabel[role="mono"] { color: %(muted)s; font-size: 9pt;
                      font-family: "Cascadia Mono", Consolas, "DejaVu Sans Mono",
                      monospace; }
QLabel[role="ok"] { color: %(success)s; }

/* ---------- cards: viewers and log ---------- */
#card { background: %(card)s; border: 1px solid %(border)s;
        border-radius: 10px; }
#cardTitle { color: %(muted)s; font-size: 9pt; font-weight: 600;
             padding: 2px 4px; }
QPlainTextEdit#log { background: %(card)s; color: #b9c4d3;
    border: none; selection-background-color: %(accent_lo)s;
    font-family: "Cascadia Mono", Consolas, "DejaVu Sans Mono", monospace;
    font-size: 9pt; }

/* ---------- inputs ---------- */
QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit,
QListWidget, QTreeWidget, QTableWidget {
    background: %(card)s; color: %(text)s; border: 1px solid %(border)s;
    border-radius: 6px; padding: 4px 6px;
    selection-background-color: %(accent_lo)s; }
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {
    border-color: %(border_hi)s; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {
    border-color: %(accent)s; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {
    color: %(muted)s; background: %(panel)s; }
QAbstractSpinBox { padding-right: 18px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {
    subcontrol-origin: border; width: 16px; border: none;
    background: transparent; }
QAbstractSpinBox::up-button { subcontrol-position: top right; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {
    background: %(card_hi)s; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { subcontrol-origin: padding;
    subcontrol-position: center right; width: 20px; border: none; }
QComboBox QAbstractItemView { background: %(card)s; color: %(text)s;
    border: 1px solid %(border_hi)s; selection-background-color: %(accent_lo)s;
    padding: 4px; outline: none; }
QCheckBox, QRadioButton { spacing: 8px; }
QCheckBox::indicator, QRadioButton::indicator { width: 16px; height: 16px; }
QCheckBox::indicator { border: 1px solid %(border_hi)s; border-radius: 4px;
                       background: %(card)s; }
QCheckBox::indicator:checked { background: %(accent)s;
                               border-color: %(accent)s; }
QCheckBox::indicator:hover { border-color: %(accent)s; }
QRadioButton::indicator { border: 1px solid %(border_hi)s; border-radius: 8px;
                          background: %(card)s; }
QRadioButton::indicator:checked { background: %(accent)s;
                                  border: 4px solid %(card)s; }
QSlider::groove:horizontal { height: 4px; background: %(border)s;
                             border-radius: 2px; }
QSlider::sub-page:horizontal { background: %(accent)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(text)s; width: 14px; height: 14px;
                             margin: -6px 0; border-radius: 7px; }

/* ---------- buttons ---------- */
QPushButton, QToolButton {
    background: %(card)s; color: %(text)s; border: 1px solid %(border)s;
    border-radius: 6px; padding: 6px 12px; }
QPushButton:hover, QToolButton:hover { background: %(card_hi)s;
                                       border-color: %(border_hi)s; }
QPushButton:pressed { background: %(border)s; }
QPushButton:disabled { color: #5d6675; background: %(panel)s;
                       border-color: %(border)s; }
QPushButton[primary="true"] { background: %(accent)s; color: white;
    border: 1px solid %(accent)s; font-weight: 600; padding: 8px 12px; }
QPushButton[primary="true"]:hover { background: %(accent_hi)s;
                                    border-color: %(accent_hi)s; }
QPushButton[primary="true"]:disabled { background: %(accent_lo)s;
    color: #9db4d6; border-color: %(accent_lo)s; }
QPushButton#pathButton { padding: 4px 6px; min-width: 24px; }

/* ---------- containers ---------- */
QGroupBox { border: 1px solid %(border)s; border-radius: 8px;
            margin-top: 16px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px;
                   color: %(muted)s; }
QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: %(border)s; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: %(border_hi)s; border-radius: 3px;
                              min-height: 30px; }
QScrollBar::handle:vertical:hover { background: %(muted)s; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: %(border_hi)s; border-radius: 3px;
                                min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QStatusBar { background: %(panel)s; color: %(muted)s;
             border-top: 1px solid %(border)s; }
QStatusBar::item { border: none; }
QMessageBox, QFileDialog, QDialog { background: %(panel)s; }
""" % p
    # glyph rules last, so they override the generic sub-control rules
    return base + glyphs


def apply(app: QtWidgets.QApplication) -> None:
    """Fusion style + dark palette + stylesheet + platform font.

    Fusion is the only Qt style that looks the same on Windows and Linux and
    honours the palette in the native dialogs (file picker, message boxes);
    the Windows style ignores half of the stylesheet.
    """
    app.setStyle("Fusion")
    p = PALETTE
    pal = QtGui.QPalette()
    for role, key in ((QtGui.QPalette.Window, "window"),
                      (QtGui.QPalette.Base, "card"),
                      (QtGui.QPalette.AlternateBase, "panel"),
                      (QtGui.QPalette.Button, "card"),
                      (QtGui.QPalette.ToolTipBase, "card")):
        pal.setColor(role, QtGui.QColor(p[key]))
    for role in (QtGui.QPalette.WindowText, QtGui.QPalette.Text,
                 QtGui.QPalette.ButtonText, QtGui.QPalette.ToolTipText):
        pal.setColor(role, QtGui.QColor(p["text"]))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(p["accent"]))
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("white"))
    pal.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(p["muted"]))
    for role in (QtGui.QPalette.WindowText, QtGui.QPalette.Text,
                 QtGui.QPalette.ButtonText):
        pal.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor("#5d6675"))
    app.setPalette(pal)

    font = app.font()
    if os.name == "nt":
        font.setFamily("Segoe UI")
    font.setPointSizeF(9.5)
    app.setFont(font)
    app.setStyleSheet(stylesheet(images=_glyph_images()))


def step_icon(number: int, size: int = 26) -> QtGui.QIcon:
    """Round badge with the step number, normal and selected state."""
    icon = QtGui.QIcon()
    for mode, fill, fg in ((QtGui.QIcon.Normal, PALETTE["card_hi"],
                            PALETTE["muted"]),
                           (QtGui.QIcon.Selected, PALETTE["accent"], "white")):
        pm = QtGui.QPixmap(size * 2, size * 2)  # 2x for HiDPI screens
        pm.fill(Qt.transparent)
        pm.setDevicePixelRatio(2.0)
        qp = QtGui.QPainter(pm)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        qp.setPen(Qt.NoPen)
        qp.setBrush(QtGui.QColor(fill))
        qp.drawEllipse(1, 1, size - 2, size - 2)
        f = qp.font()
        f.setPixelSize(int(size * 0.46))
        f.setBold(True)
        qp.setFont(f)
        qp.setPen(QtGui.QColor(fg))
        qp.drawText(QtCore.QRectF(0, 0, size, size), Qt.AlignCenter,
                    str(number))
        qp.end()
        icon.addPixmap(pm, mode)
    return icon


class CleanDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Double spin box that shows ``1.2`` instead of ``1.2000``.

    Only the TEXT changes: ``decimals`` stays what the caller set (4 in the
    GUI), so the value read by the pipeline, and therefore the deck, is the
    same as with a plain ``QDoubleSpinBox``.
    """

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt API)
        text = QtCore.QLocale(QtCore.QLocale.C).toString(
            float(value), "f", self.decimals())
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"

    def valueFromText(self, text: str) -> float:  # noqa: N802 (Qt API)
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return self.value()

    def validate(self, text, pos):  # noqa: D102 (Qt API)
        try:
            if text.strip() in ("", "-", "+", ".", "-.", "+."):
                return QtGui.QValidator.Intermediate, text, pos
            float(text.replace(",", "."))
            return QtGui.QValidator.Acceptable, text, pos
        except ValueError:
            return QtGui.QValidator.Invalid, text, pos


class WheelGuard(QtCore.QObject):
    """Ignore the mouse wheel on spin boxes, combos and sliders without focus.

    Scrolling the parameter panel with the wheel used to change whatever field
    passed under the pointer (a crimping percentage, a release duration)
    without the user noticing: a silent change of the deck. With the guard the
    wheel scrolls the panel; a field changes with the wheel only after the user
    clicked into it.
    """

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        if (event.type() == QtCore.QEvent.Wheel
                and isinstance(obj, (QtWidgets.QAbstractSpinBox,
                                     QtWidgets.QComboBox,
                                     QtWidgets.QAbstractSlider))
                and not obj.hasFocus()):
            event.ignore()
            return True
        return False


#: One guard is enough for the whole application.
_WHEEL_GUARD: WheelGuard | None = None


def wheel_guard() -> WheelGuard:
    """The application-wide ``WheelGuard`` (created on first use)."""
    global _WHEEL_GUARD
    if _WHEEL_GUARD is None:
        _WHEEL_GUARD = WheelGuard()
    return _WHEEL_GUARD


def polish_form(panel: QtWidgets.QWidget, label_chars: int = 24) -> None:
    """Make an existing parameter panel fit its width instead of clipping.

    Applied once, after a tab has built its fields, so the tabs keep building
    rows the way they always did:

    * row labels get a width in characters of the current font (not 150 fixed
      pixels) and wrap instead of being cut; 24 characters since the labels
      were spelled out in full (n_circ -> "Nodes around the circumference",
      2026-12-09): with 17 most of them wrapped on three lines;
    * combo boxes stop sizing themselves to their longest item; the full text
      stays in the popup and in the tooltip;
    * check boxes, whose text cannot wrap, carry it in the tooltip too;
    * spin boxes, combos and sliders ignore the wheel until focused.
    """
    if panel.property("tevarPolished"):
        return
    panel.setProperty("tevarPolished", True)
    fm = panel.fontMetrics()
    label_w = fm.averageCharWidth() * label_chars
    guard = wheel_guard()
    # the rows the tabs build by hand keep Qt's default 9-11 px layout
    # margins, which indented them against the helper-built rows
    for row in panel.findChildren(QtWidgets.QWidget, "",
                                  Qt.FindDirectChildrenOnly):
        lay = row.layout()
        if isinstance(lay, QtWidgets.QHBoxLayout):
            lay.setContentsMargins(0, 0, 0, 0)
    for w in panel.findChildren(QtWidgets.QWidget):
        if isinstance(w, QtWidgets.QLabel):
            if w.minimumWidth() == 150:      # row label of the old helpers
                w.setMinimumWidth(label_w)
                w.setMaximumWidth(int(label_w * 1.25))
                w.setWordWrap(True)
            elif not w.wordWrap() and w.text() and w.pixmap() is None:
                w.setWordWrap(True)
        elif isinstance(w, QtWidgets.QComboBox):
            w.setSizeAdjustPolicy(
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(8)
            w.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                            QtWidgets.QSizePolicy.Fixed)
            w.currentTextChanged.connect(w.setToolTip)
            w.setToolTip(w.currentText())
            w.view().setTextElideMode(Qt.ElideNone)
            w.setFocusPolicy(Qt.StrongFocus)
            w.installEventFilter(guard)
        elif isinstance(w, (QtWidgets.QAbstractSpinBox,
                            QtWidgets.QAbstractSlider)):
            w.setFocusPolicy(Qt.StrongFocus)
            w.installEventFilter(guard)
            if isinstance(w, QtWidgets.QAbstractSpinBox):
                w.setMinimumWidth(fm.averageCharWidth() * 9)
        elif isinstance(w, QtWidgets.QCheckBox):
            if not w.toolTip():
                w.setToolTip(w.text())
        elif isinstance(w, QtWidgets.QLineEdit):
            w.setMinimumWidth(fm.averageCharWidth() * 8)
            # the path fields hold long paths: show the whole one on hover
            w.textChanged.connect(w.setToolTip)
            w.setToolTip(w.text())
        elif isinstance(w, QtWidgets.QPushButton) and w.text() in ("…", "..."):
            w.setObjectName("pathButton")
            w.setMaximumWidth(fm.averageCharWidth() * 4 + 20)
            w.setMinimumWidth(fm.averageCharWidth() * 3 + 16)
            w.style().unpolish(w)       # objectName changed: re-read the QSS
            w.style().polish(w)


# ═════════════════════════════════════════════════════════════════════════════
# SHELL: sidebar + header + pages
# ═════════════════════════════════════════════════════════════════════════════

class AppShell(QtWidgets.QWidget):
    """Sidebar navigation, header and stacked pages.

    It replaces the row of ``QTabWidget`` tabs, whose seven long titles did not
    fit a 1400 px window. It keeps the subset of the ``QTabWidget`` API the GUI
    uses (``addTab``, ``count``, ``widget``, ``tabText``, ``currentIndex``,
    ``setCurrentIndex``, ``currentChanged``), so the tabs and the inter-tab
    signals (``InspectTab.request_tab_switch``) work unchanged.
    """

    currentChanged = pyqtSignal(int)

    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        self._titles: list[str] = []
        self._subtitles: list[str] = []

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # sidebar
        side = QtWidgets.QFrame()
        side.setObjectName("sidebar")
        side.setMinimumWidth(220)
        side.setMaximumWidth(260)
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(14, 16, 14, 12)
        sl.setSpacing(4)
        brand = QtWidgets.QLabel(title)
        brand.setObjectName("brand")
        sl.addWidget(brand)
        if subtitle:
            sub = QtWidgets.QLabel(subtitle)
            sub.setObjectName("brandSub")
            sub.setWordWrap(True)
            sl.addWidget(sub)
        sl.addSpacing(14)
        self.nav = QtWidgets.QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setIconSize(QtCore.QSize(26, 26))
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav.setWordWrap(True)
        self.nav.currentRowChanged.connect(self._on_row)
        sl.addWidget(self.nav, stretch=1)
        self.foot = QtWidgets.QLabel("")
        self.foot.setObjectName("sidebarFoot")
        self.foot.setWordWrap(True)
        sl.addWidget(self.foot)
        root.addWidget(side)

        # header + pages
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        header = QtWidgets.QFrame()
        header.setObjectName("header")
        hl = QtWidgets.QHBoxLayout(header)
        hl.setContentsMargins(20, 12, 20, 12)
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(0)
        self.page_title = QtWidgets.QLabel("")
        self.page_title.setObjectName("pageTitle")
        self.page_sub = QtWidgets.QLabel("")
        self.page_sub.setObjectName("pageSub")
        self.page_sub.setWordWrap(True)
        titles.addWidget(self.page_title)
        titles.addWidget(self.page_sub)
        hl.addLayout(titles, stretch=1)
        self.busy_label = QtWidgets.QLabel("")
        self.busy_label.setObjectName("busyLabel")
        self.busy_bar = QtWidgets.QProgressBar()
        self.busy_bar.setRange(0, 0)           # indeterminate
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedWidth(140)
        self.busy_bar.hide()
        hl.addWidget(self.busy_label)
        hl.addWidget(self.busy_bar)
        rl.addWidget(header)

        # error banner: visible until dismissed, so a failure that scrolled
        # out of the log is still noticed
        self.banner = QtWidgets.QFrame()
        self.banner.setObjectName("banner")
        bl = QtWidgets.QHBoxLayout(self.banner)
        bl.setContentsMargins(10, 4, 6, 4)
        self.banner_text = QtWidgets.QLabel("")
        self.banner_text.setWordWrap(True)
        self.banner_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.banner_text.setStyleSheet("background: transparent;")
        bl.addWidget(self.banner_text, stretch=1)
        close = QtWidgets.QPushButton("✕")
        close.setObjectName("bannerClose")
        close.setCursor(Qt.PointingHandCursor)
        close.clicked.connect(self.hide_error)
        bl.addWidget(close)
        wrap = QtWidgets.QWidget()
        wl = QtWidgets.QVBoxLayout(wrap)
        wl.setContentsMargins(16, 10, 16, 0)
        wl.addWidget(self.banner)
        self.banner.hide()
        self._banner_wrap = wrap
        wrap.hide()
        rl.addWidget(wrap)

        self.stack = QtWidgets.QStackedWidget()
        rl.addWidget(self.stack, stretch=1)
        root.addWidget(right, stretch=1)

    # ---- QTabWidget-like API ---------------------------------------- #
    def addTab(self, widget: QtWidgets.QWidget, title: str,  # noqa: N802
               subtitle: str = "") -> int:
        """Add a page; the sidebar shows ``title``, the header ``subtitle``."""
        widget.setObjectName(widget.objectName() or "page")
        idx = self.stack.addWidget(widget)
        self._titles.append(title)
        self._subtitles.append(subtitle)
        item = QtWidgets.QListWidgetItem(step_icon(idx), title)
        item.setToolTip(subtitle or title)
        item.setSizeHint(QtCore.QSize(0, 40))
        self.nav.addItem(item)
        if idx == 0:
            self.nav.setCurrentRow(0)
        return idx

    def count(self) -> int:
        """Number of pages."""
        return self.stack.count()

    def widget(self, index: int) -> QtWidgets.QWidget:
        """Page at ``index``."""
        return self.stack.widget(index)

    def tabText(self, index: int) -> str:  # noqa: N802
        """Sidebar title of page ``index``."""
        return self._titles[index]

    def currentIndex(self) -> int:  # noqa: N802
        """Index of the visible page."""
        return self.stack.currentIndex()

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        """Show page ``index`` (also selects it in the sidebar)."""
        if 0 <= index < self.count():
            self.nav.setCurrentRow(index)

    # ---- header ----------------------------------------------------- #
    def _on_row(self, row: int) -> None:
        if row < 0:
            return
        self.stack.setCurrentIndex(row)
        self.page_title.setText(self._titles[row])
        self.page_sub.setText(self._subtitles[row])
        self.currentChanged.emit(row)

    def set_busy(self, names: list[str]) -> None:
        """Show the running tasks in the header (empty list = idle)."""
        if names:
            self.busy_label.setText("Running: " + ", ".join(names))
            self.busy_bar.show()
        else:
            self.busy_label.setText("")
            self.busy_bar.hide()

    def show_error(self, where: str, message: str) -> None:
        """Show an error banner above the pages until dismissed."""
        first = (message or "").strip().splitlines()
        text = first[0] if first else "unknown error"
        if len(text) > 300:
            text = text[:300] + "…"
        self.banner_text.setText(f"<b>{where}</b> — {text} "
                                 "<span style='color:#c9a9a7'>(details in "
                                 "the log)</span>")
        self._banner_wrap.show()
        self.banner.show()

    def hide_error(self) -> None:
        """Hide the error banner."""
        self.banner.hide()
        self._banner_wrap.hide()
