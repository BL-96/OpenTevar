#!/usr/bin/env python3
"""
tevar_gui.py
============
Wizard GUI for the TEVAR pipeline.

Framework: PyQt5 + pyvistaqt (QtInteractor)

Layout: sidebar with 7 steps in sequence (look and shell: gui_theme.py)
    0. Case+geometry- patient folder (pathology flag; Aorta.stl / TL.vtp /
                      FL.vtp / FLAP.vtp) + device .inp, automatic checks, and
                      from the SAME surfaces: centerline (VMTK, subprocess) and
                      sections (pyvista), with the two seeds picked in the
                      viewport. Replaces opening VMTK by hand.
                      See docs/GEOM_FRONTEND.md.
    1. Preprocess   - section smoothing, aorta+flap mesh, merge, TL/FL classify
    2. Catheter     - parametric catheter generation (DEBUG only: the deploy
                      tab builds the catheter on the landing zone by itself)
    3. Landing zone - proximal/distal implant points, true-lumen minimum
                      diameter, standard vs reduced case
    4. Deploy       - crimping / pre-expansion / progressive release + final
                      assembly. No Fortran subroutine: the catheter motion is
                      written as explicit nodal *Boundary cards.
    5. Inspect      - TL/FL surfaces of the generated deck
    6. Results      - completed .odb vs post-op CT (launches TEVAR_validation)

Each tab has:
    - Parameter panel (left)
    - Log console (bottom)
    - 3D viewport (centre; multi-view when comparisons are needed)

Launch:
    python launch_gui.py          (or run_tevar.bat on Windows)

Dependencies (in addition to pipeline requirements):
    pip install PyQt5 pyvistaqt
"""

import os
import sys
import time
import traceback
from pathlib import Path

# Force Qt backend before importing matplotlib/pyvista
os.environ.setdefault("QT_API", "pyqt5")

try:
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import Qt, QThread, pyqtSignal
except ImportError:
    print("ERROR: PyQt5 not installed. Run: pip install PyQt5 pyvistaqt")
    sys.exit(1)

try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
except ImportError:
    print("ERROR: pyvista/pyvistaqt not installed. Run: pip install pyvista pyvistaqt")
    sys.exit(1)

import numpy as np

#: Code folder. Since September 2026 code and cases live apart: the code in
#: ``TEVAR_pipeline/``, the cases in arbitrary patient folders with their
#: outputs inside. Needed for the files that belong to the code, which must be
#: found even when the GUI is launched from another folder.
CODE_DIR = Path(__file__).resolve().parent

# Add pipeline to path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import gui_theme  # noqa: E402  (after the sys.path line above)
import gui_mesh  # noqa: E402

pv.global_theme.background = gui_theme.PALETTE['viewer_bottom']
pv.global_theme.font.color = 'white'
pv.global_theme.color = '#dddddd'


# ═════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def robust_read_vtp(path):
    """Read a .vtp robustly.

    `pv.read` may return an empty viewport (without raising an exception) on
    binary/zlib-compressed .vtp files written by VMTK/VTK. Here we first try
    pv.read; if the output is empty or fails, we fall back to the native VTK
    reader (vtkXMLPolyDataReader), which handles binary+zlib. Raises
    FileNotFoundError if the file does not exist, and RuntimeError with a clear
    message if both readers fail, so the GUI can log the reason instead of
    showing a silently empty viewport.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f".vtp file not found: {p}")

    # 1) fast attempt with pyvista
    try:
        poly = pv.read(str(p))
        if poly is not None and poly.n_points > 0:
            return poly
    except Exception:
        poly = None

    # 2) fall back to the native VTK reader (binary + zlib)
    try:
        import vtk
        import vtk.util.numpy_support  # noqa: F401  (availability check)
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(p))
        reader.Update()
        out = reader.GetOutput()
        if out is not None and out.GetNumberOfPoints() > 0:
            return pv.wrap(out)
    except Exception as e:
        raise RuntimeError(f"VTK cannot read {p.name}: {e}")

    raise RuntimeError(
        f"{p.name} read but empty (0 points): corrupted file or unrecognized "
        f"format."
    )

def parse_inp_nodes_elements(inp_path):
    """Minimal .inp parser: extracts nodes + connectivity from the first *Part."""
    nodes = {}  # id -> (x,y,z)
    elements = []
    elem_type = None
    in_node = False
    in_elem = False
    with open(inp_path, 'r') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith('*'):
                tok = s.lstrip('*').split(',', 1)[0].strip().lower()
                in_node = (tok == 'node')
                if tok == 'element':
                    in_elem = True
                    for part in s.split(','):
                        if 'type' in part.lower():
                            elem_type = part.split('=')[1].strip()
                else:
                    in_elem = False
                continue
            if in_node:
                parts = [p.strip() for p in s.split(',')]
                if len(parts) >= 4:
                    try:
                        nodes[int(parts[0])] = tuple(float(x) for x in parts[1:4])
                    except ValueError:
                        pass
            elif in_elem:
                parts = [p.strip() for p in s.split(',')]
                if len(parts) >= 2:
                    try:
                        ids = [int(x) for x in parts[1:]]
                        elements.append(ids)
                    except ValueError:
                        pass
    return nodes, elements, elem_type


def transform_pv_mesh(mesh, transform):
    """
    Apply the TEVAR transform (tthz, tthy, ref_point) to a PyVista mesh.
    Centres on ref_point, rotates Z then Y.
    Returns a transformed copy.
    """
    mesh_t = mesh.copy(deep=True)
    pts = mesh_t.points.copy()
    ref = np.array(transform['ref_point'])
    thz = np.radians(transform.get('tthz_deg', 0.0))
    thy = np.radians(transform.get('tthy_deg', 0.0))
    pts -= ref
    cz, sz = np.cos(thz), np.sin(thz)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    cy, sy = np.cos(thy), np.sin(thy)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    pts = (Ry @ Rz @ pts.T).T
    mesh_t.points = pts
    return mesh_t


def inp_to_pyvista(inp_path):
    """Convert an .inp into a pyvista.UnstructuredGrid (best-effort)."""
    nodes, elements, etype = parse_inp_nodes_elements(inp_path)
    if not nodes:
        return None
    node_ids = sorted(nodes.keys())
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    pts = np.array([nodes[nid] for nid in node_ids])

    if not elements:
        return pv.PolyData(pts)

    # Abaqus element type -> VTK cell type
    # NB: the parentheses are required — without them, 'and/or' takes precedence
    # and 4-node surface quads (catheter SFM3D4, shell M3D4/S4R) were
    # interpreted as tetrahedra (cell_type 10) and drawn incorrectly.
    et = (etype or '').upper()
    n_per_elem = len(elements[0])
    if ('C3D8' in et) or (not et and n_per_elem == 8):
        cell_type = 12  # VTK_HEXAHEDRON
        nv = 8
    elif n_per_elem == 4:
        # 4 nodes: solid tet ONLY if explicitly C3D4; otherwise a
        # surface/membrane/shell quad (SFM3D4, M3D4, S4R, ...).
        if 'C3D4' in et:
            cell_type = 10  # VTK_TETRA
        else:
            cell_type = 9   # VTK_QUAD
        nv = 4
    elif n_per_elem == 6:
        cell_type = 13  # VTK_WEDGE
        nv = 6
    else:
        # fallback: return nodes only as PolyData
        return pv.PolyData(pts)

    cells = []
    valid_count = 0
    for e in elements:
        if len(e) != nv:
            continue
        try:
            idx = [id_to_idx[i] for i in e[:nv]]
        except KeyError:
            continue
        cells.extend([nv] + idx)
        valid_count += 1

    if not cells:
        return pv.PolyData(pts)

    cell_types = np.full(valid_count, cell_type, dtype=np.uint8)
    return pv.UnstructuredGrid(np.array(cells), cell_types, pts)


def parse_inp_surfaces(inp_path, part_name=None):
    """Extract the Surface names from the requested Part (or all of them)."""
    surfs = []
    current_part = None
    with open(inp_path, 'r') as f:
        for line in f:
            s = line.strip()
            if s.startswith('*Part'):
                for p in s.split(','):
                    if 'name' in p.lower():
                        current_part = p.split('=')[1].strip()
            elif s.startswith('*End Part'):
                current_part = None
            elif s.startswith('*Surface'):
                if part_name and current_part != part_name:
                    continue
                for p in s.split(','):
                    if 'name' in p.lower():
                        surfs.append(p.split('=')[1].strip())
    return surfs


def parse_inp_full(inp_path):
    """
    Full .inp parser for the Inspect tab.
    Returns:
        nodes    : dict {node_id: (x, y, z)}
        elements : dict {elem_id: [node_id, ...]}
        elsets   : dict {name: [elem_id, ...]}
        elem_type: dict {elem_id: str}  (Abaqus type from the first *Element block)
    """
    nodes    = {}
    elements = {}
    elsets   = {}
    etype_map = {}   # elem_id -> Abaqus type string

    in_node        = False
    in_elem        = False
    in_elset       = False
    current_elset  = None
    elset_generate = False
    current_etype  = None

    with open(inp_path, 'r', errors='replace') as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith('**'):
                continue
            if s.startswith('*'):
                in_node = in_elem = in_elset = False
                upper = s.upper()
                if upper.startswith('*NODE') and 'OUTPUT' not in upper and 'FILE' not in upper:
                    in_node = True
                elif upper.startswith('*ELEMENT') and 'OUTPUT' not in upper and 'FILE' not in upper:
                    in_elem = True
                    current_etype = None
                    for part in s.split(','):
                        if 'TYPE' in part.upper() and '=' in part:
                            current_etype = part.split('=')[1].strip()
                elif upper.startswith('*ELSET'):
                    in_elset = True
                    current_elset = None
                    elset_generate = 'GENERATE' in upper
                    for part in s.split(','):
                        if 'ELSET' in part.upper() and '=' in part:
                            current_elset = part.split('=')[1].strip()
                    if current_elset and current_elset not in elsets:
                        elsets[current_elset] = []
                continue

            if in_node:
                parts = [p.strip() for p in s.split(',')]
                if len(parts) >= 4:
                    try:
                        nodes[int(parts[0])] = (
                            float(parts[1]), float(parts[2]), float(parts[3]))
                    except ValueError:
                        pass

            elif in_elem:
                parts = [p.strip() for p in s.split(',')]
                if len(parts) >= 2:
                    try:
                        eid  = int(parts[0])
                        nids = [int(x) for x in parts[1:] if x]
                        elements[eid] = nids
                        if current_etype:
                            etype_map[eid] = current_etype
                    except ValueError:
                        pass

            elif in_elset and current_elset is not None:
                parts = [p.strip() for p in s.split(',') if p.strip()]
                if elset_generate and len(parts) == 3:
                    try:
                        a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
                        elsets[current_elset].extend(range(a, b + 1, c))
                    except ValueError:
                        pass
                else:
                    for p in parts:
                        try:
                            elsets[current_elset].append(int(p))
                        except ValueError:
                            pass   # elset reference — ignore

    return nodes, elements, elsets, etype_map


def build_elset_surface(nodes, elements, etype_map, elem_ids):
    """
    Build a pv.PolyData containing only the outer faces of the elements in the
    given elset.  Supports C3D8 (hex), SFM3D4 (quad shell), C3D4 (tet).
    Returns None if no valid elements are found.
    """
    valid = [eid for eid in elem_ids if eid in elements and elements[eid]]
    if not valid:
        return None

    node_ids = sorted({n for eid in valid for n in elements[eid] if n in nodes})
    if not node_ids:
        return None

    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    pts = np.array([nodes[nid] for nid in node_ids], dtype=np.float32)

    # Determine VTK type from the first element
    sample_nv = len(elements[valid[0]])
    etype_str  = etype_map.get(valid[0], '')
    if sample_nv == 8 or 'C3D8' in etype_str.upper():
        vtk_type = 12   # VTK_HEXAHEDRON
    elif sample_nv == 4 and 'SFM' in etype_str.upper():
        vtk_type = 9    # VTK_QUAD
    elif sample_nv == 4:
        vtk_type = 10   # VTK_TETRA
    elif sample_nv == 6:
        vtk_type = 13   # VTK_WEDGE
    else:
        vtk_type = 12

    cells      = []
    n_cells    = 0
    for eid in valid:
        nids = elements[eid]
        nv   = len(nids)
        try:
            idx = [id_to_idx[n] for n in nids]
        except KeyError:
            continue
        cells.extend([nv] + idx)
        n_cells += 1

    if not cells:
        return None

    cell_types = np.full(n_cells, vtk_type, dtype=np.uint8)
    grid = pv.UnstructuredGrid(np.array(cells), cell_types, pts)
    # Extract only outer boundary faces → PolyData
    return grid.extract_surface(algorithm="dataset_surface")


# ═════════════════════════════════════════════════════════════════════════════
# WORKER THREAD (keeps the GUI responsive during long runs)
# ═════════════════════════════════════════════════════════════════════════════

class WorkerThread(QThread):
    """Thread for running pipeline functions without blocking the GUI."""
    log_signal = pyqtSignal(str)
    done_signal = pyqtSignal(bool, str)  # (ok, output_path)
    error_signal = pyqtSignal(str)       # message of the exception

    def __init__(self, func, args=(), kwargs=None, output_path=None):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs or {}
        self.output_path = output_path

    def run(self):
        # Per-thread, line-by-line capture (pipeline/stdout_router.py): the
        # log follows the run live instead of filling at the end, and two
        # workers no longer steal each other's output through the
        # process-wide sys.stdout that redirect_stdout used to swap.
        from pipeline import stdout_router
        try:
            with stdout_router.capture(self.log_signal.emit):
                self.func(*self.args, **self.kwargs)
            self.done_signal.emit(True, self.output_path or "")
        except Exception as e:
            self.log_signal.emit(f"ERROR: {e}")
            self.log_signal.emit(traceback.format_exc())
            self.error_signal.emit(f"{type(e).__name__}: {e}")
            self.done_signal.emit(False, "")


# ═════════════════════════════════════════════════════════════════════════════
# TAB BASE
# ═════════════════════════════════════════════════════════════════════════════

def _with_var(tooltip, var):
    """Tooltip followed by the code variable the widget feeds, if given."""
    if not var:
        return tooltip
    code = f"Code: {var}"
    return f"{tooltip}\n\n{code}" if tooltip else code


def _tip(widget, tooltip="", var=""):
    """Set a tooltip naming the code variable on a hand-built widget."""
    widget.setToolTip(_with_var(tooltip, var))
    return widget


class TabBase(QtWidgets.QWidget):
    """Base tab: parameter panel (left), 3D viewports and log (right).

    The three areas are in splitters, so the user can widen the parameter
    panel or the log; they used to have fixed widths (380-460 px) and a fixed
    140 px log, which cut the text of the longer rows.
    """

    #: (tab, first line of the error) when a worker of this tab raises:
    #: MainWindow shows it in a banner, so a failure is noticed even when the
    #: log has scrolled past it.
    task_failed = pyqtSignal(str)

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._workers = []
        self._build_ui()

    def _build_ui(self):
        main = QtWidgets.QHBoxLayout(self)
        main.setContentsMargins(14, 14, 14, 14)
        main.setSpacing(0)

        # Parameter panel (left), wrapped in a scroll area so nothing is clipped
        self.params_panel = QtWidgets.QWidget()
        self.params_panel.setObjectName("paramsPanel")
        self.params_layout = QtWidgets.QVBoxLayout(self.params_panel)
        self.params_layout.setAlignment(Qt.AlignTop)
        self.params_layout.setContentsMargins(14, 10, 14, 14)
        self.params_layout.setSpacing(6)

        self.params_scroll = QtWidgets.QScrollArea()
        self.params_scroll.setObjectName("paramsScroll")
        self.params_scroll.setWidget(self.params_panel)
        self.params_scroll.setWidgetResizable(True)
        # as needed rather than off: if a row is still wider than the panel
        # the user can scroll to it instead of losing it
        self.params_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.params_scroll.setMinimumWidth(340)

        # Right: viewers above, log below
        self.viewer_container = QtWidgets.QWidget()
        self.viewer_layout = QtWidgets.QGridLayout(self.viewer_container)
        self.viewer_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer_layout.setSpacing(10)

        log_card = QtWidgets.QFrame()
        log_card.setObjectName("card")
        ll = QtWidgets.QVBoxLayout(log_card)
        ll.setContentsMargins(10, 6, 6, 6)
        ll.setSpacing(2)
        log_head = QtWidgets.QHBoxLayout()
        log_title = QtWidgets.QLabel("LOG")
        log_title.setObjectName("cardTitle")
        log_head.addWidget(log_title)
        log_head.addStretch(1)
        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setObjectName("log")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(20000)
        for text, slot in (("Copy", self._copy_log),
                           ("Clear", self.log_box.clear)):
            b = QtWidgets.QPushButton(text)
            b.setFlat(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(slot)
            log_head.addWidget(b)
        ll.addLayout(log_head)
        ll.addWidget(self.log_box, stretch=1)

        right = QtWidgets.QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        right.setHandleWidth(10)
        right.addWidget(self.viewer_container)
        right.addWidget(log_card)
        right.setStretchFactor(0, 4)
        right.setStretchFactor(1, 1)
        right.setSizes([620, 190])

        split = QtWidgets.QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(12)
        split.addWidget(self.params_scroll)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 1000])
        main.addWidget(split)
        self._split = split
        self._panel_fitted = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self._panel_fitted:
            self._panel_fitted = True
            # after the first layout pass, when the real widths are known
            QtCore.QTimer.singleShot(0, self._fit_params_panel)

    def _fit_params_panel(self):
        """Widen the parameter panel to its content, up to half the tab.

        The fixed 440 px start was too narrow for the deploy panel: at
        1366x768 with 125% scaling (a common laptop) the rows were cut on the
        right and needed the horizontal scrollbar (GUI audit, 2026-11-29). The
        content width is known only once the subclass has added its rows,
        so it is measured here, at the first show.
        """
        total = sum(self._split.sizes())
        if total <= 0:
            return
        sb = self.params_scroll.verticalScrollBar().sizeHint().width()
        frame = 2 * self.params_scroll.frameWidth()
        need = self.params_panel.sizeHint().width() + sb + frame + 4
        left = max(self._split.sizes()[0], min(need, total // 2))
        self._split.setSizes([left, total - left])

    def _copy_log(self):
        QtWidgets.QApplication.clipboard().setText(self.log_box.toPlainText())

    def log(self, msg):
        ts = time.strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{ts}] {msg}")
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum()
        )

    def add_viewer(self, row, col, title=""):
        """Add a 3D viewport, as a titled card, to the centre grid."""
        card = QtWidgets.QFrame()
        card.setObjectName("card")
        gl = QtWidgets.QVBoxLayout(card)
        gl.setContentsMargins(8, 6, 8, 8)
        gl.setSpacing(4)
        if title:
            lbl = QtWidgets.QLabel(title.upper())
            lbl.setObjectName("cardTitle")
            # wrap rather than cut: two cards side by side on a narrow screen
            # cut "FINAL ASSEMBLY (AORTA+CATH+DEVICE)" (GUI audit, 2026-11-29)
            lbl.setWordWrap(True)
            lbl.setToolTip(title)
            gl.addWidget(lbl)
        plotter = QtInteractor(card)
        # kept so the title can say what the viewer is showing right now:
        # the "smoothed" viewer of the Vessel mesh tab shows the aortic wall
        # or the ideal flap sections, and the title did not tell which.
        plotter._tevar_title = lbl if title else None
        # lets a tab put display controls inside the card, under the title
        plotter._tevar_card_layout = gl
        plotter.set_background(gui_theme.PALETTE["viewer_bottom"],
                               top=gui_theme.PALETTE["viewer_top"])
        plotter.add_axes(color='white')
        gl.addWidget(plotter.interactor, stretch=1)
        self.viewer_layout.addWidget(card, row, col)
        return plotter

    @staticmethod
    def set_viewer_title(plotter, title):
        """Change the card title of a viewer made by :meth:`add_viewer`."""
        lbl = getattr(plotter, "_tevar_title", None)
        if lbl is not None:
            lbl.setText(title.upper())
            lbl.setToolTip(title)

    def add_param_label(self, text, bold=False):
        """Section title (``bold``) or wrapped explanatory text."""
        lbl = QtWidgets.QLabel(text)
        lbl.setWordWrap(True)
        if bold:
            lbl.setObjectName("sectionTitle")
            lbl.setText(text.upper())
        elif len(text) <= 70 and "<" not in text:
            # short plain lines are the sub-headings of a section
            lbl.setObjectName("subTitle")
        else:
            lbl.setProperty("role", "hint")
        self.params_layout.addWidget(lbl)
        return lbl

    def add_param_field(self, label, default, kind="float", tooltip="",
                        var=""):
        """Labelled numeric/text field.

        ``var`` is the name of the code variable or configuration key the
        field feeds (e.g. ``n_circ``): it is appended to the tooltip, so that
        a label written for people still leads to the variable. The full
        label -> variable table is docs/GUI_LABELS.md.
        """
        tooltip = _with_var(tooltip, var)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        lbl = QtWidgets.QLabel(label)
        lbl.setMinimumWidth(150)
        row.addWidget(lbl)
        if kind == "int":
            w = QtWidgets.QSpinBox()
            w.setRange(1, 1_000_000)
            w.setValue(int(default))
        elif kind == "float":
            # same decimals as before: only the displayed text is shorter
            w = gui_theme.CleanDoubleSpinBox()
            w.setRange(-1e9, 1e9)
            w.setDecimals(4)
            w.setValue(float(default))
        elif kind == "path":
            w = QtWidgets.QLineEdit(str(default))
        else:
            w = QtWidgets.QLineEdit(str(default))
        if tooltip:
            w.setToolTip(tooltip)
            lbl.setToolTip(tooltip)
        row.addWidget(w, stretch=1)
        container = QtWidgets.QWidget()
        container.setLayout(row)
        self.params_layout.addWidget(container)
        return w

    def add_stacked_row(self, label, *widgets):
        """Label on its own line, ``widgets`` on a full-width line below it.

        For menus whose items are phrases, not numbers: beside a 24-character
        label the field column is ~130 px wide and the pathology and device
        menus showed "Dissection — Aorta, TL, F" and "— choose a devic"
        (GUI review, 2026-12-17). The first widget stretches, the others (a
        "…" button) keep their size.
        """
        box = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        lbl = QtWidgets.QLabel(label)
        col.addWidget(lbl)
        line = QtWidgets.QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        for i, w in enumerate(widgets):
            line.addWidget(w, stretch=1 if i == 0 else 0)
        col.addLayout(line)
        self.params_layout.addWidget(box)
        return lbl

    def add_param_path(self, label, default, tooltip="", var=""):
        """Labelled path field with a file picker; ``var`` as in
        ``add_param_field``."""
        tooltip = _with_var(tooltip, var)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        lbl = QtWidgets.QLabel(label)
        lbl.setMinimumWidth(150)
        row.addWidget(lbl)
        w = QtWidgets.QLineEdit(str(default))
        if tooltip:
            w.setToolTip(tooltip)
            lbl.setToolTip(tooltip)
        row.addWidget(w, stretch=1)
        btn = QtWidgets.QPushButton("…")
        btn.setMaximumWidth(28)
        def pick():
            f, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, f"Select {label}", "",
                "All (*.*);;"
                "Geometry (*.stl *.vtp *.vtu *.vtk *.ply *.obj);;"
                "VTP (*.vtp);;VTU (*.vtu);;INP (*.inp);;Fortran (*.f *.for)"
            )
            if f:
                w.setText(f)
        btn.clicked.connect(pick)
        row.addWidget(btn)
        container = QtWidgets.QWidget()
        container.setLayout(row)
        self.params_layout.addWidget(container)
        return w

    def add_button(self, text, callback, primary=False):
        btn = QtWidgets.QPushButton(text)
        btn.setCursor(Qt.PointingHandCursor)
        if primary:
            btn.setProperty("primary", True)   # styled in gui_theme
        btn.clicked.connect(callback)
        self.params_layout.addWidget(btn)
        return btn

    def add_separator(self):
        line = QtWidgets.QFrame()
        line.setObjectName("separator")
        line.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.params_layout.addWidget(line)

    def is_busy(self):
        """True while a worker started by this tab is still running."""
        return any(w.isRunning() for w in self._workers)

    def run_in_thread(self, func, args=(), kwargs=None, on_done=None):
        """Run ``func`` in a worker thread, streaming its output to the log.

        Only one worker per tab: the preprocess modules share module-level
        ``CFG`` dicts, so two steps at once would overwrite each other's
        configuration, and the single ``self.worker`` attribute used to be
        overwritten, destroying a running QThread (Qt aborts the process on
        that. Returns True if started. If refused, the message goes to the log
        and ``on_done(False, "")`` is called, because the callers disable their
        button before starting and rely on ``on_done`` to re-enable it.
        """
        if self.is_busy():
            self.log("Another task of this tab is still running: wait for "
                     "it to finish.")
            if on_done:
                on_done(False, "")
            return False
        worker = WorkerThread(func, args, kwargs or {})
        worker.log_signal.connect(self.log)
        failed = getattr(self, "task_failed", None)  # absent on test stubs
        if failed is not None:
            worker.error_signal.connect(failed.emit)
        if on_done:
            worker.done_signal.connect(on_done)
        # keep a reference until the thread has really finished
        self._workers.append(worker)
        worker.finished.connect(lambda w=worker: self._workers.remove(w)
                                if w in self._workers else None)
        worker.finished.connect(worker.deleteLater)
        self.worker = worker
        worker.start()
        return True


# ═════════════════════════════════════════════════════════════════════════════
# TAB 0: CASE (STL folder + device + automatic check)
# ═════════════════════════════════════════════════════════════════════════════

class CaseTab(TabBase):
    """
    Pipeline entry point: pick the FOLDER with the case STLs and the
    DEVICE .inp file. The four roles (aorta, flap, true lumen, false lumen)
    are recognised automatically and can still be overridden by hand.

    The full run also starts from here: the manual preprocessing (tab 2) is
    only for debugging or exceptional cases.
    """

    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._case = None
        self._build_params()
        self._build_viewers()
        # align role visibility and app_state with the default pathology
        # (dissection) right away, without triggering a scan
        self.app_state['pathology'] = self.pathology()
        self._on_pathology_changed()

    def _build_params(self):
        self.add_param_label("CASE — pathology, patient folder, device",
                             bold=True)
        self.add_separator()

        # The pathology decides which roles exist: in the aneurysm the vessel
        # has a single lumen, so flap, true and false lumen must be neither
        # searched for nor reported as missing.
        self.pathology_w = QtWidgets.QComboBox()
        self.pathology_w.addItem("Dissection — Aorta, TL, FLAP",
                                 "dissection")
        self.pathology_w.addItem("Aneurysm — Aorta only", "aneurysm")
        self.pathology_w.currentIndexChanged.connect(self._on_pathology_changed)
        self.add_stacked_row("Pathology:", self.pathology_w)

        self.add_param_label(
            "In the patient folder the files are named <b>Aorta.stl</b>, "
            "<b>TL.vtp</b>, <b>FL.vtp</b>, <b>FLAP.vtp</b> — for the aneurysm "
            "only <b>Aorta.stl</b>. With those names recognition is exact; "
            "other names go through scoring and can be corrected by hand.")
        self.add_separator()

        # Known cases: patients and baseline study cases (the pig, the phantoms).
        # Cases live in arbitrary folders outside the code, on purpose; the
        # registry saves digging them out with the picker every time.
        row_c = QtWidgets.QHBoxLayout()
        lbl_c = QtWidgets.QLabel("Registered cases:")
        lbl_c.setMinimumWidth(150)
        row_c.addWidget(lbl_c)
        self.known_combo = QtWidgets.QComboBox()
        self.known_combo.activated.connect(self._on_known_case)
        row_c.addWidget(self.known_combo, stretch=1)
        cont_c = QtWidgets.QWidget()
        cont_c.setLayout(row_c)
        self.params_layout.addWidget(cont_c)

        row_b = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Register current case")
        b_add.clicked.connect(self._on_register_case)
        b_del = QtWidgets.QPushButton("Forget")
        b_del.setMaximumWidth(90)
        b_del.clicked.connect(self._on_forget_case)
        row_b.addWidget(b_add, stretch=1)
        row_b.addWidget(b_del)
        cont_b = QtWidgets.QWidget()
        cont_b.setLayout(row_b)
        self.params_layout.addWidget(cont_b)
        self._reload_known_cases()

        row = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel("Patient folder:")
        lbl.setMinimumWidth(150)
        row.addWidget(lbl)
        self.case_dir_w = QtWidgets.QLineEdit("")
        _tip(self.case_dir_w, "Folder with Aorta.stl, TL, FL, FLAP (.stl or "
             ".vtp); output/ and run/ are written inside it", "case_dir")
        row.addWidget(self.case_dir_w, stretch=1)
        btn = QtWidgets.QPushButton("…")
        btn.setMaximumWidth(28)
        btn.clicked.connect(self._pick_dir)
        row.addWidget(btn)
        cont = QtWidgets.QWidget()
        cont.setLayout(row)
        self.params_layout.addWidget(cont)

        self.btn_scan = self.add_button("Recognise case files", self._on_scan)

        self.add_separator()
        self.roles_hdr = self.add_param_label("Case surfaces (recognised, editable)")
        self.role_w = {}
        for role, label in (("aorta", "Aortic wall:"), ("flap", "Flap:"),
                            ("true_lumen", "True lumen (TL):"),
                            ("false_lumen", "False lumen (FL):")):
            self.role_w[role] = self.add_param_path(
                label, "", var=f"roles['{role}']")

        self.add_separator()
        # The device is NOT a patient file: it is an entry of the library of
        # pre-crimped endografts (OTS_devices_Library/Endograft_Precrimp),
        # built once per device and reused on every case. Here you pick it
        # from the menu instead of hunting for the right three .inp files.
        self.add_param_label("Endograft — device library")
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.activated.connect(self._on_device_chosen)
        btn_d = QtWidgets.QPushButton("…")
        btn_d.setMaximumWidth(28)
        btn_d.setToolTip("Choose the folder of a library entry")
        btn_d.clicked.connect(self._pick_device_dir)
        self.add_stacked_row("Device:", self.device_combo, btn_d)
        self.device_info_w = QtWidgets.QLabel("—")
        self.device_info_w.setWordWrap(True)
        self.params_layout.addWidget(self.device_info_w)
        # Which state the deck starts from. The library's crimped device carries
        # only coordinates, not the nitinol prestress: see
        # case_pipeline.device_cfg. The default is the expanded one, i.e. the
        # deck of the completed runs (Crimp in the deck, then release).
        self.device_mode_w = QtWidgets.QComboBox()
        self.device_mode_w.addItem("expanded — crimping in the deck (prestress)",
                                   "expanded")
        self.device_mode_w.addItem("already crimped — stage A (no prestress)",
                                   "crimped")
        _tip(self.device_mode_w, var="device_mode")
        self.add_stacked_row("Device initial state:", self.device_mode_w)
        self._device_entry = None
        self._reload_devices()

        self.add_separator()
        self.cl_hdr = self.add_param_label(
            "True-lumen centerline — optional: if left empty, the Geometry "
            "section below computes it from the surfaces above.")
        self.cl_w = self.add_param_path("Centerline (.vtp):", "",
                                        var="centerline_tl")
        self.cl_info_w = QtWidgets.QLabel("—")
        self.cl_info_w.setWordWrap(True)
        self.params_layout.addWidget(self.cl_info_w)

        self.add_separator()
        self.btn_check = self.add_button("Check required files",
                                         self._on_check, primary=True)
        self.params_layout.addStretch(1)

    def _build_viewers(self):
        self.view_case = self.add_viewer(0, 0, "Case surfaces")

    # ------------------------------------------------------------------ #
    def _pick_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select the folder with the case STLs",
            self.case_dir_w.text() or "")
        if d:
            self.case_dir_w.setText(d)
            self._on_scan()

    def pathology(self):
        return self.pathology_w.currentData()

    # ------------------------------------------------------------------ #
    # device library
    # ------------------------------------------------------------------ #
    def _reload_devices(self, extra=None):
        """Fill the menu with the library entries, the shipped examples (plus ``extra``)."""
        from pipeline import device_library as dl
        from pipeline import paths
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self.device_combo.addItem("— choose a device —", None)
        root = paths.device_library_root()
        # The example devices of examples/devices are always offered: without a
        # library in .env (a fresh clone) they were the only ready devices and
        # the menu still came up empty.
        examples = dl.list_entries(paths.CODE_DIR / "examples" / "devices")
        entries = (dl.list_entries(root) if root else []) + examples
        for e in entries:
            label = f"{e.folder.name}  [example]" if e in examples else e.label
            self.device_combo.addItem(label if e.ok else f"{label}  (!)",
                                      str(e.folder))
        if extra and all(str(extra) != self.device_combo.itemData(i)
                         for i in range(self.device_combo.count())):
            self.device_combo.addItem(f"{Path(extra).name}  (outside library)",
                                      str(extra))
        self.device_combo.blockSignals(False)
        if not entries and not extra:
            self.device_info_w.setText(
                "No library entry found"
                + (f" in {root}" if root else " (TEVAR_DEVICE_LIBRARY not "
                                              "set in .env)")
                + ", and no example in examples/devices. Pick an entry folder "
                  "(with device.json) with the … button.")

    def _pick_device_dir(self):
        from pipeline import paths
        root = paths.device_library_root()
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Library entry folder (with device.json)",
            str(root) if root else "")
        if not d:
            return
        self._reload_devices(extra=d)
        i = self.device_combo.findData(d)
        if i >= 0:
            self.device_combo.setCurrentIndex(i)
        self._on_device_chosen(self.device_combo.currentIndex())

    def _on_device_chosen(self, index):
        folder = self.device_combo.itemData(index)
        if not folder:
            self._device_entry = None
            self.device_info_w.setText("—")
            return
        from pipeline import device_library as dl
        entry = dl.load_entry(folder)
        self._device_entry = entry
        self._describe_device_entry(entry)

    def _describe_device_entry(self, entry):
        """Summary of the entry: this is where problems show up, not downstream."""
        if entry is None:
            self.device_info_w.setText("—")
            return
        m = entry.manifest
        if not entry.ok:
            self.device_info_w.setText("ENTRY NOT USABLE:\n  "
                                       + "\n  ".join(entry.problems))
            for p in entry.problems:
                self.log(f"  device: {p}")
            return
        prov = m.get("provenance") or {}
        txt = (f"{entry.label}\nPart {m.get('part_name')}, "
               f"{'with graft' if m.get('has_graft') else 'wire only'}, "
               f"L {m.get('length_mm', 0):.1f} mm"
               + (f", {m['n_nodes']} nodes" if m.get("n_nodes") else "") + "\n"
               f"crimped to r {m.get('crimped_radius_mm', 0):.2f} mm "
               f"(nominal {m.get('nominal_radius_mm', 0):.2f} mm)"
               + (f"\npre-crimped on {prov.get('date')}" if prov.get("date") else ""))
        self.device_info_w.setText(txt)
        self.log(f"  device: {entry.label}")

    # ------------------------------------------------------------------ #
    # registry of known cases
    # ------------------------------------------------------------------ #
    def _reload_known_cases(self):
        from pipeline import case_registry as cr
        self.known_combo.blockSignals(True)
        self.known_combo.clear()
        self.known_combo.addItem("— choose a case —", None)
        for c in cr.load():
            self.known_combo.addItem(cr.describe(c), c)
        self.known_combo.blockSignals(False)

    def _on_known_case(self, index):
        case = self.known_combo.itemData(index)
        if not case:
            return
        if not Path(case["dir"]).is_dir():
            self.log(f"Folder not found: {case['dir']}")
            return
        # the case pathology wins over the one selected by hand: it is a
        # property of the patient, not an operator preference
        i = self.pathology_w.findData(case["pathology"])
        if i >= 0 and i != self.pathology_w.currentIndex():
            self.pathology_w.setCurrentIndex(i)   # already triggers the scan
            self.case_dir_w.setText(case["dir"])
            self._on_scan()
        else:
            self.case_dir_w.setText(case["dir"])
            self._on_scan()
        self.log(f"Case: {case['name']} ({case['pathology']})")

    def _on_register_case(self):
        from pipeline import case_registry as cr
        d = self.case_dir_w.text().strip()
        if not d or not Path(d).is_dir():
            self.log("No folder to register.")
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Register case", "Case name:",
            text=Path(d).name)
        if not ok or not name.strip():
            return
        kind, ok = QtWidgets.QInputDialog.getItem(
            self, "Register case", "Type:",
            ["patient", "baseline study case"], 0, False)
        if not ok:
            return
        cr.add(name.strip(), d, pathology=self.pathology(),
               kind="study" if kind.startswith("baseline") else "patient")
        self._reload_known_cases()
        self.log(f"Registered: {name.strip()} → {d}")

    def _on_forget_case(self):
        from pipeline import case_registry as cr
        case = self.known_combo.currentData()
        if not case:
            self.log("Choose a case from the menu first.")
            return
        cr.remove(case["dir"])
        self._reload_known_cases()
        self.log(f"Removed from registry: {case['name']} "
                 f"(the folder on disk was not touched)")

    def _on_pathology_changed(self):
        """Show only the roles the pathology provides for.

        In the aneurysm flap, true and false lumen do not exist: leaving them
        on the page would invite filling them in, and the validator would
        ignore them anyway. Hiding them is more honest than disabling them.
        """
        from pipeline import case_inputs as ci
        wanted = ci.ROLES_BY_PATHOLOGY[self.pathology()]
        for role, w in self.role_w.items():
            visible = role in wanted
            cont = w.parentWidget()
            if cont is not None:
                cont.setVisible(visible)
            if not visible:
                w.setText("")
        self.app_state['pathology'] = self.pathology()
        # the true-lumen centerline only makes sense in the dissection; in the
        # aneurysm the reference curve is that of the aorta itself
        self.cl_hdr.setText(
            "True-lumen centerline — optional: if left empty, the Geometry "
            "section below computes it from the surfaces above."
            if self.pathology() == "dissection" else
            "Aortic centerline — optional: if left empty, the Geometry "
            "section below computes it from Aorta.stl.")
        self.log(f"Pathology: {self.pathology()}")
        if self.case_dir_w.text().strip():
            self._on_scan()

    def _on_scan(self):
        from pipeline import case_inputs as ci
        d = self.case_dir_w.text().strip()
        if not d or not Path(d).is_dir():
            self.log(f"Invalid folder: {d!r}")
            return
        try:
            case = ci.scan_case_dir(d, pathology=self.pathology())
        except Exception as e:
            self.log(f"Scan error: {e}")
            return
        self._case = case
        self.app_state['case'] = case
        self.app_state['pathology'] = case["pathology"]
        self.app_state['case_dir'] = case["dir"]
        for line in ci.describe(case).splitlines():
            self.log(line)
        for role, w in self.role_w.items():
            w.setText(case["roles"].get(role) or "")
        # The .inp files found in the patient folder are NO longer offered as
        # the device: the device comes from the pre-crimped library, and a
        # case .inp (often a vessel mesh or an old stent) ended up selected
        # merely because it was there.
        if case["devices"]:
            self.log(f"  ({len(case['devices'])} .inp in the case folder, "
                     "ignored: the device is chosen from the library)")
        self._render_case()

    def _render_case(self):
        colors = {"aorta": "salmon", "flap": "gold",
                  "true_lumen": "deepskyblue", "false_lumen": "mediumpurple"}
        try:
            self.view_case.clear()
            n = 0
            for role, w in self.role_w.items():
                p = w.text().strip()
                if not p or not Path(p).exists():
                    continue
                m = pv.read(p)
                self.view_case.add_mesh(m, color=colors[role],
                                        opacity=0.45 if role == "aorta" else 0.9,
                                        show_edges=False, label=role)
                n += 1
            if n:
                self.view_case.add_legend()
                self.view_case.reset_camera()
            self.view_case.add_axes(color='white')
        except Exception as e:
            self.log(f"  Rendering error: {e}")

    def _on_check(self):
        """Automatic check of the required files (NEW_TASK spec)."""
        from pipeline import case_inputs as ci
        case = self._case or {"roles": {}, "surfaces": [], "devices": [],
                              "notes": [], "dir": self.case_dir_w.text()}
        case = dict(case)
        case["pathology"] = self.pathology()
        wanted = ci.ROLES_BY_PATHOLOGY[case["pathology"]]
        case["roles"] = {r: (w.text().strip() or None)
                         for r, w in self.role_w.items() if r in wanted}
        from pipeline import case_pipeline as cp
        entry = self._device_entry
        dcfg = (cp.device_cfg(entry, self.device_mode_w.currentData())
                if (entry and entry.ok) else {})
        device = dcfg.get("device_inp")
        ok, problems, warnings = ci.validate_case(case, device)
        if entry is not None and not entry.ok:
            problems += [f"device: {p}" for p in entry.problems]
            ok = False

        # The centerline is no longer an input requirement: since 2026-09-11
        # tab 1 Geometry computes it from the surfaces. If present it is used
        # right away, if missing it is only reported — blocking here would mean
        # bringing back the manual preprocessing that tab 1 was created to remove.
        cl = self.cl_w.text().strip()
        if cl and not Path(cl).exists():
            problems.append(f"centerline given but not found: {cl!r}")
            ok = False
        elif not cl:
            warnings.append("centerline not given: it will be computed in "
                            "the Geometry section")

        for w_ in warnings:
            self.log(f"  warning: {w_}")
        for p in problems:
            self.log(f"  MISSING: {p}")

        if ok:
            self._describe_device_entry(entry)
            # NOMINAL dimensions (expanded device): those are what the landing
            # zone must accommodate. Measuring them on the crimped device would
            # give a delivery-profile radius and a randomly sized landing zone.
            self._describe_device(str(entry.expanded))
            if cl:
                self._describe_centerline(cl)
            self.app_state.update(case_roles=case["roles"], device_inp=device,
                                  device_entry=str(entry.folder),
                                  device_cfg=dcfg,
                                  centerline_tl=(cl or None),
                                  pathology=case["pathology"])
            self.log("Check passed: now generate the geometry (Geometry "
                     "section below)."
                     if not cl else
                     "Check passed: the case is ready for deployment.")
        else:
            self.log("Check NOT passed: provide the missing files.")
        self._render_case()
        return ok

    def _describe_device(self, device):
        """Measure the EXPANDED device and store its dimensions in app_state."""
        try:
            from pipeline import device_inp as dv
            d = dv.device_dimensions(device)
            self.log(f"  nominal dimensions: Part {d['part_name']} — "
                     f"D {d['diameter']:.2f} mm, L {d['length']:.2f} mm")
            self.app_state['device_dims'] = d
        except Exception as e:
            self.log(f"  device not measurable: {e}")

    def _describe_centerline(self, cl):
        try:
            from pipeline import lz_geometry as lzg
            pts, rad = lzg.load_centerline_with_radii(cl)
            if rad is None:
                self.cl_info_w.setText(
                    "WARNING: no radius (MaximumInscribedSphereRadius): "
                    "cannot decide standard/reduced case.")
                self.log("  centerline WITHOUT lumen radii")
                return
            txt = (f"{len(pts)} points, L {lzg.arclength(pts)[-1]:.1f} mm, "
                   f"D {2 * rad.min():.2f}–{2 * rad.max():.2f} mm")
            self.cl_info_w.setText(txt)
            self.log(f"  centerline: {txt}")
        except Exception as e:
            self.cl_info_w.setText(f"unreadable: {e}")
            self.log(f"  centerline unreadable: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 0: CASE + GEOMETRY (a single tab: folder -> roles -> seeds -> .vtp)
# ═════════════════════════════════════════════════════════════════════════════

class CaseGeometryTab(CaseTab):
    """From the patient folder to the ``.vtp`` files the Preprocess expects.

    **Why a single tab.** There used to be two: "Case" recognised the files in
    the folder, "Geometry" asked for them again in its own path field. Two
    tabs to pick the same files, with the second able to point somewhere else
    than the first without anything flagging it. Here the surface being worked
    on **is the role's one**, read from the recognised fields above: there is
    no second place to choose it, so they cannot diverge.

    The gesture this tab replaces is opening VMTK and clicking the two seeds
    on the surface: the two points are picked in the viewport next to it, and
    ``pipeline.geom_frontend`` does the rest.

    Division of labour (measured, see ``docs/GEOM_FRONTEND.md``): the
    **centerlines** are computed by VMTK in a subprocess, because the pyvista
    fallback on the true lumen is off by 1.8 mm median and underestimates the
    radius by half a millimetre, and on the flap by more than 6 mm; the
    **sections** are cut by pyvista along the VMTK curve.

    The flap sections are NOT generated here: they depend on
    ``aorta_hex.inp``, which is created halfway through the Preprocess. See the
    button of the same name in tab 1.
    """

    outputs_ready = pyqtSignal(dict)   # -> the Preprocess pre-fills its fields

    #: Surfaces on which computing a centerline makes sense. The false lumen
    #: is not here: it serves the cross-check of the TL/FL classification, not
    #: as a curve.
    GEOM_ROLES = (("aorta", "Aorta (wall)"),
                  ("true_lumen", "True lumen"),
                  ("flap", "Flap"))

    def __init__(self, app_state, parent=None):
        self._seeds = {}          # role -> [source_point, target_point]
        self._picking = False
        self._surface = None      # mesh of the displayed surface
        self._produced = {}
        super().__init__(app_state, parent)

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def _build_params(self):
        super()._build_params()          # pathology, folder, roles, device
        self._build_geometry_params()

    def _build_geometry_params(self):
        self.add_separator()
        self.add_param_label("GEOMETRY — centerline and sections", bold=True)
        self.add_param_label(
            "Work is done on the surface of the role chosen below: it is the "
            "one recognised above, no other is chosen. Two seeds per surface "
            "are needed, proximal and distal — the same two points that are "
            "clicked in VMTK.")

        row = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel("Surface to process:")
        lbl.setMinimumWidth(150)
        row.addWidget(lbl)
        self.geom_role_combo = QtWidgets.QComboBox()
        self.geom_role_combo.currentIndexChanged.connect(self._on_geom_role_changed)
        row.addWidget(self.geom_role_combo, stretch=1)
        cont = QtWidgets.QWidget()
        cont.setLayout(row)
        self.params_layout.addWidget(cont)

        self.surface_info_w = QtWidgets.QLabel("—")
        self.surface_info_w.setWordWrap(True)
        self.params_layout.addWidget(self.surface_info_w)

        self.seed_lbl = QtWidgets.QLabel("no seeds")
        self.seed_lbl.setWordWrap(True)
        self.seed_lbl.setProperty("role", "ok")
        self.params_layout.addWidget(self.seed_lbl)

        self.btn_pick = self.add_button("Pick seeds (click on the surface)",
                                        self._on_toggle_picking)
        self.btn_clear = self.add_button("Clear seeds of this surface",
                                         self._on_clear_seeds)

        self.add_separator()
        self.add_param_label("Centerline (VMTK)")
        self.step_w = self.add_param_field(
            "Centerline point spacing (mm):", 1.0,
            tooltip="vmtkCenterlineResampling -length. 1.0 is the value used "
                    "in the historical vmtk_pipeline.py.",
            var="resampling_step_mm")
        self.smooth_w = QtWidgets.QCheckBox("Smooth the centerline (VMTK)")
        _tip(self.smooth_w, "vmtkCenterlineSmoothing", "smoothing")
        self.smooth_w.setChecked(True)
        self.params_layout.addWidget(self.smooth_w)

        self.add_param_label("Cross-sections (pyvista)")
        self.nsec_w = self.add_param_field(
            "Number of cross-sections:", 200, "int", var="n_sections")
        self.ncirc_w = self.add_param_field(
            "Points per cross-section:", 64, "int",
            tooltip="Must match 'Nodes around the circumference' of the "
                    "aortic wall mesh (step 1).",
            var="n_circ")

        self.add_separator()
        self.out_dir_w = self.add_param_path(
            "Geometry output folder:", "", var="geom_dir")
        self.vmtk_w = self.add_param_path(
            "VMTK Python interpreter (empty = auto):", "",
            tooltip="python.exe of the separate VMTK environment; empty = "
                    "VMTK_PYTHON from the environment or the .env",
            var="vmtk_python")

        self.add_separator()
        self.btn_cl = self.add_button("Compute the centerline of this surface",
                                      self._on_centerline)
        self.btn_sec = self.add_button("Cut the cross-sections of this surface",
                                       self._on_sections)
        self.btn_all = self.add_button("Generate the whole case geometry",
                                       self._on_build_all, primary=True)
        self.add_separator()
        self.btn_full_case = self.add_button(
            "▶ Generate the full case (geometry → mesh → .inp)",
            self._on_full_case, primary=True)
        self.params_layout.addStretch(1)

    def _build_viewers(self):
        self.view_case = self.add_viewer(0, 0, "Case surfaces + seeds")
        self.view_cl = self.add_viewer(0, 1, "Centerline (colour = inscribed radius)")

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    def _role(self):
        return self.geom_role_combo.currentData()

    def _surface_path(self):
        """Path of the surface being worked on.

        Single source: the role field recognised above. No second field to
        fill in, no chance of divergence.
        """
        role = self._role()
        if not role:
            return ""
        w = self.role_w.get(role)
        return w.text().strip() if w else ""

    def _cfg(self):
        return dict(
            resampling_step_mm=float(self.step_w.value()),
            smoothing=bool(self.smooth_w.isChecked()),
            n_sections=int(self.nsec_w.value()),
            n_circ=int(self.ncirc_w.value()),
            vmtk_python=(self.vmtk_w.text().strip() or None),
        )

    def _out_dir(self):
        d = self.out_dir_w.text().strip()
        if not d:
            case_dir = self.app_state.get('case_dir') or self.case_dir_w.text().strip()
            if not case_dir:
                raise RuntimeError(
                    "No output folder and no case: choose the patient folder "
                    "first.")
            d = str(Path(case_dir) / "output" / "geom")
            self.out_dir_w.setText(d)
        p = Path(d)
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------ #
    # reactions to case changes
    # ------------------------------------------------------------------ #
    def _refresh_geom_roles(self):
        """The menu holds the pathology roles that have a file.

        A role without a file in the menu would be a trap: you select it,
        press Centerline, and only then find out there is nothing to work on.
        """
        from pipeline import case_inputs as ci
        pathology = self.pathology()
        wanted = ci.ROLES_BY_PATHOLOGY.get(pathology, ci.ROLES)
        current = self._role()
        self.geom_role_combo.blockSignals(True)
        self.geom_role_combo.clear()
        for key, label in self.GEOM_ROLES:
            if key not in wanted:
                continue
            w = self.role_w.get(key)
            has = bool(w and w.text().strip())
            self.geom_role_combo.addItem(
                label if has else f"{label}  (file missing)", key)
        idx = self.geom_role_combo.findData(current)
        self.geom_role_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.geom_role_combo.blockSignals(False)
        self._on_geom_role_changed()

    def _on_pathology_changed(self):
        super()._on_pathology_changed()
        if hasattr(self, "geom_role_combo"):
            self._refresh_geom_roles()

    def _on_scan(self):
        super()._on_scan()
        case_dir = self.app_state.get('case_dir')
        if case_dir and not self.out_dir_w.text().strip():
            self.out_dir_w.setText(str(Path(case_dir) / "output" / "geom"))
        self._refresh_geom_roles()

    def _on_geom_role_changed(self):
        self._stop_picking()
        path = self._surface_path()
        if not path:
            self.surface_info_w.setText("no file for this role")
            self._surface = None
        elif not Path(path).exists():
            self.surface_info_w.setText(f"file not found: {Path(path).name}")
            self._surface = None
        else:
            try:
                self._surface = pv.read(path)
                self.surface_info_w.setText(
                    f"{Path(path).name} — {self._surface.n_points} points, "
                    f"{self._surface.n_cells} cells")
            except Exception as e:
                self._surface = None
                self.surface_info_w.setText(f"unreadable: {e}")
        self._refresh_seed_label()
        self._render_case()

    def _refresh_seed_label(self):
        pts = self._seeds.get(self._role(), [])
        if not pts:
            self.seed_lbl.setText("seeds: none")
        elif len(pts) == 1:
            self.seed_lbl.setText(
                "seed 1 (proximal): (%.2f, %.2f, %.2f)\nseed 2: —" % tuple(pts[0]))
        else:
            self.seed_lbl.setText(
                "seed 1 (proximal): (%.2f, %.2f, %.2f)\n"
                "seed 2 (distal):   (%.2f, %.2f, %.2f)"
                % (tuple(pts[0]) + tuple(pts[1])))

    # ------------------------------------------------------------------ #
    # viewport: case surfaces, highlighting the one being worked on
    # ------------------------------------------------------------------ #
    def _render_case(self):
        colors = {"aorta": "salmon", "flap": "gold",
                  "true_lumen": "deepskyblue", "false_lumen": "mediumpurple"}
        active = self._role()
        try:
            self.view_case.clear()
            n = 0
            for role, w in self.role_w.items():
                p = w.text().strip()
                if not p or not Path(p).exists():
                    continue
                m = pv.read(p)
                # the active surface is opaque, the others are context: they
                # help orientation, but the seeds go on the former
                is_active = (role == active)
                self.view_case.add_mesh(
                    m, color=colors.get(role, "white"),
                    opacity=0.9 if is_active else 0.15,
                    show_edges=False, label=role)
                n += 1
            for i, pt in enumerate(self._seeds.get(active, [])):
                self.view_case.add_mesh(
                    pv.Sphere(radius=2.0, center=pt),
                    color="lime" if i == 0 else "deepskyblue")
            if n:
                self.view_case.reset_camera()
            self.view_case.add_axes(color='white')
        except Exception as e:
            self.log(f"  Rendering error: {e}")

    # ------------------------------------------------------------------ #
    # seed picking
    # ------------------------------------------------------------------ #
    def _on_toggle_picking(self):
        if self._surface is None:
            self.log("No surface to click on: check the role.")
            return
        role = self._role()
        if self._picking:
            self._stop_picking()
            return
        self._seeds.setdefault(role, [])
        if len(self._seeds[role]) >= 2:
            self.log("There are already two seeds: clear them before picking again.")
            return
        try:
            self.view_case.enable_surface_point_picking(
                callback=self._on_pick, show_point=True, left_clicking=True,
                show_message=False)
        except Exception as e:
            self.log(f"Picking not available: {e}")
            return
        self._picking = True
        self.btn_pick.setText("End selection")
        self.log(f"[{role}] click the PROXIMAL seed, then the DISTAL one.")

    def _stop_picking(self):
        if not getattr(self, "_picking", False):
            return
        try:
            self.view_case.disable_picking()
        except Exception:
            pass
        self._picking = False
        self.btn_pick.setText("Pick seeds (click on the surface)")

    def _on_pick(self, point, *args):
        role = self._role()
        pts = self._seeds.setdefault(role, [])
        if len(pts) >= 2:
            return
        p = np.asarray(point, dtype=float).ravel()[:3]
        pts.append(p)
        self.log("  seed %d: (%.3f, %.3f, %.3f)" % (len(pts), p[0], p[1], p[2]))
        self._refresh_seed_label()
        self._render_case()
        if len(pts) >= 2:
            self._stop_picking()
            self.log(f"[{role}] two seeds picked: you can compute the centerline.")

    def _on_clear_seeds(self):
        self._seeds.pop(self._role(), None)
        self._refresh_seed_label()
        self._render_case()
        self.log("Seeds cleared.")

    # ------------------------------------------------------------------ #
    # actions
    # ------------------------------------------------------------------ #
    def _require(self, role):
        """(path, seeds) of the role, or None with a message in the log."""
        w = self.role_w.get(role)
        path = w.text().strip() if w else ""
        if not path or not Path(path).exists():
            self.log(f"[{role}] no file: choose it in the role field.")
            return None
        pts = self._seeds.get(role, [])
        if len(pts) < 2:
            self.log(f"[{role}] two seeds needed: pick them in the viewport.")
            return None
        return path, pts

    def _on_centerline(self):
        role = self._role()
        got = self._require(role)
        if got is None:
            return
        path, pts = got
        out = self._out_dir() / f"{role}_CL.vtp"
        cfg = self._cfg()

        def work():
            from pipeline import geom_frontend as gf
            gf.centerline_of(path, out, pts[0], pts[1], cfg=cfg, log=print)

        self.log(f"[{role}] VMTK centerline… (30-60 s on a dense surface)")
        self._set_busy(True)
        self.run_in_thread(work, on_done=lambda ok, _:
                           self._on_cl_done(ok, role, out))

    def _on_cl_done(self, ok, role, out):
        self._set_busy(False)
        if not ok:
            self.log("Centerline FAILED — see the error above.")
            return
        self._produced[f"{role}_centerline"] = str(out)
        self.log(f"[{role}] written {out}")
        self._render_centerline(out)
        self._emit_outputs()

    def _render_centerline(self, path):
        try:
            m = pv.read(str(path))
            v = self.view_cl
            v.clear()
            key = "MaximumInscribedSphereRadius"
            if key in m.point_data:
                v.add_mesh(m, scalars=key, line_width=4,
                           render_lines_as_tubes=True, cmap="viridis")
            else:
                v.add_mesh(m, color="cyan", line_width=4,
                           render_lines_as_tubes=True)
            if self._surface is not None:
                v.add_mesh(self._surface, color="gray", opacity=0.15)
            v.reset_camera()
            v.add_axes(color="white")
        except Exception as e:
            self.log(f"Centerline preview failed: {e}")

    def _on_sections(self):
        role = self._role()
        got = self._require(role)
        if got is None:
            return
        path, _ = got
        cl = self._produced.get(f"{role}_centerline")
        if not cl:
            self.log("Compute the centerline of this surface first.")
            return
        out_name = "ALL_section_raw.vtp" if role == "aorta" \
            else f"{role}_sections.vtp"
        out = self._out_dir() / out_name
        cfg = self._cfg()

        def work():
            from pipeline import geom_frontend as gf
            gf.sections_along_centerline(path, cl, out, cfg=cfg, log=print)

        self.log(f"[{role}] sections along the centerline…")
        self._set_busy(True)

        def done(ok, _):
            self._set_busy(False)
            if ok:
                self._produced[f"{role}_sections"] = str(out)
                self.log(f"[{role}] written {out}")
                self._emit_outputs()
            else:
                self.log("Sections FAILED — see the error above.")

        self.run_in_thread(work, on_done=done)

    def _on_build_all(self):
        from pipeline import case_inputs as ci
        wanted = [k for k, _ in self.GEOM_ROLES
                  if k in ci.ROLES_BY_PATHOLOGY[self.pathology()]]
        roles, missing_file = {}, []
        for key in wanted:
            w = self.role_w.get(key)
            p = w.text().strip() if w else ""
            if not p or not Path(p).exists():
                missing_file.append(key)
                continue
            roles[key] = p
        if missing_file:
            self.log("No file: " + ", ".join(missing_file))
        if not roles:
            self.log("Nothing to generate.")
            return
        out_dir = self._out_dir()
        cfg = self._cfg()
        # Seeds are optional: where missing, geom_frontend proposes them from
        # the open boundaries of the vessel (aorta, true lumen) and the flap
        # goes through section cutting. Those clicked in the viewport take
        # priority.
        seeds = self._chosen_seeds(roles)

        def work():
            from pipeline import geom_frontend as gf
            res = gf.build_case_geometry(roles, seeds, out_dir, cfg=cfg,
                                         log=print)
            self._produced.update(res)

        self.log("Generating the case geometry… "
                 "(one VMTK centerline per surface, ~30 s each)")
        self._set_busy(True)

        def done(ok, _):
            self._set_busy(False)
            if not ok:
                self.log("Generation FAILED — see the error above.")
                return
            for k, v in sorted(self._produced.items()):
                self.log(f"  {k}: {v}")
            tl = (self._produced.get("true_lumen_centerline")
                  or self._produced.get("aorta_centerline"))
            if tl:
                self._render_centerline(tl)
            self._emit_outputs()

        self.run_in_thread(work, on_done=done)

    def _chosen_seeds(self, roles):
        """Complete seeds (two points) picked by hand for the given roles."""
        return {k: (self._seeds[k][0], self._seeds[k][1])
                for k in roles if len(self._seeds.get(k, [])) >= 2}

    def _on_full_case(self):
        """Folder + device -> run/assembly_final.inp, without other tabs.

        Calls ``pipeline.case_pipeline.run_full_case``: the same sequence as
        tabs 0, 1 and 4, with their defaults. The tabs remain for redoing a
        step by hand or changing its parameters.
        """
        if not self._on_check():
            self.log("Full case not started: complete the check.")
            return
        from pipeline import case_inputs as ci
        wanted = ci.ROLES_BY_PATHOLOGY[self.pathology()]
        roles = {r: w.text().strip() for r, w in self.role_w.items()
                 if r in wanted and w.text().strip()}
        entry = self._device_entry
        mode = self.device_mode_w.currentData()
        case_dir = self.app_state.get('case_dir') or self.case_dir_w.text().strip()
        seeds = self._chosen_seeds(roles)
        deploy = {}
        if self.app_state.get('landing_zone') is not None:
            deploy["landing_zone"] = self.app_state['landing_zone']
        # mass scaling chosen in tab 4 (deployment_core default if never
        # touched): the deck is the same, whichever button writes it
        if self.app_state.get('mass_scaling_dt'):
            deploy["mass_scaling_dt"] = self.app_state['mass_scaling_dt']
        geom_cfg = self._cfg()
        pathology = self.pathology()
        holder = {}

        def work():
            from pipeline import case_pipeline as cp
            holder["res"] = cp.run_full_case(
                case_dir, roles, entry, device_mode=mode, seeds=seeds,
                geom_cfg=geom_cfg, deploy_cfg=deploy, pathology=pathology,
                log=print)

        self.log("FULL CASE: geometry -> mesh -> deploy "
                 "(a few minutes; the log scrolls below)")
        self._set_busy(True)

        def done(ok, _):
            self._set_busy(False)
            if not ok or "res" not in holder:
                self.log("Full case FAILED — see the error above.")
                return
            res = holder["res"]
            geom, pre, dep = res["geometry"], res["preprocess"], res["deploy"]
            self._produced.update({k: v for k, v in geom.items()
                                   if k != "seeds"})
            for k, (a, b) in (geom.get("seeds") or {}).items():
                self._seeds[k] = [np.asarray(a), np.asarray(b)]
            self.app_state.update(
                centerline_tl=geom["true_lumen_centerline"],
                vessel_inp=pre["vessel_inp"], aorta_inp=pre["aorta_inp"],
                flap_inp=pre["flap_inp"], deploy_result=dep)
            self.cl_w.setText(geom["true_lumen_centerline"])
            self._emit_outputs()
            self._render_centerline(geom["true_lumen_centerline"])
            self._refresh_seed_label()
            lz, cr = dep["landing_zone"], dep["crimp"]
            self.log(f"Landing zone: indices {lz['id_start']}->{lz['id_end']}, "
                     f"{lz['seg_length']:.1f} mm, D min TL "
                     f"{lz['min_diameter']:.2f} mm")
            self.log("Step: " + ", ".join(m["name"] for m in dep["steps"])
                     + f"  (crimping r = {cr['r_crimp']:.2f} mm)")
            self.log(f"DECK READY: {dep['outputs']['assembly_inp']}")
            self.log("Check the landing zone (step 3): the automatic one is "
                     "the widest segment, not the clinical one.")

        self.run_in_thread(work, on_done=done)

    def _set_busy(self, busy):
        for b in (self.btn_cl, self.btn_sec, self.btn_all, self.btn_full_case):
            b.setEnabled(not busy)

    def _emit_outputs(self):
        self.app_state['geometry'] = dict(self._produced)
        self.outputs_ready.emit(dict(self._produced))


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2: PREPROCESS (smooth + aorta + flap + merge)
# ═════════════════════════════════════════════════════════════════════════════

class PreprocessTab(TabBase):
    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._build_params()
        self._build_viewers()

    def _build_params(self):
        self.add_param_label("VESSEL MESH — aortic wall + flap", bold=True)
        self.add_separator()

        # Fields deliberately empty: these files belong **to the case**, and
        # since 2026-09-11 they are produced by tab 1 Geometry, which writes
        # them inside the patient folder and fills these fields by itself.
        # Keeping the historical names as defaults would make it look for the
        # pig files next to the code, which after the move is not even where
        # they live any more.
        self.add_param_label(
            "Input — filled by step 0 (Case & geometry), or chosen by hand")
        self.aorta_sections_w = self.add_param_path(
            "Aortic wall cross-sections (.vtp):", "", var="aorta_sections")
        self.flap_sections_w = self.add_param_path(
            "Flap cross-sections (.vtp):", "", var="flap_sections")
        self.flap_centerline_w = self.add_param_path(
            "Flap centerline (.vtp):", "", var="flap_centerline")

        self.add_separator()
        self.add_param_label("Aortic wall mesh (hexahedra)")
        self.n_circ_w  = self.add_param_field(
            "Nodes around the circumference:", 64, "int",
            tooltip="Nodes on each ring of the wall; must match 'Points per "
                    "cross-section' of the geometry (step 0).",
            var="n_circ")
        self.n_wall_w  = self.add_param_field(
            "Elements through the wall thickness:", 4, "int",
            var="n_wall")
        self.wall_w    = self.add_param_field(
            "Wall thickness (mm):", 2.0, var="wall_thickness_mm")
        self.long_density_w = self.add_param_field(
            "Axial density (element rings per mm):", 0.8,
            tooltip="Rings along the vessel = arc length x density (at least "
                    "3 per cross-section).",
            var="long_density")
        self.target_sec_w   = self.add_param_field(
            "Cross-sections kept after smoothing:", 200, "int",
            var="target_n_sections (smoothing), target_input_sec (mesher)")

        self.add_separator()
        self.add_param_label("Merge wall + flap")
        self.merge_tol_w = self.add_param_field(
            "Node merge tolerance (mm):", 0.15,
            tooltip="Flap nodes closer than this to a wall node are merged "
                    "with it.",
            var="merge_tolerance_mm")

        self.add_separator()
        self.add_param_label("True / false lumen classification")
        self.tl_centerline_w = self.add_param_path(
            "True-lumen centerline (.vtp):", "", var="centerline_tl")

        self.add_separator()
        self.add_param_label(
            "Output folder — inside the patient folder, not next to the code")
        self.output_dir_w = self.add_param_path(
            "Output folder:", "", var="output_dir")

        self.add_separator()
        self.btn_smooth = self.add_button("1. Smooth the wall cross-sections",
                                          self._on_smooth)
        self.btn_aorta = self.add_button("2. Aortic wall hex mesh",
                                         self._on_aorta_mesh)
        # Must sit between 2 and 3: the ideal sections snap the lens tips to
        # the inner wall, so they need aorta_hex.inp (step 2); the step-3
        # keypoints are then computed on the sections that come out of here.
        # On the real sections the flap mesher produces 92% of hexes rejected
        # by the Abaqus vol-check, on these 0.45%.
        self.add_param_label("Ideal flap cross-sections")
        self.flap_thick_w = self.add_param_field(
            "Flap thickness (mm):", 2.0,
            tooltip="Maximum thickness, in the body of the flap (lens-shaped "
                    "section, thinner at the tips).",
            var="flap_thickness_mm")
        self.flap_nsec_w = self.add_param_field(
            "Number of flap cross-sections:", 200, "int", var="n_sections")
        self.flap_npts_w = self.add_param_field(
            "Points per flap cross-section:", 84, "int",
            tooltip="Even number: half on each face of the flap.",
            var="n_points_section")
        self.btn_flap_sec = self.add_button(
            "2b. Ideal flap cross-sections (needs step 2)",
            self._on_flap_ideal_sections)

        self.btn_keypoints = self.add_button("3. Auto-detect flap keypoints",
                                             self._on_auto_keypoints)
        # Field to display / edit keypoint indices
        row_kp = QtWidgets.QHBoxLayout()
        lbl_kp = QtWidgets.QLabel("Flap keypoints (indices):")
        lbl_kp.setMinimumWidth(150)
        row_kp.addWidget(lbl_kp)
        self.keypoints_w = QtWidgets.QLineEdit("auto")
        self.keypoints_w.setToolTip(
            "Index list (e.g. 0,30,78,128,...) or 'auto' for automatic "
            "detection\n\nCode: keypoints"
        )
        row_kp.addWidget(self.keypoints_w, stretch=1)
        kp_container = QtWidgets.QWidget()
        kp_container.setLayout(row_kp)
        self.params_layout.addWidget(kp_container)

        self.btn_flap = self.add_button("4. Flap hex mesh",
                                        self._on_flap_mesh)
        self.btn_merge = self.add_button("5. Merge wall + flap",
                                         self._on_merge, primary=True)
        self.btn_classify = self.add_button("6. Classify true / false lumen",
                                            self._on_classify, primary=True)

        self.params_layout.addStretch(1)

    def _build_viewers(self):
        # 4 viewports in a 2×2 grid: raw sections, smooth, aorta+flap, merged
        # The bracket says which surface the viewer shows; it is updated by
        # each step, because viewer 2 also shows the ideal flap sections and
        # viewer 3 the wall alone before the flap exists.
        self.view_raw    = self.add_viewer(
            0, 0, "1. Raw cross-sections (aortic wall)")
        self.view_smooth = self.add_viewer(
            0, 1, "2. Smoothed cross-sections (aortic wall)")
        self.view_aorta  = self.add_viewer(1, 0, "3. Hex mesh (aortic wall)")
        self.view_merge  = self.add_viewer(
            1, 1, "4. Merged vessel (wall + flap, Part AORTA-1)")

    def _on_flap_ideal_sections(self):
        """Ideal flap sections from centerline + inner aorta wall.

        Calls ``user_flap_sections_ideal.build_ideal_sections``, which until
        now was launched by hand from the command line between step 2 and 4.
        Requires ``ParallelTransportNormals`` on the flap centerline: if it is
        missing, the module stops by itself with an explicit message — that is
        why the Geometry tab always computes the VMTK attributes.
        """
        cl = self.flap_centerline_w.text().strip()
        out_dir = Path(self.output_dir_w.text().strip() or "output")
        aorta_inp = out_dir / "aorta_hex.inp"
        if not cl or not Path(cl).exists():
            self.log(f"Flap centerline not found: {cl!r}")
            return
        if not aorta_inp.exists():
            self.log(f"Missing {aorta_inp}: run step 2 first "
                     f"(Aorta hex mesh).")
            return
        out = out_dir / "flap_sections_ideal.vtp"

        from pipeline import user_flap_sections_ideal as ufsi
        cfg = dict(ufsi.CFG)
        cfg.update(
            input_centerline=str(cl),
            input_aorta_inp=str(aorta_inp),
            output_sections=str(out),
            flap_thickness_mm=float(self.flap_thick_w.value()),
            n_sections=int(self.flap_nsec_w.value()),
            n_points_section=int(self.flap_npts_w.value()),
        )

        def work():
            secs, info = ufsi.build_ideal_sections(cfg)
            ufsi.write_vtp_ascii(cfg["output_sections"], secs)
            print("wrote %d sections x %d points -> %s"
                  % (len(secs), len(secs[0]), cfg["output_sections"]))

        self.log("Ideal flap sections…")
        self.btn_flap_sec.setEnabled(False)

        def done(ok, _):
            self.btn_flap_sec.setEnabled(True)
            if not ok:
                self.log("Ideal sections FAILED — see the error above.")
                return
            self.flap_sections_w.setText(str(out))
            self.log(f"flap_sections → {out}")
            self._show_vtp_in(self.view_smooth, str(out), color='gold')
            self.set_viewer_title(self.view_smooth,
                                  "2. Ideal cross-sections (flap)")

        self.run_in_thread(work, on_done=done)

    def prefill_from_geometry(self, produced):
        """Pre-fill the fields with the files just generated by the Geometry tab.

        Only the matching fields, and only those: if the Geometry tab did not
        produce the flap sections (it cannot, they depend on aorta_hex.inp) the
        field stays as it was, without silently clearing it.
        """
        mapping = (
            ("aorta_sections", self.aorta_sections_w),
            ("flap_centerline", self.flap_centerline_w),
            ("true_lumen_centerline", self.tl_centerline_w),
            ("flap_sections", self.flap_sections_w),
        )
        touched = []
        for key, widget in mapping:
            path = produced.get(key)
            if path:
                widget.setText(str(path))
                touched.append(key)
        if touched:
            self.log("From the Geometry tab: " + ", ".join(touched))

        # The preprocess outputs belong to the case, not to the code folder:
        # if the case is known, the output folder points inside it.
        case_dir = self.app_state.get('case_dir')
        if case_dir:
            out = Path(case_dir) / "output"
            if self.output_dir_w.text().strip() != str(out):
                self.output_dir_w.setText(str(out))
                self.log(f"Output folder → {out}")
        if "flap_sections" not in produced:
            self.log("Flap sections not pre-filled: they are generated after "
                     "step 2 (the aorta_hex.inp nodes are needed).")

    def _show_vtp_in(self, viewer, vtp_path, color='cyan'):
        try:
            poly = robust_read_vtp(vtp_path)  # handles binary/zlib .vtp
            viewer.clear()
            viewer.add_mesh(poly, color=color, line_width=1.5,
                            render_lines_as_tubes=True, show_edges=False)
            viewer.reset_camera()
            viewer.add_axes(color='white')
        except Exception as e:
            self.log(f"  Error loading {vtp_path}: {e}")

    def _show_mesh_in(self, viewer, mesh, color='lightblue', show_edges=True):
        viewer.clear()
        viewer.add_mesh(mesh, color=color, show_edges=show_edges,
                        edge_color='#444444', opacity=1.0)
        viewer.reset_camera()
        viewer.add_axes(color='white')

    # ── Action handlers ──────────────────────────────────────────────────

    def _on_smooth(self):
        from pipeline import user_smooth_sections as uss
        in_p = self.aorta_sections_w.text()
        out_dir = Path(self.output_dir_w.text())
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = str(out_dir / "ALL_sections_smooth.vtp")
        if not Path(in_p).exists():
            self.log(f"File not found: {in_p}")
            return

        # Show raw sections
        self._show_vtp_in(self.view_raw, in_p, color='orange')

        uss.CFG.update(dict(
            input_sections=in_p, output_sections=out_p,
            target_n_sections=int(self.target_sec_w.value()),
            n_points_per_section=84,
            fourier_modes=1,
        ))
        self.log(f"Smoothing sections: {in_p} -> {out_p}")
        self.btn_smooth.setEnabled(False)
        def done(ok, _):
            self.btn_smooth.setEnabled(True)
            if ok:
                self.app_state['aorta_smooth_vtp'] = out_p
                self._show_vtp_in(self.view_smooth, out_p, color='cyan')
                self.set_viewer_title(
                    self.view_smooth,
                    "2. Smoothed cross-sections (aortic wall)")
                self.log("  Smoothing done.")
        self.run_in_thread(uss.main, on_done=done)

    def _on_aorta_mesh(self):
        from pipeline import user_artery_mesh as uar
        smooth = self.app_state.get('aorta_smooth_vtp')
        if not smooth or not Path(smooth).exists():
            self.log("Run step 1 (smooth) first!")
            return
        out_dir = Path(self.output_dir_w.text())
        out_inp = str(out_dir / "aorta_hex.inp")
        out_vtu = str(out_dir / "aorta_hex.vtu")
        # In the aneurysm the wall IS the deck vessel: no flap and no merge, so
        # it is written directly as Part AORTA-1 / ARTERY_MAT (as
        # case_pipeline.run_preprocess does) and immediately becomes the
        # vessel_inp.
        aneurysm = self.app_state.get("pathology") == "aneurysm"
        uar.CFG.update(dict(
            input_sections=smooth, output_inp=out_inp, output_vtu=out_vtu,
            wall_thickness_mm=float(self.wall_w.value()),
            n_wall=int(self.n_wall_w.value()),
            n_circ=int(self.n_circ_w.value()),
            long_density=float(self.long_density_w.value()),
            target_input_sec=int(self.target_sec_w.value()),
            fourier_modes=8,
            # always explicit: uar.CFG is global
            part_name="AORTA-1" if aneurysm else "ARTERY",
            material_name="ARTERY_MAT" if aneurysm else "ARTERY",
        ))
        self.log("Aorta hex mesh...")
        self.btn_aorta.setEnabled(False)
        def done(ok, _):
            self.btn_aorta.setEnabled(True)
            if ok:
                self.app_state['aorta_inp'] = out_inp
                self.app_state['aorta_vtu'] = out_vtu
                if aneurysm:
                    self.app_state['vessel_inp'] = out_inp
                    self.log(f"  aneurysm: vessel_inp -> {out_inp} "
                             f"(Part AORTA-1), ready for Deploy")
                # Show aorta in viewer 3
                try:
                    if Path(out_vtu).exists():
                        mesh = pv.read(out_vtu)
                    else:
                        mesh = inp_to_pyvista(out_inp)
                    if mesh is not None:
                        self._show_mesh_in(self.view_aorta, mesh, color='salmon')
                        self.set_viewer_title(self.view_aorta,
                                              "3. Hex mesh (aortic wall)")
                        self.log(f"  Aorta: {mesh.n_points} nodes, "
                                f"{mesh.n_cells} elements")
                except Exception as e:
                    self.log(f"  Viz error: {e}")
        self.run_in_thread(uar.main, on_done=done)

    def _on_auto_keypoints(self):
        """Analyse flap sections and automatically select keypoints."""
        from pipeline import user_flap_sections as ufs
        aorta_inp = self.app_state.get('aorta_inp')
        flap_sec  = self.flap_sections_w.text()
        flap_cl   = self.flap_centerline_w.text()
        if not aorta_inp or not Path(aorta_inp).exists():
            self.log("Run step 2 (aorta mesh) first!")
            return
        if not Path(flap_sec).exists():
            self.log(f"Flap sections file not found: {flap_sec}")
            return
        out_dir = Path(self.output_dir_w.text())
        ufs.CFG.update(dict(
            input_sections    = flap_sec,
            input_centerline  = flap_cl,
            input_aorta_inp   = aorta_inp,
            n_keypoints_target = 13,
            twist_threshold_rad = 0.25,
            min_spacing_mm     = 25.0,
            min_spacing_idx    = 18,
            use_tip_distance_filter = True,
            max_tip_dist_mm    = 5.0,
            output_proposed_indices = str(out_dir / "proposed_keypoints.txt"),
        ))
        self.log("Analysing flap keypoints...")
        self.btn_keypoints.setEnabled(False)
        def done(ok, _):
            self.btn_keypoints.setEnabled(True)
            if ok:
                proposed = self.app_state.get('proposed_keypoints')
                if proposed:
                    self.keypoints_w.setText(
                        ", ".join(str(i) for i in proposed)
                    )
                    self.log(f"  {len(proposed)} keypoints proposed: {proposed}")
        def run_analysis():
            result = ufs.main()
            self.app_state['proposed_keypoints'] = result
        self.run_in_thread(run_analysis, on_done=done)

    def _on_flap_mesh(self):
        from pipeline import user_flap_mesh as ufm
        aorta_inp = self.app_state.get('aorta_inp')
        flap_sec = self.flap_sections_w.text()
        flap_cl  = self.flap_centerline_w.text()
        if not aorta_inp or not Path(aorta_inp).exists():
            self.log("Run step 2 (aorta mesh) first!")
            return
        if not Path(flap_sec).exists():
            self.log(f"Flap sections file not found: {flap_sec}")
            return

        # Read keypoints from the field (auto-detected or manual)
        kp_text = self.keypoints_w.text().strip()
        if kp_text.lower() == "auto":
            self.log("Keypoints = 'auto': run 'Auto-detect flap keypoints' first!")
            return
        try:
            kp_indices = [int(x.strip()) for x in kp_text.split(",") if x.strip()]
        except ValueError:
            self.log(f"Invalid keypoints: {kp_text}")
            return
        if len(kp_indices) < 4:
            self.log(f"At least 4 keypoints required, got {len(kp_indices)}")
            return

        out_dir = Path(self.output_dir_w.text())
        out_inp = str(out_dir / "flap_hex.inp")
        out_vtu = str(out_dir / "flap_hex.vtu")
        cfg = dict(ufm.CFG)
        cfg.update(dict(
            input_sections=flap_sec, input_centerline=flap_cl,
            input_aorta_inp=aorta_inp,
            output_inp=out_inp, output_vtu=out_vtu,
            n_trans=24, n_thick=2, long_density=1.0,
            M_min=40, M_max=300,
            keypoint_indices  = kp_indices,
            material_name='FLAP_MAT',
        ))
        self.log("Flap hex mesh...")
        self.btn_flap.setEnabled(False)
        def done(ok, _):
            self.btn_flap.setEnabled(True)
            if ok:
                self.app_state['flap_inp'] = out_inp
                # Show aorta + flap together in viewer 3
                try:
                    aorta_mesh = inp_to_pyvista(aorta_inp)
                    flap_mesh  = inp_to_pyvista(out_inp)
                    self.view_aorta.clear()
                    if aorta_mesh is not None:
                        self.view_aorta.add_mesh(aorta_mesh, color='salmon',
                                                 opacity=0.5, show_edges=False)
                    if flap_mesh is not None:
                        self.view_aorta.add_mesh(flap_mesh, color='gold',
                                                 show_edges=True, edge_color='#666666')
                    self.view_aorta.reset_camera()
                    self.view_aorta.add_axes(color='white')
                    self.set_viewer_title(
                        self.view_aorta,
                        "3. Hex mesh (aortic wall + flap, yellow)")
                    self.log(f"  Flap: {flap_mesh.n_points if flap_mesh else 0} nodes")
                except Exception as e:
                    self.log(f"  Viz error: {e}")
        self.run_in_thread(ufm.build_flap_hex, args=(cfg,), on_done=done)

    def _on_merge(self):
        from pipeline import user_merge_vessel as umv
        aorta = self.app_state.get('aorta_inp')
        flap = self.app_state.get('flap_inp')
        if not aorta or not flap:
            self.log("Run steps 2 and 3 (aorta + flap meshes) first!")
            return
        out_dir = Path(self.output_dir_w.text())
        out_inp = str(out_dir / "dissected_aorta.inp")
        out_vtu = str(out_dir / "dissected_aorta.vtu")
        cfg = dict(umv.CFG)
        cfg.update(dict(
            input_aorta_inp=aorta, input_flap_inp=flap,
            output_merged_inp=out_inp, output_merged_vtu=out_vtu,
            merge_tolerance_mm=float(self.merge_tol_w.value()),
            safe_merge=True,
            part_name='AORTA-1', instance_name='AORTA-1-1',
            material_name_artery='ARTERY_MAT', material_name_flap='FLAP_MAT',
        ))
        self.log("Merging aorta + flap...")
        self.btn_merge.setEnabled(False)
        def done(ok, _):
            self.btn_merge.setEnabled(True)
            if ok:
                self.app_state['vessel_inp'] = out_inp
                try:
                    if Path(out_vtu).exists():
                        mesh = pv.read(out_vtu)
                    else:
                        mesh = inp_to_pyvista(out_inp)
                    self._show_mesh_in(self.view_merge, mesh,
                                        color='lightskyblue', show_edges=True)
                    self.log(f"  AORTA-1 merged: {mesh.n_points} nodes, "
                            f"{mesh.n_cells} elements")
                except Exception as e:
                    self.log(f"  Viz error: {e}")
        self.run_in_thread(umv.merge_aorta_flap, args=(cfg,), on_done=done)

    def _on_classify(self):
        from pipeline.classify_lumen import classify_and_inject
        vessel = self.app_state.get('vessel_inp')
        if not vessel or not Path(vessel).exists():
            self.log("Run step 5 (merge) first — vessel_inp not found!")
            return
        cl_path = self.tl_centerline_w.text().strip()
        if not cl_path or not Path(cl_path).exists():
            self.log(f"TL centerline not found: {cl_path!r}")
            return
        out_dir = Path(self.output_dir_w.text())
        out_inp = str(out_dir / "dissected_aorta_classified.inp")
        self.log("Lumen classification (geometric v3)...")
        self.btn_classify.setEnabled(False)

        def _run():
            classify_and_inject(
                dissected_inp = vessel,
                centerline_tl = cl_path,
                output_inp    = out_inp,
            )
            # same cleanup as the full case: the hexes that the flap guard
            # flagged as degenerate are rejected by the Abaqus vol-check
            from pipeline.case_pipeline import _drop_flagged_flap_elements
            _drop_flagged_flap_elements(out_inp, print)

        def done(ok, _):
            self.btn_classify.setEnabled(True)
            if ok:
                self.app_state['vessel_inp'] = out_inp
                self.log(f"  Classification done → {out_inp}")
                self.log("  SURF_TL and SURF_FL now available in the .inp")
            # errors already logged by run_in_thread

        self.run_in_thread(_run, on_done=done)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2: CATHETER (debug — normally generated by the Deploy tab)
# ═════════════════════════════════════════════════════════════════════════════

class CatheterTab(TabBase):
    """
    Preview of the CATHETER SET.

    In the normal flow the catheter is no longer generated by hand: the Deploy
    tab builds it, sized on the device and already oriented along the
    proximal-distal axis of the landing zone. This tab remains for debugging
    and for exceptional cases where radii/length/mesh density must be forced.
    """

    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._build_params()
        self._build_viewers()

    def _build_params(self):
        self.add_param_label("CATHETER — preview (debug only)", bold=True)
        self.add_separator()
        self.add_param_label(
            "In the normal flow press «Generate deployment» directly in the "
            "Deploy tab: the catheter is sized on the device and oriented on "
            "the landing zone.")

        self.add_separator()
        self.r_in_w  = self.add_param_field(
            "Inner sheath radius (mm):", 8.0, var="r_inner")
        self.r_out_w = self.add_param_field(
            "Outer sheath radius (mm, 0 = none):", 0.0,
            tooltip="Outer sheath of the reduced case (TL diameter < 10 mm)",
            var="r_outer")
        self.len_w   = self.add_param_field(
            "Sheath length (mm):", 120.0, var="length")
        self.nc_w    = self.add_param_field(
            "Nodes around the circumference:", 40, "int", var="n_circ")
        self.nl_w    = self.add_param_field(
            "Elements along the length:", 40, "int", var="n_long")
        self.etype_w = self.add_param_field(
            "Abaqus element type:", "SFM3D4R", "str", var="element_type")

        self.add_separator()
        self.add_param_label("Output")
        self.out_w = self.add_param_path(
            "Catheter file (.inp):", "output/catheter.inp", var="out_inp")

        self.add_separator()
        self.btn_gen = self.add_button("Generate catheter on the landing zone",
                                       self._on_generate, primary=True)
        self.params_layout.addStretch(1)

    def _build_viewers(self):
        self.view_cath = self.add_viewer(0, 0, "Catheter (preview)")
        self.view_cath_in_artery = self.add_viewer(0, 1,
            "Catheter + aorta/flap (aligned)")

    def _on_generate(self):
        from pipeline import catheter_py as cp
        LZ = self.app_state.get('landing_zone_obj')
        if LZ is None:
            self.log("Compute the landing zone first (step 3).")
            return
        out_inp = self.out_w.text()
        Path(out_inp).parent.mkdir(parents=True, exist_ok=True)
        r_out = float(self.r_out_w.value())
        self.log(f"Generating catheter -> {out_inp}")
        self.btn_gen.setEnabled(False)

        def gen():
            system = cp.build_catheter_system(
                r_inner=float(self.r_in_w.value()),
                length=float(self.len_w.value()),
                n_circ=int(self.nc_w.value()), n_long=int(self.nl_w.value()),
                element_type=self.etype_w.text(),
                r_outer=(r_out if r_out > 0 else None))
            coords = cp.bake_system(system, LZ["R"], LZ["mid"])
            text = cp.catheter_part_block(system, coords, part_name="CATH")
            Path(out_inp).write_text(text, encoding="utf-8")
            print(f">> {out_inp}: {system['n_nodes']} nodes, "
                  f"{system['n_elements']} elements, "
                  f"{'2 sheaths' if system['dual'] else '1 sheath'}")

        def done(ok, _):
            self.btn_gen.setEnabled(True)
            if not ok:
                return
            self.app_state['catheter_inp'] = out_inp
            try:
                mesh = inp_to_pyvista(out_inp)
                if mesh is None:
                    return
                self.view_cath.clear()
                self.view_cath.add_mesh(mesh, color='gold', show_edges=True,
                                        edge_color='#aaaaaa')
                self.view_cath.reset_camera()
                self.view_cath.add_axes(color='white')

                self.view_cath_in_artery.clear()
                vessel_inp = self.app_state.get('vessel_inp')
                if vessel_inp and Path(vessel_inp).exists():
                    v = inp_to_pyvista(vessel_inp)
                    if v is not None:
                        self.view_cath_in_artery.add_mesh(
                            v, color='salmon', opacity=0.3, show_edges=False)
                self.view_cath_in_artery.add_mesh(mesh, color='gold',
                                                  show_edges=False)
                self.view_cath_in_artery.reset_camera()
                self.view_cath_in_artery.add_axes(color='white')
                self.log(f"  Catheter: {mesh.n_points} nodes, "
                         f"{mesh.n_cells} elements")
            except Exception as e:
                self.log(f"  Rendering error: {e}")

        self.run_in_thread(gen, on_done=done)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3: LANDING ZONE (proximal / distal implant point)
# ═════════════════════════════════════════════════════════════════════════════

class LandingZoneTab(TabBase):
    """
    Replaces the old «Transform» tab.

    That tab computed the tthz/tthy rotation that brought the MESH into the
    frame of the catheter built at the origin: it only served the VDISP
    subroutine. Now the catheter is built directly on the proximal-distal
    axis, so what needs choosing are the two implant POINTS on the true-lumen
    centerline (NEW_TASK spec, item 2).
    """

    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._pts = None
        self._radii = None
        self._build_params()
        self._build_viewers()

    def _build_params(self):
        self.add_param_label("LANDING ZONE — proximal and distal ends", bold=True)
        self.add_separator()

        # Empty, not the file name of a case: the centerline is brought by
        # tabs 0/1 in app_state['centerline_tl'].
        self.cl_w = self.add_param_path("True-lumen centerline (.vtp):", "",
                                        var="centerline_tl")
        self.btn_load = self.add_button("Load centerline", self._on_load)

        self.add_separator()
        self.add_param_label("How the landing zone is chosen")
        self.mode_w = QtWidgets.QComboBox()
        self.mode_w.addItems(["automatic (device length)",
                              "indices on the centerline",
                              "curvilinear abscissae (mm)"])
        self.params_layout.addWidget(self.mode_w)
        self.i0_w = self.add_param_field(
            "Proximal end:", 0, "int",
            tooltip="Centerline point index, or abscissa in mm, depending on "
                    "the choice above", var="id_start")
        self.i1_w = self.add_param_field(
            "Distal end:", 1, "int",
            tooltip="Centerline point index, or abscissa in mm, depending on "
                    "the choice above", var="id_end")
        # add_param_field makes int spin boxes start at 1: "Proximal 0" (the
        # inlet of the centerline) would silently become 1 until a centerline
        # resets the range in _load_centerline.
        self.i0_w.setRange(0, 1_000_000)
        self.i1_w.setRange(0, 1_000_000)
        self.delta_w = self.add_param_field(
            "Margin for the minimum diameter (points):", 3, "int",
            tooltip="The minimum true-lumen diameter is searched on the "
                    "landing zone widened by this many centerline points on "
                    "each side", var="delta")

        # ── Where it was actually deployed ────────────────────────────────
        # With the post-op CT stent in view, proximal and distal are chosen by
        # looking at the implanted device instead of guessing indices: it is
        # the way to simulate the SAME release that the validation then
        # compares with the CT.
        self.add_separator()
        self.add_param_label("Registered stent (post-op CT) — optional")
        self.stent_w = self.add_param_path(
            "Post-op stent (.stl):", "",
            tooltip="stent_registrato.stl: the stent segmented on the "
                    "follow-up CT, registered onto the pre-op CT frame",
            var="postop_stent")
        self.show_stent_w = QtWidgets.QCheckBox("Show the post-op stent")
        self.show_stent_w.setChecked(True)
        self.show_stent_w.toggled.connect(lambda _on: self._render(self._lz))
        self.params_layout.addWidget(self.show_stent_w)
        self.btn_from_stent = self.add_button(
            "Propose from the stent ends", self._on_from_stent)
        self.pick_w = QtWidgets.QPushButton("Pick the points with a click")
        self.pick_w.setCheckable(True)
        self.pick_w.setToolTip(
            "Click on the centerline or on the stent: the point is moved to "
            "the nearest centerline point. The first click is the proximal "
            "one, the second the distal one, then it starts over.")
        self.pick_w.toggled.connect(self._on_pick_toggled)
        self.params_layout.addWidget(self.pick_w)
        self.pick_info_w = QtWidgets.QLabel("")
        self.pick_info_w.setWordWrap(True)
        self.pick_info_w.setProperty("role", "info")
        self.params_layout.addWidget(self.pick_info_w)

        self.add_separator()
        self.btn_compute = self.add_button("Compute landing zone",
                                           self._on_compute, primary=True)
        self.info_w = QtWidgets.QLabel("—")
        self.info_w.setWordWrap(True)
        self.info_w.setProperty("role", "info")
        self.params_layout.addWidget(self.info_w)
        self.params_layout.addStretch(1)
        self._lz = None
        self._next_pick = 0          # 0 = proximal, 1 = distal
        self._stent_mesh = None
        self._stent_path = None

    def _build_viewers(self):
        self.view_cl = self.add_viewer(0, 0, "Centerline + landing zone")
        self.view_prof = self.add_viewer(0, 1, "True-lumen diameter")

    # ------------------------------------------------------------------ #
    def _on_load(self):
        from pipeline import lz_geometry as lzg
        p = self.cl_w.text().strip() or self.app_state.get('centerline_tl', '')
        if not p or not Path(p).exists():
            self.log(f"Centerline not found: {p!r}")
            return
        try:
            self._pts, self._radii = lzg.load_centerline_with_radii(p)
        except Exception as e:
            self.log(f"Read error: {e}")
            return
        n = len(self._pts)
        self.i0_w.setRange(0, max(n - 1, 1))
        self.i1_w.setRange(0, max(n - 1, 1))
        self.i0_w.setValue(int(0.05 * (n - 1)))
        self.i1_w.setValue(int(0.95 * (n - 1)))
        msg = f"{n} points, L {lzg.arclength(self._pts)[-1]:.1f} mm"
        if self._radii is not None:
            msg += (f", D {2 * self._radii.min():.2f}"
                    f"-{2 * self._radii.max():.2f} mm")
        else:
            msg += "  — WARNING: no lumen radius"
        self.log(f"Centerline loaded: {msg}")
        self.app_state['centerline_tl'] = p
        self._lz = None
        self._cl_rendered = False     # new curve: reframe the view
        self._render()

    def showEvent(self, event):
        """Pick up centerline and registered stent from the case chosen in tab 0."""
        super().showEvent(event)
        if not self.cl_w.text().strip() and self.app_state.get('centerline_tl'):
            self.cl_w.setText(self.app_state['centerline_tl'])
        if not self.stent_w.text().strip():
            from pipeline import case_inputs as ci
            p = ci.find_postop_stent(self.app_state.get('case_dir'))
            if p:
                self.stent_w.setText(p)
                self.log(f"Registered stent found: {Path(p).name}")

    # ------------------------------------------------------------------ #
    # registered stent and point picking by click
    # ------------------------------------------------------------------ #
    def _stent(self):
        """Mesh of the registered stent (cached until the path changes)."""
        p = self.stent_w.text().strip()
        if not p or not Path(p).is_file():
            self._stent_mesh, self._stent_path = None, None
            return None
        if p != self._stent_path:
            try:
                self._stent_mesh = pv.read(p)
                self._stent_path = p
            except Exception as e:
                self.log(f"STL unreadable: {e}")
                self._stent_mesh, self._stent_path = None, None
        return self._stent_mesh

    def _nearest_index(self, xyz):
        """Index of the nearest centerline point (one or more points)."""
        from scipy.spatial import cKDTree
        tree = cKDTree(self._pts)
        return tree.query(np.atleast_2d(np.asarray(xyz, float)))[1]

    def _set_indices(self, i0, i1):
        """Switch to index selection and recompute."""
        self.mode_w.setCurrentIndex(1)
        self.i0_w.setValue(int(i0))
        self.i1_w.setValue(int(i1))
        self._on_compute()

    def _on_from_stent(self):
        """Landing zone = centerline segment covered by the registered stent.

        Each STL point is moved to the nearest centerline point; the ends are
        the 1st and 99th percentile of the indices, not min and max: a detached
        segmentation fragment (patient case A has some) would on its own shift an end by
        centimetres. With two overlapping devices the proposal covers both: it
        is then corrected by clicking.
        """
        if self._pts is None:
            self._on_load()
        mesh = self._stent()
        if self._pts is None or mesh is None:
            self.log("The centerline and the registered STL are needed.")
            return
        idx = self._nearest_index(mesh.points)
        i0, i1 = (int(v) for v in np.percentile(idx, [1, 99]))
        self.log(f"Registered stent: covers indices {i0} -> {i1} "
                 f"({len(mesh.points)} points)")
        self._set_indices(i0, i1)

    def _on_pick_toggled(self, on):
        if self._pts is None:
            self._on_load()
        if on and self._pts is None:
            self.pick_w.setChecked(False)
            return
        self._next_pick = 0
        self.pick_info_w.setText(
            "click 1: PROXIMAL, click 2: DISTAL" if on else "")
        self._render(self._lz)

    def _on_pick(self, point, *_):
        """pyvista callback: clicked point -> index on the centerline."""
        if point is None or self._pts is None:
            return
        i = int(self._nearest_index(point)[0])
        if self._next_pick == 0:
            self.i0_w.setValue(i)
            self.pick_info_w.setText(f"proximal = index {i}; now the DISTAL")
            self._next_pick = 1
        else:
            self.i1_w.setValue(i)
            self._next_pick = 0
            self.pick_info_w.setText(
                f"proximal {self.i0_w.value()}, distal {i}: landing zone "
                "recomputed (click again to change it)")
            self._set_indices(self.i0_w.value(), i)

    def _spec(self):
        mode = self.mode_w.currentIndex()
        if mode == 1:
            return {"indices": (int(self.i0_w.value()), int(self.i1_w.value()))}
        if mode == 2:
            return {"mm": (float(self.i0_w.value()), float(self.i1_w.value()))}
        return None

    def _on_compute(self):
        from pipeline import lz_geometry as lzg
        if self._pts is None:
            self._on_load()
        if self._pts is None:
            return
        if self._radii is None:
            self.log("The centerline does not contain the lumen radii: cannot "
                     "compute the minimum diameter.")
            return
        dev = self.app_state.get('device_dims')
        try:
            i0, i1 = lzg.resolve_landing_zone(
                self._pts, self._radii, self._spec(),
                device_length_mm=(dev["length"] if dev else None))
            LZ = lzg.landing_zone(self._pts, self._radii, i0, i1,
                                  delta=int(self.delta_w.value()))
        except Exception as e:
            self.log(f"Error: {e}")
            return
        self.i0_w.setValue(LZ["id_start"])
        self.i1_w.setValue(LZ["id_end"])
        thr = 10.0
        case = "REDUCED" if LZ["min_diameter"] < thr else "STANDARD"
        txt = (f"indices {LZ['id_start']} -> {LZ['id_end']}\n"
               f"length {LZ['seg_length']:.1f} mm\n"
               f"minimum TL diameter {LZ['min_diameter']:.2f} mm\n"
               f"{case} case (threshold {thr:.0f} mm)")
        self.info_w.setText(txt)
        for line in txt.splitlines():
            self.log(f"  {line}")
        self.app_state['landing_zone'] = (LZ["id_start"], LZ["id_end"])
        self.app_state['landing_zone_obj'] = LZ
        self._lz = LZ
        self._render(LZ)

    def _render(self, LZ=None):
        try:
            self.view_cl.disable_picking()
        except Exception:
            pass
        # The camera is kept between one click and the next: resetting it to
        # the initial view at every picked point would force reframing the arch.
        cam = (self.view_cl.camera_position
               if getattr(self, "_cl_rendered", False) else None)
        try:
            self.view_cl.clear()
            if self._pts is None:
                return
            # The points as they are (Spline resampled: the drawn points were
            # not those of the centerline). The thin tube makes the curve
            # clickable: nobody hits a 4 px line.
            poly = pv.lines_from_points(self._pts)
            picking = bool(self.pick_w.isChecked())
            if self._radii is not None:
                poly["D"] = 2.0 * self._radii
                self.view_cl.add_mesh(poly.tube(radius=0.6), scalars="D",
                                      cmap="viridis", pickable=True)
            else:
                self.view_cl.add_mesh(poly.tube(radius=0.6), color='cyan',
                                      pickable=True)
            stent = self._stent() if self.show_stent_w.isChecked() else None
            if stent is not None:
                self.view_cl.add_mesh(stent, color='lightgray', opacity=0.55,
                                      pickable=True, label='registered stent')
            if LZ is not None:
                self.view_cl.add_mesh(pv.Line(LZ["p_start"], LZ["p_end"]),
                                      color='red', line_width=6)
                self.view_cl.add_points(
                    np.vstack([LZ["p_start"], LZ["p_end"]]), color='yellow',
                    point_size=14, render_points_as_spheres=True)
            vessel = self.app_state.get('vessel_inp')
            if vessel and Path(vessel).exists():
                v = inp_to_pyvista(vessel)
                if v is not None:
                    # not clickable: the click must pass through the wall and
                    # land on the centerline or the stent
                    self.view_cl.add_mesh(v, color='salmon', opacity=0.25,
                                          pickable=False)
            if picking:
                self.view_cl.enable_point_picking(
                    callback=self._on_pick, left_clicking=True,
                    picker='cell', show_message=False, show_point=True,
                    color='yellow', point_size=12)
            if cam is not None:
                self.view_cl.camera_position = cam
            else:
                self.view_cl.reset_camera()
            self._cl_rendered = True
            self.view_cl.add_axes(color='white')

            self.view_prof.clear()
            if self._radii is not None:
                from pipeline import lz_geometry as lzg
                s = lzg.arclength(self._pts)
                chart_pts = np.column_stack(
                    [s, 2.0 * self._radii, np.zeros_like(s)])
                self.view_prof.add_mesh(
                    pv.Spline(chart_pts, len(chart_pts)), color='cyan',
                    line_width=3)
                if LZ is not None:
                    for idx in (LZ["id_start"], LZ["id_end"]):
                        self.view_prof.add_points(
                            np.array([[s[idx], 2 * self._radii[idx], 0.0]]),
                            color='yellow', point_size=12,
                            render_points_as_spheres=True)
                self.view_prof.view_xy()
                self.view_prof.reset_camera()
        except Exception as e:
            self.log(f"  Rendering error: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4: DEPLOY + FINAL ASSEMBLY (no Fortran subroutine)
# ═════════════════════════════════════════════════════════════════════════════

class AssemblyTab(TabBase):
    """
    Generates ``run/assembly_final.inp`` by calling
    ``deployment_core.build_deployment``.

    Compared with the previous version the VDISP parameters (OP/IR/SMALLR/ACR)
    are gone: the catheter motion is no longer delegated to a Fortran
    subroutine but written as nodal ``*Boundary`` cards. In their place are
    the crimping parameters of the spec.
    """

    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._build_params()
        self._build_viewers()

    def _build_params(self):
        self.add_param_label("DEPLOY & ASSEMBLY — Abaqus deck", bold=True)
        self.add_separator()

        self.add_param_label("Input")
        # The device comes from tab 0 (entry of the pre-crimped library): here
        # you see which one, you do not pick another file. Two places to choose
        # the device were two places to get it wrong.
        self.device_lbl_w = QtWidgets.QLabel("device: — (choose in step 0)")
        self.device_lbl_w.setWordWrap(True)
        self.params_layout.addWidget(self.device_lbl_w)
        # No CAE template: materials, section controls and contact properties
        # live in pipeline/deck_physics.py, and the only case-dependent thing
        # (which wall nodes are constrained) is chosen below.
        self.cl_w = self.add_param_path("True-lumen centerline (.vtp):", "",
                                        var="centerline_vtp")

        self.add_separator()
        self.add_param_label("Crimping and release")
        # Defaults from deployment_core.DEFAULT_CFG, the one configuration of
        # the deploy: hard-coded here they had drifted (3 release phases,
        # distal-first, against 1 proximal-first in the CLI), so the GUI and
        # tevar_case.py wrote different decks for the same case (GUI audit,
        # 2026-11-29).
        from deployment_core import DEFAULT_CFG as _D
        self.thr_w = self.add_param_field(
            "Reduced-case threshold, min. TL diameter (mm):",
            float(_D["reduced_threshold_mm"]),
            tooltip="Below this minimum true-lumen diameter two sheaths with "
                    "pre-expansion are used",
            var="reduced_threshold_mm")
        self.pct_w = self.add_param_field(
            "Crimped diameter (% of min. TL diameter):",
            100.0 * float(_D["crimp_pct"]),
            tooltip="90% = spec value", var="crimp_pct (as a fraction)")
        self.relf_w = self.add_param_field(
            "Release radius / sheath radius:", float(_D["release_factor"]),
            var="release_factor")
        self.nph_w = self.add_param_field(
            "Number of release steps:", int(_D["release_phases"]), "int",
            var="release_phases")
        # the items are also the values passed to the deploy: the label of
        # the row explains them, the items stay "proximal" / "distal"
        row_dir = QtWidgets.QHBoxLayout()
        lbl_dir = QtWidgets.QLabel("Release starts from:")
        lbl_dir.setMinimumWidth(150)
        row_dir.addWidget(lbl_dir)
        self.dir_w = QtWidgets.QComboBox()
        self.dir_w.addItems(["proximal", "distal"])
        self.dir_w.setCurrentText(str(_D["release_direction"]))
        _tip(self.dir_w, "The end of the device that opens first",
             "release_direction")
        lbl_dir.setToolTip(self.dir_w.toolTip())
        row_dir.addWidget(self.dir_w, stretch=1)
        cont_dir = QtWidgets.QWidget()
        cont_dir.setLayout(row_dir)
        self.params_layout.addWidget(cont_dir)

        self.add_separator()
        self.add_param_label("Device delivery")
        # STRAIGHT delivery: cath and device are created straight on the
        # proximal-distal axis (as they come from the pipeline and from here)
        # and the deck crimps and bends them in TWO separate steps: Crimp
        # (straight) + Bend.
        self.straight_w = QtWidgets.QCheckBox(
            "Straight delivery: Crimp and Bend as two separate steps")
        _tip(self.straight_w, var="straight_delivery")
        self.straight_w.setChecked(True)
        self.params_layout.addWidget(self.straight_w)
        self.fr_w = self.add_param_field(
            "Delivery system profile (Fr):", 26, "int",
            var="delivery_profile_fr")
        # The library device is ALREADY crimped (stage A, with its prestress
        # state): the Crimp step is skipped and the Bend on the centerline
        # remains. The entry says so, not a checkbox to tick.
        self.prestate_lbl_w = QtWidgets.QLabel("")
        self.prestate_lbl_w.setWordWrap(True)
        self.prestate_lbl_w.setProperty("role", "info")
        self.params_layout.addWidget(self.prestate_lbl_w)

        self.add_separator()
        self.add_param_label("Solver (Abaqus/Explicit)")
        # It was fixed at 1e-7 in deployment_core and could only be changed by
        # hand in the deck (or from the command line): the preliminary 1e-6
        # runs of 18-09 went through master_pipeline.py for this reason.
        # Editable menu: a value outside the list can also be typed.
        row_ms = QtWidgets.QHBoxLayout()
        lbl_ms = QtWidgets.QLabel("Target stable time increment (s):")
        lbl_ms.setMinimumWidth(150)
        row_ms.addWidget(lbl_ms)
        self.ms_w = QtWidgets.QComboBox()
        self.ms_w.setEditable(True)
        self.ms_w.addItems(["1E-07", "5E-07", "1E-06"])
        self.ms_w.setToolTip(
            "*Fixed/Variable Mass Scaling, type=BELOW MIN.\n"
            "1E-07 = production (verified decks); 1E-06 = preliminary, about "
            "10x faster but the wire gains ~1000x its mass: check "
            "ALLKE/ALLIE per element set before trusting the numbers."
            "\n\nCode: mass_scaling_dt")
        self.ms_w.currentTextChanged.connect(self._on_mass_scaling_changed)
        row_ms.addWidget(self.ms_w, stretch=1)
        cont_ms = QtWidgets.QWidget()
        cont_ms.setLayout(row_ms)
        self.params_layout.addWidget(cont_ms)
        self.vms_w = QtWidgets.QCheckBox(
            "Variable mass scaling (re-applied every 100 increments)")
        _tip(self.vms_w, var="variable_mass_scaling")
        self.vms_w.setChecked(True)
        self.params_layout.addWidget(self.vms_w)

        # Step durations. The 5 ms Crimp killed two patient case A runs (GORE
        # 40-40-150, 18-09): the graft membrane collapses in the folds at
        # r ~5 mm. The library stage A crimped the same device all the way
        # in 10 ms.
        self.t_crimp_w = self.add_param_field(
            "Crimp step duration (ms):", 1e3 * float(_D["step_time_crimp_s"]),
            tooltip="Slower = more quasi-static, but more increments",
            var="step_time_crimp_s (in s)")
        self.t_bend_w = self.add_param_field(
            "Bend step duration (ms):", 1e3 * float(_D["step_time_bend_s"]),
            var="step_time_bend_s (in s)")
        self.t_rel_w = self.add_param_field(
            "Duration of each release step (ms):",
            1e3 * float(_D["step_time_release_s"]),
            var="step_time_release_s (in s)")
        # Restart points per step (*RESTART, WRITE, NUMBER INTERVAL). With 1
        # a restart is only possible from the end of a step: on the cluster a
        # walltime cut halfway through a 20 ms Crimp (~3 h) would throw away
        # the whole step.
        self.rst_w = self.add_param_field(
            "Restart states saved per step:", 4, "int",
            tooltip="More points = restart closer to the cut, but larger "
                    ".abq/.res files (one full state per point)",
            var="restart_intervals")

        self.add_separator()
        self.add_param_label("Catheter (delivery sheaths)")
        self.clear_w = self.add_param_field(
            "Device to inner sheath clearance (mm):",
            float(_D["cath_clearance_mm"]), var="cath_clearance_mm")
        self.gap_w = self.add_param_field(
            "Inner to outer sheath gap (mm):",
            float(_D["cath_outer_gap_mm"]),
            tooltip="Only in the reduced case, which has two sheaths",
            var="cath_outer_gap_mm")
        self.nc_w = self.add_param_field(
            "Sheath nodes around the circumference:",
            int(_D["cath_n_circ"]), "int", var="cath_n_circ")
        self.nl_w = self.add_param_field(
            "Sheath elements along the length:",
            int(_D["cath_n_long"]), "int", var="cath_n_long")

        # ── Wall constraints ─────────────────────────────────────────────
        # Which nsets of the vessel mesh stay fixed in every step. It changes
        # from patient to patient (segment length, supra-aortic trunks in the
        # mesh or not), so it is chosen here by looking at the nodes.
        self.add_separator()
        self.add_param_label("Aortic wall constraints")
        self.anchor_list_w = QtWidgets.QListWidget()
        self.anchor_list_w.setMaximumHeight(130)
        self.anchor_list_w.setToolTip(
            "Nsets of the vessel Part. Checked = fixed in every step "
            "(zero acceleration on the DOFs chosen below).")
        self.params_layout.addWidget(self.anchor_list_w)
        row_dof = QtWidgets.QHBoxLayout()
        row_dof.addWidget(_tip(QtWidgets.QLabel("Fixed directions:"),
                                var="anchor_dofs"))
        self.dof_w = {}
        for d, lbl in ((1, "x"), (2, "y"), (3, "z")):
            cb = QtWidgets.QCheckBox(lbl)
            cb.setChecked(True)
            row_dof.addWidget(cb)
            self.dof_w[d] = cb
        cont_dof = QtWidgets.QWidget()
        cont_dof.setLayout(row_dof)
        self.params_layout.addWidget(cont_dof)
        self.btn_anchor = self.add_button("Show constrained nodes",
                                          self._on_show_anchor)
        self._anchor_src = None       # vessel_inp the list was read from
        self._anchor_part = None

        self.add_separator()
        self.add_param_label("Output")
        self.run_dir_w = self.add_param_path(
            "Run folder (Abaqus deck):", "run", var="run_dir")

        self.add_separator()
        self.btn_full = self.add_button("Generate the deployment deck",
                                        self._on_full_assembly, primary=True)
        self.summary_w = QtWidgets.QLabel("—")
        self.summary_w.setWordWrap(True)
        self.summary_w.setProperty("role", "info")
        self.params_layout.addWidget(self.summary_w)
        self.params_layout.addStretch(1)

    def mass_scaling_dt(self):
        """Mass-scaling dt as an Abaqus string, or None if invalid."""
        txt = self.ms_w.currentText().strip().upper()
        try:
            if float(txt) <= 0:
                return None
        except ValueError:
            return None
        return txt

    def _on_mass_scaling_changed(self, _text):
        # the tab 0 "full case" also writes the deck: it reads from here
        dt = self.mass_scaling_dt()
        if dt:
            self.app_state['mass_scaling_dt'] = dt

    def _build_viewers(self):
        self.view_path = self.add_viewer(0, 0, "Catheter on the landing zone")
        self.view_full = self.add_viewer(
            0, 1, "Final assembly (aorta + catheter + device)")
        # meshes of the last deploy, kept so the display controls redraw the
        # view without reading the .inp files again
        self._scene = {}
        # No depth peeling: on a software OpenGL (Mesa, remote desktop) it
        # drew the stent alone and dropped every translucent actor.
        self._build_view_controls()

    def _build_view_controls(self):
        """Display controls of the final-assembly view, inside its card.

        The device was hard to see: a translucent vessel, an opaque catheter
        and a device drawn as one green block. The stent is what makes the
        device readable, so it is drawn solid and shaded, and the graft can
        be dimmed or hidden. Display only: the deck is not rebuilt.
        """
        bar = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(bar)
        grid.setContentsMargins(0, 0, 0, 2)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)

        def slider(lo, hi, value, tip):
            w = QtWidgets.QSlider(Qt.Horizontal)
            w.setRange(lo, hi)
            w.setValue(value)
            w.setToolTip(tip)
            w.valueChanged.connect(self._draw_full)
            return w

        self.vessel_opacity_w = slider(
            0, 100, 20, "Opacity of the aortic wall (0 = invisible)")
        self.brightness_w = slider(
            0, 100, 40, "Ambient light on every part: raise it if the "
            "device looks dark against the background")
        self.graft_mode_w = QtWidgets.QComboBox()
        self.graft_mode_w.addItem("Graft: light (secondary)", "light")
        self.graft_mode_w.addItem("Graft: solid", "solid")
        self.graft_mode_w.addItem("Graft: hidden", "hidden")
        self.graft_mode_w.setToolTip(
            "The graft (fabric) hides the stent rings: draw it as a light "
            "translucent skin, solid, or not at all")
        self.graft_mode_w.currentIndexChanged.connect(self._draw_full)
        self.show_cath_w = QtWidgets.QCheckBox("Catheter")
        self.show_cath_w.setChecked(True)
        self.show_cath_w.toggled.connect(self._draw_full)
        # Edges of the vessel too only on request: ~100k faces of edges
        # turn the translucent wall into a dark cloud that hides the device.
        self.edges_mode_w = QtWidgets.QComboBox()
        self.edges_mode_w.addItem("Mesh edges: none", "none")
        self.edges_mode_w.addItem("Mesh edges: device", "device")
        self.edges_mode_w.addItem("Mesh edges: all", "all")
        self.edges_mode_w.setToolTip("Draw the element edges (mesh detail)")
        self.edges_mode_w.currentIndexChanged.connect(self._draw_full)

        grid.addWidget(QtWidgets.QLabel("Vessel opacity"), 0, 0)
        grid.addWidget(self.vessel_opacity_w, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Brightness"), 0, 2)
        grid.addWidget(self.brightness_w, 0, 3)
        grid.addWidget(self.graft_mode_w, 1, 0, 1, 2)
        grid.addWidget(self.show_cath_w, 1, 2)
        grid.addWidget(self.edges_mode_w, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        layout = getattr(self.view_full, "_tevar_card_layout", None)
        if layout is not None:
            layout.insertWidget(1, bar)     # under the title, above the view

    def showEvent(self, event):
        """Every time the tab comes back to the foreground, resync the state.

        Without this, the device chosen in tab 0 only appeared after pressing
        the button, i.e. when it was too late to notice it was the wrong one.
        """
        super().showEvent(event)
        try:
            self._sync_from_state()
        except Exception as e:      # the GUI must not die over a label
            self.log(f"state not synchronised: {e}")

    # ------------------------------------------------------------------ #
    def _sync_from_state(self):
        """Pick up what the previous tabs have already chosen."""
        cl = self.app_state.get('centerline_tl')
        if cl:
            self.cl_w.setText(cl)
        cfg = self.app_state.get('device_cfg') or {}
        dev = self.app_state.get('device_inp')
        entry = self.app_state.get('device_entry')
        self.device_lbl_w.setText(
            f"device: {Path(entry).name}\n{dev}" if dev
            else "device: — (choose in step 0)")
        self.prestate_lbl_w.setText(
            "pre-crimped device: the Crimp step is skipped"
            if cfg.get("device_prestate") == "crimped" else "")
        # Output in the patient folder: in here lives the code, and a "run/"
        # relative to the current folder would end up wherever the GUI was
        # launched from.
        case_dir = self.app_state.get('case_dir')
        if case_dir and self.run_dir_w.text().strip() in ("", "run"):
            self.run_dir_w.setText(str(Path(case_dir) / "run"))
        self._refresh_anchor_list()

    # ------------------------------------------------------------------ #
    # wall constraints
    # ------------------------------------------------------------------ #
    def _refresh_anchor_list(self):
        """Fill the list with the nsets of the vessel Part (if it changed)."""
        from deployment_core import DEFAULT_CFG, part_nset_nodes
        from pipeline.module_02_transform_part import read_part_unchanged
        vessel = self.app_state.get('vessel_inp')
        if not vessel or not Path(vessel).is_file():
            self.anchor_list_w.clear()
            self._anchor_src = None
            return
        if vessel == self._anchor_src:
            return
        try:
            part = read_part_unchanged(vessel, DEFAULT_CFG["vessel_part_name"])
        except Exception as e:
            self.log(f"Vessel Part unreadable: {e}")
            return
        self._anchor_part = part
        self._anchor_src = vessel
        nsets = part_nset_nodes(part)
        # Default = segment ends, as in the historical deck: inlet and outlet
        # separately if present (so one can be released), otherwise their
        # union ARTERYend.
        names_uc = {n.upper() for n in nsets}
        if {"ARTERYINLET", "ARTERYOUTLET"} <= names_uc:
            default = {"ARTERYINLET", "ARTERYOUTLET"}
        else:
            default = {DEFAULT_CFG["artery_end_nset"].upper()}
        self.anchor_list_w.clear()
        for name, ids in nsets.items():
            it = QtWidgets.QListWidgetItem(f"{name}  ({len(ids)} nodes)")
            it.setData(Qt.UserRole, name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if name.upper() in default
                             else Qt.Unchecked)
            self.anchor_list_w.addItem(it)
        self.log(f"Constraints: {len(nsets)} nsets in the vessel mesh, checked "
                 f"{', '.join(sorted(default))}")

    def _anchor_cfg(self):
        names = [self.anchor_list_w.item(i).data(Qt.UserRole)
                 for i in range(self.anchor_list_w.count())
                 if self.anchor_list_w.item(i).checkState() == Qt.Checked]
        dofs = tuple(d for d, cb in self.dof_w.items() if cb.isChecked())
        return names, dofs

    def _on_show_anchor(self):
        """Transparent wall + nodes of the checked nsets, one colour per set."""
        from deployment_core import part_nset_nodes
        from pipeline import device_inp as dv
        self._sync_from_state()
        if self._anchor_part is None:
            self.log("The vessel mesh is needed (step 1).")
            return
        names, dofs = self._anchor_cfg()
        if not names:
            self.log("No nset checked: the aorta would be free.")
        try:
            coords = dv.get_node_coords(self._anchor_part)
            nsets = part_nset_nodes(self._anchor_part)
            self.view_path.clear()
            v = inp_to_pyvista(self._anchor_src)
            if v is not None:
                self.view_path.add_mesh(v, color='salmon', opacity=0.2)
            colors = ['yellow', 'deepskyblue', 'lime', 'magenta', 'orange']
            for k, n in enumerate(names):
                pts = np.array([coords[i] for i in nsets.get(n, [])
                                if i in coords], float)
                if len(pts):
                    self.view_path.add_points(
                        pts, color=colors[k % len(colors)], point_size=8,
                        render_points_as_spheres=True,
                        label=f"{n} ({len(pts)})")
            try:
                self.view_path.add_legend()
            except Exception:
                pass
            self.view_path.reset_camera()
            self.log(f"Constrained: {', '.join(names) or '-'}; DOF "
                     f"{','.join(map(str, dofs)) or '-'}")
        except Exception as e:
            self.log(f"  Rendering error: {e}")

    def _on_full_assembly(self):
        self._sync_from_state()
        vessel_inp = self.app_state.get('vessel_inp')
        device_inp = self.app_state.get('device_inp')
        cl_path = self.cl_w.text().strip()
        anchor_names, anchor_dofs = self._anchor_cfg()
        if not anchor_names or not anchor_dofs:
            self.log("CONSTRAINTS: choose at least one nset and one DOF. A "
                     "free aorta goes unstable under contact.")
            return

        missing = [f"{n}: {p}" for n, p in
                   (('vessel mesh', vessel_inp),
                    ('device (tab 0)', device_inp),
                    ('centerline', cl_path))
                   if not p or not Path(p).exists()]
        if missing:
            self.log("MISSING FILES:")
            for m in missing:
                self.log(f"  {m}")
            return

        ms_dt = self.mass_scaling_dt()
        if ms_dt is None:
            self.log(f"Invalid mass scaling: {self.ms_w.currentText()!r} "
                     "(a positive number is needed, e.g. 1E-07)")
            return

        run_dir = Path(self.run_dir_w.text())
        run_dir.mkdir(parents=True, exist_ok=True)

        cfg = dict(
            mass_scaling_dt=ms_dt,
            variable_mass_scaling=bool(self.vms_w.isChecked()),
            step_time_crimp_s=1e-3 * float(self.t_crimp_w.value()),
            step_time_bend_s=1e-3 * float(self.t_bend_w.value()),
            step_time_release_s=1e-3 * float(self.t_rel_w.value()),
            restart_intervals=int(self.rst_w.value()),
            centerline_vtp=cl_path, vessel_inp=vessel_inp,
            device_inp=device_inp,
            anchor_nsets=anchor_names, anchor_dofs=anchor_dofs,
            landing_zone=self.app_state.get('landing_zone'),
            reduced_threshold_mm=float(self.thr_w.value()),
            crimp_pct=float(self.pct_w.value()) / 100.0,
            release_factor=float(self.relf_w.value()),
            release_phases=int(self.nph_w.value()),
            release_direction=self.dir_w.currentText(),
            straight_delivery=bool(self.straight_w.isChecked()),
            delivery_profile_fr=(int(self.fr_w.value())
                                 if self.straight_w.isChecked() else None),
            cath_clearance_mm=float(self.clear_w.value()),
            cath_outer_gap_mm=float(self.gap_w.value()),
            cath_n_circ=int(self.nc_w.value()),
            cath_n_long=int(self.nl_w.value()),
            run_dir=str(run_dir),
            cath_inp=str(run_dir / "catheter.inp"),
            output_inp_name="assembly_final.inp",
        )
        # update and not **kwargs: the library entry redefines device_inp,
        # which in the dict literal would give "multiple values".
        cfg.update(self.app_state.get('device_cfg') or {})
        # The pathology chosen in tab 0 decides whether the deck has a flap.
        # Without this line an aneurysmal case would receive the flap contacts
        # and the deck would name surfaces that do not exist in its mesh.
        cfg["pathology"] = self.app_state.get("pathology", "dissection")
        self.log(f"pathology: {cfg['pathology']}")

        def task():
            from deployment_core import build_deployment
            res = build_deployment(
                cfg=cfg, base_dir=".",
                progress=lambda i, n, m: print(f"[{i}/{n}] {m}"))
            if res["status"] != "ok":
                print("Deployment ERROR:", res["error"])
                raise RuntimeError(res["error"])
            self.app_state['deploy_result'] = res
            print(f"\nDone. Output: {res['outputs']['assembly_inp']}")

        self.log("Starting deployment...")
        self.btn_full.setEnabled(False)

        def done(ok, _):
            self.btn_full.setEnabled(True)
            if not ok:
                return
            res = self.app_state.get('deploy_result') or {}
            self._show_summary(res)
            self._render(res, vessel_inp, device_inp)

        self.run_in_thread(task, on_done=done)

    def _show_summary(self, res):
        cr = res.get("crimp", {})
        ct = res.get("catheter", {})
        if not cr:
            return
        rel = ", ".join(f"{k} {v:.2f}" for k, v in cr["r_release"].items())
        txt = (f"{cr['case'].upper()} case — TL D min "
               f"{cr['min_diameter_mm']:.2f} mm\n"
               f"crimping r = {cr['r_crimp']:.2f} mm"
               + ("  (limited by the device profile)"
                  if cr.get("r_crimp_clamped") else "") + "\n"
               + (f"pre-expansion r = {cr['r_pre']:.2f} mm\n"
                  if cr.get("r_pre") else "")
               + f"release r = {rel} mm, {cr['release_phases']} phases\n"
               f"sheaths: {'inner+outer' if ct.get('dual') else 'single'}, "
               f"{ct.get('n_nodes', 0)} nodes\n"
               "step: " + ", ".join(m["name"] for m in res.get("steps", [])))
        self.summary_w.setText(txt)
        for line in txt.splitlines():
            self.log(f"  {line}")

    def _render(self, res, vessel_inp, device_inp):
        try:
            cath_inp = (res.get("outputs") or {}).get("catheter_inp")
            self.view_path.clear()
            # Vessel and catheter read ONCE and reduced to their surface: the
            # volumetric vessel mesh (~200k nodes) loaded twice, plus the
            # device with all its edges, was the load under which the GUI hit
            # a native crash (exit 139) after the patient case A Deploy.
            v = c = None
            if vessel_inp and Path(vessel_inp).exists():
                v = inp_to_pyvista(vessel_inp)
                v = v.extract_surface() if v is not None else None
            if cath_inp and Path(cath_inp).exists():
                c = inp_to_pyvista(cath_inp)
            if v is not None:
                self.view_path.add_mesh(v, color='salmon', opacity=0.35,
                                        show_edges=False, label='AORTA-1')
            if c is not None:
                self.view_path.add_mesh(c, color='gold', opacity=0.6,
                                        show_edges=False, label='CATH')
            # The device split into stent (solid struts or beams) and graft
            # (membrane): inp_to_pyvista kept one cell type and dropped the
            # graft quads altogether.
            dev = gui_mesh.device_components(device_inp)
            lz = res.get("landing_zone")
            if lz and any(g is not None for g in dev.values()):
                # the original .inp is not positioned yet: apply the same
                # transform used by the deployment
                from pipeline import device_inp as dv
                from pipeline import lz_geometry as lzg
                dims = dv.device_dimensions(device_inp)
                R_lz = lzg.rotation_z_to_axis(np.asarray(lz["axis"]))
                R_comb = R_lz @ lzg.rotation_z_to_axis(dims["axis"]).T
                t = np.asarray(lz["mid"]) - R_comb @ dims["center"]
                dev = gui_mesh.transform_components(dev, R_comb, t)
            self._scene = {
                "vessel": v, "catheter": c,
                "stent": (dev["stent"].extract_surface()
                          if dev["stent"] is not None else None),
                "graft": (dev["graft"].extract_surface()
                          if dev["graft"] is not None else None),
            }
            try:
                self.view_path.add_legend()
            except Exception:
                pass
            self.view_path.reset_camera()
            self.view_path.add_axes(color='white')
            self._draw_full(reset_camera=True)
            out = (res.get("outputs") or {}).get("assembly_inp")
            if out:
                self.log(f"  Deck ready: {out}")
        except Exception as e:
            self.log(f"  Rendering error: {e}")

    def _draw_full(self, *_args, reset_camera=False):
        """Redraw the final-assembly view from the cached meshes.

        Called by the deploy and by every display control; the camera is
        kept unless ``reset_camera`` (a new deploy).
        """
        scene = getattr(self, "_scene", None) or {}
        if not any(m is not None for m in scene.values()):
            return
        view = self.view_full
        try:
            cam = None if reset_camera else view.camera_position
            view.clear()
            light = self.brightness_w.value() / 100.0
            look = dict(ambient=0.10 + 0.50 * light,
                        diffuse=0.90 - 0.30 * light)
            edges_mode = self.edges_mode_w.currentData()
            edges = edges_mode != "none"
            edge_kw = dict(show_edges=edges, edge_color='#4a525c')
            vessel_op = self.vessel_opacity_w.value() / 100.0
            if scene.get("vessel") is not None and vessel_op > 0:
                view.add_mesh(scene["vessel"], color='salmon',
                              opacity=vessel_op, label='Aorta (AORTA-1)',
                              show_edges=edges_mode == "all",
                              edge_color='#9a5a50', **look)
            if scene.get("catheter") is not None and \
                    self.show_cath_w.isChecked():
                # faint: the sheaths are long and wrap the device, opaque
                # they hid the stent completely
                view.add_mesh(scene["catheter"], color='#d9b44a', opacity=0.12,
                              label='Catheter', show_edges=False, **look)
            if scene.get("stent") is not None:
                # light metal, shaded with a highlight: the rings read as
                # wires even from far away
                view.add_mesh(scene["stent"], color='#e8ecf2',
                              smooth_shading=True, specular=0.6,
                              specular_power=25, label='Stent',
                              **edge_kw, **look)
            mode = self.graft_mode_w.currentData()
            if scene.get("graft") is not None and mode != "hidden":
                light_graft = mode == "light"
                view.add_mesh(scene["graft"], color='#7fd1e8',
                              opacity=0.18 if light_graft else 1.0,
                              label='Graft',
                              show_edges=edges and not light_graft,
                              edge_color='#4a525c', **look)
            try:
                view.add_legend(bcolor=None, face='rectangle')
            except Exception:
                pass
            view.add_axes(color='white')
            if cam is None:
                view.reset_camera()
            else:
                view.camera_position = cam
        except Exception as e:
            self.log(f"  Rendering error: {e}")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 5: INSPECT TL/FL
# ═════════════════════════════════════════════════════════════════════════════

class InspectTab(TabBase):
    """
    Inspection tab: loads a classified .inp and renders
    ETRUE_LUMEN (red) / EFALSE_LUMEN (blue) / MEMBRANEELEMENTSFL (yellow)
    directly in PyVista — no Abaqus required.
    """

    # Signal emitted when the user sends the loaded file to the Assembly tab.
    # Carries the tab index to switch to (3 = Assembly).
    request_tab_switch = pyqtSignal(int)

    # Elsets to display: (elset_name, hex_colour, ui_label, base_opacity)
    _LAYERS = [
        ("ETRUE_LUMEN",        "#e05050", "TL  (red)",    1.0),
        ("EFALSE_LUMEN",       "#4488dd", "FL  (blue)",   1.0),
        ("MEMBRANEELEMENTSFL", "#f0c040", "Flap (yellow)", 0.7),
    ]

    def _build_params(self):
        self.add_param_label("INSPECT — true / false lumen", bold=True)
        self.add_separator()

        self.inp_w = self.add_param_path(
            "Classified vessel mesh (.inp):",
            "output/dissected_aorta_classified.inp")
        self.btn_load = self.add_button(
            "Load .inp", self._on_load, primary=True)

        self.add_separator()
        self.add_param_label("Visible layers")

        for name, color, label, _ in self._LAYERS:
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_toggle)
            self.params_layout.addWidget(cb)
            self._checks[name] = cb

        self.add_separator()

        # Global opacity
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Opacity:"))
        self.opacity_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(90)
        self.opacity_slider.setTickInterval(10)
        self.opacity_slider.valueChanged.connect(self._on_opacity)
        row.addWidget(self.opacity_slider, stretch=1)
        self.opacity_lbl = QtWidgets.QLabel("90%")
        row.addWidget(self.opacity_lbl)
        c = QtWidgets.QWidget(); c.setLayout(row)
        self.params_layout.addWidget(c)

        self.add_separator()
        self.add_button("Reset camera", self._on_reset_camera)
        self.add_button("Light / dark background", self._on_toggle_bg)

        self.add_separator()
        self.btn_send = self.add_button(
            "▶  Use this mesh in Deploy (step 4)", self._on_send_to_assembly,
            primary=True)
        self.btn_send.setEnabled(False)

        self.add_separator()
        self.stats_lbl = QtWidgets.QLabel("—")
        self.stats_lbl.setWordWrap(True)
        self.stats_lbl.setProperty("role", "info")
        self.params_layout.addWidget(self.stats_lbl)

        self.params_layout.addStretch(1)

    def _build_viewers(self):
        self.view = self.add_viewer(0, 0, "True lumen (red) / false lumen (blue)")
        # Make the viewer tall (occupy the full height)
        self.viewer_layout.setRowStretch(0, 1)

    # ── UI construction ──────────────────────────────────────────────────────
    def __init__(self, app_state, parent=None):
        self._meshes   = {}
        self._actors   = {}
        self._checks   = {}
        self._inp_data = None
        self._dark_bg  = True
        super().__init__(app_state, parent)

    # Override to build params and viewers separately
    def _build_ui(self):
        super()._build_ui()
        self._build_params()
        self._build_viewers()

    # ── callbacks ────────────────────────────────────────────────────────────
    def _on_load(self):
        inp_path = self.inp_w.text().strip()
        if not Path(inp_path).exists():
            self.log(f"File not found: {inp_path}")
            return
        self.btn_load.setEnabled(False)
        self.log(f"Parsing {Path(inp_path).name} ...")

        def _parse():
            return parse_inp_full(inp_path)

        def done(ok, _):
            self.btn_load.setEnabled(True)
            if not ok:
                return
            # result is not passed through on_done; retrieve it from the attribute
            self._render_meshes()

        # parse_inp_full is synchronous; use a thread to keep the GUI responsive
        import threading
        def _worker():
            try:
                result = parse_inp_full(inp_path)
                self._inp_data = result
                QtCore.QMetaObject.invokeMethod(
                    self, "_render_meshes", Qt.QueuedConnection)
            except Exception as e:
                QtCore.QMetaObject.invokeMethod(
                    self, "_on_parse_error",
                    Qt.QueuedConnection,
                    QtCore.Q_ARG(str, str(e)))
            finally:
                QtCore.QMetaObject.invokeMethod(
                    self.btn_load, "setEnabled",
                    Qt.QueuedConnection,
                    QtCore.Q_ARG(bool, True))

        threading.Thread(target=_worker, daemon=True).start()

    @QtCore.pyqtSlot()
    def _render_meshes(self):
        if self._inp_data is None:
            return
        nodes, elements, elsets, etype_map = self._inp_data

        self.view.clear()
        self._meshes.clear()
        self._actors.clear()

        stats_lines = []
        for name, color, label, base_opacity in self._LAYERS:
            ids = elsets.get(name, [])
            if not ids:
                self.log(f"  Elset '{name}' not found in file")
                self._meshes[name] = None
                continue
            self.log(f"  {name}: {len(ids)} elements → build surface...")
            mesh = build_elset_surface(nodes, elements, etype_map, ids)
            self._meshes[name] = mesh
            if mesh is None:
                self.log(f"  {name}: empty mesh")
                continue
            opacity = (self.opacity_slider.value() / 100.0) * base_opacity
            if self._checks[name].isChecked():
                actor = self.view.add_mesh(
                    mesh, color=color, opacity=opacity,
                    show_edges=False, label=label)
                self._actors[name] = actor
            stats_lines.append(
                f"{label}: {len(ids):,} elem, "
                f"{mesh.n_points:,} surf nodes")

        self.view.add_axes(color='white')
        self.view.reset_camera()
        self.stats_lbl.setText("\n".join(stats_lines) if stats_lines else "—")
        self.log("  View updated.")
        # Enable "Send to Assembly" once at least one layer is loaded
        if any(m is not None for m in self._meshes.values()):
            self.btn_send.setEnabled(True)

    @QtCore.pyqtSlot(str)
    def _on_parse_error(self, msg):
        self.log(f"Parse error: {msg}")

    def _on_toggle(self):
        """Show / hide a layer without re-parsing."""
        if not self._inp_data:
            return
        nodes, elements, elsets, etype_map = self._inp_data
        opacity_val = self.opacity_slider.value() / 100.0

        for name, color, label, base_opacity in self._LAYERS:
            mesh = self._meshes.get(name)
            if mesh is None:
                continue
            visible = self._checks[name].isChecked()
            if visible and name not in self._actors:
                actor = self.view.add_mesh(
                    mesh, color=color,
                    opacity=opacity_val * base_opacity,
                    show_edges=False, label=label)
                self._actors[name] = actor
            elif not visible and name in self._actors:
                self.view.remove_actor(self._actors.pop(name))

        self.view.render()

    def _on_opacity(self, value):
        self.opacity_lbl.setText(f"{value}%")
        opacity_val = value / 100.0
        for name, _, _, base_opacity in self._LAYERS:
            actor = self._actors.get(name)
            if actor:
                actor.GetProperty().SetOpacity(opacity_val * base_opacity)
        self.view.render()

    def _on_reset_camera(self):
        self.view.reset_camera()
        self.view.render()

    def _on_toggle_bg(self):
        self._dark_bg = not self._dark_bg
        if self._dark_bg:
            self.view.set_background(gui_theme.PALETTE["viewer_bottom"],
                                     top=gui_theme.PALETTE["viewer_top"])
        else:
            self.view.set_background('#f0f0f0')
        self.view.render()

    def _on_send_to_assembly(self):
        """Set the loaded classified .inp as the active vessel file and switch to the Deploy tab."""
        inp_path = self.inp_w.text().strip()
        if not Path(inp_path).exists():
            self.log(f"File not found: {inp_path}")
            return
        self.app_state['vessel_inp'] = inp_path
        self.log(f"vessel_inp → {inp_path}")
        self.log("Switching to Assembly tab — review surface names (SURF_TL / SURF_FL).")
        # index 4 since Case and Geometry became a single tab
        self.request_tab_switch.emit(4)  # index 4 = tab "4. Deploy + Assembly"


# ═════════════════════════════════════════════════════════════════════════════
# TAB 6: RESULTS (FEA metrics vs post-op CT, TEVAR_validation repo)
# ═════════════════════════════════════════════════════════════════════════════

class ResultsTab(TabBase):
    """
    Last link: if the patient folder contains a **completed** deployment
    ``.odb`` and the stent segmented from the post-op CT
    (``stent_registrato.stl``), compute the agreement metrics between
    simulation and CT.

    The computation is not here: it lives in the ``TEVAR_validation`` repo and
    is launched in a subprocess (``pipeline/validation_runner``). Two separate
    repos, a small contract: the inputs are found by ``run_case.py --list``,
    the outcome comes back in ``status.json``.

    The Stage 1 scripts open the ``.odb`` with ``abaqus python``: on a real run
    they take minutes, which is why the output is shown as it arrives
    (``QProcess``) and not at the end.
    """

    def __init__(self, app_state, parent=None):
        super().__init__(app_state, parent)
        self._proc = None
        self._found = {}
        self._build_params()
        self._build_viewers()

    def _build_params(self):
        self.add_param_label("RESULTS — simulation vs post-operative CT",
                             bold=True)
        self.add_separator()
        self.add_param_label(
            "Required in the patient folder: a <b>completed .odb</b> "
            "(the .sta says COMPLETED SUCCESSFULLY and has increments) and "
            "<b>stent_registrato.stl</b>, the stent from the follow-up CT "
            "already registered in 3D Slicer onto the pre-op CT frame.")

        row = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel("Patient folder:")
        lbl.setMinimumWidth(150)
        row.addWidget(lbl)
        self.case_dir_w = QtWidgets.QLineEdit("")
        row.addWidget(self.case_dir_w, stretch=1)
        btn = QtWidgets.QPushButton("…")
        btn.setMaximumWidth(28)
        btn.clicked.connect(self._pick_dir)
        row.addWidget(btn)
        cont = QtWidgets.QWidget()
        cont.setLayout(row)
        self.params_layout.addWidget(cont)

        self.btn_scan = self.add_button("Find the .odb and the post-op stent",
                                        self._on_scan)

        self.add_separator()
        row_o = QtWidgets.QHBoxLayout()
        lbl_o = QtWidgets.QLabel("Simulation (.odb) to analyse:")
        lbl_o.setMinimumWidth(150)
        row_o.addWidget(lbl_o)
        self.odb_combo = QtWidgets.QComboBox()
        row_o.addWidget(self.odb_combo, stretch=1)
        cont_o = QtWidgets.QWidget()
        cont_o.setLayout(row_o)
        self.params_layout.addWidget(cont_o)

        self.found_w = QtWidgets.QLabel("—")
        self.found_w.setWordWrap(True)
        self.found_w.setProperty("role", "info")
        self.params_layout.addWidget(self.found_w)

        self.add_separator()
        self.fea_w = QtWidgets.QCheckBox(
            "Also stress, wall apposition and energy")
        self.fea_w.setChecked(True)
        self.params_layout.addWidget(self.fea_w)
        self.skip_w = QtWidgets.QCheckBox(
            "Reuse exports already extracted (skip Abaqus)")
        self.params_layout.addWidget(self.skip_w)

        self.add_separator()
        self.btn_run = self.add_button("Compute metrics", self._on_run,
                                       primary=True)
        self.btn_stop = self.add_button("Stop", self._on_stop)
        self.btn_stop.setEnabled(False)
        self.btn_open = self.add_button("Open report folder",
                                        self._on_open_report)
        self.btn_open.setEnabled(False)
        self.summary_w = QtWidgets.QLabel("—")
        self.summary_w.setWordWrap(True)
        self.summary_w.setProperty("role", "mono")
        self.params_layout.addWidget(self.summary_w)
        self.params_layout.addStretch(1)

    def _build_viewers(self):
        self.view_cmp = self.add_viewer(0, 0, "Simulated stent (green) vs post-op "
                                              "CT (grey)")

    # ------------------------------------------------------------------ #
    def showEvent(self, event):
        super().showEvent(event)
        case_dir = self.app_state.get('case_dir')
        if case_dir and not self.case_dir_w.text().strip():
            self.case_dir_w.setText(case_dir)

    def _pick_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Patient folder", self.case_dir_w.text() or "")
        if d:
            self.case_dir_w.setText(d)
            self._on_scan()

    def _case_dir(self):
        return (self.case_dir_w.text().strip()
                or self.app_state.get('case_dir') or "")

    def _on_scan(self):
        from pipeline import validation_runner as vr
        case_dir = self._case_dir()
        if not case_dir or not Path(case_dir).is_dir():
            self.log(f"Invalid folder: {case_dir!r}")
            return
        self.log("Searching for inputs in the patient folder...")
        found = vr.discover(case_dir)
        self._found = found
        if found.get("error"):
            self.found_w.setText(found["error"])
            self.log(f"  {found['error']}")
            return
        self.odb_combo.clear()
        completed = [d for d in found.get("odbs", [])
                     if d["status"] == "completed"]
        for d in completed:
            p = Path(d["odb"])
            self.odb_combo.addItem(f"{p.parent.name}/{p.name} "
                                   f"({d['n_steps']} steps)", d["odb"])
        chosen = found.get("odb")
        if chosen:
            i = self.odb_combo.findData(chosen)
            if i >= 0:
                self.odb_combo.setCurrentIndex(i)
        other = len(found.get("odbs", [])) - len(completed)
        lines = [f"{len(completed)} completed runs"
                 + (f", {other} discarded (datacheck, aborted or running)"
                    if other else ""),
                 f"CT: {Path(found['ct_stl']).name}" if found.get("ct_stl")
                 else "CT: stent_registrato.stl missing",
                 f"centerline: {Path(found['centerline']).name}"
                 if found.get("centerline") else
                 "centerline: none (the CT PCA axis will be used)"]
        for m in found.get("missing", []):
            lines.append(f"MISSING: {m}")
        self.found_w.setText("\n".join(lines))
        for line in lines:
            self.log(f"  {line}")

    def _on_run(self):
        from pipeline import validation_runner as vr
        case_dir = self._case_dir()
        if not case_dir or not Path(case_dir).is_dir():
            self.log("Choose the patient folder first.")
            return
        if not self._found or self._found.get("error"):
            self._on_scan()
        if not self._found or self._found.get("error"):
            return
        odb = self.odb_combo.currentData() or self._found.get("odb")
        if not odb:
            self.log("No completed .odb to analyse.")
            return
        if not self._found.get("ct_stl"):
            self.log("stent_registrato.stl missing: there is nothing to "
                     "compare the simulation against.")
            return
        # the true-lumen centerline is the one the previous tabs already used
        # for the landing zone: it is the same curve, not another one
        cl = (self.app_state.get('centerline_tl')
              or self._found.get("centerline"))
        cmd = vr.command(case_dir, odb=odb, centerline=cl,
                         skip_extract=self.skip_w.isChecked(),
                         with_fea=self.fea_w.isChecked())
        if cmd is None:
            self.log("TEVAR_validation not found: set TEVAR_VALIDATION "
                     "in .env.")
            return
        exe, args = cmd
        self._status_path = vr.status_path(case_dir, odb)
        self.log(f"Analysing {Path(odb).name} (Stage 1 opens the .odb with "
                 "Abaqus: it may take minutes)")

        self._proc = QtCore.QProcess(self)
        self._proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_proc_output)
        self._proc.finished.connect(self._on_proc_finished)
        self._proc.errorOccurred.connect(
            lambda e: self.log(f"process start error: {e}"))
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._proc.start(exe, args)

    def _on_proc_output(self):
        if self._proc is None:
            return
        data = bytes(self._proc.readAllStandardOutput()).decode(
            "utf-8", errors="replace")
        for line in data.splitlines():
            if line.strip():
                self.log(f"  {line.rstrip()}")

    def _on_stop(self):
        if self._proc is not None:
            self.log("stop requested")
            self._proc.kill()

    def _on_proc_finished(self, code, _status):
        from pipeline import validation_runner as vr
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._proc = None
        status = vr.read_status(self._status_path)
        self.summary_w.setText(vr.summarize(status))
        self.btn_open.setEnabled(bool(status.get("out")))
        self._last_out = status.get("out")
        self.log(f"finished with code {code}")
        if code == 0:
            self._render(status)

    def _on_open_report(self):
        out = getattr(self, "_last_out", None)
        if out:
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(Path(out) / "validation")))

    def _render(self, status):
        """Overlay the two point clouds written by the validation, if present."""
        out = status.get("out")
        if not out:
            return
        d = Path(out) / "validation"
        try:
            self.view_cmp.clear()
            for name, color, opacity in (("ct_stent_distance.vtp", "lightgray", 0.5),
                                         ("sim_stent_distance.vtp", "lime", 1.0)):
                p = d / name
                if p.is_file():
                    self.view_cmp.add_mesh(pv.read(str(p)), color=color,
                                           opacity=opacity, label=name.split("_")[0])
            cl = d / "stent_centerline_ct.vtp"
            if cl.is_file():
                self.view_cmp.add_mesh(pv.read(str(cl)), color="deepskyblue",
                                       line_width=3, label="centerline CT")
            try:
                self.view_cmp.add_legend()
            except Exception:
                pass
            self.view_cmp.reset_camera()
            self.view_cmp.add_axes(color='white')
        except Exception as e:
            self.log(f"  Rendering error: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═════════════════════════════════════════════════════════════════════════════

class MainWindow(QtWidgets.QMainWindow):
    """Application window: sidebar with the seven steps, header, pages."""

    #: (sidebar title, header subtitle) of each page, in pipeline order. The
    #: indices are the ones the tabs use among themselves
    #: (``InspectTab.request_tab_switch.emit(4)`` = Deploy).
    PAGES = (
        ("Case & geometry",
         "Patient folder, pathology and device; centerlines and sections are "
         "computed here from the surfaces"),
        ("Vessel mesh",
         "Section smoothing, aorta and flap hexahedral mesh, merge, TL/FL "
         "classification"),
        ("Catheter",
         "Parametric catheter — debug only: the deploy builds it on the "
         "landing zone by itself"),
        ("Landing zone",
         "Proximal and distal implant points, minimum true-lumen diameter, "
         "standard or reduced case"),
        ("Deploy & assembly",
         "Crimp, bend, pre-expansion and progressive release; writes "
         "assembly_final.inp"),
        ("Inspect TL / FL",
         "True lumen, false lumen and flap of the generated deck"),
        ("Results",
         "Completed .odb against the post-operative CT (TEVAR_validation)"),
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("OpenTevar")
        self._fit_to_screen()

        # Shared state across the tabs
        self.app_state = {}

        # Case and geometry are ONE tab: they used to be two, and the second
        # required re-selecting the same files the first had already
        # recognised. Now the surface being worked on is the role's one.
        self.tab_case       = CaseGeometryTab(self.app_state)
        self.tab_preprocess = PreprocessTab(self.app_state)
        self.tab_catheter   = CatheterTab(self.app_state)
        self.tab_lz         = LandingZoneTab(self.app_state)
        self.tab_assembly   = AssemblyTab(self.app_state)
        self.tab_inspect    = InspectTab(self.app_state)
        self.tab_results    = ResultsTab(self.app_state)

        # sidebar shell instead of a QTabWidget: same API for the calls below
        self.tabs = gui_theme.AppShell(
            "OpenTevar", "Endograft deployment in dissected and aneurysmal aortas")
        pages = (self.tab_case, self.tab_preprocess, self.tab_catheter,
                 self.tab_lz, self.tab_assembly, self.tab_inspect,
                 self.tab_results)
        for tab, (title, sub) in zip(pages, self.PAGES):
            self.tabs.addTab(tab, title, sub)
            # here and not in TabBase.__init__: CaseTab builds its rows after
            # the base constructor has returned
            gui_theme.polish_form(tab.params_panel)
            tab.task_failed.connect(
                lambda msg, t=title: self._on_task_failed(t, msg))
        self.tabs.foot.setText("Abaqus/Explicit deck generator")

        # Wire inter-tab signals
        self.tab_inspect.request_tab_switch.connect(self.tabs.setCurrentIndex)
        # freshly generated .vtp files pre-fill the Preprocess fields
        self.tab_case.outputs_ready.connect(
            self.tab_preprocess.prefill_from_geometry)

        self.setCentralWidget(self.tabs)

        # Status bar
        self.status = self.statusBar()
        self.status.showMessage("Ready")

        # The header shows which tabs are running. Polling is simpler and
        # sturdier than wiring every worker's start/finish to the window: the
        # tabs already know whether they are busy (TabBase.is_busy).
        self._busy_timer = QtCore.QTimer(self)
        self._busy_timer.timeout.connect(self._refresh_busy)
        self._busy_timer.start(400)

    def _fit_to_screen(self):
        """Open at 90 % of the available screen, never larger than it.

        A fixed 1400x900 did not fit a 1366x768 laptop and was cramped on a
        2560 px monitor.
        """
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:
            self.resize(1440, 900)
            return
        geo = screen.availableGeometry()
        self.resize(int(geo.width() * 0.9), int(geo.height() * 0.9))
        self.setMinimumSize(min(1100, geo.width()), min(680, geo.height()))
        self.move(geo.center() - self.rect().center())

    def _refresh_busy(self):
        busy = [self.tabs.tabText(i) for i in range(self.tabs.count())
                if getattr(self.tabs.widget(i), "is_busy", lambda: False)()]
        self.tabs.set_busy(busy)

    def _on_task_failed(self, where, message):
        self.tabs.show_error(where, message)
        self.status.showMessage(f"{where}: task failed", 10000)

    def closeEvent(self, event):
        """Ask before closing while a pipeline task is running.

        A QThread destroyed while running aborts the whole process and a
        Python thread cannot be stopped from outside, so closing mid-deploy
        would lose the run with no explanation. The user can still choose to
        close.
        """
        busy = [self.tabs.tabText(i) for i in range(self.tabs.count())
                if getattr(self.tabs.widget(i), "is_busy", lambda: False)()]
        if busy:
            answer = QtWidgets.QMessageBox.question(
                self, "Task running",
                "A task is still running in: " + ", ".join(busy)
                + ".\nClosing now will abort it. Close anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            # exit hard: waiting for a non-interruptible worker would hang
            event.accept()
            os._exit(0)
        event.accept()


def main():
    """Start the GUI. Also the entry point used by launch_gui.py, which runs
    the dependency pre-check first and then calls this function."""
    gui_theme.enable_high_dpi()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("TEVAR Pipeline")
    gui_theme.apply(app)
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
