"""
gui_mesh.py
===========
Preview meshes for the GUI viewers, read from Abaqus ``.inp`` files and split
by **what the elements are**, not by how they are stored.

Why a separate reader. ``tevar_gui.inp_to_pyvista`` builds one grid with one
cell type, taken from the first element block: on a device ``.inp`` (solid
struts ``C3D8R`` + membrane graft ``M3D4R``) it drew the struts and silently
dropped every graft quad. The Deploy view must show the stent clearly and the
graft as a light, secondary skin (the stent is what tells the device apart),
so here every ``*Element`` block keeps its own type and the blocks are grouped
into ``stent`` (solids, beams) and ``graft`` (membranes, shells, surface
elements).

Display only: nothing here is written into a deck.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Abaqus type prefix -> (VTK cell type, number of corner nodes used).
#: Higher-order elements are drawn with their corner nodes only.
_VTK_CELLS = (
    ("C3D8", 12, 8),    # VTK_HEXAHEDRON
    ("C3D20", 12, 8),
    ("C3D6", 13, 6),    # VTK_WEDGE
    ("C3D15", 13, 6),
    ("C3D10", 10, 4),   # VTK_TETRA
    ("C3D4", 10, 4),
    ("M3D4", 9, 4),     # VTK_QUAD
    ("M3D8", 9, 4),
    ("S4", 9, 4),
    ("S8", 9, 4),
    ("SFM3D4", 9, 4),
    ("M3D3", 5, 3),     # VTK_TRIANGLE
    ("M3D6", 5, 3),
    ("S3", 5, 3),
    ("SFM3D3", 5, 3),
    ("B3", 3, 2),       # VTK_LINE (beams: B31, B32, B33)
    ("T3D", 3, 2),      # trusses
)

#: Element type prefixes that make up the graft (fabric) of a device.
_GRAFT_PREFIXES = ("M3D", "S3", "S4", "S8", "SFM")


def _cell_spec(etype: str):
    """(vtk_type, n_nodes) for an Abaqus element type, or None if unknown."""
    et = etype.upper()
    # longest prefix first, so SFM3D4 does not match S... and C3D10 not C3D1
    for prefix, vtk, n in sorted(_VTK_CELLS, key=lambda c: -len(c[0])):
        if et.startswith(prefix):
            return vtk, n
    return None


def component_of(etype: str) -> str:
    """``"graft"`` for membranes/shells/surface elements, else ``"stent"``."""
    return "graft" if etype.upper().startswith(_GRAFT_PREFIXES) else "stent"


def read_element_blocks(inp_path):
    """Nodes and element blocks of an ``.inp``, each block with its own type.

    Returns ``(nodes, blocks)``: ``nodes`` maps id -> (x, y, z); ``blocks`` is
    a list of ``(etype, [connectivity, ...])``. Continuation lines of long
    elements (``C3D20``) are joined.
    """
    nodes: dict[int, tuple[float, float, float]] = {}
    blocks: list[tuple[str, list[list[int]]]] = []
    mode = None
    pending: list[int] = []
    with open(inp_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("**"):
                continue
            if s.startswith("*"):
                if pending and blocks:
                    blocks[-1][1].append(pending)
                pending = []
                head = [p.strip() for p in s.lstrip("*").split(",")]
                kw = head[0].lower()
                if kw == "node":
                    mode = "node"
                elif kw == "element":
                    etype = ""
                    for p in head[1:]:
                        k, _, v = p.partition("=")
                        if k.strip().lower() == "type":
                            etype = v.strip()
                    blocks.append((etype, []))
                    mode = "elem"
                else:
                    mode = None
                continue
            parts = [p for p in (x.strip() for x in s.split(",")) if p]
            try:
                if mode == "node" and len(parts) >= 4:
                    nodes[int(parts[0])] = tuple(float(x) for x in parts[1:4])
                elif mode == "elem":
                    ids = [int(x) for x in parts]
                    # a line ending with a comma continues on the next one
                    if pending:
                        pending.extend(ids)
                    else:
                        pending = ids
                    if not s.endswith(","):
                        blocks[-1][1].append(pending)
                        pending = []
            except ValueError:
                pending = []
    if pending and blocks:
        blocks[-1][1].append(pending)
    return nodes, blocks


def _grid(points, id_to_idx, blocks):
    """One UnstructuredGrid from several typed blocks (None if no cell)."""
    import pyvista as pv

    cells: list[int] = []
    types: list[int] = []
    for etype, elements in blocks:
        spec = _cell_spec(etype)
        if spec is None:
            continue
        vtk, n = spec
        for e in elements:
            conn = e[1:1 + n]          # e[0] is the element id
            if len(conn) != n:
                continue
            try:
                cells.extend([n] + [id_to_idx[i] for i in conn])
            except KeyError:
                continue
            types.append(vtk)
    if not types:
        return None
    return pv.UnstructuredGrid(np.asarray(cells),
                               np.asarray(types, dtype=np.uint8), points)


def device_components(inp_path):
    """``{"stent": grid | None, "graft": grid | None}`` from a device ``.inp``.

    Both grids share the same point array (the whole node table), so a rigid
    transform applied to one ``points`` array must be applied to the other
    too; :func:`transform_components` does it.
    """
    if not inp_path or not Path(inp_path).exists():
        return {"stent": None, "graft": None}
    nodes, blocks = read_element_blocks(inp_path)
    if not nodes:
        return {"stent": None, "graft": None}
    ids = sorted(nodes)
    id_to_idx = {nid: i for i, nid in enumerate(ids)}
    pts = np.array([nodes[i] for i in ids], dtype=float)
    out = {}
    for comp in ("stent", "graft"):
        mine = [b for b in blocks if component_of(b[0]) == comp]
        out[comp] = _grid(pts, id_to_idx, mine) if mine else None
    return out


def transform_components(components, R, t):
    """Apply ``x -> R x + t`` to every grid, returning new grids."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    out = {}
    for name, g in components.items():
        if g is None:
            out[name] = None
            continue
        g = g.copy(deep=True)
        g.points = (R @ np.asarray(g.points).T).T + t
        out[name] = g
    return out
