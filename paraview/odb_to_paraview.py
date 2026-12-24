# -*- coding: utf-8 -*-
"""
odb_to_paraview.py  --  TEVAR deployment -> ParaView time series.

Runs INSIDE the Abaqus Python environment (Python 2.7 + odbAccess), the SAME
interpreter used by `results/extract_odb.py`.  ParaView cannot open
an .odb directly, so this script reads the .odb and writes, for EVERY frame of
EVERY step, the *deformed* mesh of each requested instance as an XML
unstructured-grid file (.vtu), plus one ParaView collection file (.pvd) that
ties the whole sequence together as an animation.
COPY AND PASTE THIS IN THE PYCHARM TERMINAL
-------
cd <patient>\run
abaqus python ..\paraview\odb_to_paraview.py assembly_final_v3.odb --out paraview_export
------
Difference from extract_odb.py: that one exports only the LAST frame for the
metrics report; THIS one walks the full time history so you can build a video
of the stent deployment.

Robust to incomplete/locked/corrupt .odb: each frame is read inside a try/except
and only committed if it reads cleanly.  If the .odb cannot be read past some
frame (e.g. the job is still running), extraction STOPS and finalizes the .pvd
with the frames already exported instead of crashing.

Output (default: ./paraview_export/):

    deployment.pvd                 <- OPEN THIS IN PARAVIEW (all parts together)
    STENT-1.pvd                    <- one collection per instance (per-part styling
    AORTA-1-1.pvd                     and used by make_video.py)
    CATH-1.pvd
    vtu/STENT-1_0000.vtu           <- one .vtu per (instance, frame)
    vtu/STENT-1_0001.vtu
    vtu/AORTA-1-1_0000.vtu
    vtu/CATH-1_0000.vtu
    ...
    meta.json                      <- steps, frames, fields, times actually written

The .pvd lists each instance as a separate ParaView "part" at each timestep, so
in ParaView the deployment opens as a single multi-block time series: you can
style the stent (metal), the aortic wall (translucent) and the catheter
independently, scrub the timeline and export the movie.

Fields written (only those actually present in the odb):
    U            nodal displacement vector  + |U| magnitude   (point data)
    S_Mises      nodal-averaged von Mises stress              (point data)
    S_MaxPrinc   nodal-averaged max principal stress          (point data)
    PEEQ         nodal-averaged equiv. plastic strain         (point data)
    RF_mag       nodal reaction-force magnitude               (point data)
                 -> the contact/constraint force at each node (use it to colour
                    the aortic wall: where the stent pushes, RF is high)
    CF_mag       nodal concentrated-force magnitude           (point data)
    STATUS       element status (1=alive, 0=deleted)          (cell data, if any)
    Part         integer id of the instance                   (cell data)

IMPORTANT: every field is read with getSubset(region=instance).  Node and
element labels are NOT unique across instances (the stent and the aorta both
have a node "5"), so without restricting to the instance the displacement of one
part leaks onto another and the exported mesh comes out shredded.

How to run (from the folder that contains the .odb, e.g. <patient>/run/):

    abaqus python odb_to_paraview.py assembly_final_contactfix_v3.odb \
        --out paraview_export

    # only the stent and the wall, every 2nd frame, only the release steps:
    abaqus python odb_to_paraview.py job.odb \
        --instances STENT-1,AORTA-1-1 --every 2 --steps Step-5,Step-6

Useful flags:
    --out DIR            output folder            (default: paraview_export)
    --instances A,B,C    instances to export      (default: ALL in the assembly)
    --steps  S1,S2       steps to export          (default: ALL, in odb order)
    --every  N           keep 1 frame out of N    (default: 1 = every frame)
    --first-of-step      keep only the first frame of each step (very light)
    --no-stress          skip S / PEEQ / RF / CF (geometry-only, much faster)

This file is dependency-light: it uses odbAccess + the std-lib only.
"""

from __future__ import print_function

import os
import sys
import json

try:
    from odbAccess import openOdb
    from abaqusConstants import NODAL, ELEMENT_NODAL, CENTROID, MISES, MAX_PRINCIPAL
    _HAVE_ODB = True
except Exception:
    # Lets the file be imported / lint-parsed outside Abaqus.
    _HAVE_ODB = False


# --------------------------------------------------------------------------- #
#  Abaqus element type  ->  (VTK cell type id, number of CORNER nodes to keep) #
#  Quadratic elements are linearised (corner nodes only) for a robust,        #
#  version-independent export; that is plenty for a deployment movie.          #
# --------------------------------------------------------------------------- #
VTK_HEX, VTK_WEDGE, VTK_TET = 12, 13, 10
VTK_QUAD, VTK_TRI, VTK_LINE, VTK_VERTEX = 9, 5, 3, 1

ELEM_MAP = {
    # 3D solids (hex)
    "C3D8": (VTK_HEX, 8), "C3D8R": (VTK_HEX, 8), "C3D8I": (VTK_HEX, 8),
    "C3D8H": (VTK_HEX, 8), "C3D20": (VTK_HEX, 8), "C3D20R": (VTK_HEX, 8),
    # wedges
    "C3D6": (VTK_WEDGE, 6), "C3D15": (VTK_WEDGE, 6),
    # tets
    "C3D4": (VTK_TET, 4), "C3D10": (VTK_TET, 4), "C3D10M": (VTK_TET, 4),
    # shells / membranes / surface elements (quad)
    "S4": (VTK_QUAD, 4), "S4R": (VTK_QUAD, 4), "S4R5": (VTK_QUAD, 4),
    "M3D4": (VTK_QUAD, 4), "M3D4R": (VTK_QUAD, 4),
    "SFM3D4": (VTK_QUAD, 4), "SFM3D4R": (VTK_QUAD, 4),
    "SFM3D4R5": (VTK_QUAD, 4),
    # shells / membranes / surface elements (tri)
    "S3": (VTK_TRI, 3), "S3R": (VTK_TRI, 3),
    "M3D3": (VTK_TRI, 3), "SFM3D3": (VTK_TRI, 3),
    # beams / trusses (line)
    "T3D2": (VTK_LINE, 2), "T3D3": (VTK_LINE, 2),
    "B31": (VTK_LINE, 2), "B32": (VTK_LINE, 2),
}

# nodal vector fields exported as a magnitude scalar (name -> output name)
VECTOR_MAG_FIELDS = [("RF", "RF_mag"), ("CF", "CF_mag")]


def _vtk_for(elem_type):
    """Return (vtk_type, n_corner) for an Abaqus element type, or (None, 0)."""
    t = elem_type.upper()
    if t in ELEM_MAP:
        return ELEM_MAP[t]
    # heuristics for types not in the table
    if t.startswith("C3D8") or t.startswith("C3D20"):
        return (VTK_HEX, 8)
    if t.startswith("C3D6") or t.startswith("C3D15"):
        return (VTK_WEDGE, 6)
    if t.startswith("C3D4") or t.startswith("C3D10"):
        return (VTK_TET, 4)
    if t.startswith(("S4", "M3D4", "SFM3D4")):
        return (VTK_QUAD, 4)
    if t.startswith(("S3", "M3D3", "SFM3D3")):
        return (VTK_TRI, 3)
    if t.startswith(("T3D", "B3", "B2")):
        return (VTK_LINE, 2)
    return (None, 0)


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #
def _parse_args(argv):
    cfg = {"odb": None, "out": "paraview_export", "instances": None,
           "steps": None, "every": 1, "first_of_step": False, "stress": True,
           "tag_elsets": ["ECATHETER", "ECATHETER1"]}
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out":
            cfg["out"] = argv[i + 1]; i += 2
        elif a == "--instances":
            cfg["instances"] = [s.strip() for s in argv[i + 1].split(",") if s.strip()]; i += 2
        elif a == "--steps":
            cfg["steps"] = [s.strip() for s in argv[i + 1].split(",") if s.strip()]; i += 2
        elif a == "--tag-elsets":
            cfg["tag_elsets"] = [s.strip() for s in argv[i + 1].split(",") if s.strip()]; i += 2
        elif a == "--every":
            cfg["every"] = max(1, int(argv[i + 1])); i += 2
        elif a == "--first-of-step":
            cfg["first_of_step"] = True; i += 1
        elif a == "--no-stress":
            cfg["stress"] = False; i += 1
        elif a in ("-h", "--help"):
            print(__doc__); raise SystemExit(0)
        elif a.startswith("--"):
            sys.stderr.write("Unknown flag: %s\n" % a); i += 1
        else:
            pos.append(a); i += 1
    if not pos:
        raise SystemExit("Usage: abaqus python odb_to_paraview.py <job.odb> "
                         "[--out DIR] [--instances A,B] [--steps S1,S2] "
                         "[--every N] [--first-of-step] [--no-stress]")
    cfg["odb"] = pos[0]
    return cfg


# --------------------------------------------------------------------------- #
#  Mesh (built once per instance from the reference configuration)            #
# --------------------------------------------------------------------------- #
class InstanceMesh(object):
    """Static topology of one instance: point list + VTK cells.

    label2idx maps Abaqus node label -> 0-based point index, so per-frame field
    values (keyed by node label) can be scattered onto the point array.
    """
    def __init__(self, instance, tag_elsets=None):
        self.name = instance.name
        self.node_labels = []        # index -> Abaqus node label
        self.label2idx = {}          # node label -> point index
        self.ref = []                # index -> (x,y,z) reference coords
        for n in instance.nodes:
            self.label2idx[n.label] = len(self.node_labels)
            self.node_labels.append(n.label)
            c = n.coordinates
            self.ref.append((c[0], c[1], c[2]))

        self.cell_conn = []          # list of [pt indices]
        self.cell_types = []         # parallel VTK type ids
        self.cell_elabels = []       # Abaqus element label per kept cell
        skipped = {}
        for e in instance.elements:
            vtk_t, ncorner = _vtk_for(e.type)
            if vtk_t is None:
                skipped[e.type] = skipped.get(e.type, 0) + 1
                continue
            conn = e.connectivity[:ncorner]
            try:
                idx = [self.label2idx[lab] for lab in conn]
            except KeyError:
                continue  # element references a node not in this instance
            self.cell_conn.append(idx)
            self.cell_types.append(vtk_t)
            self.cell_elabels.append(e.label)
        self.skipped = skipped

        # Per-cell ESET tag (which named element set a cell belongs to): value =
        # index in tag_elsets, or -1 if none. Used by make_video.py to hide the
        # catheter sets once they are no longer needed (e.g. ECATHETER after
        # Step-2, ECATHETER1 after Step-5).
        self.cell_eset = None
        if tag_elsets:
            label2val = {}
            for vi, en in enumerate(tag_elsets):
                es = None
                try:
                    es = instance.elementSets[en]
                except Exception:
                    es = None
                if es is None:
                    continue
                try:
                    elems = es.elements
                    # instance-level sets give a flat sequence; be defensive
                    try:
                        flat = list(elems) if hasattr(elems[0], "label") \
                            else [e2 for grp in elems for e2 in grp]
                    except Exception:
                        flat = list(elems)
                    for e2 in flat:
                        label2val[e2.label] = vi
                except Exception:
                    continue
            if label2val:
                self.cell_eset = [label2val.get(el, -1)
                                  for el in self.cell_elabels]

    def n_points(self):
        return len(self.node_labels)

    def n_cells(self):
        return len(self.cell_conn)


# --------------------------------------------------------------------------- #
#  Per-frame field extraction  (ALL restricted to region=instance)            #
# --------------------------------------------------------------------------- #
def _deformed_points(mesh, frame, instance):
    """Single pass over U (restricted to `instance`) for one frame. Returns
    (points_flat, umag_per_point, uvec_flat):
        points_flat : [x0,y0,z0, x1,y1,z1, ...] deformed coordinates
        umag        : [|U0|, |U1|, ...]
        uvec_flat   : [ux0,uy0,uz0, ...] displacement vector (point data)."""
    n = mesh.n_points()
    pts = []
    for c in mesh.ref:
        pts.append(c[0]); pts.append(c[1]); pts.append(c[2])
    umag = [0.0] * n
    uvec = [0.0] * (3 * n)

    sub = frame.fieldOutputs["U"].getSubset(region=instance)
    for v in sub.values:
        idx = mesh.label2idx.get(v.nodeLabel)
        if idx is None:
            continue
        d = v.data
        b = 3 * idx
        pts[b] += d[0]; pts[b + 1] += d[1]; pts[b + 2] += d[2]
        uvec[b] = d[0]; uvec[b + 1] = d[1]; uvec[b + 2] = d[2]
        umag[idx] = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5

    return pts, umag, uvec


def _nodal_reduce(mesh, fld, instance, invariant=None, position=ELEMENT_NODAL,
                  magnitude=False):
    """Nodal-averaged scalar from FieldOutput `fld`, restricted to `instance`.

    - invariant: e.g. MISES / MAX_PRINCIPAL for a tensor field (else use raw).
    - position : ELEMENT_NODAL for S/PEEQ, NODAL for RF/CF/U-like fields.
    - magnitude: True for vector fields (RF, CF) -> sqrt(sum d_i^2).

    Returns a per-point list, or None if the field is unavailable.  Reads with
    region=instance so shared labels across instances do not collide."""
    if fld is None:
        return None
    if invariant is not None:
        try:
            fld = fld.getScalarField(invariant=invariant)
        except Exception:
            return None
    sub = None
    try:
        sub = fld.getSubset(region=instance, position=position)
    except Exception:
        try:
            sub = fld.getSubset(region=instance)
        except Exception:
            return None

    n = mesh.n_points()
    acc = [0.0] * n
    cnt = [0] * n
    got = False
    for v in sub.values:
        lab = getattr(v, "nodeLabel", None)
        if lab is None:
            continue
        idx = mesh.label2idx.get(lab)
        if idx is None:
            continue
        d = v.data
        if magnitude:
            try:
                val = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5
            except (TypeError, IndexError):
                try:
                    val = abs(d)
                except Exception:
                    continue
        else:
            try:
                val = float(d)
            except (TypeError, ValueError):
                try:
                    val = float(d[0])
                except Exception:
                    continue
        acc[idx] += val
        cnt[idx] += 1
        got = True
    if not got:
        return None
    out = [0.0] * n
    for i in range(n):
        if cnt[i]:
            out[i] = acc[i] / cnt[i]
    return out


def _cell_status(mesh, frame, instance):
    """Per-cell STATUS (1 alive / 0 deleted) if present, restricted to instance."""
    fos = frame.fieldOutputs
    if "STATUS" not in fos.keys():
        return None
    try:
        sub = fos["STATUS"].getSubset(region=instance, position=CENTROID)
    except Exception:
        try:
            sub = fos["STATUS"].getSubset(region=instance)
        except Exception:
            return None
    by_elem = {}
    for v in sub.values:
        by_elem[v.elementLabel] = v.data
    if not by_elem:
        return None
    return [by_elem.get(el, 1.0) for el in mesh.cell_elabels]


# --------------------------------------------------------------------------- #
#  VTU / PVD writers (ASCII XML, no external deps)                            #
# --------------------------------------------------------------------------- #
def _write_vtu(path, mesh, points, point_arrays, cell_arrays):
    """point_arrays / cell_arrays: list of (name, ncomp, flat_values)."""
    npts = mesh.n_points()
    ncells = mesh.n_cells()

    offsets = []
    conn_flat = []
    off = 0
    for c in mesh.cell_conn:
        conn_flat.extend(c)
        off += len(c)
        offsets.append(off)

    f = open(path, "w")
    try:
        w = f.write
        w('<?xml version="1.0"?>\n')
        w('<VTKFile type="UnstructuredGrid" version="0.1" '
          'byte_order="LittleEndian">\n')
        w('  <UnstructuredGrid>\n')
        w('    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (npts, ncells))

        if point_arrays:
            scal = next((nm for nm, nc, _ in point_arrays if nc == 1), "")
            vec = next((nm for nm, nc, _ in point_arrays if nc == 3), "")
            w('      <PointData Scalars="%s" Vectors="%s">\n' % (scal, vec))
            for name, ncomp, vals in point_arrays:
                w('        <DataArray type="Float32" Name="%s" '
                  'NumberOfComponents="%d" format="ascii">\n' % (name, ncomp))
                _write_floats(w, vals)
                w('        </DataArray>\n')
            w('      </PointData>\n')

        if cell_arrays:
            w('      <CellData>\n')
            for name, ncomp, vals in cell_arrays:
                w('        <DataArray type="Float32" Name="%s" '
                  'NumberOfComponents="%d" format="ascii">\n' % (name, ncomp))
                _write_floats(w, vals)
                w('        </DataArray>\n')
            w('      </CellData>\n')

        w('      <Points>\n')
        w('        <DataArray type="Float32" NumberOfComponents="3" '
          'format="ascii">\n')
        _write_floats(w, points)
        w('        </DataArray>\n')
        w('      </Points>\n')

        w('      <Cells>\n')
        w('        <DataArray type="Int64" Name="connectivity" '
          'format="ascii">\n')
        _write_ints(w, conn_flat)
        w('        </DataArray>\n')
        w('        <DataArray type="Int64" Name="offsets" format="ascii">\n')
        _write_ints(w, offsets)
        w('        </DataArray>\n')
        w('        <DataArray type="UInt8" Name="types" format="ascii">\n')
        _write_ints(w, mesh.cell_types)
        w('        </DataArray>\n')
        w('      </Cells>\n')

        w('    </Piece>\n')
        w('  </UnstructuredGrid>\n')
        w('</VTKFile>\n')
    finally:
        f.close()


def _write_floats(w, vals, per_line=6):
    buf = []
    for i, x in enumerate(vals):
        buf.append("%.6g" % x)
        if (i + 1) % per_line == 0:
            buf.append("\n")
        else:
            buf.append(" ")
    w("".join(buf))
    if not vals or len(vals) % per_line != 0:
        w("\n")


def _write_ints(w, vals, per_line=12):
    buf = []
    for i, x in enumerate(vals):
        buf.append(str(int(x)))
        if (i + 1) % per_line == 0:
            buf.append("\n")
        else:
            buf.append(" ")
    w("".join(buf))
    if not vals or len(vals) % per_line != 0:
        w("\n")


def _write_pvd(path, entries):
    """entries: list of (timestep, part_id, relative_file)."""
    f = open(path, "w")
    try:
        w = f.write
        w('<?xml version="1.0"?>\n')
        w('<VTKFile type="Collection" version="0.1" '
          'byte_order="LittleEndian">\n')
        w('  <Collection>\n')
        for t, part, rel in entries:
            w('    <DataSet timestep="%.8g" part="%d" file="%s"/>\n'
              % (t, part, rel))
        w('  </Collection>\n')
        w('</VTKFile>\n')
    finally:
        f.close()


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #
def main(argv):
    cfg = _parse_args(argv)
    if not _HAVE_ODB:
        raise SystemExit("odbAccess not available: run me with `abaqus python` "
                         "(or `abaqus viewer -noGUI odb_to_paraview.py -- ...`).")

    outdir = cfg["out"]
    vtudir = os.path.join(outdir, "vtu")
    if not os.path.isdir(vtudir):
        os.makedirs(vtudir)
    else:
        # [fix 2026-06-22] Remove stale frames/collections from a previous
        # run. An incomplete/aborted re-extraction otherwise leaves OLD .vtu
        # frames mixed with new ones (e.g. pre-getSubset-fix frames with
        # inverted hexes) -> "dirty stent" in the video. Clean first.
        for _f in os.listdir(vtudir):
            if _f.endswith(".vtu"):
                try: os.remove(os.path.join(vtudir, _f))
                except OSError: pass
        for _f in os.listdir(outdir):
            if _f.endswith(".pvd"):
                try: os.remove(os.path.join(outdir, _f))
                except OSError: pass

    print("Opening %s ..." % cfg["odb"])
    odb = openOdb(cfg["odb"], readOnly=True)
    try:
        asm = odb.rootAssembly
        all_inst = list(asm.instances.keys())
        want = cfg["instances"] or all_inst
        inst_names = []
        for nm in want:
            if nm in all_inst:
                inst_names.append(nm)
            else:
                cand = [k for k in all_inst if k.upper() == nm.upper()]
                if cand:
                    inst_names.append(cand[0])
                else:
                    sys.stderr.write("  [warn] instance '%s' not found "
                                     "(have: %s)\n" % (nm, ", ".join(all_inst)))
        if not inst_names:
            raise SystemExit("No matching instances; aborting.")

        # build static meshes once
        meshes = {}
        instances = {}
        part_id = {}
        for pid, nm in enumerate(inst_names):
            inst = asm.instances[nm]
            instances[nm] = inst
            meshes[nm] = InstanceMesh(inst, cfg.get("tag_elsets"))
            part_id[nm] = pid
            m = meshes[nm]
            msg = "  mesh '%s': %d points, %d cells" % (nm, m.n_points(), m.n_cells())
            if m.skipped:
                msg += "  (skipped: %s)" % ", ".join(
                    "%s x%d" % (k, v) for k, v in m.skipped.items())
            print(msg)

        step_keys = list(odb.steps.keys())
        if cfg["steps"]:
            step_keys = [s for s in step_keys if s in cfg["steps"]]
            if not step_keys:
                raise SystemExit("None of the requested steps exist; aborting.")

        pvd_entries = []
        per_inst_entries = {}
        meta_frames = []
        point_fields = set()
        cell_fields = set()
        t_offset = 0.0
        gframe = 0
        aborted = False

        for sname in step_keys:
            step = odb.steps[sname]
            frames = step.frames
            nf = len(frames)
            print("Step '%s': %d frames" % (sname, nf))
            for fi in range(nf):
                keep = (fi % cfg["every"] == 0) or (fi == nf - 1)
                if cfg["first_of_step"]:
                    keep = (fi == 0)
                if not keep:
                    continue

                # Read the whole frame inside a try: a partially written /
                # corrupt .odb raises an AbaqusException ("Handle is not to an
                # Array object ... File may be unusable") at the unwritten
                # frontier.  Stage the frame and only commit if it reads cleanly,
                # then stop and finalize with whatever was already exported.
                try:
                    frame = frames[fi]
                    tval = t_offset + frame.frameValue
                    frame_pvd = []
                    frame_inst = []

                    for nm in inst_names:
                        mesh = meshes[nm]
                        inst = instances[nm]
                        if mesh.n_cells() == 0:
                            continue
                        pts, umag, uvec = _deformed_points(mesh, frame, inst)

                        parrays = [("U", 3, uvec), ("U_mag", 1, umag)]
                        if cfg["stress"]:
                            fos = frame.fieldOutputs       # fetched ONCE
                            keys = fos.keys()
                            if "S" in keys:
                                Sf = fos["S"]
                                mis = _nodal_reduce(mesh, Sf, inst, MISES,
                                                    ELEMENT_NODAL)
                                if mis is not None:
                                    parrays.append(("S_Mises", 1, mis))
                                mxp = _nodal_reduce(mesh, Sf, inst, MAX_PRINCIPAL,
                                                    ELEMENT_NODAL)
                                if mxp is not None:
                                    parrays.append(("S_MaxPrinc", 1, mxp))
                            if "PEEQ" in keys:
                                peeq = _nodal_reduce(mesh, fos["PEEQ"], inst,
                                                     None, ELEMENT_NODAL)
                                if peeq is not None:
                                    parrays.append(("PEEQ", 1, peeq))
                            for src_name, out_name in VECTOR_MAG_FIELDS:
                                if src_name in keys:
                                    arr = _nodal_reduce(mesh, fos[src_name], inst,
                                                        None, NODAL, magnitude=True)
                                    if arr is not None:
                                        parrays.append((out_name, 1, arr))

                        carrays = [("Part", 1, [part_id[nm]] * mesh.n_cells())]
                        status = _cell_status(mesh, frame, inst)
                        if status is not None:
                            carrays.append(("STATUS", 1, status))
                        if mesh.cell_eset is not None:
                            carrays.append(("ESET", 1, mesh.cell_eset))

                        fname = "%s_%04d.vtu" % (nm, gframe)
                        _write_vtu(os.path.join(vtudir, fname), mesh, pts,
                                   parrays, carrays)
                        for pn, _, _ in parrays:
                            point_fields.add(pn)
                        for cn, _, _ in carrays:
                            cell_fields.add(cn)
                        rel = os.path.join("vtu", fname).replace("\\", "/")
                        frame_pvd.append((tval, part_id[nm], rel))
                        frame_inst.append((nm, tval, rel))
                except Exception as e:
                    sys.stderr.write(
                        "\n  [stop] cannot read frame index %d of step '%s': %s\n"
                        "         The .odb looks incomplete / locked / corrupt "
                        "(often the job is still running or did not finish "
                        "writing).  Finalizing with the %d frame(s) already "
                        "exported.\n" % (fi, sname, e, gframe))
                    aborted = True
                    break

                # commit the frame (it read cleanly)
                pvd_entries.extend(frame_pvd)
                for nm, tt, rel in frame_inst:
                    per_inst_entries.setdefault(nm, []).append((tt, rel))
                meta_frames.append({"global": gframe, "step": sname,
                                    "frame_id": frame.frameId,
                                    "time": tval})
                print("  frame %d (step time %g) -> t=%g  [%s]"
                      % (frame.frameId, frame.frameValue, tval,
                         ", ".join(inst_names)))
                gframe += 1

            if aborted:
                break
            if nf:
                t_offset += frames[-1].frameValue

        pvd_path = os.path.join(outdir, "deployment.pvd")
        _write_pvd(pvd_path, pvd_entries)

        # one .pvd per instance (single-part) for easy per-part styling
        inst_pvds = {}
        for nm in inst_names:
            ents = [(t, 0, rel) for (t, rel) in per_inst_entries.get(nm, [])]
            if not ents:
                continue
            ipath = os.path.join(outdir, "%s.pvd" % nm)
            _write_pvd(ipath, ents)
            inst_pvds[nm] = os.path.basename(ipath)

        meta = {
            "odb": os.path.abspath(cfg["odb"]),
            "instances": inst_names,
            "part_ids": part_id,
            "instance_pvds": inst_pvds,
            "steps": step_keys,
            "n_written_frames": len(meta_frames),
            "frames": meta_frames,
            "point_fields": sorted(point_fields),
            "cell_fields": sorted(cell_fields),
            "elset_tags": ({en: vi for vi, en in enumerate(cfg.get("tag_elsets") or [])}
                           if "ESET" in cell_fields else {}),
            "stress_exported": cfg["stress"],
            "note": "Open deployment.pvd in ParaView. Coordinates are deformed "
                    "(reference + U). Stress in odb units (MPa if SI-mm); "
                    "RF_mag is the nodal reaction/contact force.",
        }
        mf = open(os.path.join(outdir, "meta.json"), "w")
        json.dump(meta, mf, indent=2)
        mf.close()

        print("\nDone. Wrote %d frames x %d instances."
              % (len(meta_frames), len(inst_names)))
        print("Point fields: %s" % ", ".join(sorted(point_fields)))
        if aborted:
            print("NOTE: extraction stopped early because the .odb could not be "
                  "read past frame %d." % len(meta_frames))
            print("      If the analysis is still running, wait for it to finish "
                  "(no .lck file) and re-run; if the job crashed, use a "
                  "completed .odb.")
            if not meta_frames:
                print("      No readable frames were found -> no video can be "
                      "made from this .odb.")
        print("Open in ParaView:  %s" % os.path.abspath(pvd_path))
    finally:
        odb.close()


if __name__ == "__main__":
    main(sys.argv[1:])
