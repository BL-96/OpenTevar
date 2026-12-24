"""
pipeline/vmtk_runner.py
=======================
Bridge to VMTK, which lives in a separate interpreter.

**Why a subprocess and not an import.** Until VMTK 1.5 the only VMTK was a
standalone conda env with Python 3.6 and VTK 8.1, which cannot live in the
pipeline process (Python 3.10+, recent VTK). Since VMTK 1.5 there are pip
wheels (``pip install vmtk``, Python >= 3.12, VTK 9.6) that do live in the
pipeline environment; the subprocess is kept because it serves both: with
``vmtk`` importable in the current interpreter, the subprocess is simply
that interpreter (``vmtk_python``), and a VTK crash inside VMTK cannot take
the GUI down with it. Checked on 2026-11-28: VMTK 1.5.2 from pip gives the
CASE0 aorta centerline bit-identical to the one shipped in
``examples/CASE0/geom`` (260 points, 259.7 mm).

This file has **two halves**:

* the *caller* half (``vmtk_python()``, ``centerline()``), importable normally
  by the pipeline and the GUI;
* the *driver* half (``_main()``), executed by this same file when the VMTK
  interpreter runs it. The ``vmtk``/``vtk`` imports live in there, never at
  module level, so importing from the pipeline side does not blow up.

**The ``pointlist`` seed selector of the CLI cannot be used.** In this
installation ``vmtkcenterlines.py`` line 128 does ``range(len(...)/3)``, which
in Python 3 is a ``TypeError``: Python 2 code never updated. The driver works
around it by converting the coordinates into *point ids* with a
``vtkPointLocator`` — exactly what that selector would do — and using the
``idlist`` selector, which does not have the bug.

Validation (2026-09-11, porcine case, ``flap_extended.stl``): the centerline
regenerated from here matches the hand-made ``flap_centerline.vtp`` within
**0.31 mm median and 0.50 mm at the 95th percentile**, median radius 1.256 vs
1.253 mm. See ``docs/GEOM_FRONTEND.md``.
"""

#   NB: no ``from __future__ import annotations`` and no type annotations in
#   the signatures — half of this file runs under Python 3.6.

import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["vmtk_python", "have_vmtk", "centerline", "VmtkNotFound", "VmtkFailed"]


class VmtkNotFound(RuntimeError):
    """The VMTK interpreter was not found."""


class VmtkFailed(RuntimeError):
    """VMTK started but returned an error."""


# --------------------------------------------------------------------------- #
# CALLER half — runs in the pipeline interpreter
# --------------------------------------------------------------------------- #

#: Paths where the VMTK interpreter is looked for, in order. The first that
#: exists wins. Overridden by the ``VMTK_PYTHON`` environment variable.
VMTK_CANDIDATES = (
    Path.home() / "VMTK" / "python.exe",
    Path.home() / "vmtk" / "python.exe",
    Path("C:/VMTK/python.exe"),
)


def vmtk_python(explicit=None):
    """Path of the VMTK interpreter.

    Order: explicit argument, ``$VMTK_PYTHON``, the current interpreter if it
    can import ``vmtk`` (``pip install vmtk``), the known candidates, finally
    ``vmtkcenterlines`` on the PATH. Raises ``VmtkNotFound`` with a message
    saying where it looked: never fail silently.
    """
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise VmtkNotFound(f"VMTK_PYTHON given but does not exist: {p}")

    # environment first, then the .env next to the code (the .env used to be
    # ignored outside run_tevar.bat, 2026-11-13)
    from pipeline import paths
    env = paths.setting("VMTK_PYTHON")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise VmtkNotFound(f"$VMTK_PYTHON given but does not exist: {p}")

    # `pip install vmtk` in the pipeline environment (VMTK >= 1.5): the
    # current interpreter is the VMTK interpreter
    import importlib.util
    import sys
    if importlib.util.find_spec("vmtk") is not None:
        return Path(sys.executable)

    for cand in VMTK_CANDIDATES:
        if cand.is_file():
            return cand

    on_path = shutil.which("vmtkcenterlines")
    if on_path:
        raise VmtkNotFound(
            "Found 'vmtkcenterlines' on the PATH, but the VMTK Python "
            "interpreter is needed, not the console script. Set $VMTK_PYTHON "
            "to the python.exe of the VMTK environment."
        )

    looked = "\n  ".join(str(c) for c in VMTK_CANDIDATES)
    raise VmtkNotFound(
        "VMTK not found. Install it in this environment with "
        "'pip install vmtk' (Python >= 3.12), or set VMTK_PYTHON (environment "
        "variable or line of the .env next to the code) to the python of an "
        "environment that has it. Also looked in:\n  " + looked
    )


def have_vmtk(explicit=None):
    """True if the VMTK interpreter is reachable. Does not raise."""
    try:
        vmtk_python(explicit)
        return True
    except VmtkNotFound:
        return False


def centerline(surface, out_vtp, source_point, target_point,
               resampling_step=1.0, smoothing=True, attributes=True,
               vmtk_py=None, timeout=1800, log=None):
    """VMTK centerline between two points, with the full set of arrays.

    ``surface``       : .stl or .vtp of the surface (path).
    ``source_point``  : (x, y, z) of the proximal seed — **coordinates**, not id.
    ``target_point``  : (x, y, z) of the distal seed.
    ``resampling_step``: resampling step in mm (1.0 = what
                        ``vmtk_pipeline.py`` used by hand).
    ``smoothing``     : apply ``vmtkCenterlineSmoothing``.
    ``attributes``    : apply ``CenterlineAttributes`` + ``CenterlineGeometry``,
                        which is what produces ``ParallelTransportNormals``.
                        Needed for the ideal flap sections: do not disable it
                        if the output goes to ``user_flap_sections_ideal``.
    ``log``           : callable receiving the output lines, for the GUI.

    Returns the Path of the written .vtp. Raises ``VmtkFailed`` with the error
    text if VMTK does not make it.

    Paths with spaces (``TEVAR pipeline/``) are handled by copying the inputs
    to a temporary folder: some VMTK scripts of this version cannot digest
    them.
    """
    py = vmtk_python(vmtk_py)
    surface = Path(surface)
    out_vtp = Path(out_vtp)
    if not surface.is_file():
        raise FileNotFoundError(f"Surface does not exist: {surface}")
    out_vtp.parent.mkdir(parents=True, exist_ok=True)

    needs_tmp = (" " in str(surface)) or (" " in str(out_vtp))
    tmp = tempfile.mkdtemp(prefix="vmtkrun_") if needs_tmp else None
    try:
        if tmp:
            work_in = Path(tmp) / ("surface" + surface.suffix.lower())
            shutil.copy(str(surface), str(work_in))
            work_out = Path(tmp) / "centerline.vtp"
        else:
            work_in, work_out = surface, out_vtp

        cmd = [
            str(py), str(Path(__file__).resolve()), "centerline",
            "--ifile", str(work_in),
            "--ofile", str(work_out),
            "--source", *[repr(float(v)) for v in source_point],
            "--target", *[repr(float(v)) for v in target_point],
            "--step", repr(float(resampling_step)),
        ]
        if not smoothing:
            cmd.append("--no-smoothing")
        if not attributes:
            cmd.append("--no-attributes")

        if log:
            log("VMTK: " + " ".join(cmd[:3]) + " …")
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
        if log:
            for line in (proc.stdout or "").splitlines():
                log("  " + line)
        if proc.returncode != 0:
            raise VmtkFailed(
                "VMTK returned code %d.\n--- stdout ---\n%s\n--- stderr ---\n%s"
                % (proc.returncode, proc.stdout, proc.stderr)
            )
        if not Path(work_out).is_file():
            raise VmtkFailed(
                "VMTK finished without errors but did not write %s.\n%s"
                % (work_out, proc.stdout)
            )
        if tmp:
            shutil.copy(str(work_out), str(out_vtp))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    return out_vtp


# --------------------------------------------------------------------------- #
# DRIVER half — runs in the VMTK interpreter (Python 3.6, VTK 8.1)
# --------------------------------------------------------------------------- #

def _drive_centerline(args):
    import vtk                                   # noqa: local import on purpose
    from vmtk import vmtkscripts                 # noqa

    reader = vmtkscripts.vmtkSurfaceReader()
    reader.InputFileName = args.ifile
    reader.Execute()
    surface = reader.Surface
    n_pts = surface.GetNumberOfPoints()
    if n_pts == 0:
        raise RuntimeError("The surface that was read has no points: " + args.ifile)
    print("surface: %d points" % n_pts)

    # coordinates -> point id. It is what the 'pointlist' selector would do,
    # which in this version has the Python 2 bug.
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()
    sid = locator.FindClosestPoint(list(args.source))
    tid = locator.FindClosestPoint(list(args.target))
    sp = surface.GetPoint(sid)
    tp = surface.GetPoint(tid)
    d_s = sum((a - b) ** 2 for a, b in zip(sp, args.source)) ** 0.5
    d_t = sum((a - b) ** 2 for a, b in zip(tp, args.target)) ** 0.5
    print("seed source: id %d, %.3f mm from the requested point" % (sid, d_s))
    print("seed target: id %d, %.3f mm from the requested point" % (tid, d_t))

    cl = vmtkscripts.vmtkCenterlines()
    cl.Surface = surface
    cl.SeedSelectorName = "idlist"
    cl.SourceIds = [sid]
    cl.TargetIds = [tid]
    cl.Resampling = 1
    cl.ResamplingStepLength = args.step
    cl.Execute()
    out = cl.Centerlines

    if not args.no_smoothing:
        sm = vmtkscripts.vmtkCenterlineSmoothing()
        sm.Centerlines = out
        sm.Execute()
        out = sm.Centerlines

        rs = vmtkscripts.vmtkCenterlineResampling()
        rs.Centerlines = out
        rs.Length = args.step
        rs.Execute()
        out = rs.Centerlines

    if not args.no_attributes:
        at = vmtkscripts.vmtkCenterlineAttributes()
        at.Centerlines = out
        at.AbscissasArrayName = "Abscissas"
        at.Execute()
        out = at.Centerlines

        gm = vmtkscripts.vmtkCenterlineGeometry()
        gm.Centerlines = out
        gm.Execute()
        out = gm.Centerlines

    writer = vmtkscripts.vmtkSurfaceWriter()
    writer.Input = out
    writer.OutputFileName = args.ofile
    writer.Execute()

    pd = out.GetPointData()
    arrays = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    print("written %s: %d points" % (args.ofile, out.GetNumberOfPoints()))
    print("array: %s" % ", ".join(arrays))


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="VMTK driver. Must be run with the VMTK interpreter, not "
                    "with the pipeline one.")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("centerline")
    p.add_argument("--ifile", required=True)
    p.add_argument("--ofile", required=True)
    p.add_argument("--source", nargs=3, type=float, required=True)
    p.add_argument("--target", nargs=3, type=float, required=True)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--no-smoothing", action="store_true")
    p.add_argument("--no-attributes", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "centerline":
        _drive_centerline(args)
    else:
        ap.error("missing subcommand")


if __name__ == "__main__":
    _main()
