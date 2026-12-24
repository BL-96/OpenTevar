"""
pipeline/validation_runner.py
=============================
Bridge to the ``TEVAR_validation`` repo (post-processing of the ``.odb``).

**In a subprocess, not with an import.** Validation is a repo of its own with
its own history and dependencies (matplotlib, the two Stages that run with
``abaqus python``), and the Results tab must be able to say "it is not there"
instead of making the GUI fail at start-up. The contract is small and textual:
two commands of ``run_case.py`` and its ``status.json``.

    discover(case_dir)   -> what it finds in the patient folder, without
                            running anything (``run_case.py --list``)
    command(case_dir...) -> (executable, arguments) to hand to QProcess
    read_status(path)    -> ``status.json`` written by the run

None of these functions raises: errors come back in the dict, because the GUI
shows them next to the button.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pipeline import paths

#: Name of the file the run writes for every analysed .odb.
STATUS_NAME = "status.json"


def interpreter() -> str:
    """Python used to run ``run_case.py``.

    The one running the GUI: it already has numpy, scipy and pyvista, which
    are the dependencies of Stage 2. ``TEVAR_PYTHON`` overrides it.
    """
    return paths.setting("TEVAR_PYTHON") or sys.executable


def script() -> Path | None:
    d = paths.validation_dir()
    return (d / "run_case.py") if d else None


def command(case_dir, odb=None, centerline=None, abaqus=None,
            skip_extract=False, with_fea=True, list_only=False):
    """``(exe, args)`` for QProcess/subprocess. ``None`` if the repo is missing."""
    s = script()
    if s is None:
        return None
    args = [str(s), str(case_dir)]
    if list_only:
        args.append("--list")
    else:
        if odb:
            args += ["--odb", str(odb)]
        if centerline:
            args += ["--centerline", str(centerline)]
        if abaqus:
            args += ["--abaqus", str(abaqus)]
        if skip_extract:
            args.append("--skip-extract")
        if not with_fea:
            args.append("--no-fea")
    return interpreter(), args


def discover(case_dir) -> dict:
    """Inputs found in the patient folder. Key ``error`` if that is not possible."""
    cmd = command(case_dir, list_only=True)
    if cmd is None:
        return {"error": "TEVAR_validation not found: set "
                         "TEVAR_VALIDATION in .env", "ready": False}
    exe, args = cmd
    try:
        p = subprocess.run([exe] + args, capture_output=True, text=True,
                           timeout=120, errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "ready": False}
    if p.returncode != 0:
        return {"error": (p.stderr or p.stdout or "").strip() or
                         f"run_case.py --list -> exit {p.returncode}",
                "ready": False}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError as exc:
        return {"error": f"unreadable output: {exc}", "ready": False}


def status_path(case_dir, odb) -> Path:
    """Where the run writes the status for that .odb."""
    return Path(case_dir) / "validation" / Path(odb).stem / STATUS_NAME


def read_status(path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {"error": f"no {STATUS_NAME} in {p.parent}"}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": f"{STATUS_NAME} unreadable: {exc}"}


#: Per-ring metrics of ``validation_summary.json`` and their labels.
METRICS = (("er_pct", "e_R %"), ("el_mm", "e_L mm"), ("et_mm", "e_T mm"),
           ("ea_deg", "e_A deg"), ("eoa_pct", "err OA %"),
           ("hd_max_mm", "dist max mm"))


def validation_summary(status: dict) -> dict:
    """``validation_summary.json`` of a run (empty dict if not there yet).

    It is the file the GUI panel and ``tools/campaign.py`` read the metrics
    from: ``{"summary": {key: {"mean", "sd"}}, "globals": {...}}``.
    """
    out = status.get("out")
    if not out:
        return {}
    js = Path(out) / "validation" / "validation_summary.json"
    if not js.is_file():
        return {}
    try:
        return json.loads(js.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def summarize(status: dict) -> str:
    """Summary for the GUI panel: stages + main metrics."""
    if status.get("error"):
        return status["error"]
    lines = []
    for name, st in (status.get("stages") or {}).items():
        mark = {"ok": "ok", "error": "ERROR", "running": "running"}.get(
            st.get("status"), st.get("status", "?"))
        lines.append(f"{name}: {mark}" + (f" — {st['error']}"
                                          if st.get("error") else ""))
    summary = validation_summary(status)
    s, g = summary.get("summary") or {}, summary.get("globals") or {}
    for key, label in METRICS:
        if key in s:
            lines.append(f"{label:<11} mean {s[key]['mean']:+7.2f}  "
                         f"SD {s[key]['sd']:5.2f}")
    if g.get("length_sim_mm"):
        lines.append(f"length      sim {g['length_sim_mm']:.1f} mm  "
                     f"CT {g['length_ct_mm']:.1f} mm "
                     f"({g['length_err_pct']:+.1f} %)")
    return "\n".join(lines) or "(no stage recorded)"
