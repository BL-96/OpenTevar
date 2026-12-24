#!/usr/bin/env python3
"""
tools/campaign.py
=================
A campaign of runs: several decks built from ONE commit of the code, launched
in sequence and validated, with one table that says how each one ended.

**Why it exists.** Until October 2026 the decks were built one at a time,
by hand, from the GUI or from per-case scripts: decks compared as "the same
campaign" came from different commits, and a difference in the results mixed
a change of code with a change of case. Here the list of runs is a manifest,
``campaign.json`` records the commit every deck was built from, and the
status table reads the outcome from the files Abaqus and ``TEVAR_validation``
leave behind — nothing is typed by hand.

Usage::

    python tools/campaign.py build  <manifest.json> <campaign dir> [--only ID ...]
    python tools/campaign.py status <campaign dir> [--write]

``build`` writes ``<campaign dir>/<id>/<id>.inp`` for every run, the
launchers ``run_campaign.bat`` / ``run_campaign.sh`` (one
``tools/run_local_abaqus.py`` per deck: datacheck, analysis, then the
validation where the run asks for it) and ``campaign.json``. ``status``
reads the ``.sta`` of every job and the ``status.json`` of every validation
and prints a markdown table (``--write``: also ``CAMPAIGN_STATUS.md``).

Manifest (JSON; see ``examples/campaigns/``)::

    {
      "name": "2026-11_graft_release",
      "note": "free text, copied into campaign.json",
      "defaults": {"deploy_cfg": {...}},       # applied to every run first
      "runs": [
        {"id": "synthetic_gore", "builder": "synthetic", "device": "GORE_like_3131100",
         "coarse": false},
        {"id": "patient01", "builder": "case", "case_dir": "<cases>/PATIENT01",
         "pathology": "dissection", "device_library": "<library>/<ID>",
         "device_mode": "expanded", "deploy_cfg": {...}, "validate": true},
        {"id": "patient02_recipe", "builder": "recipe",
         "recipe": "<path>/my_recipe.py",
         "case_dir": "<cases>/PATIENT02", "device_inp": "<path>/device_expanded.inp",
         "validate": true}
      ]
    }

Builders: ``case`` = a patient folder with the ``tevar_case.py`` conventions
(``output/geom`` and the preprocessed vessel already there); ``synthetic`` = the
synthetic dissection of the tests with an example device (``examples/devices``), meshed once
per campaign; ``recipe`` = a Python file with ``recipe_cfg(case_dir,
device_inp, out_dir, job_name)`` returning a ``build_deployment`` cfg.

The job name of every run is its ``id``: ``TEVAR_validation`` files its
results under ``<case>/validation/<odb stem>/``, so two runs of the same case
must not both be called ``assembly_final``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

STATE_NAME = "campaign.json"
STATUS_NAME = "CAMPAIGN_STATUS.md"
BUILDERS = ("case", "synthetic", "recipe")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


# ── manifest ─────────────────────────────────────────────────────────────────

def load_manifest(path, only=None) -> dict:
    """Read and check the manifest. Raises ``ValueError`` listing every problem.

    All the problems at once: a campaign is built in one go and stopping at
    the first typo of five costs five rounds. Placeholder paths only count
    for the runs being built (``only``), so a half-edited manifest can
    already build its synthetic runs.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    problems, seen = [], set()
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        problems.append("'runs' must be a non-empty list")
        runs = []
    for i, r in enumerate(runs):
        rid = r.get("id", "")
        where = f"run {i} ({rid or 'no id'})"
        if not _ID.match(rid):
            problems.append(f"{where}: 'id' must be letters, digits, _ or -"
                            " (it becomes the Abaqus job name)")
        elif rid in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(rid)
        b = r.get("builder")
        if b not in BUILDERS:
            problems.append(f"{where}: 'builder' must be one of {BUILDERS}")
        need = dict(case=("case_dir", "device_library"), synthetic=("device",),
                    recipe=("recipe", "case_dir", "device_inp")).get(b, ())
        problems += [f"{where}: '{k}' missing" for k in need if not r.get(k)]
        if r.get("validate") and b == "synthetic":
            problems.append(f"{where}: the synthetic case has no post-op CT to validate against")
        if r.get("validate") and not r.get("case_dir"):
            problems.append(f"{where}: 'validate' needs 'case_dir'")
        placeholders = [k for k, v in r.items()
                        if isinstance(v, str) and "EDIT_ME" in v]
        if placeholders and (not only or rid in only):
            problems.append(f"{where}: still a placeholder: {placeholders}")
    if problems:
        raise ValueError("manifest " + str(path) + ":\n  " + "\n  ".join(problems))
    return data


def code_version() -> dict:
    """Commit of the code that builds the decks, and whether it is modified."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=CODE_DIR, capture_output=True,
                                  text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return dict(commit=git("rev-parse", "HEAD") or "unknown",
                dirty=bool(git("status", "--porcelain", "--untracked-files=no")))


# ── build ────────────────────────────────────────────────────────────────────

def _run_cfg(manifest: dict, run: dict, run_dir: Path) -> dict:
    """``deploy_cfg`` of a run: defaults, then the run, then where to write."""
    cfg = dict((manifest.get("defaults") or {}).get("deploy_cfg") or {})
    cfg.update(run.get("deploy_cfg") or {})
    cfg.update(run_dir=str(run_dir), cath_inp=str(run_dir / "catheter.inp"),
               output_inp_name=f"{run['id']}.inp")
    return cfg


def _entry(path):
    from pipeline import device_library as dl
    entry = dl.load_entry(path)
    if not entry.ok:
        raise RuntimeError("invalid library entry: " + "; ".join(entry.problems))
    return entry


def _build_case(manifest, run, run_dir, log) -> dict:
    from pipeline import case_pipeline as cp
    pathology = run.get("pathology", "dissection")
    case = Path(run["case_dir"])
    geom = cp.geometry_from_dir(case / "output" / "geom")
    missing = [k for k in cp.GEOM_REQUIRED[pathology] if k not in geom]
    if missing:
        raise RuntimeError(f"{case}/output/geom incomplete ({missing}): "
                           "run 'tevar_case.py geometry' first")
    vessel = cp.vessel_inp_path(case, pathology)
    if not vessel.is_file():
        raise RuntimeError(f"{vessel} missing: run 'tevar_case.py preprocess' first")
    return cp.run_deploy(case, geom, vessel, _entry(run["device_library"]),
                         device_mode=run.get("device_mode", "expanded"),
                         deploy_cfg=_run_cfg(manifest, run, run_dir),
                         pathology=pathology, log=log)


def _build_synthetic(manifest, run, run_dir, log, cache: dict) -> dict:
    from pipeline import case_pipeline as cp
    sys.path.insert(0, str(CODE_DIR / "examples" / "synthetic_devices"))
    import build_synthetic_devices as bsd
    entry = bsd.load_devices([run["device"]])[run["device"]]
    coarse = bool(run.get("coarse"))
    key = "synthetic_coarse" if coarse else "synthetic"
    if key not in cache:          # one mesh per campaign, shared by every device
        case = run_dir.parent / f"_{key}"
        cache[key] = (case,) + bsd.prepare(case, log=log, coarse=coarse)
    case, files, vessel = cache[key]
    cfg = dict(bsd.sc.DEPLOY_CFG)
    cfg.update(_run_cfg(manifest, run, run_dir))
    return cp.run_deploy(case, files, vessel, entry, deploy_cfg=cfg,
                         pathology="dissection", log=log)


def _build_recipe(manifest, run, run_dir, log) -> dict:
    import deployment_core as dc
    src = Path(run["recipe"])
    src = src if src.is_absolute() else CODE_DIR / src
    spec = importlib.util.spec_from_file_location(f"recipe_{run['id']}", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.recipe_cfg(run["case_dir"], run["device_inp"], run_dir,
                         job_name=run["id"])
    # the run's own overrides win over the recipe, the output paths over both
    cfg.update(run.get("deploy_cfg") or {})
    cfg.update(run_dir=str(run_dir), cath_inp=str(run_dir / "catheter.inp"),
               output_inp_name=f"{run['id']}.inp")
    res = dc.build_deployment(cfg, base_dir=run["case_dir"],
                              progress=lambda i, n, m: log(f"[{i}/{n}] {m}"))
    if res["status"] != "ok":
        raise RuntimeError(f"deploy: {res['error']}")
    return res


def _summary(res: dict) -> dict:
    """What the status table shows about the deck itself."""
    cfg = res.get("config") or {}
    lz = res.get("landing_zone") or {}
    return dict(
        device=Path((res.get("device") or {}).get("path", "")).name,
        landing_zone=[lz.get("id_start"), lz.get("id_end")],
        min_diameter_mm=lz.get("min_diameter"),
        crimp_case=(res.get("crimp") or {}).get("case"),
        steps=[m["name"] for m in res.get("steps") or []],
        graft_contact_scheme=(cfg.get("graft_contact_scheme")
                              if cfg.get("graft_surface_name") else "no graft"),
        mass_scaling_dt=cfg.get("mass_scaling_dt"),
    )


def build(manifest_path, campaign_dir, only=None, log=print) -> dict:
    """Build every deck of the manifest. Returns the state written to ``campaign.json``.

    A run that fails is recorded with its error and the others go on: one
    patient folder missing its preprocess must not cost the rest of the
    campaign.
    """
    from pipeline import paths
    manifest = load_manifest(manifest_path, only)
    out = Path(campaign_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / STATE_NAME
    state = (json.loads(state_file.read_text(encoding="utf-8"))
             if state_file.is_file() and only else {"runs": {}})
    state.update(name=manifest.get("name", out.name), note=manifest.get("note", ""),
                 manifest=manifest, code=code_version(),
                 built_at=_dt.datetime.now().isoformat(timespec="seconds"))
    validation = paths.validation_dir()
    state["validation_dir"] = str(validation) if validation else None
    cache: dict = {}
    for run in manifest["runs"]:
        rid = run["id"]
        if only and rid not in only:
            continue
        run_dir = out / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        log(f"=== {rid} ({run['builder']})")
        rec = dict(builder=run["builder"], case_dir=run.get("case_dir"),
                   validate=bool(run.get("validate")),
                   deck=str(run_dir / f"{rid}.inp"), code=state["code"])
        try:
            if run["builder"] == "case":
                res = _build_case(manifest, run, run_dir, log)
            elif run["builder"] == "synthetic":
                res = _build_synthetic(manifest, run, run_dir, log, cache)
            else:
                res = _build_recipe(manifest, run, run_dir, log)
            from tools.check_deck import check_deck
            problems = check_deck(rec["deck"])
            rec.update(status="built" if not problems else "deck problems",
                       error="; ".join(problems[:5]) or None, **_summary(res))
        except (RuntimeError, ValueError, OSError, SystemExit) as exc:
            rec.update(status="build failed", error=str(exc))
        log(f"    {rec['status']}" + (f": {rec['error']}" if rec.get("error") else ""))
        state["runs"][rid] = rec
    state_file.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    write_launchers(out, state)
    return state


def write_launchers(out: Path, state: dict) -> None:
    """``run_campaign.bat`` / ``.sh``: the built decks one after the other.

    Sequential on purpose: every job asks the licence server for tokens on
    its own (``run_local_abaqus`` waits for them), and two jobs started
    together would just queue each other. A failed job does not stop the
    next one.
    """
    runner = CODE_DIR / "tools" / "run_local_abaqus.py"
    val = state.get("validation_dir")
    lines = []
    for rid, rec in state["runs"].items():
        if rec.get("status") != "built":
            lines.append((None, f"{rid}: not built ({rec.get('status')})"))
            continue
        args = [str(runner), rec["deck"]]
        if rec.get("validate") and val:
            args += ["--case", rec["case_dir"], "--validation", val]
        lines.append((args, rid))
    py = sys.executable

    def q(s):
        return f'"{s}"'
    bat = ["@echo off", ":: Generated by tools/campaign.py: one job after the other.",
           ":: MAXCPUS = cpus per job (run_local_abaqus picks fewer if the",
           ":: licence has fewer free tokens).", "if not defined MAXCPUS set MAXCPUS=8"]
    sh = ["#!/usr/bin/env bash", "# Generated by tools/campaign.py: one job after the other.",
          'MAXCPUS="${MAXCPUS:-8}"']
    for args, rid in lines:
        if args is None:
            bat.append(f":: skipped {rid}")
            sh.append(f"# skipped {rid}")
            continue
        cmd = " ".join(q(a) for a in [py] + args)
        bat += [f"echo === {rid}", f"{cmd} --max-cpus %MAXCPUS%"]
        sh += [f"echo '=== {rid}'", f"{cmd} --max-cpus \"$MAXCPUS\""]
    if not val and any(r.get("validate") for r in state["runs"].values()):
        note = ("TEVAR_validation not found when building: set TEVAR_VALIDATION "
                "in .env and rebuild to validate after each run")
        bat.insert(1, f":: {note}")
        sh.insert(1, f"# {note}")
    (out / "run_campaign.bat").write_text("\r\n".join(bat) + "\r\n", encoding="utf-8")
    p = out / "run_campaign.sh"
    p.write_text("\n".join(sh) + "\n", encoding="utf-8")
    p.chmod(0o755)


# ── status ───────────────────────────────────────────────────────────────────

def job_state(deck) -> dict:
    """Outcome of the Abaqus job of a deck, from the files next to it."""
    from tools.run_local_abaqus import _errors, completed
    job = Path(deck).with_suffix("")
    sta = job.with_suffix(".sta")
    if not Path(deck).is_file():
        return dict(state="no deck")
    errors = _errors(job)
    if completed(job):
        return dict(state="completed")
    if errors:
        return dict(state="error", detail=errors[0])
    if job.with_suffix(".lck").is_file():
        return dict(state="running", detail=_last_increment(sta))
    if sta.is_file():
        return dict(state="stopped", detail=_last_increment(sta))
    return dict(state="not run")


def _last_increment(sta: Path) -> str:
    """``step N, t=...`` of the last increment of an Explicit ``.sta``.

    The Explicit ``.sta`` has a ``STEP n ORIGIN t0`` header per step and then
    one row per output increment: increment, total time, step time, ...
    """
    if not sta.is_file():
        return ""
    step, last = None, None
    for line in sta.read_text(errors="replace").splitlines():
        m = re.match(r"^\s*STEP\s+(\d+)\s+ORIGIN", line)
        if m:
            step = m.group(1)
            continue
        f = line.split()
        if len(f) >= 5 and f[0].isdigit():
            try:
                float(f[1])
            except ValueError:
                continue
            last = f[1]
    return f"step {step}, t={last}" if step and last else ""


def validation_state(rec: dict) -> dict:
    """Stages and main metrics of the validation of a run (if it was asked)."""
    from pipeline import validation_runner as vr
    if not rec.get("validate"):
        return dict(state="-")
    status = vr.read_status(vr.status_path(rec["case_dir"], Path(rec["deck"]).with_suffix(".odb")))
    if status.get("error"):
        return dict(state="not run")
    stages = status.get("stages") or {}
    bad = [n for n, s in stages.items() if s.get("status") == "error"]
    running = [n for n, s in stages.items() if s.get("status") == "running"]
    s = (vr.validation_summary(status).get("summary") or {})
    metrics = {k: s[k]["mean"] for k, _ in vr.METRICS if k in s}
    state = ("error: " + ", ".join(bad)) if bad else \
            ("running" if running else ("ok" if stages else "?"))
    return dict(state=state, metrics=metrics)


def _cell(text: str, width: int = 160) -> str:
    """One markdown table cell: errors span lines and may contain pipes."""
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= width else text[:width - 1] + "…"


def status(campaign_dir) -> tuple[str, dict]:
    """Markdown table of the campaign and the per-run data behind it."""
    from pipeline import validation_runner as vr
    out = Path(campaign_dir)
    state = json.loads((out / STATE_NAME).read_text(encoding="utf-8"))
    code = state.get("code") or {}
    head = [f"# Campaign {state.get('name')}", "",
            f"Built {state.get('built_at')} from commit `{code.get('commit', '?')[:10]}`"
            + (" (modified working tree)" if code.get("dirty") else "") + ".",
            state.get("note") or "", ""]
    cols = ["run", "deck", "graft contacts", "Abaqus", "validation"] + \
           [label for _, label in vr.METRICS]
    table = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    data = {}
    for rid, rec in state["runs"].items():
        built = rec.get("status") == "built"
        job = job_state(rec["deck"]) if built else dict(state="-")
        val = validation_state(rec) if built else dict(state="-")
        data[rid] = dict(build=rec, job=job, validation=val)
        deck = rec.get("status") + (f": {rec['error']}" if rec.get("error") else "")
        abq = job["state"] + (f" ({job['detail']})" if job.get("detail") else "")
        m = val.get("metrics") or {}
        table.append("| " + " | ".join(
            [rid, _cell(deck), str(rec.get("graft_contact_scheme", "-")),
             _cell(abq), _cell(val["state"])]
            + [f"{m[k]:+.2f}" if k in m else "" for k, _ in vr.METRICS]) + " |")
    return "\n".join(head + table) + "\n", data


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build every deck of a manifest")
    b.add_argument("manifest")
    b.add_argument("campaign_dir")
    b.add_argument("--only", action="append", metavar="ID",
                   help="rebuild only this run (repeatable); the others keep their record")
    s = sub.add_parser("status", help="outcome of every job and validation")
    s.add_argument("campaign_dir")
    s.add_argument("--write", action="store_true", help=f"also write {STATUS_NAME}")
    a = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        st.reconfigure(errors="replace")      # the pipeline prints check marks
    if a.cmd == "build":
        try:
            state = build(a.manifest, a.campaign_dir, a.only)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        failed = [r for r, v in state["runs"].items() if v["status"] != "built"]
        print(f"\n{len(state['runs']) - len(failed)} decks built, "
              f"{len(failed)} not: {failed}" if failed else
              f"\n{len(state['runs'])} decks built.")
        print(f"launch: {Path(a.campaign_dir) / 'run_campaign.bat'}  (or .sh)")
        return 1 if failed else 0
    text, _ = status(a.campaign_dir)
    print(text)
    if a.write:
        (Path(a.campaign_dir) / STATUS_NAME).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
