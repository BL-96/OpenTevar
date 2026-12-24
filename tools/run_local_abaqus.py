#!/usr/bin/env python3
"""
run_local_abaqus.py
===================
Run an Abaqus/Explicit deck on the local machine when the network licence
has free tokens, then (optionally) the case validation.

Written for a network licence shared with a cluster (40 "abaqus" tokens):
Slurm jobs take almost all of it and a direct launch fails
with "License for explicit is not available". Here ``lmstat`` is queried, the
number of cpus the free tokens allow is chosen (Explicit asks for
int(5 * cpus^0.422) tokens: 1->5, 2->6, 4->8, 8->12) and we wait until at
least one cpu fits.

Sequence: datacheck (stops on exit code != 0 or ***ERROR in the .dat or the
.sta: the Packager writes there) -> continue with the SAME cpus (the domain
decomposition is fixed by the datacheck) -> if the .sta ends with
"COMPLETED SUCCESSFULLY", validation with TEVAR_validation/run_case.py.

Usage:
    python tools/run_local_abaqus.py <deck.inp> [--max-cpus 8]
        [--case <patient folder> --centerline <TL_CL.vtp>
         --validation <TEVAR_validation>]
"""
from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("run_local")
ABQ = "abaqus"


def tokens_needed(cpus: int) -> int:
    return int(5 * cpus ** 0.422)


def free_tokens() -> int | None:
    """Free 'abaqus' tokens according to lmstat; None if the server does not answer."""
    try:
        out = subprocess.run(f"{ABQ} licensing lmstat -f abaqus", shell=True,
                             capture_output=True, text=True, timeout=120).stdout
    except subprocess.TimeoutExpired:
        return None
    m = re.search(r"Users of abaqus:\s*\(Total of (\d+) licenses? issued;\s*"
                  r"Total of (\d+) licenses? in use\)", out)
    return int(m.group(1)) - int(m.group(2)) if m else None


def pick_cpus(free: int, max_cpus: int) -> int:
    best = 0
    for n in range(1, max_cpus + 1):
        if tokens_needed(n) <= free:
            best = n
    return best


def _errors(job: Path) -> list[str]:
    out = []
    for ext in (".dat", ".sta"):
        f = job.with_suffix(ext)
        if f.is_file():
            txt = f.read_text(errors="replace")
            out += [l.strip() for l in txt.splitlines() if "***ERROR" in l]
    return out


def _abaqus(args: str, cwd: Path) -> tuple[int, str]:
    p = subprocess.run(f"{ABQ} {args}", shell=True, cwd=cwd,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def completed(job: Path) -> bool:
    sta = job.with_suffix(".sta")
    if not sta.is_file():
        return False
    txt = sta.read_text(errors="replace")
    ok = txt.rfind("COMPLETED SUCCESSFULLY")
    ko = max(txt.rfind("NOT BEEN COMPLETED"), txt.rfind("***ERROR"))
    return ok > ko and re.search(r"^\s*STEP\s+\d+\s+ORIGIN", txt, re.M) is not None


def run(inp: Path, max_cpus: int, poll_s: int, fixed_cpus: int | None = None) -> bool:
    cwd, name = inp.parent, inp.stem
    job = cwd / name
    while True:
        if fixed_cpus:
            # lmstat does not count the jobs launched from this machine: with
            # 36/40 tokens "in use" a local 8-cpu job still starts (2026-10-04)
            cpus = fixed_cpus
            log.info("fixed cpus: %d (no token check)", cpus)
        else:
            free = free_tokens()
            cpus = pick_cpus(free or 0, max_cpus)
            if cpus == 0:
                log.info("free tokens: %s, at least 5 needed: waiting %d s", free, poll_s)
                time.sleep(poll_s)
                continue
            log.info("free tokens %d -> %d cpus (%d tokens)", free, cpus, tokens_needed(cpus))
        for ext in (".lck", ".sta", ".dat", ".pac", ".sel"):
            job.with_suffix(ext).unlink(missing_ok=True)
        rc, out = _abaqus(f"job={name} cpus={cpus} double=both ask_delete=OFF "
                          f"datacheck interactive", cwd)
        # Locally the licence is a teaching one: parallel runs go through
        # parallel_teaching (4 in total, often taken by others). Abaqus exits
        # with rc=0 even when it does not get the licence: fall back to 1 cpu,
        # which does not need it.
        if cpus > 1 and ("Licensed number of users already reached" in out
                         or "Error checking out Abaqus license" in out):
            log.info("parallel licence not available with %d cpus: retrying with 1", cpus)
            fixed_cpus = 1
            continue
        if "not available" in out.lower() and "license" in out.lower():
            log.info("licence taken by others in the meantime: retrying in %d s", poll_s)
            time.sleep(poll_s)
            continue
        err = _errors(job)
        # the exit code is not enough (rc=0 even without a licence): continue
        # needs the .pac and .sel, so their presence is the criterion
        missing = [e for e in (".pac", ".sel") if not job.with_suffix(e).is_file()]
        if rc != 0 or err or missing:
            if missing:
                log.error("datacheck without %s", " ".join(missing))
            log.error("datacheck failed (rc=%d):\n%s\n%s", rc, "\n".join(err[:20]), out[-2000:])
            return False
        log.info("datacheck ok, starting the analysis")
        job.with_suffix(".lck").unlink(missing_ok=True)
        rc, out = _abaqus(f"job={name} cpus={cpus} double=both ask_delete=OFF "
                          f"continue interactive", cwd)
        if "not available" in out.lower() and "license" in out.lower():
            log.info("licence lost between datacheck and analysis: restarting from scratch in %d s", poll_s)
            time.sleep(poll_s)
            continue
        ok = completed(job)
        log.info("analysis %s (rc=%d)", "COMPLETED" if ok else "NOT completed", rc)
        if not ok:
            log.error("%s", out[-3000:])
        return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inp", type=Path)
    ap.add_argument("--max-cpus", type=int, default=8)
    ap.add_argument("--cpus", type=int, help="fixed cpus: start immediately, without the token check")
    ap.add_argument("--poll-s", type=int, default=600)
    ap.add_argument("--case", type=Path, help="patient folder for the validation")
    ap.add_argument("--centerline", type=Path)
    ap.add_argument("--validation", type=Path, help="folder of the TEVAR_validation repo")
    a = ap.parse_args()
    inp = a.inp.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(inp.with_suffix(".runlocal.log"))])
    if not run(inp, a.max_cpus, a.poll_s, a.cpus):
        return 1
    if a.case and a.validation:
        cmd = [sys.executable, str(a.validation / "run_case.py"), str(a.case),
               "--odb", str(inp.with_suffix(".odb")), "--abaqus", ABQ]
        if a.centerline:
            cmd += ["--centerline", str(a.centerline)]
        log.info("validation: %s", " ".join(cmd))
        rc = subprocess.run(cmd).returncode
        log.info("validation finished, exit %d", rc)
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
