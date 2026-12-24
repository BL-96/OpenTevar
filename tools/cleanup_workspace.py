#!/usr/bin/env python3
"""
cleanup_workspace.py
====================
Cleanup of the ``vessel_pipe`` working area of the TEVAR pipeline.

Why it exists
-------------
``vessel_pipe/run/`` and the ``run_*`` folders accumulate Abaqus *scratch*
(``.abq``, ``.pac``, ``.stt``, ``.mdl``, ``.res``, ``.sel``, ``.simdir/``...),
which weighs tens of GB and is **entirely regenerable** by rerunning the job
from the ``.inp``. Cleaning it by hand is slow and risky: a single deleted
``.inp`` or ``.odb`` is enough to destroy real work.

This script keeps three categories strictly apart:

============  ==========================================================
category      content
============  ==========================================================
SCRATCH       solver working files, always regenerable (default)
DAT           input echo (``.dat``), regenerable but useful for checks
ODB           the actual results: lost unless the job is rerun
============  ==========================================================

Sources, ``.inp`` decks, geometries and documentation are **never touched**:
there is a whitelist of protected extensions and a list of critical files
(including the historical CAE template ``complete_assembly_try1.inp``, which
the pipeline no longer uses but which remains a reference).

Usage
-----
Inventory, without deleting anything (default behaviour)::

    python tools/cleanup_workspace.py

Delete the scratch::

    python tools/cleanup_workspace.py --apply

Also include the ``.dat`` and/or ``.odb`` files (with exceptions)::

    python tools/cleanup_workspace.py --with-dat --apply
    python tools/cleanup_workspace.py --with-odb \\
        --keep-odb assembly_final --keep-odb CASE_0_v4 --apply

Move superseded run folders to ``_archive/``::

    python tools/cleanup_workspace.py --archive --apply

Every run with ``--apply`` writes a ``cleanup_log_<timestamp>.txt`` log in
the workspace root, with the complete list of what was removed.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

LOG = logging.getLogger("cleanup")

# ═════════════════════════════════════════════════════════════════════════════
# RULES
# ═════════════════════════════════════════════════════════════════════════════

#: Extensions that are NEVER deleted, whatever tier is requested.
#: It is a defensive whitelist: should a rule further down be wrong, sources
#: and geometry still stay where they are.
PROTECTED_SUFFIXES: frozenset[str] = frozenset({
    ".py", ".pyx", ".f", ".for", ".f90",
    ".inp", ".stl", ".vtp", ".vtu", ".vtk", ".ply", ".obj", ".stp", ".step",
    ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".csv", ".npy", ".npz",
    ".bat", ".sh", ".cae", ".jnl",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf",
    ".docx", ".pptx", ".xlsx",
    ".gitignore", ".gitattributes",
})

#: Files that are never touched, regardless of extension.
PROTECTED_NAMES: frozenset[str] = frozenset({
    "complete_assembly_try1.inp",   # former CAE template: historical reference deck
    "assembly_manual.inp",
    "assembly_manual_v1.inp",
})

#: Folders the script never enters.
FORBIDDEN_DIRS: frozenset[str] = frozenset({".git", ".idea", ".vscode", ".svn"})

#: SCRATCH — solver working files, always regenerable from the ``.inp``.
SCRATCH_SUFFIXES: frozenset[str] = frozenset({
    ".abq", ".pac", ".stt", ".mdl", ".res", ".sel", ".prt",
    ".lck", ".simlog", ".sim", ".env", ".com", ".rpt", ".rec",
    ".exception", ".023", ".log", ".fil", ".ipm", ".ods", ".par",
    ".pes", ".pmg", ".sta_bak", ".stt_bak",
})

#: SCRATCH — name patterns (``abaqus.rpy``, ``abaqus.rpy.17``, ``*.SMABulk``).
SCRATCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^abaqus\d*\.rpy(\.\d+)?$", re.I),
    re.compile(r"^abaqus\d*\.rec$", re.I),
    re.compile(r"^abaqus_acis\.log$", re.I),
    re.compile(r"^ABQ(caeK|vwrK|comK)\..*\.exception$", re.I),
    re.compile(r".*\.SMABulk.*$", re.I),
    re.compile(r"^explicit_dp\.env$", re.I),
    re.compile(r"^\.write_test_\d+$", re.I),
    re.compile(r"^~\$.*$"),                       # Office lock files
    re.compile(r"^Thumbs\.db$", re.I),
    re.compile(r"^desktop\.ini$", re.I),
)

#: SCRATCH — regenerable folders.
SCRATCH_DIR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r".*\.simdir$", re.I),
    re.compile(r"^__pycache__$"),
    re.compile(r"^\.pytest_cache$"),
    re.compile(r"^\.ipynb_checkpoints$"),
)

#: Superseded run folders, candidates for moving to ``_archive/``.
DEFAULT_ARCHIVE_DIRS: tuple[str, ...] = (
    "run_v2", "run_v3", "run_v4", "run_v5", "run_v6", "run_v7",
    "run_fix", "run_graft", "run_latest", "run_ms10", "run_pytest",
    "run_case", "precrimp_case",
)

#: Folders that are NEVER moved, even if named by mistake.
NEVER_ARCHIVE: frozenset[str] = frozenset({
    "pipeline", "paraview", "run", "output", "stents", "tools",
    "cases", "devices", "templates", "docs", ".git",
})

ARCHIVE_DIRNAME = "_archive"


# ═════════════════════════════════════════════════════════════════════════════
# MODEL
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Item:
    """A candidate for removal."""

    path: Path
    size: int
    tier: str          # "scratch" | "dat" | "odb"
    is_dir: bool = False


@dataclass
class Plan:
    """What the script proposes to do."""

    items: list[Item] = field(default_factory=list)
    archive_moves: list[tuple[Path, Path]] = field(default_factory=list)
    skipped_protected: list[Path] = field(default_factory=list)

    def by_tier(self, tier: str) -> list[Item]:
        return [i for i in self.items if i.tier == tier]

    def total(self, tier: str | None = None) -> int:
        src = self.items if tier is None else self.by_tier(tier)
        return sum(i.size for i in src)


# ═════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def human(n: int) -> str:
    """Bytes -> readable string (``1.2 GB``)."""
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


def dir_size(path: Path) -> int:
    """Recursive size of a folder; unreadable files count as 0."""
    total = 0
    for root, dirs, files in os.walk(path, onerror=lambda _e: None):
        dirs[:] = [d for d in dirs if d not in FORBIDDEN_DIRS]
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def is_protected(path: Path) -> bool:
    """True if the file must not be touched under any circumstances."""
    if path.name.lower() in PROTECTED_NAMES:
        return True
    # ``.rpy.17`` has suffix ".17": the second-to-last suffix is checked too.
    suffixes = [s.lower() for s in path.suffixes[-2:]] or [path.suffix.lower()]
    return any(s in PROTECTED_SUFFIXES for s in suffixes)


def matches(name: str, patterns: Iterable[re.Pattern[str]]) -> bool:
    return any(p.match(name) for p in patterns)


def classify(path: Path, with_dat: bool, with_odb: bool,
             keep_odb: Sequence[str]) -> str | None:
    """
    Tier of the file, or ``None`` if it must be left where it is.

    The order of the checks matters: protection comes first of all, so an
    ``.inp`` inside a run folder cannot end up in any tier.
    """
    name = path.name
    suffix = path.suffix.lower()

    if suffix == ".odb":
        if not with_odb:
            return None
        stem = path.stem.lower()
        if any(k.lower() in stem for k in keep_odb):
            return None
        return "odb"

    if suffix == ".dat":
        return "dat" if with_dat else None

    if is_protected(path):
        return None

    if suffix in SCRATCH_SUFFIXES or matches(name, SCRATCH_PATTERNS):
        return "scratch"

    return None


# ═════════════════════════════════════════════════════════════════════════════
# SCAN
# ═════════════════════════════════════════════════════════════════════════════

def validate_root(root: Path) -> None:
    """
    Refuse to work outside a recognisable ``vessel_pipe`` workspace.

    Without this check an ``--apply`` launched from the wrong folder would
    delete someone else's scratch (or worse) without noticing.
    """
    markers = ("pipeline", "tevar_gui.py")
    missing = [m for m in markers if not (root / m).exists()]
    if missing:
        raise SystemExit(
            f"'{root}' does not look like the vessel_pipe workspace "
            f"(missing: {', '.join(missing)}).\n"
            f"Run the script from the vessel_pipe folder, or pass "
            f"--root <path>."
        )


def build_plan(root: Path, with_dat: bool, with_odb: bool,
               keep_odb: Sequence[str], do_archive: bool,
               archive_dirs: Sequence[str]) -> Plan:
    """Walk the workspace and build the plan, without modifying anything."""
    plan = Plan()
    archive_root = root / ARCHIVE_DIRNAME

    if do_archive:
        for name in archive_dirs:
            if name in NEVER_ARCHIVE:
                LOG.warning("protected folder, not archived: %s", name)
                continue
            src = root / name
            if src.is_dir():
                plan.archive_moves.append((src, archive_root / name))

    # Note: folders destined for the archive are still DESCENDED into, so
    # their scratch is deleted before the move and only what is worth keeping
    # ends up in ``_archive/``.
    for current, dirs, files in os.walk(root, topdown=True,
                                        onerror=lambda _e: None):
        cur = Path(current)

        dirs[:] = [d for d in dirs
                   if d not in FORBIDDEN_DIRS and (cur / d) != archive_root]

        # regenerable folders: removed whole, without descending into them
        keep_dirs = []
        for d in dirs:
            if matches(d, SCRATCH_DIR_PATTERNS):
                p = cur / d
                plan.items.append(Item(p, dir_size(p), "scratch", is_dir=True))
            else:
                keep_dirs.append(d)
        dirs[:] = keep_dirs

        for name in files:
            p = cur / name
            tier = classify(p, with_dat, with_odb, keep_odb)
            if tier is None:
                continue
            try:
                size = p.stat().st_size
            except OSError as exc:
                LOG.debug("stat failed on %s: %s", p, exc)
                continue
            plan.items.append(Item(p, size, tier))

    plan.items.sort(key=lambda i: -i.size)
    return plan


# ═════════════════════════════════════════════════════════════════════════════
# REPORT
# ═════════════════════════════════════════════════════════════════════════════

def report(plan: Plan, root: Path, top: int = 25) -> None:
    """Print the inventory: totals per tier, per folder, and the largest files."""
    print("\n" + "=" * 74)
    print(f"  INVENTORY — {root}")
    print("=" * 74)

    for tier, label in (("scratch", "SCRATCH (regenerable from the .inp)"),
                        ("dat", "DAT (input echo)"),
                        ("odb", "ODB (results)")):
        items = plan.by_tier(tier)
        if items:
            print(f"\n  {label:<42s} {len(items):>5d} items     "
                  f"{human(plan.total(tier)):>12s}")

    per_dir: dict[Path, int] = {}
    for item in plan.items:
        try:
            key = item.path.parent.relative_to(root)
        except ValueError:
            key = item.path.parent
        per_dir[key] = per_dir.get(key, 0) + item.size
    if per_dir:
        print("\n  Per folder:")
        for d, size in sorted(per_dir.items(), key=lambda kv: -kv[1])[:15]:
            print(f"    {str(d) or '.':<50s} {human(size):>12s}")

    if plan.items:
        print(f"\n  The {min(top, len(plan.items))} largest items:")
        for item in plan.items[:top]:
            try:
                rel = item.path.relative_to(root)
            except ValueError:
                rel = item.path
            mark = "/" if item.is_dir else " "
            print(f"    {human(item.size):>12s}  [{item.tier:<7s}] {rel}{mark}")

    if plan.archive_moves:
        print("\n  To be moved to _archive/:")
        for src, _dst in plan.archive_moves:
            print(f"    {human(dir_size(src)):>12s}  {src.name}/")

    print("\n" + "-" * 74)
    print(f"  TOTAL RECOVERABLE: {human(plan.total())}")
    print("-" * 74)


# ═════════════════════════════════════════════════════════════════════════════
# EXECUTION
# ═════════════════════════════════════════════════════════════════════════════

def execute(plan: Plan, root: Path) -> tuple[int, int, int]:
    """
    Apply the plan. Return ``(removed, failed, bytes_freed)``.

    Errors do not stop the run: a file locked by an open Abaqus is normal and
    must not prevent cleaning up everything else.
    """
    removed = failed = freed = 0

    # Delete first, then archive: this way the scratch of superseded folders
    # (which is precisely the bulk of the weight) does not end up in
    # ``_archive/``.
    for item in plan.items:
        try:
            if item.is_dir:
                shutil.rmtree(item.path, ignore_errors=False)
            else:
                item.path.unlink()
            removed += 1
            freed += item.size
            LOG.info("REMOVED  %-10s %12s  %s",
                     item.tier, human(item.size), item.path)
        except OSError as exc:
            failed += 1
            LOG.error("removal failed %s: %s", item.path, exc)

    for src, dst in plan.archive_moves:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                LOG.warning("destination already exists, skipping: %s", dst)
                continue
            shutil.move(str(src), str(dst))
            LOG.info("ARCHIVED  %s -> %s", src.name, dst)
        except OSError as exc:
            failed += 1
            LOG.error("archiving failed %s: %s", src, exc)

    return removed, failed, freed


def setup_logging(root: Path, apply_changes: bool, verbose: bool) -> Path | None:
    """Console + log file (only when actually deleting)."""
    LOG.setLevel(logging.DEBUG if verbose else logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.WARNING if not verbose else logging.DEBUG)
    console.setFormatter(logging.Formatter("  %(levelname)s: %(message)s"))
    LOG.addHandler(console)

    if not apply_changes:
        return None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = root / f"cleanup_log_{stamp}.txt"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    return log_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cleanup of the vessel_pipe workspace (dry-run by default).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----")[-1],
    )
    p.add_argument("--root", default=".",
                   help="vessel_pipe folder (default: current)")
    p.add_argument("--apply", action="store_true",
                   help="actually run; without this flag only the inventory is printed")
    p.add_argument("--with-dat", action="store_true",
                   help="also include the .dat files (Abaqus input echo)")
    p.add_argument("--with-odb", action="store_true",
                   help="also include the .odb files: WARNING, these are the results")
    p.add_argument("--keep-odb", action="append", default=[], metavar="NAME",
                   help="substring of .odb files to keep (repeatable)")
    p.add_argument("--archive", action="store_true",
                   help=f"move superseded run folders to {ARCHIVE_DIRNAME}/")
    p.add_argument("--archive-dir", action="append", default=None, metavar="NAME",
                   help="folder to archive (repeatable; default: built-in list)")
    p.add_argument("--yes", action="store_true",
                   help="do not ask for interactive confirmation")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()
    validate_root(root)

    log_path = setup_logging(root, args.apply, args.verbose)

    archive_dirs = args.archive_dir or list(DEFAULT_ARCHIVE_DIRS)
    plan = build_plan(root, args.with_dat, args.with_odb, args.keep_odb,
                      args.archive, archive_dirs)
    report(plan, root)

    if not plan.items and not plan.archive_moves:
        print("\n  Nothing to do: the workspace is already clean.\n")
        return 0

    if not args.apply:
        print("\n  DRY-RUN: nothing was modified.")
        print("  Rerun with --apply to execute.\n")
        return 0

    if args.with_odb and not args.yes:
        print("\n  *** You are about to delete .odb files: the results CANNOT be "
              "recovered without rerunning the job. ***")
    if not args.yes:
        answer = input("\n  Proceed? [type 'yes' to confirm] ").strip().lower()
        if answer not in ("si", "sì", "s", "yes", "y"):
            print("  Cancelled.\n")
            return 1

    removed, failed, freed = execute(plan, root)

    print(f"\n  Removed {removed} items, freed {human(freed)}.")
    if failed:
        print(f"  {failed} items not removed (files in use or permissions): "
              f"see the log.")
    if log_path:
        print(f"  Log: {log_path}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
