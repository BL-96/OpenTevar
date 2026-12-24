"""
pipeline/paths.py
=================
Paths that depend on the MACHINE: `.env`, device library, validation repo.

Three ways of finding a folder, in this order: environment variable, line in
the `.env` next to the code, search walking up the folder tree. It is the
same scheme used for the companion folders: walking
up the tree survives moves, counting levels broke at the first relocation.
The logic lives in one place here because there are now three external paths
and the GUI asks for all of them.
"""

from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]

#: Pre-crimped entries written by OTS_devices_Library/Endograft_Precrimp.
DEVICE_LIBRARY_REL = Path("OTS_devices_Library") / "EndograftLibrary" / "crimped"
#: Post-processing repo (.odb vs post-op CT).
VALIDATION_REL = Path("TEVAR_validation")


def read_dotenv(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Minimal ``.env``: ``KEY=VALUE``, blank lines and ``#`` ignored.

    No quotes around values: ``run_tevar.bat`` would take them as part of the
    path, so the format is this one and no other.
    """
    p = Path(path) if path else CODE_DIR / ".env"
    out: dict[str, str] = {}
    if not p.is_file():
        return out
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def setting(name: str) -> str | None:
    """Value of a key: the environment first, then the ``.env``."""
    return os.environ.get(name) or read_dotenv().get(name) or None


def _search_up(rel: Path, marker: str | None = None) -> Path | None:
    for parent in CODE_DIR.parents:
        cand = parent / rel
        if cand.is_dir() and (marker is None or (cand / marker).exists()):
            return cand
    return None


def device_library_root() -> Path | None:
    """Root of the pre-crimped library entries, or ``None`` if missing.

    The GUI shows a menu of what it finds here; a different folder can always
    be picked by hand, this is only the starting point.
    """
    env = setting("TEVAR_DEVICE_LIBRARY")
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    return _search_up(DEVICE_LIBRARY_REL)


def validation_dir() -> Path | None:
    """Folder of TEVAR_validation (the one with ``run_case.py``), or ``None``."""
    env = setting("TEVAR_VALIDATION")
    if env:
        p = Path(env)
        return p if (p / "run_case.py").is_file() else None
    return _search_up(VALIDATION_REL, marker="run_case.py")
