"""
pipeline/case_registry.py
=========================
List of known cases: patients and baseline study cases (the pig, phantoms).

**Why it exists.** Cases live in arbitrary folders, outside the code, and that
is intentional. The price is having to remember where they are and fish them
out with the folder picker every time. Here they are recorded once: name,
folder, pathology, and from then on they are picked from a menu.

The registry does **not** contain case data and does not copy it: only the
path and two labels. If the folder disappears the entry stays but is flagged
as unreachable — a broken entry that says where to look is better than an
entry that silently vanished.

Where the file lives: ``cases.json`` next to the code, or the path in
``$TEVAR_CASES_FILE``. It can be versioned if cases live on a shared path, or
kept out of git if the paths are personal — ``.gitignore`` does not exclude
it, the choice is up to whoever uses it.
"""

import json
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]

#: Registry file name. Can be overridden with $TEVAR_CASES_FILE.
DEFAULT_REGISTRY = CODE_DIR / "cases.json"

VALID_PATHOLOGIES = ("dissection", "aneurysm")


def registry_path(explicit=None):
    """Path of the registry file."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("TEVAR_CASES_FILE")
    return Path(env) if env else DEFAULT_REGISTRY


def load(path=None):
    """Read the registry. Returns a list of dicts, empty if it does not exist.

    An unreadable file does not take down the GUI: the problem is recorded in
    the special ``_error`` entry and an empty registry is used. Losing the
    case list is a nuisance; not being able to open the GUI is a blocker.
    """
    p = registry_path(path)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [{"name": "(unreadable registry)", "dir": str(p),
                 "pathology": "dissection", "_error": str(exc)}]
    cases = data.get("cases", data if isinstance(data, list) else [])
    out = []
    for c in cases:
        if not isinstance(c, dict) or not c.get("dir"):
            continue
        out.append({
            "name": c.get("name") or Path(c["dir"]).name,
            "dir": c["dir"],
            "pathology": (c.get("pathology") if c.get("pathology")
                          in VALID_PATHOLOGIES else "dissection"),
            "kind": c.get("kind", "patient"),     # "patient" | "study"
            "note": c.get("note", ""),
        })
    return out


def save(cases, path=None):
    """Rewrite the registry. Study cases before patients, then by name."""
    p = registry_path(path)
    ordered = sorted(cases, key=lambda c: (c.get("kind") != "study",
                                           c.get("name", "").lower()))
    payload = {
        "_comment": "Known cases of the TEVAR pipeline. 'kind': study = "
                    "baseline study case (pig, phantoms), patient = patient. "
                    "Paths and labels only: no case data.",
        "cases": ordered,
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 encoding="utf-8")
    return p


def add(name, case_dir, pathology="dissection", kind="patient", note="",
        path=None):
    """Add or update a case (key: the folder). Returns the list."""
    if pathology not in VALID_PATHOLOGIES:
        raise ValueError(f"Unknown pathology: {pathology!r}")
    case_dir = str(Path(case_dir))
    cases = [c for c in load(path) if Path(c["dir"]) != Path(case_dir)]
    cases.append({"name": name or Path(case_dir).name, "dir": case_dir,
                  "pathology": pathology, "kind": kind, "note": note})
    save(cases, path)
    return load(path)


def remove(case_dir, path=None):
    """Remove a case from the registry. The folder on disk is not touched."""
    cases = [c for c in load(path) if Path(c["dir"]) != Path(case_dir)]
    save(cases, path)
    return cases


def describe(case):
    """Line for the GUI menu: says right away if the folder is gone."""
    tag = "study" if case.get("kind") == "study" else "patient"
    path_ok = Path(case["dir"]).is_dir()
    label = f"{case['name']}  [{tag}, {case['pathology']}]"
    return label if path_ok else label + "  ⚠ folder not found"
