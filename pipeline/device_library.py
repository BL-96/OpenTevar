"""
pipeline/device_library.py
==========================
Reading an entry of the library of ALREADY CRIMPED endografts.

**Why only reading lives here.** Pre-crimping (stage A) and device generation
live in a separate repo, ``OTS_devices_Library/Endograft_Precrimp``: they are
done once per device and do not depend on the patient. TEVAR_pipeline consumes
their result. The entry format is the contract between the two repos and is
defined twice, here and in ``endograft_precrimp/library.py``; the test
``tests/test_library.py`` of that repo checks that the constants match.

::

    <entry>/
    ├── device.json          manifest
    ├── device_expanded.inp  nominal geometry
    ├── device_crimped.inp   output of stage A
    └── sutures.json         only if the graft is tied with *Equation

``load_entry`` does not raise for an incomplete entry: it returns the errors in
``DeviceEntry.problems``, because the GUI has to show them next to the field,
not close.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1

EXPANDED = "device_expanded.inp"
CRIMPED = "device_crimped.inp"
SUTURES = "sutures.json"
MANIFEST = "device.json"


@dataclass
class DeviceEntry:
    """Library entry resolved on disk."""

    folder: Path
    manifest: dict = field(default_factory=dict)
    expanded: Path | None = None
    crimped: Path | None = None
    sutures: Path | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def label(self) -> str:
        m = self.manifest
        parts = [m.get("manufacturer"), m.get("model"), m.get("catalog_code")]
        name = " ".join(str(p) for p in parts if p) or self.folder.name
        r0, r1 = m.get("nominal_radius_mm"), m.get("crimped_radius_mm")
        if r0 and r1:
            name += f"  (D {2 * r0:.1f} -> {2 * r1:.1f} mm)"
        return name

    def deployment_cfg(self) -> dict:
        """Overrides of ``deployment_core.DEFAULT_CFG`` for this device."""
        cfg = dict(device_inp=str(self.crimped), device_prestate="crimped",
                   device_expanded_inp=str(self.expanded))
        if self.sutures:
            cfg["device_sutures_json"] = str(self.sutures)
        if self.manifest.get("part_name"):
            cfg["stent_part_name"] = self.manifest["part_name"]
        return cfg


def load_entry(folder: str | os.PathLike) -> DeviceEntry:
    """Read and check an entry. Errors end up in ``problems``."""
    folder = Path(folder)
    e = DeviceEntry(folder=folder)
    if not folder.is_dir():
        e.problems.append(f"folder does not exist: {folder}")
        return e
    mpath = folder / MANIFEST
    if mpath.is_file():
        try:
            e.manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            e.problems.append(f"{MANIFEST} unreadable: {exc}")
    else:
        e.problems.append(f"missing {MANIFEST}: the entry was not published "
                          "with endograft_precrimp.library publish")
    schema = e.manifest.get("schema")
    if e.manifest and schema != SCHEMA_VERSION:
        e.problems.append(f"schema {schema} not supported (expected {SCHEMA_VERSION})")

    files = e.manifest.get("files") or {}
    exp = folder / (files.get("expanded") or EXPANDED)
    cr = folder / (files.get("crimped") or CRIMPED)
    for label, p in (("expanded", exp), ("crimped", cr)):
        if not p.is_file():
            e.problems.append(f"missing the {label} device: {p.name}")
    e.expanded = exp if exp.is_file() else None
    e.crimped = cr if cr.is_file() else None

    sut_name = files.get("sutures")
    if sut_name:
        sp = folder / sut_name
        if sp.is_file():
            e.sutures = sp
        else:
            e.problems.append(f"the manifest declares {sut_name} but the file is missing")
    return e


def list_entries(library_root: str | os.PathLike) -> list[DeviceEntry]:
    """All entries (subfolders with a manifest) of a library root."""
    root = Path(library_root)
    if not root.is_dir():
        return []
    return [load_entry(d) for d in sorted(root.iterdir())
            if d.is_dir() and (d / MANIFEST).is_file()]
