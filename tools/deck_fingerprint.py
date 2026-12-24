#!/usr/bin/env python3
"""
tools/deck_fingerprint.py
=========================
Structural fingerprint of an Abaqus deck (.inp), compared with a tolerance:
the regression check that survives a change of platform or library versions.

Why not only the SHA-256. The CASE0 deck is deterministic on one machine, but
its bytes depend on the floating-point path: on Linux with numpy 2.5 / scipy
1.18 / vtk 9.7 it came out with a different hash from the Windows reference
(Python 3.10, numpy 2.2), and even with the pinned versions of
``.github/constraints.txt`` Linux gave a third one. Between the two Linux
runs the vessel and the catheter were byte-identical; only the device nodes
differed, by up to 62 mm, because the device was placed end-to-end reversed
(the sign of an SVD axis, see ``pipeline/device_inp.part_dimensions``): for
the symmetric CASE0 tube it is the same node set with other ids. A hash
cannot tell that from a broken mesh; this fingerprint can. The sign is now
fixed (``device_inp.orient_device_axis``: the two Linux builds give the same
bytes); the node statistics stay order-invariant until ``expected.json`` is
regenerated on the reference platform with the fixed sign, after which they
could also compare coordinates in id order.

What the fingerprint holds (all of it is compared):

* ``structure_sha256``: hash of the deck with every real literal replaced by
  ``#`` and the blanks around commas removed. It covers the keyword sequence
  and parameters, names, sets, node and element ids, connectivity, and how
  many reals each line carries. Any change of topology, contacts, steps or
  amplitudes changes it.
* ``keywords``: how many times each keyword occurs (readable when the hash
  differs).
* ``node_blocks``: for every ``*Node`` block, with its Part, the node count
  and, per axis, min, max, mean, standard deviation and ``sorted_chunks``:
  the axis values sorted, then averaged over runs of ``CHUNK`` consecutive
  values. Sorting makes them independent of the node numbering (the reversed
  device above passes); chunking keeps them local: one node moved by 1 mm
  moves the mean of its chunk by ~1e-3 mm, ten times the tolerance, where a
  global mean over 200 000 nodes would dilute it to 5e-6. The threshold is
  about 0.1 mm for one isolated node, far less for any change that moves a
  region of the mesh.
* ``reals``: for every other keyword, count, min, max, mean and mean of the
  absolute value of the reals of its data lines (materials, amplitudes,
  boundary values, step controls), and separately the reals in the keyword
  parameters (``*Fixed Mass Scaling, dt=1e-07``).

Tolerances. Coordinates are written with 6 decimals, so the last printed
digit moves with round-off: node statistics pass within ``ATOL`` = 1e-4 mm,
100x that print resolution and 1/5000 of the wall thickness through one
element (0.5 mm), plus ``RTOL``. The other reals span many orders of
magnitude (a mass-scaling dt of 1e-7 s next to a modulus of 47 800 MPa): an
absolute tolerance would let a doubled dt pass, so each keyword is compared
relatively, within ``REAL_RTOL`` of its own mean absolute value.

Usage::

    python tools/deck_fingerprint.py run/assembly_final.inp            # print it (JSON)
    python tools/deck_fingerprint.py run/assembly_final.inp --against ref.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

#: A real literal: digits with a decimal point and/or an exponent. Integers
#: (ids, connectivity, DOFs) are left alone, and so are digits inside names
#: (``C3D8R``, ``Release-1``) thanks to the look-arounds.
REAL_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+(?=[eE][-+]?\d))(?:[eE][-+]?\d+)?(?![\w.])")
COMMA_RE = re.compile(r"\s*,\s*")
PART_RE = re.compile(r"\bname\s*=\s*([^\s,]+)", re.IGNORECASE)

#: Absolute tolerance (deck units: mm, MPa, s) and relative tolerance.
ATOL = 1e-4
RTOL = 1e-6
#: Relative tolerance of the ``reals`` of each keyword (scale: their mean |value|).
REAL_RTOL = 1e-5
#: Sorted values averaged per chunk of ``sorted_chunks``.
CHUNK = 1024


def _keyword(line: str) -> str:
    return line.split(",", 1)[0].strip().upper()


def _stats(values: np.ndarray) -> dict:
    return dict(count=int(values.size), min=float(values.min()),
                max=float(values.max()), mean=float(values.mean()),
                mean_abs=float(np.abs(values).mean()))


def _axis_stats(col: np.ndarray) -> dict:
    s = np.sort(col)
    chunks = [round(float(s[i:i + CHUNK].mean()), 6) for i in range(0, s.size, CHUNK)]
    return dict(min=float(s[0]), max=float(s[-1]), mean=float(col.mean()),
                std=float(col.std()), sorted_chunks=chunks)


def fingerprint(deck: Path | str) -> dict:
    """Return the structural fingerprint of ``deck`` (see the module docstring)."""
    text = Path(deck).read_text(encoding="utf-8", errors="replace")
    sha = hashlib.sha256()
    keywords: Counter = Counter()
    reals: dict = defaultdict(list)
    node_blocks: list = []

    part = None
    kw = None
    coords: list | None = None

    def close_nodes():
        nonlocal coords
        if coords:
            xyz = np.asarray(coords, float)
            node_blocks.append(dict(
                part=part, count=int(xyz.shape[0]),
                axes=[_axis_stats(xyz[:, k]) for k in range(xyz.shape[1])]))
        coords = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        sha.update(COMMA_RE.sub(",", REAL_RE.sub("#", line)).encode("utf-8"))
        sha.update(b"\n")
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            close_nodes()
            kw = _keyword(line)
            keywords[kw] += 1
            # reals in the parameters (``dt=1e-07``, ``factor=...``) are
            # hashed as ``#``: keep their values here, or a changed mass
            # scaling target would pass unseen
            params = [float(v) for v in REAL_RE.findall(line)]
            if params:
                reals[kw + " (parameters)"].extend(params)
            if kw == "*PART":
                m = PART_RE.search(line)
                part = m.group(1) if m else None
            elif kw == "*END PART":
                part = None
            elif kw == "*NODE":
                coords = []
            continue
        tokens = [t.strip() for t in line.split(",")]
        if coords is not None:
            try:
                coords.append([float(t) for t in tokens[1:] if t])
                continue
            except ValueError:
                pass
        vals = [float(t) for t in tokens if t and REAL_RE.fullmatch(t)]
        if kw is not None and vals:
            reals[kw].extend(vals)
    close_nodes()

    return dict(
        structure_sha256=sha.hexdigest(),
        keywords=dict(sorted(keywords.items())),
        node_blocks=node_blocks,
        reals={k: _stats(np.asarray(v, float)) for k, v in sorted(reals.items())},
    )


def _close(a: float, b: float, atol: float, rtol: float) -> bool:
    return abs(a - b) <= atol + rtol * abs(b)


def _walk(got, exp, path: str, atol: float, rtol: float, out: list[str]) -> None:
    """Recursive comparison: reals with tolerance, everything else exactly."""
    if isinstance(exp, dict) and isinstance(got, dict):
        for k in sorted(set(exp) | set(got)):
            if k not in got or k not in exp:
                out.append(f"{path}.{k}: only in {'expected' if k in exp else 'deck'}")
                continue
            _walk(got[k], exp[k], f"{path}.{k}", atol, rtol, out)
    elif isinstance(exp, list) and isinstance(got, list):
        if len(exp) != len(got):
            out.append(f"{path}: {len(got)} items, expected {len(exp)}")
            return
        for i, (g, e) in enumerate(zip(got, exp)):
            _walk(g, e, f"{path}[{i}]", atol, rtol, out)
    elif isinstance(exp, float) or isinstance(got, float):
        if not (isinstance(got, (int, float)) and isinstance(exp, (int, float))
                and _close(float(got), float(exp), atol, rtol)):
            out.append(f"{path}: {got!r}, expected {exp!r} (atol {atol:g}, rtol {rtol:g})")
    elif got != exp:
        out.append(f"{path}: {got!r}, expected {exp!r}")


def compare(got: dict, expected: dict, atol: float = ATOL, rtol: float = RTOL,
            real_rtol: float = REAL_RTOL) -> list[str]:
    """Differences between two fingerprints; an empty list means equivalent decks.

    ``atol``/``rtol`` apply to the node statistics, ``real_rtol`` to the other
    reals, keyword by keyword (see the module docstring).
    """
    out: list[str] = []
    _walk({k: v for k, v in got.items() if k != "reals"},
          {k: v for k, v in expected.items() if k != "reals"},
          "fingerprint", atol, rtol, out)
    g_reals, e_reals = got.get("reals", {}), expected.get("reals", {})
    for k in sorted(set(g_reals) | set(e_reals)):
        if k not in g_reals or k not in e_reals:
            out.append(f"fingerprint.reals.{k}: only in "
                       f"{'expected' if k in e_reals else 'deck'}")
            continue
        scale = abs(float(e_reals[k].get("mean_abs", 0.0)))
        _walk(g_reals[k], e_reals[k], f"fingerprint.reals.{k}",
              real_rtol * scale, real_rtol, out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inp", help="deck (.inp)")
    ap.add_argument("--against", help="JSON with a reference fingerprint (or a CASE0 "
                                      "expected.json): compare instead of printing")
    a = ap.parse_args(argv)
    fp = fingerprint(a.inp)
    if not a.against:
        print(json.dumps(fp, indent=1))
        return 0
    ref = json.loads(Path(a.against).read_text(encoding="utf-8"))
    ref = ref.get("deck_fingerprint", ref)
    diffs = compare(fp, ref)
    print("equivalent" if not diffs else "DIFFERS")
    for d in diffs[:50]:
        print("  -", d)
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
