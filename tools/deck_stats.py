#!/usr/bin/env python3
"""
deck_stats.py
=============
Read-only report on an Abaqus/Explicit deck (.inp): mesh size and estimated
increments per step, without invoking Abaqus. Born on the evening of
2026-09-15 when the "explicit" licence was unavailable and
quick_release_check.bat could not even complete the datacheck: this script
stays useful anyway, as a zero-cost pre-check before consuming a seat, or when
the licence is unreachable.

What it does, in a single pass over the file:
  - counts nodes and elements (per type) from the *NODE / *ELEMENT blocks;
  - for each *STEP, reads the *DYNAMIC, EXPLICIT period and the
    *FIXED MASS SCALING, DT=... target, and estimates increments as period/DT;
  - flags whether *VARIABLE MASS SCALING is also present: in that case the
    estimate is only an order of magnitude, because variable scaling can
    raise DT above the fixed target during contact. It does not try to guess
    a correct number in that case, it only reports the fact.

It does not invoke Abaqus, writes nothing, does not touch the deck. Same
*FIXED MASS SCALING parsing logic already used in make_fast_deck.py: here it
is read-only and tied to the step, there it is the rewrite.

Usage:
    python tools/deck_stats.py run_v8/assembly_final.inp
    python tools/deck_stats.py run_v8/assembly_final.inp --factor 100
"""

import argparse
import re
from collections import Counter
from pathlib import Path

STEP_NAME_RE = re.compile(r"\bname\s*=\s*([^\s,]+)", re.IGNORECASE)
ELEMENT_TYPE_RE = re.compile(r"\btype\s*=\s*([A-Za-z0-9]+)", re.IGNORECASE)
FLOAT_RE = re.compile(r"[0-9.eE+-]+")


def parse_deck(lines):
    """Single pass: count the mesh and collect step/mass-scaling data."""
    node_count = 0
    element_counts = Counter()
    mode = None  # None | "node" | "element"
    current_elem_type = None

    steps = []  # dicts: name, period, fixed_dt, variable_dt (None if absent)
    current_step = None
    awaiting_period = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        if line.startswith("**"):
            continue

        if line.startswith("*"):
            upper = line.upper()

            if upper.startswith("*STEP"):
                m = STEP_NAME_RE.search(line)
                current_step = {
                    "name": m.group(1) if m else f"step{len(steps) + 1}",
                    "period": None,
                    "fixed_dt": None,
                    "variable_dt": None,
                }
                steps.append(current_step)
                mode = None
                awaiting_period = False
                continue

            if upper.startswith("*END STEP"):
                current_step = None
                mode = None
                awaiting_period = False
                continue

            if upper.startswith("*DYNAMIC") and "EXPLICIT" in upper:
                awaiting_period = True
                mode = None
                continue

            if upper.startswith("*FIXED MASS SCALING"):
                m = re.search(r"\bDT\s*=\s*([0-9.eE+-]+)", line, re.IGNORECASE)
                if current_step is not None and m:
                    current_step["fixed_dt"] = float(m.group(1))
                mode = None
                continue

            if upper.startswith("*VARIABLE MASS SCALING"):
                m = re.search(r"\bDT\s*=\s*([0-9.eE+-]+)", line, re.IGNORECASE)
                if current_step is not None:
                    current_step["variable_dt"] = float(m.group(1)) if m else True
                mode = None
                continue

            if upper.startswith("*NODE") and "OUTPUT" not in upper:
                mode = "node"
                awaiting_period = False
                continue

            if upper.startswith("*ELEMENT") and "OUTPUT" not in upper:
                m = ELEMENT_TYPE_RE.search(line)
                current_elem_type = m.group(1) if m else "UNKNOWN"
                mode = "element"
                awaiting_period = False
                continue

            # any other keyword closes the current data blocks
            mode = None
            awaiting_period = False
            continue

        # data line (does not start with '*')
        if awaiting_period:
            m = FLOAT_RE.search(line)
            if current_step is not None and m:
                current_step["period"] = float(m.group(0))
            awaiting_period = False
            continue

        if mode == "node":
            node_count += 1
        elif mode == "element":
            element_counts[current_elem_type] += 1

    return node_count, element_counts, steps


def report(deck_path: Path, factor: float) -> None:
    lines = deck_path.read_text(encoding="utf-8", errors="replace").splitlines()
    node_count, element_counts, steps = parse_deck(lines)

    size_mb = deck_path.stat().st_size / (1024 * 1024)
    print(f"{deck_path}  ({size_mb:,.1f} MB)")
    print()
    print(f"Nodes: {node_count:,}")
    total_elements = sum(element_counts.values())
    print(f"Elements: {total_elements:,}")
    for etype, count in sorted(element_counts.items(), key=lambda kv: -kv[1]):
        print(f"    {etype:<12} {count:,}")

    print()
    print(f"Step ({len(steps)}):")
    total_incr_before = 0.0
    total_incr_after = 0.0
    any_variable = False
    for st in steps:
        name = st["name"]
        period = st["period"]
        fixed_dt = st["fixed_dt"]
        variable_dt = st["variable_dt"]
        if period is None or fixed_dt is None:
            print(f"  {name:<14} period or *FIXED MASS SCALING not found, skipping the estimate")
            continue

        incr_before = period / fixed_dt
        incr_after = period / (fixed_dt * factor)
        total_incr_before += incr_before
        total_incr_after += incr_after

        flag = ""
        if variable_dt:
            any_variable = True
            flag = "  [*VARIABLE MASS SCALING present: estimate only indicative]"

        print(f"  {name:<14} period={period:g}  DT_fixed={fixed_dt:g}"
              f"  increments~{incr_before:,.0f}{flag}")

    print()
    print(f"Total estimated increments (fixed DT): ~{total_incr_before:,.0f}")
    print(f"Total estimated increments with factor x{factor:g}: ~{total_incr_after:,.0f}")
    if any_variable:
        print("NB: at least one step also uses *VARIABLE MASS SCALING; the actual DT during")
        print("    the run can rise above the fixed target in contact, so the actual number")
        print("    of increments can be lower than this estimate. Always check ALLKE/ALLIE")
        print("    (<5-10%) after the run, do not rely on the count alone.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", help="deck to inspect (.inp)")
    ap.add_argument("--factor", type=float, default=1.0,
                    help="hypothetical mass-scaling factor to evaluate "
                         "(same meaning as make_fast_deck.py --factor), default 1 = none")
    args = ap.parse_args()

    deck_path = Path(args.inp)
    if not deck_path.exists():
        raise SystemExit(f"Deck not found: {deck_path}")

    report(deck_path, args.factor)


if __name__ == "__main__":
    main()
