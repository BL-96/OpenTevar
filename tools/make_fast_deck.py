#!/usr/bin/env python3
"""
make_fast_deck.py
=================
Create a "quick run" variant of an Abaqus/Explicit deck by raising the
mass-scaling target, so that it completes in far fewer increments.

Why mass scaling rather than shortening the steps: compressing time would
change the loading rate (the deployment would no longer be quasi-static).
Raising the *FIXED MASS SCALING target leaves the step periods unchanged and
acts only on the stable increment.

The original ratio between steps is preserved: Step-5 (stent release, the
most delicate transient) has a target 10x tighter than the others, and stays
10x tighter after scaling too.

Usage:
    python tools/make_fast_deck.py run/assembly_final.inp            # x100
    python tools/make_fast_deck.py run/assembly_final.inp --factor 50
    python tools/make_fast_deck.py run/assembly_final.inp -o out.inp

AFTER THE RUN, always check the energy balance: ALLKE/ALLIE must stay low
(roughly <5-10%), otherwise mass scaling is too aggressive and the result is
no longer quasi-static -> rerun with a smaller --factor.
"""

import argparse
import re
from pathlib import Path


def scale_mass_scaling(text, factor):
    """Multiply by `factor` every DT target of the *FIXED MASS SCALING blocks."""
    found = []

    def repl(m):
        head, dt_txt, tail = m.group(1), m.group(2), m.group(3)
        dt_new = float(dt_txt) * factor
        found.append((dt_txt, dt_new))
        return f"{head}{dt_new:.6G}{tail}"

    out = re.sub(r"(\*FIXED MASS SCALING\s*,\s*DT\s*=\s*)([0-9.eE+-]+)(.*)",
                 repl, text, flags=re.IGNORECASE)
    return out, found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", help="source deck (.inp)")
    ap.add_argument("--factor", type=float, default=100.0,
                    help="multiplier of the DT target (default 100)")
    ap.add_argument("-o", "--output", default=None,
                    help="output deck (default: <name>_fast.inp)")
    args = ap.parse_args()

    src = Path(args.inp)
    dst = Path(args.output) if args.output else src.with_name(src.stem + "_fast.inp")
    text = src.read_text(encoding="utf-8", errors="replace")

    periods = [float(x) for x in
               re.findall(r"\*DYNAMIC, EXPLICIT\s*\n,\s*([0-9.eE+-]+)", text,
                          re.IGNORECASE)]
    out, found = scale_mass_scaling(text, args.factor)
    if not found:
        raise SystemExit("No *FIXED MASS SCALING block found: "
                         "does the deck use automatic mass scaling?")

    dst.write_text(out, encoding="utf-8")

    incr_before = sum(p / float(o) for p, (o, _) in zip(periods, found))
    incr_after = sum(p / n for p, (_, n) in zip(periods, found))
    print(f"  {src.name} -> {dst.name}   (factor x{args.factor:g})")
    for old, new in found:
        print(f"    DT {old} -> {new:.6G}")
    print(f"  estimated increments: ~{incr_before:,.0f} -> ~{incr_after:,.0f}")
    print("  NB: after the run check ALLKE/ALLIE (<5-10%).")


if __name__ == "__main__":
    main()
