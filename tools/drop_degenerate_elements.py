#!/usr/bin/env python3
"""
drop_degenerate_elements.py
===========================
Remove the elements of an elset (default ERR_FLAP_DEGENERATE) from an .inp.

Why it is needed: flap_quality_guard runs fail-soft (flap_mark_degenerate=True).
The flap hexes that are still degenerate after the repair attempts are
MARKED in *Elset=ERR_FLAP_DEGENERATE and excluded from the contact surfaces,
but they stay in the mesh. An element with zero/negative volume, however, is
FATAL for Abaqus regardless of contact:

    ***ERROR: The volume of N elements is zero, small, or negative
              (set ErrElemVolSmallNegZero)

Since those elements are already declared unusable and carry no material
(volume ~0), deleting them is preferable to letting them block the run.

The script:
  - removes the elements from all *Element blocks;
  - removes them from all *Elset (explicit lists and 'generate' ranges, which
    are expanded only if they intersect the elements to remove);
  - deletes the *Elset that end up empty (Abaqus rejects an empty elset);
  - leaves the nodes (unreferenced nodes are harmless for Abaqus).

Usage:
    python tools/drop_degenerate_elements.py output/dissected_aorta.inp
    python tools/drop_degenerate_elements.py in.inp --elset ERR_FLAP_DEGENERATE -o out.inp
"""

import argparse
import re
from pathlib import Path


def _parse_elset_ids(body, generate):
    nums = [int(x) for x in re.findall(r"\d+", body)]
    if not generate:
        return set(nums)
    ids = set()
    for i in range(0, len(nums), 3):
        a = nums[i]
        b = nums[i + 1] if i + 1 < len(nums) else a
        st = nums[i + 2] if i + 2 < len(nums) else 1
        ids |= set(range(a, b + 1, st or 1))
    return ids


def _fmt_ids(ids, per_line=12):
    ids = sorted(ids)
    return "".join(", ".join(str(i) for i in ids[k:k + per_line]) + "\n"
                   for k in range(0, len(ids), per_line))


def drop_elements(text, victims):
    """Remove `victims` (set of ids) from the *Element blocks and from every *Elset."""
    out_lines = []
    lines = text.splitlines()
    i, n = 0, len(lines)
    n_elem_removed = 0
    elsets_emptied = []

    while i < n:
        line = lines[i]
        head = line.strip()

        # ---- *Element block --------------------------------------------
        if re.match(r"^\*Element\b", head, re.IGNORECASE):
            out_lines.append(line)
            i += 1
            while i < n and not lines[i].lstrip().startswith("*"):
                row = lines[i].strip()
                if row:
                    eid = int(row.split(",", 1)[0])
                    if eid in victims:
                        n_elem_removed += 1
                        i += 1
                        continue
                out_lines.append(lines[i])
                i += 1
            continue

        # ---- *Elset block ----------------------------------------------
        m = re.match(r"^\*Elset\s*,\s*elset\s*=\s*([^,\s]+)(.*)$", head, re.IGNORECASE)
        if m:
            name, opts = m.group(1), m.group(2)
            generate = "generate" in opts.lower()
            j = i + 1
            body = []
            while j < n and not lines[j].lstrip().startswith("*"):
                body.append(lines[j])
                j += 1
            ids = _parse_elset_ids("\n".join(body), generate)
            hit = ids & victims
            if not hit:
                out_lines.append(line)
                out_lines.extend(body)
            else:
                kept = ids - victims
                if not kept:
                    elsets_emptied.append(name)          # elset removed entirely
                else:
                    # rewritten as an explicit list (the 'generate' range is
                    # no longer valid once elements in the middle are removed)
                    new_opts = re.sub(r",\s*generate", "", opts, flags=re.IGNORECASE)
                    out_lines.append(f"*Elset, elset={name}{new_opts}")
                    out_lines.extend(_fmt_ids(kept).rstrip("\n").splitlines())
            i = j
            continue

        out_lines.append(line)
        i += 1

    return "\n".join(out_lines) + "\n", n_elem_removed, elsets_emptied


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("--elset", default="ERR_FLAP_DEGENERATE",
                    help="elset holding the elements to remove (default ERR_FLAP_DEGENERATE)")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    src = Path(args.inp)
    dst = Path(args.output) if args.output else src.with_name(src.stem + "_clean.inp")
    text = src.read_text(encoding="utf-8", errors="replace")

    victims = set()
    for m in re.finditer(r"^\*Elset\s*,\s*elset\s*=\s*" + re.escape(args.elset)
                         + r"\b([^\n]*)\n((?:(?!\*)[^\n]*\n)*)",
                         text, re.IGNORECASE | re.MULTILINE):
        victims |= _parse_elset_ids(m.group(2), "generate" in m.group(1).lower())

    if not victims:
        raise SystemExit(f"Elset '{args.elset}' not found or empty: nothing to do.")

    new_text, n_removed, emptied = drop_elements(text, victims)
    dst.write_text(new_text, encoding="utf-8")

    print(f"  {src.name} -> {dst.name}")
    print(f"  elset '{args.elset}': {len(victims)} elements to remove")
    print(f"  *Element lines removed: {n_removed}")
    if emptied:
        print(f"  elsets emptied and removed: {', '.join(emptied)}")


if __name__ == "__main__":
    main()
