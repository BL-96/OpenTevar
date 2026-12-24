#!/usr/bin/env python3
"""
02_transform_part.py
====================
Reads a Part from an Abaqus .inp file, applies a rigid transform
to the nodes and returns the text of the transformed Part.

Used for ARTERY (and any other Part that must be positioned).
"""

import numpy as np
import re
from pathlib import Path


def extract_part(inp_content: str, part_name: str) -> str:
    """Extract the text of a *Part ... *End Part from the .inp file contents."""
    pattern = (
        r"(\*Part\s*,\s*name\s*=\s*"
        + re.escape(part_name)
        + r"\b.*?\*End Part)"
    )
    m = re.search(pattern, inp_content, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        raise ValueError(f"Part '{part_name}' not found in the .inp file")
    return m.group(1)


def parse_nodes(part_text: str) -> tuple:
    """
    Extract the nodes from the Part text.
    Returns (node_ids, coords) where:
        node_ids : list[int]
        coords   : np.ndarray (N,3)
    """
    node_ids = []
    coords   = []
    in_node  = False

    for line in part_text.splitlines():
        ls = line.strip()
        if re.match(r'^\*Node', ls, re.I):
            in_node = True
            continue
        if ls.startswith("*") and not ls.startswith("**"):
            in_node = False
            continue
        if in_node:
            parts = [p.strip() for p in ls.split(",")]
            if len(parts) >= 4:
                try:
                    node_ids.append(int(parts[0]))
                    coords.append([float(parts[1]),
                                   float(parts[2]),
                                   float(parts[3])])
                except ValueError:
                    pass

    return node_ids, np.array(coords)


def transform_part_nodes(part_text: str, transform: dict) -> str:
    """
    Apply the transform to the Part nodes and rewrite the *Node block.
    Replaces only the node lines, leaving all other
    keywords (elements, sets, sections, etc.) unchanged.
    """
    from pipeline.module_01_compute_transform import apply_transform

    node_ids, coords = parse_nodes(part_text)
    if len(coords) == 0:
        print("  ⚠  No node found in the Part")
        return part_text

    # Check NaN/Inf in the ORIGINAL nodes (before the transform)
    bad_orig = ~np.isfinite(coords).all(axis=1)
    if bad_orig.any():
        bad_ids = [node_ids[i] for i in np.where(bad_orig)[0]]
        print(f"  ⚠  {bad_orig.sum()} ORIGINAL nodes with NaN/Inf coords "
              f"(ids: {bad_ids[:10]}{' ...' if len(bad_ids) > 10 else ''})")
        # replace with (0,0,0) to avoid the Abaqus error
        coords[bad_orig] = 0.0

    # Apply transform
    coords_new = apply_transform(coords, transform)

    # Check after the transform (to catch numerical amplifications)
    bad_new = ~np.isfinite(coords_new).all(axis=1)
    if bad_new.any():
        bad_ids = [node_ids[i] for i in np.where(bad_new)[0]]
        print(f"  ⚠  {bad_new.sum()} nodes are NaN/Inf AFTER the transform "
              f"(ids: {bad_ids[:10]}{' ...' if len(bad_ids) > 10 else ''})")
        coords_new[bad_new] = 0.0

    # Rebuild the *Node block
    node_lines_new = []
    for nid, (x, y, z) in zip(node_ids, coords_new):
        node_lines_new.append(f"{nid:7d},  {x:18.6f},  {y:18.6f},  {z:18.6f}")
    node_block_new = "\n".join(node_lines_new) + "\n"

    def replace_node_block(m):
        header = m.group(1)
        return header + "\n" + node_block_new

    pattern = r"(\*Node[^\n]*)\n(?:(?!\*)[^\n]*\n)+"
    result  = re.sub(pattern, replace_node_block, part_text,
                     count=1, flags=re.IGNORECASE)

    n_nodes = len(node_ids)
    print(f"  Transformed {n_nodes:,} nodes")
    return result


def sanitize_part_nodes(part_text: str) -> str:
    """
    Check the nodes of a Part and replace any NaN/Inf with (0,0,0).
    Used for Parts read "as-is" (CATH, STENT) without transform.
    Prints a clear warning.
    """
    node_ids, coords = parse_nodes(part_text)
    if len(coords) == 0:
        return part_text

    bad = ~np.isfinite(coords).all(axis=1)
    if not bad.any():
        return part_text

    bad_ids = [node_ids[i] for i in np.where(bad)[0]]
    print(f"  ⚠  {bad.sum()} nodes with NaN/Inf in the original Part "
          f"(ids: {bad_ids[:10]}{' ...' if len(bad_ids) > 10 else ''})")
    coords[bad] = 0.0

    node_lines_new = []
    for nid, (x, y, z) in zip(node_ids, coords):
        node_lines_new.append(f"{nid:7d},  {x:18.6f},  {y:18.6f},  {z:18.6f}")
    node_block_new = "\n".join(node_lines_new) + "\n"

    def replace_node_block(m):
        return m.group(1) + "\n" + node_block_new

    pattern = r"(\*Node[^\n]*)\n(?:(?!\*)[^\n]*\n)+"
    return re.sub(pattern, replace_node_block, part_text, count=1, flags=re.IGNORECASE)


def read_and_transform_part(
    inp_file:   str,
    part_name:  str,
    transform:  dict,
    new_name:   str = None,
) -> str:
    """
    Full pipeline:
        1. Read the .inp file
        2. Extract Part 'part_name'
        3. Apply the transformation
        4. Rename the Part if new_name is specified

    Returns the transformed Part as a string.
    """
    print(f"  Reading '{part_name}' from '{Path(inp_file).name}'...")
    with open(inp_file, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    part_text = extract_part(content, part_name)
    part_text = transform_part_nodes(part_text, transform)

    if new_name and new_name != part_name:
        part_text = part_text.replace(
            f"name={part_name}",
            f"name={new_name}",
            1
        )
        print(f"  Part renamed: {part_name} → {new_name}")

    return part_text


def read_part_unchanged(inp_file: str, part_name: str) -> str:
    """
    Extract a Part from the .inp file and sanitize its nodes (NaN/Inf -> 0).
    Used for CATH and STENT.
    """
    print(f"  Reading '{part_name}' from '{Path(inp_file).name}' (unchanged)...")
    with open(inp_file, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    return sanitize_part_nodes(extract_part(content, part_name))


def translate_part_nodes(part_text: str, translation: np.ndarray) -> str:
    """
    Apply only a pure translation to the nodes.
    Used for STENT (offset Z=10mm).
    """
    node_ids, coords = parse_nodes(part_text)
    coords_new = coords + translation

    node_lines_new = []
    for nid, (x, y, z) in zip(node_ids, coords_new):
        node_lines_new.append(f"{nid:7d},  {x:18.6f},  {y:18.6f},  {z:18.6f}")
    node_block_new = "\n".join(node_lines_new) + "\n"

    def replace_node_block(m):
        return m.group(1) + "\n" + node_block_new

    pattern = r"(\*Node[^\n]*)\n(?:(?!\*)[^\n]*\n)+"
    return re.sub(pattern, replace_node_block, part_text, count=1, flags=re.IGNORECASE)
    print("Module 02_transform_part — import as a library from the master script")
