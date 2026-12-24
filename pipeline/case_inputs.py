#!/usr/bin/env python3
"""
case_inputs.py
==============
"One case = one folder" front-end of the TEVAR pipeline.

The historical GUI asked ONE BY ONE for the intermediate files (.vtp of the
aorta sections, .vtp of the flap sections, flap centerline, true-lumen
centerline...), which the user had to produce by hand before starting. Here
the FOLDER with the case STLs is asked for instead, and the four roles
required by the specification are recognised automatically:

    aorta        full aortic wall (true + false lumen)
    flap         dissection flap
    true_lumen   true lumen
    false_lumen  false lumen

plus the .inp file of the DEVICE (which the specification asks to select in
the GUI and import at the start of the procedure).

Recognition is based on file names (keyword scores, English and Italian file
names), with a geometric fallback when names are not enough: among the
remaining candidates the true lumen is the one with smaller volume than the
false one when both are contained in the aorta, and the flap is the surface
with the highest area/volume ratio (it is a flap, not a closed tube).

Every role stays OVERRIDABLE from the GUI anyway: automatic recognition is a
convenience, not a constraint.
"""

import re
from pathlib import Path

ROLES = ("aorta", "flap", "true_lumen", "false_lumen")

#: Supported pathologies. It decides which roles are needed and which are
#: ignored: in an aneurysm the vessel has **a single lumen**, so flap, true and
#: false lumen do not exist and are neither searched for nor asked for.
PATHOLOGIES = ("dissection", "aneurysm")

#: Roles that make sense for each pathology.
ROLES_BY_PATHOLOGY = {
    "dissection": ROLES,
    "aneurysm": ("aorta",),
}

#: Roles without which nothing starts.
REQUIRED_BY_PATHOLOGY = {
    "dissection": ("aorta", "flap", "true_lumen"),
    "aneurysm": ("aorta",),
}

#: **Canonical names**: if the file is called like this, that is its role,
#: full stop. The comparison is on the name without extension, case
#: insensitive. Convention agreed on 2026-09-11 — the patient folder contains
#: ``Aorta.stl``, ``TL.vtp``, ``FL.vtp``, ``FLAP.vtp`` (only ``Aorta.stl`` in
#: an aneurysm). This path skips name scoring and geometric fallback entirely:
#: it is exact by construction, and removes the class of errors in which
#: ``stent_registered.stl`` ended up assigned to the flap.
CANONICAL_STEMS = {
    "aorta": ("aorta",),
    "true_lumen": ("tl", "true_lumen", "truelumen"),
    "false_lumen": ("fl", "false_lumen", "falselumen"),
    "flap": ("flap",),
}


#: Stent segmented from the post-operative CT, already registered in 3D Slicer
#: onto the frame of the pre-op CT. It is not a case role (it does not enter
#: the mesh): it shows where the device was really released, to choose the
#: landing zone, and it is used by the validation. Same names that
#: ``TEVAR_validation/run_case.py`` looks for (Italian and English spelling).
POSTOP_STENT_NAMES = ("stent_registrato.stl", "stent_registered.stl")


#: Folder holding the follow-up CT, next to the pre-op files.
POSTOP_DIR_NAMES = ("post_op", "postop", "post-op")


def postop_search_dirs(case_dir):
    """Where to look for the post-op stent, in order.

    The case folder itself, its ``Post_op/``, and the same two one level up.
    The level up is for the layout of the first patient case (2026-09-18): ``<case>/Patient_files/``
    is the case folder the GUI receives, and the follow-up CT is in
    ``<case>/Post_op/``, next to it rather than inside.
    """
    d = Path(case_dir) if case_dir else None
    if d is None or not d.is_dir():
        return []
    out = []
    for base in (d, d.parent):
        out.append(base)
        out += [p for p in base.iterdir()
                if p.is_dir() and p.name.lower() in POSTOP_DIR_NAMES]
    return out


def find_postop_stent(case_dir):
    """Path of the registered post-op stent, or None.

    Only in the folders of ``postop_search_dirs`` and case-insensitive: it is
    a file the user puts there by hand, not a derivative the pipeline spreads
    in ``output/``.
    """
    for d in postop_search_dirs(case_dir):
        by_name = {p.name.lower(): p for p in d.iterdir() if p.is_file()}
        for name in POSTOP_STENT_NAMES:
            if name in by_name:
                return str(by_name[name])
    return None


def _w(word):
    """
    Pattern for ``word`` as a whole word inside a FILE NAME.

    ``\\b`` does not work here: ``_`` and digits are word characters for
    regexes, so ``\\bflap\\b`` does NOT match ``flap_closed.stl`` and
    ``\\btl\\b`` does not match ``TL_coll_clip_CL.vtp`` - which is exactly how
    the 'flap' and 'true_lumen' roles stayed at score 0 and ended in the
    geometric fallback, which assigned them to the wrong files
    (``stent_registered.stl`` as flap). Here the boundary is "not a letter",
    so ``_``, ``-``, digits, start and end of the name separate words.
    """
    return r"(?<![A-Za-z])" + word + r"(?![A-Za-z])"


# keywords -> score. More specific patterns weigh more, so
# "TrueLumen_collateral_smooth.stl" does not end up on 'aorta' just because it
# contains 'lumen'. The Italian patterns (vero/falso lume, lembo, setto)
# recognise Italian file names.
KEYWORDS = {
    "true_lumen": [
        (r"true[\W_]*lumen", 10), (_w("tl"), 8), (r"vero[\W_]*lume", 10),
        (r"lume[\W_]*vero", 10), (r"truelumen", 10),
    ],
    "false_lumen": [
        (r"false[\W_]*lumen", 10), (_w("fl"), 8), (r"falso[\W_]*lume", 10),
        (r"lume[\W_]*falso", 10), (r"falselumen", 10),
    ],
    "flap": [
        (_w("flap"), 10), (r"lembo", 10), (r"dissection[\W_]*flap", 12),
        (r"septum", 8), (r"setto", 8),
    ],
    "aorta": [
        (_w("aorta"), 10), (r"aortic", 8), (_w("wall"), 5),
        (r"full[\W_]*aortic", 12), (r"all[\W_]*aorta", 12), (_w("vessel"), 5),
    ],
}

# penalties: a file containing these terms is almost certainly NOT patient
# geometry
NEGATIVE = [
    (r"stent", -20), (r"graft", -20), (r"endo", -15), (r"device", -15),
    (r"support", -15), (r"drill", -15), (r"deformed", -15), (r"plane", -10),
    (r"preview", -10), (r"post[\W_]*op", -10),
    # centerlines and VMTK derivatives: polylines, not case surfaces
    (r"centerline", -20), (_w("cl"), -20), (_w("att"), -15),
    (_w("sm"), -15), (_w("res"), -15),
]

# ``.vtu``/``.vtk`` are here because the flap often arrives as an unstructured
# grid (volume mesh) instead of an STL: ``geom_frontend.as_surface`` extracts
# its boundary before passing it to VMTK. ``_surface_metrics`` already called
# ``extract_surface``, so geometric scoring works on these formats unchanged.
SURFACE_EXT = (".stl", ".vtp", ".vtu", ".vtk", ".ply", ".obj")
DEVICE_EXT = (".inp",)


# ═════════════════════════════════════════════════════════════════════════════
# NAME SCORING
# ═════════════════════════════════════════════════════════════════════════════

def _score(name, role):
    s = name.lower()
    total = 0
    for pat, w in KEYWORDS[role]:
        if re.search(pat, s):
            total += w
    for pat, w in NEGATIVE:
        if re.search(pat, s):
            total += w
    # 'flap' must not steal the aorta file and vice versa
    if role == "aorta" and re.search(_w("flap") + r"|lembo", s):
        total -= 12
    if role == "true_lumen" and re.search(r"false|falso", s):
        total -= 15
    if role == "false_lumen" and re.search(r"true|vero", s):
        total -= 15
    return total


def _is_hardware(name):
    """
    True if the name gives away hardware or a derivative (stent, graft, print
    support, post-op geometry...). The geometric fallback MUST exclude them: a
    ``stent_registered.stl`` has the highest area/volume ratio in the folder
    and would be mistaken for the flap.
    """
    s = name.lower()
    return any(re.search(pat, s) for pat, w in NEGATIVE if w <= -15)


def _claims_other_role(name, role, threshold=8):
    """
    True if the NAME clearly claims a role other than ``role`` (and does not
    claim ``role``). Used by the geometric fallback: in a folder without a
    false-lumen STL, without this check the 'false_lumen' role would end up
    "by exclusion" on a second variant of the flap
    (``flap_extended_decimated.stl``), which is worse than leaving it empty and
    letting the user choose.
    """
    if _score(name, role) > 0:
        return False
    return any(_score(name, r) >= threshold for r in ROLES if r != role)


def _surface_metrics(path):
    """
    ``(area, volume)`` of the surface; ``(None, None)`` if the file is not
    readable or is NOT a surface.

    The second case is real: a case folder often also contains the VMTK
    centerlines (.vtp with polylines only). Without the check on the number
    of triangular cells they would end up among the candidates with zero
    area/volume and be assigned to an anatomical role.
    """
    try:
        import pyvista as pv
        m = pv.read(str(path)).extract_surface(
            algorithm="dataset_surface", progress_bar=False
        ).triangulate().clean()
        if m.n_cells == 0 or m.n_points < 4 or m.area <= 0.0:
            return None, None
        return float(m.area), float(abs(m.volume))
    except Exception:
        return None, None


# ═════════════════════════════════════════════════════════════════════════════
# FOLDER SCAN
# ═════════════════════════════════════════════════════════════════════════════

def scan_case_dir(case_dir, recursive=True, use_geometry=True,
                  pathology="dissection"):
    """
    Scan ``case_dir`` and assign the roles of the pathology.

    ``pathology``: ``"dissection"`` (aorta + flap + true + false lumen) or
    ``"aneurysm"`` (aorta only — the vessel has a single lumen, flap and lumens
    do not exist and are neither searched for nor reported as missing).

    Assignment goes in three stages, from the most to the least reliable:

    1. **canonical names** (``Aorta.stl``, ``TL.vtp``, ``FL.vtp``, ``FLAP.vtp``):
       exact match on the name without extension. If the case follows the
       convention everything ends here and the two stages below touch nothing;
    2. **name scoring**, for folders that do not follow the convention;
    3. **geometric fallback**, for whatever is left.

    Returns a dict:
        dir        : scanned folder (str)
        pathology  : the pathology used for the scan
        surfaces   : list of all surface files found
        devices    : list of the candidate device .inp files
        roles      : {role: path | None} — only the roles of the pathology
        scores     : {role: [(path, score), ...]} sorted
        notes      : list of messages (ambiguous assignments, fallbacks used)
    """
    if pathology not in PATHOLOGIES:
        raise ValueError(f"Unknown pathology: {pathology!r}. "
                         f"Expected: {', '.join(PATHOLOGIES)}")
    base = Path(case_dir)
    if not base.is_dir():
        raise NotADirectoryError(f"Invalid case folder: {case_dir}")

    wanted = ROLES_BY_PATHOLOGY[pathology]

    it = base.rglob("*") if recursive else base.glob("*")
    surfaces, devices = [], []
    for p in sorted(it):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in SURFACE_EXT:
            surfaces.append(p)
        elif ext in DEVICE_EXT:
            devices.append(p)

    scores = {r: sorted(((p, _score(p.name, r)) for p in surfaces),
                        key=lambda t: -t[1]) for r in wanted}

    roles = {r: None for r in wanted}
    notes = []
    taken = set()

    # --- 1. canonical names: exact, so they win over everything --------------
    for p in surfaces:
        stem = p.stem.strip().lower()
        for role in wanted:
            if roles[role] is None and stem in CANONICAL_STEMS[role]:
                roles[role] = p
                taken.add(p)
                notes.append(f"'{p.name}' -> {role} (canonical name)")
                break

    # --- 2. name scoring ----------------------------------------------------
    # greedy on the global score: the strongest match wins first, so a file
    # that scores well on two roles goes to the right one.
    ranked = sorted(
        ((r, p, sc) for r in wanted for (p, sc) in scores[r] if sc > 0),
        key=lambda t: -t[2],
    )
    for role, path, sc in ranked:
        if roles[role] is not None or path in taken:
            continue
        roles[role] = path
        taken.add(path)

    # --- 3. geometric fallback ----------------------------------------------
    missing = [r for r in wanted if roles[r] is None]
    if missing and use_geometry and surfaces:
        full = {r: roles.get(r) for r in ROLES}
        full, notes = _geometric_fallback(full, surfaces, taken, notes)
        for r in wanted:
            roles[r] = full.get(r)
        missing = [r for r in wanted if roles[r] is None]

    for r in missing:
        notes.append(f"role '{r}' not recognised automatically: "
                     f"select it by hand")

    return dict(
        dir=str(base),
        pathology=pathology,
        surfaces=[str(p) for p in surfaces],
        devices=[str(p) for p in devices],
        roles={r: (str(roles[r]) if roles[r] else None) for r in wanted},
        scores={r: [(str(p), s) for p, s in scores[r]] for r in wanted},
        notes=notes,
    )


def _geometric_fallback(roles, surfaces, taken, notes):
    """
    Fill the missing roles with geometric criteria:
      * aorta       = closed surface with the LARGEST volume
      * flap        = surface with the highest area/volume ratio (a flap)
      * true/false  = among the remaining ones, the true lumen has the
                      smaller volume
    """
    free = [p for p in surfaces if p not in taken and not _is_hardware(p.name)]
    skipped = [p for p in surfaces
               if p not in taken and _is_hardware(p.name)]
    if skipped:
        notes.append("excluded from geometric recognition (hardware, "
                     "derivatives or centerlines): "
                     + ", ".join(p.name for p in skipped))
    if not free:
        return roles, notes
    metrics = {}
    for p in free:
        a, v = _surface_metrics(p)
        if a is not None:
            metrics[p] = (a, v)
    if not metrics:
        return roles, notes

    def _eligible(role):
        """Candidates whose name does not claim a different role."""
        return {p: m for p, m in metrics.items()
                if not _claims_other_role(p.name, role)}

    def _assign(role, path, why):
        roles[role] = path
        taken.add(path)
        metrics.pop(path, None)
        notes.append(f"{role} assigned {why}: {path.name}")

    if roles["aorta"] is None:
        cand = _eligible("aorta")
        if cand:
            _assign("aorta", max(cand, key=lambda k: cand[k][1]),
                    "by largest volume")

    if roles["flap"] is None:
        cand = _eligible("flap")
        if cand:
            _assign("flap",
                    max(cand, key=lambda k: cand[k][0] / max(cand[k][1], 1e-9)),
                    "by area/volume ratio")

    # true and false lumen: among the remaining candidates the true lumen has
    # the smaller volume.
    for role, why in (("true_lumen", "by smaller volume"),
                      ("false_lumen", "by exclusion")):
        if roles[role] is not None:
            continue
        cand = _eligible(role)
        if cand:
            _assign(role, min(cand, key=lambda k: cand[k][1]), why)

    return roles, notes


# ═════════════════════════════════════════════════════════════════════════════
# CHECK
# ═════════════════════════════════════════════════════════════════════════════

REQUIRED_ROLES = REQUIRED_BY_PATHOLOGY["dissection"]


def validate_case(case, device_inp=None, required=None):
    """
    Automatic check of the required files (specification: "automatic check of
    the required files").

    ``required`` is derived from the pathology of the case when not given: in
    an aneurysm the aorta is enough, and flap/lumens are not even mentioned.

    Returns ``(ok, problems, warnings)``. The false lumen is not blocking: it
    helps the TL/FL classification of the surfaces but the pipeline can derive
    it as the difference between aorta and true lumen.
    """
    problems, warnings = [], []
    roles = case.get("roles", {})
    pathology = case.get("pathology", "dissection")
    if required is None:
        required = REQUIRED_BY_PATHOLOGY.get(pathology, REQUIRED_ROLES)

    for r in required:
        p = roles.get(r)
        if not p:
            problems.append(f"missing the surface of role '{r}'")
        elif not Path(p).is_file():
            problems.append(f"file of role '{r}' not found: {p}")

    if pathology == "dissection" and not roles.get("false_lumen"):
        warnings.append("false lumen not identified: the TL/FL classification "
                        "will use only the true-lumen centerline")

    if device_inp is None:
        problems.append("no device file (.inp) selected")
    elif not Path(device_inp).is_file():
        problems.append(f"device file not found: {device_inp}")

    return (len(problems) == 0), problems, warnings


def describe(case):
    """Text summary for the GUI log."""
    pathology = case.get("pathology", "dissection")
    label = {"dissection": "dissection", "aneurysm": "aneurysm"}[pathology]
    L = [f"Case folder: {case['dir']}",
         f"  pathology         : {label}",
         f"  surfaces found    : {len(case['surfaces'])}",
         f"  candidate .inp    : {len(case['devices'])}"]
    for r in ROLES_BY_PATHOLOGY[pathology]:
        p = case["roles"].get(r)
        L.append(f"  {r:12s}: {Path(p).name if p else '-- not identified --'}")
    for n in case["notes"]:
        L.append(f"  note: {n}")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        c = scan_case_dir(sys.argv[1])
        print(describe(c))
    else:
        print(f"usage: python {Path(__file__).name} <case_folder>")
