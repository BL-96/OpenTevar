"""
pipeline/deck_physics.py
========================
All the deck physics that is NOT geometry: materials, section controls,
contact properties. It is the only source of these blocks: the deck does not
read anything from external files.

**Why there is no CAE template any more.** Until 2026-09-18 these blocks were
extracted from ``complete_assembly_try1.inp``: 33 MB of CAE deck of an old
case (with its meshes inside), unversioned, from which the deck took about
thirty lines in total. Assembly, sets and steps of the template were already
discarded or rewritten: ``deck_steps`` generates the steps, ``module_04`` the
assembly, and the wall anchoring is an nset of the patient mesh. In 2026-10
the template path was **removed**: the values below are the template ones
copied verbatim (numbers and formatting included), so the decks stay
identical to those validated on patient case A.

Whoever wants to change a material or a friction coefficient changes it here,
in git, and the change is visible in the repo history.

Units: mm, t (tonnes), s, MPa — those of the deck.

Names the rest of the pipeline expects (do not rename them without updating
their users):

==================  ===============================  ==========================
name                used by                          chosen in
==================  ===============================  ==========================
``ARTERY_MAT``      wall, ``*Solid Section``          ``user_merge_vessel``
``FLAP_MAT``        flap, ``*Solid Section``          ``user_merge_vessel``
``MAT_GORE``        device wire                       ``device_material_name``
``EPFTE``           graft fabric                      ``graft_material_name``
``EC-1``            section controls of the struts    ``device_section_controls``
``SECCONTROL_FL``   section controls of the flap      flap mesh
``ART`` / ``PEN``   sheath/device/vessel contact      ``interaction_prop``
``SELFC``           endograft self-contact            ``self_contact_prop``
``SHEATH``          "rough" sheath <-> device         ``sheath_device_friction``
==================  ===============================  ==========================
"""

from __future__ import annotations

import re

# ═════════════════════════════════════════════════════════════════════════════
# MATERIALS
# ═════════════════════════════════════════════════════════════════════════════

#: Aortic wall: linear elastic, Rayleigh damping.
ARTERY = """\
*Material, name=ARTERY_MAT
*Density
1.0e-9,
*Elastic, type=iso
0.5,0.3
*DAMPING,ALPHA=264, BETA=1.0e-9"""

#: Nitinol wire: Abaqus superelastic model (``*SUPERELASTIC``, Auricchio),
#: parameters of the ``ABQ_SUPER_ELASTIC_N3D`` library.
NITINOL = """\
*Material, name=MAT_GORE
*SUPERELASTIC
47800.,    0.3,  0.063,   550.,   620.,   450.,   250., 0.0279
    37.,     0.,     0.
*Density
 6.45e-09,
*Elastic
 57500., 0.3
*Damping, alpha=50.0"""

#: Graft fabric (ePTFE).
EPTFE = """\
*Material, name=EPFTE
*Density
 1e-09,
*Elastic
 55.2, 0.46
*Plastic
 6.6,0."""

#: Fixed-value materials, in the order they end up in the deck.
MATERIALS = (ARTERY, NITINOL, EPTFE)

#: Dissection flap: the only material configurable from ``cfg`` (keys
#: ``flap_E``, ``flap_nu``, ``flap_density``, ``flap_damping_a/b``), because it
#: is the parameter that is varied in sensitivity studies.
FLAP_DEFAULTS = dict(flap_mat_name="FLAP_MAT", flap_E=0.277, flap_nu=0.49,
                     flap_density=1.2e-9, flap_damping_a=264.0,
                     flap_damping_b=1e-9)


def flap_material(cfg: dict) -> str:
    """``*Material`` of the flap (canonical order Density, Elastic, Damping)."""
    c = {k: cfg.get(k, v) for k, v in FLAP_DEFAULTS.items()}
    return (
        f"*Material, name={c['flap_mat_name']}\n"
        f"*Density\n {c['flap_density']},\n"
        f"*Elastic\n {c['flap_E']}, {c['flap_nu']}\n"
        f"*Damping, alpha={c['flap_damping_a']}, beta={c['flap_damping_b']}\n"
    )


def artery_material(cfg: dict) -> str:
    """``ARTERY`` with the elastic constants of ``cfg`` (``wall_E``, ``wall_nu``).

    Without those keys the block is the default one, so every existing deck stays
    byte for byte what it was. The wall was a fixed constant (E 0.5 MPa): on patient case A the
    simulated stent diameters are 3.0-4.5 mm above the post-op CT at s 25-55 mm in every
    release, and the wall stiffness is the first hypothesis to test (15 Nov 2026), so it
    is configurable like the flap now.
    """
    if "wall_E" not in cfg and "wall_nu" not in cfg:
        return ARTERY
    return ARTERY.replace("0.5,0.3", f"{cfg.get('wall_E', 0.5)},{cfg.get('wall_nu', 0.3)}")


def _material_name(block: str) -> str:
    m = re.search(r"\*Material\s*,\s*name\s*=\s*([^,\s]+)", block, re.I)
    return m.group(1) if m else ""


def materials(cfg: dict, needed: set[str]) -> list[str]:
    """``*Material`` blocks for the names referenced by the Parts.

    ONLY the used materials are emitted: an extra ``*Material`` is not an
    error for Abaqus, but a deck that declares only what it uses is easier to
    read and to compare. ``cfg["material_rename"]`` (optional, ``{old: new}``)
    gives a material of this file the name an external device calls it by. A
    name that is referenced and not defined here becomes a stub with a
    warning: better a deck that starts and is visibly wrong in the .dat than
    one that stops without saying why.
    """
    rename = cfg.get("material_rename") or {}
    out, seen = [], set()
    for block in MATERIALS:
        if block is ARTERY:
            block = artery_material(cfg)
        name = _material_name(block)
        new = rename.get(name)
        if new:
            block = block.replace(f"name={name}", f"name={new}", 1)
            name = new
        if name in needed and name not in seen:
            out.append(block)
            seen.add(name)
    flap_name = cfg.get("flap_mat_name", FLAP_DEFAULTS["flap_mat_name"])
    if flap_name in needed:
        out.append(flap_material(cfg))
        seen.add(flap_name)
    for name in sorted(needed - seen):
        print(f"  ⚠ Material '{name}' referenced but not defined in "
              f"pipeline/deck_physics.py: writing a minimal stub.")
        out.append(f"*Material, name={name}\n*Density\n 1e-9,\n"
                   f"*Elastic\n 1.0, 0.3\n")
    return out


# ═════════════════════════════════════════════════════════════════════════════
# SECTION CONTROLS
# ═════════════════════════════════════════════════════════════════════════════

#: Enhanced hourglass control for the thin C3D8R of the struts (edge ~0.1 mm):
#: without it they degenerate under crimping. No distortion control: on patient case A
#: (v_new vs the cluster series, nodc, Nov 2026) it doubled the artificial energy of the
#: wire (ALLAE/ALLIE at end of release 38.6 % with, 19.3 % without) and left the
#: released shape unchanged (diameter error vs post-op CT +8.2 vs +7.7 %);
#: both runs completed.
EC1 = """\
*Section Controls, name=EC-1, hourglass=ENHANCED
1., 1., 1."""

#: Enhanced hourglass and distortion control for the hexahedra of the flap
#: (distortion control here not yet tested without).
SECCONTROL_FL = (
    "*Section Controls, name=SECCONTROL_FL, hourglass=ENHANCED, "
    "distortion control=YES\n"
    " 1., 1., 1.\n"
)

SECTION_CONTROLS = (EC1, SECCONTROL_FL)


# ═════════════════════════════════════════════════════════════════════════════
# CONTACT PROPERTIES
# ═════════════════════════════════════════════════════════════════════════════

#: ART: sheath/device against the wall (friction 0.1, default normal
#: behaviour of general contact). PEN: hard contact with friction 0.3.
INTERACTION_PROPERTIES = """\
*Surface Interaction, name=ART
1.
*Friction
0.1,
**
*Surface Interaction, name=PEN
*Surface Behavior, PRESSURE-OVERCLOSURE=HARD
*Friction
0.3,"""


def self_contact_property(cfg: dict) -> str | None:
    """Property of the SELF-CONTACT of graft and struts (``SELFC``).

    Frictionless and hard (in general contact Abaqus/Explicit enforces it with
    the PENALTY method): the most stable combination for fabric folding during
    crimping. Friction would add no useful physics here and would introduce
    stick-slip between folds sliding on each other. ``self_contact_damping``
    adds normal viscous damping (fraction of critical damping), none
    tangential: it removes energy from the impacts between folds instead of
    giving it back as rebound (patient case A v4..v6).
    """
    name = cfg.get("self_contact_prop", "SELFC")
    if not cfg.get("self_contact", True) or not name:
        return None
    sc = (f"*Surface Interaction, name={name}\n"
          f"*Surface Behavior, PRESSURE-OVERCLOSURE=HARD\n")
    damp = cfg.get("self_contact_damping")
    if damp:
        sc += ("*Contact Damping, definition=CRITICAL DAMPING FRACTION\n"
               f"{float(damp):g}, 0.0\n")
    return sc


def sheath_property(cfg: dict) -> str | None:
    """Sheath <-> device without sliding (``SHEATH``, ``*Friction, ROUGH``).

    Only with ``sheath_device_friction`` = ``"rough"`` or
    ``"rough_until_release"``. As in real catheterisation, the device moves
    with the sheath until the sheath opens: with the ART friction (0.1) the
    sheath, whose velocity is prescribed, bent onto the centerline leaving the
    wire behind (no_graft_v2, 29 mm out at one end at the end of Bend). At
    release the sheath moves away radially, the contact separates and the
    constraint disappears by itself, without touching the general contact.

    No blank line after ``*Friction, ROUGH``: Abaqus reads it as a data line
    (a friction coefficient) and rejects the deck, "ROUGH FRICTION CANNOT BE
    SPECIFIED IN CONJUNCTION WITH ANY FRICTION OPTION..." (v13_noms).
    """
    if cfg.get("sheath_device_friction") not in ("rough", "rough_until_release"):
        return None
    return ("*Surface Interaction, name=SHEATH\n"
            "*Surface Behavior, PRESSURE-OVERCLOSURE=HARD\n"
            "*Friction, ROUGH")


# ═════════════════════════════════════════════════════════════════════════════
# COMPOSITION
# ═════════════════════════════════════════════════════════════════════════════

def physics_lines(cfg: dict, needed_materials: set[str]) -> list[str]:
    """The MATERIALS, SECTION CONTROLS and INTERACTION PROPERTIES sections.

    ``rstrip()`` on every material: a BLANK line at the end of a ``*Material``
    is read by Abaqus as a DATA LINE of its last sub-option. After
    ``*Damping`` it only produces a warning, but after a tabular sub-option
    such as ``*Plastic`` it becomes a row of zeros and is fatal ("yield stress
    must not be zero").
    """
    lines = ["**\n** MATERIALS\n**"]
    lines.extend(m.rstrip() for m in materials(cfg, needed_materials))
    lines.append("**\n** SECTION CONTROLS\n**")
    lines.extend(SECTION_CONTROLS)
    lines.append("**\n** INTERACTION PROPERTIES\n**")
    lines.append(INTERACTION_PROPERTIES)
    for extra in (self_contact_property(cfg), sheath_property(cfg)):
        if extra:
            lines.append(extra)
    return lines
