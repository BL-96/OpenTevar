#!/usr/bin/env python3
"""
deck_steps.py
=============
Generation of the ``*Step`` blocks of the TEVAR deck.

Up to v3 the steps came from a CAE template (``complete_assembly_try1.inp``,
no longer used): 6 fixed steps in which the catheter motion was delegated to
the Fortran subroutine

    *Boundary, TYPE=DISPLACEMENT, OP=MOD, USER, AMPLITUDE=AMP-k
    CATH-1.NCATHETER1, 1, 1, 1.0
    ...

Here the same steps are generated in Python with the EXPLICIT displacement of
every node (see ``crimp_bc.boundary_block``), hence:

  * no subroutine to compile -> ``abaqus job=... input=...`` and that's it;
  * the number of steps follows the deployment plan (crimp, optional
    pre-expansion, N release phases) instead of being fixed at 6;
  * every solver parameter stays the one of the verified hand-made deck
    (Dynamic/Explicit, bulk viscosity, fixed mass scaling, output requests),
    because the goal is to change HOW the catheter moves, not how the solver
    runs.

The solver settings remain configurable from ``cfg`` so the GUI can expose
them in its advanced/debug section.
"""

import numpy as np

from . import crimp_bc


# values taken from the verified hand-made deck (run_graft/assembly_final.inp)
DEFAULT_STEP_CFG = dict(
    # Crimp 20 / Bend 10 / Release 90 ms, as deployment_core.DEFAULT_CFG
    # (patient case A v_new_real_b, COMPLETED 2026-11-04)
    step_time_crimp_s     = 2.0e-2,
    step_time_bend_s      = 1.0e-2,
    step_time_preexpand_s = 0.5e-2,
    step_time_release_s   = 9.0e-2,
    bulk_viscosity        = "0.06, 0.12",
    mass_scaling_dt       = "1E-07",
    mass_scaling_type     = "BELOW MIN",
    # [v8] *Fixed Mass Scaling acts ONCE at the start of the step: if an
    # element distorts DURING the step its dt drops again and drags down the
    # stable increment of the whole model. In v7 this happened in Release-1:
    # the critical element was 36653 of ELSET_GRAFT (M3D4R membrane, no bending
    # stiffness -> it folds and the characteristic length collapses), dt went
    # from 8.8E-07 to 1.7E-07 (-5x) and the run got stuck.
    # *Variable Mass Scaling re-applies the scaling every `frequency`
    # increments, so dt stays anchored to the target for the whole step.
    variable_mass_scaling = True,
    mass_scaling_frequency = 100,
    # dt of the release steps only (None = same as mass_scaling_dt). patient case A:
    # with 5e-08 in the whole deck (v11) the shell fabric, 4x lighter, gave way
    # in the Crimp (tight fold between wire and sheath, nodes at 7e5 mm/s at
    # 25 ms), while with 1e-07 (v10) Crimp and Bend went through: the lower dt
    # is needed in the release, where the kinetics of the re-opening device
    # matter most.
    mass_scaling_dt_release = None,
    output_intervals      = 10,       # no. of frames per step
    # history points per step (None = same as frames); 50 resolve the energy
    # balance of a 90 ms release (patient case A v_new_real_b)
    history_intervals     = 50,
    # V for the kinetic checks, PE/PEEQ/SDV for the wire plasticity and the
    # superelastic state, CSTRESS for the device-wall pressure: what
    # TEVAR_validation reads (results/extract_odb.py)
    node_output           = "U, V, RF, CF, COORD",
    element_output        = "S, LE, PE, PEEQ, SDV, EDT",
    contact_output        = "CSTRESS",  # *Contact Output variables (None = none)
    energy_output         = True,
    # 4 restart points per step: a run cut by the licence or the network is
    # resumed with `abaqus ... recover` close to where it stopped (patient case A
    # v_easy3, 2026-10-07)
    restart_intervals     = 4,
    # DOFs fixed on the wall anchoring nsets (see _anchor_block).
    # The actual value comes from deployment_core.DEFAULT_CFG / GUI.
    anchor_dofs           = (3, 2),
)


def _amplitude_block(name, t_tot):
    return "\n".join([
        f"*Amplitude, name={name}, definition=SMOOTH STEP",
        f"0., 0., {t_tot:g}, 1.",
    ])


def _fill_ttot(lines, t_tot):
    """Replace the duration placeholder in the amplitudes of the phase."""
    return [ln.replace("__TTOT__", f"{t_tot:g}") for ln in lines]


def _anchor_block(anchor_ref, op="NEW", dofs=(3, 2)):
    """
    Anchoring of the aortic wall, present in every step: without it the aorta
    goes unstable under contact (deformation speed > wave speed -> abort).

    ``anchor_ref`` is a qualified nset or a list of nsets (since 2026-09-18 the
    user picks them case by case); ``dofs`` the constrained degrees of
    freedom. The constraint is ZERO ACCELERATION: with zero initial velocity it
    is equivalent to holding those DOFs still, and it does not conflict with
    the velocity BCs of the catheter. The default (3, 2) and the line order are
    those of the historical hand-made deck.
    """
    refs = [anchor_ref] if isinstance(anchor_ref, str) else list(anchor_ref)
    lines = [f"*Boundary, type=ACCELERATION, op={op}"]
    for ref in refs:
        lines += [f"{ref}, {d},{d},0" for d in dofs]
    return "\n".join(lines)


def _output_block(t_tot, C):
    n = max(1, int(C["output_intervals"]))
    dt = t_tot / n
    # The history (energies per element set) costs a few KB: it can stay
    # dense even when field frames are thinned out to fit a small disk quota.
    # Without this, with 1 frame per step the energies had 2 points per step.
    n_h = max(1, int(C.get("history_intervals") or n))
    dt_h = t_tot / n_h
    L = [
        "**",
        "** OUTPUT REQUESTS",
        "**",
        f"*Output, field, TIME INTERVAL={dt:g}",
        "*Node Output",
        C["node_output"],
        "*Element Output, directions=YES",
        C["element_output"],
    ]
    if C.get("contact_output"):
        # in the field block: contact pressure/forces of the general contact
        L += ["*Contact Output", C["contact_output"]]
    L += [
        f"*Output, history, variable=PRESELECT, TIME INTERVAL={dt_h:g}",
    ]
    if C.get("energy_output", True):
        L += ["*ENERGY OUTPUT,VARIABLE=ALL,PER ELEMENT SET",
              "*ENERGY OUTPUT,VARIABLE=ALL"]
    if C.get("restart_intervals"):
        L += [f"*RESTART,WRITE,NUMBER INTERVAL={int(C['restart_intervals'])}"]
    return "\n".join(L)


def _mass_scaling_block(C):
    """Mass-scaling cards of the step.

    ``*Fixed`` scales at the start of the step; ``*Variable`` re-scales every
    ``frequency`` increments and is what keeps the stable increment up when
    the mesh distorts during the step (graft membrane folding in the crimp and
    in the releases). Both with the same target ``dt``: ``type=BELOW MIN``
    only touches the elements below it, so the added mass stays the minimum
    needed (~0.25 % in v7).
    """
    if not C.get("mass_scaling_dt"):
        # no scaling: increment set by the smallest element (GORE wire
        # ~2.2e-08 s), physical masses and inertias
        return ""
    L = [f"*Fixed Mass Scaling, dt={C['mass_scaling_dt']}, "
         f"type={C['mass_scaling_type']}"]
    if C.get("variable_mass_scaling", True):
        L.append(f"*Variable Mass Scaling, dt={C['mass_scaling_dt']}, "
                 f"type={C['mass_scaling_type']}, "
                 f"frequency={int(C.get('mass_scaling_frequency', 100))}")
    return chr(10).join(L)


def build_step(name, t_tot, amp_text, bc_text, anchor_ref, C, comment=""):
    """A complete ``*Step`` block (Abaqus/Explicit).

    ``amp_text`` already contains the ``*Amplitude`` cards of the phase: one
    per continuity group (see ``crimp_bc.continuity_groups``), each starting
    from the value reached in the previous phase, not from zero.
    """
    L = [
        "**" + "-" * 76,
        f"** STEP: {name}" + (f" - {comment}" if comment else ""),
        "**" + "-" * 76,
        f"*Step, nlgeom=YES, name={name}",
        "*Dynamic, Explicit",
        f", {t_tot:g}",
        "**",
        "*Bulk Viscosity",
        C["bulk_viscosity"],
        "**",
        _mass_scaling_block(C),
        "**",
        "** LOADS / BOUNDARY CONDITIONS",
        "**",
        amp_text,
        "**",
        bc_text,
        _anchor_block(anchor_ref, dofs=tuple(C.get("anchor_dofs") or (3, 2))),
        _output_block(t_tot, C),
        "*End Step",
    ]
    return "\n".join(x for x in L if x != "")


def build_steps(plan, system, cath_instance, anchor_ref, cfg=None):
    """
    Translate the plan of ``crimp_bc.plan_deployment_phases`` into the full text
    of the STEPS section of the deck.

    Returns ``(steps_text, step_meta)`` where ``step_meta`` is the list
    ``[{index, name, kind, target_mm, time_s}, ...]``: used by the GUI and by
    the contact schedule (``module_04`` inserts the contacts by step index).
    """
    C = dict(DEFAULT_STEP_CFG)
    if cfg:
        C.update({k: v for k, v in cfg.items() if k in DEFAULT_STEP_CFG})

    time_by_kind = {
        "crimp": C["step_time_crimp_s"],
        "bend": C.get("step_time_bend_s", C["step_time_crimp_s"]),
        "preexpand": C["step_time_preexpand_s"],
        "release": C["step_time_release_s"],
    }
    comment_by_kind = {
        "crimp": "crimping to the catheter diameter, STRAIGHT",
        "bend": "bending of the system onto the centerline (radius unchanged)",
        "preexpand": "pre-expansion of the outer sheath to 10 mm",
        "release": "progressive opening of the sheath, the device "
                   "self-expands",
    }

    blocks, meta = [], []
    # starting state: the sheath as it was built. Every phase starts from the
    # radius reached by the previous one, so the prescribed trajectory is
    # continuous and there is no jump at the start of a step.
    prev_r = {role: v.copy() for role, v in plan["r_start"].items()}
    for i, ph in enumerate(plan["phases"], start=1):
        t = float(time_by_kind[ph["kind"]])
        # [v4 opt.1] With STRAIGHT delivery the total displacement is affine
        # in r: two phases are not parallel vectors and a scalar amplitude
        # cannot blend them (measured ~13 mm jump at the start of a step). The
        # first step (crimp+bend) starts from zero displacement, so it stays
        # exact with DISPLACEMENT BCs; from the following phases on VELOCITY
        # BCs are used, which do not reference the initial configuration and
        # so cannot introduce position jumps.
        # The straight Crimp stays in DISPLACEMENT (proportional, exact from
        # zero). Bend and releases use VELOCITY: the Bend because it is a
        # non-radial displacement that a scalar amplitude cannot blend, the
        # releases for the same reason already measured (~13 mm jump).
        use_velocity = bool(plan.get("straight")) and ph["kind"] != "crimp"
        if use_velocity:
            amp_lines, bc_lines = crimp_bc.phase_velocity_blocks(
                system, plan, ph, prev_r, t, instance=cath_instance)
            amp_text = "\n".join(amp_lines)          # times already numeric
        else:
            amp_lines, bc_lines = crimp_bc.phase_boundary_blocks(
                system, plan, ph, prev_r, instance=cath_instance)
            amp_text = "\n".join(_fill_ttot(amp_lines, t))
        C_ph = C
        if ph["kind"] == "release" and C.get("mass_scaling_dt_release"):
            C_ph = dict(C, mass_scaling_dt=C["mass_scaling_dt_release"])
        blocks.append(build_step(ph["name"], t, amp_text, "\n".join(bc_lines),
                                 anchor_ref, C_ph,
                                 comment=comment_by_kind[ph["kind"]]))
        meta.append(dict(index=i, name=ph["name"], kind=ph["kind"],
                         target_mm=float(ph["target_mm"]), time_s=t,
                         n_amplitudes=sum(1 for ln in amp_lines
                                          if ln.startswith("*Amplitude"))))
        prev_r = {role: np.asarray(v, float).copy()
                  for role, v in ph["r"].items()}

    return "\n".join(blocks) + "\n", meta


def contact_schedule_from_meta(meta):
    """
    Derive the contact schedule from the generated steps.

    Physical logic (the same as the hand-made deck, but tied to the ACTUAL
    steps and no longer to the fixed indices 2/5/6 of the v3 deck):

        catheter <-> device         : from the first step (it is the contact
                                      that transmits the crimping)
        OUTER sheath <-> wall/      : from the PreExpand step (first RELEASE if
        TL side of the flap           there is none; it only exists in the reduced case; the INNER
                                      sheath never touches the vessel, see
                                      module_04)
        device <-> wall/flap        : from the first RELEASE step
        FL side of flap <-> wall    : from the second release step (final
                                      apposition, once the device is open)

    [FIX] ``cath_step`` was 1 ("the catheter is already inside the true
    lumen"), but during crimping NOTHING must engage the aorta: there the
    sheath is only compressing the device. On top of that, the catheter
    system is wider than the narrow stretches of the true lumen (on that case
    R_int 14.5 mm against a lumen of 13.9-15.65 mm), so with the contact
    active from t=0 the sheath pushed the wall from the first increment.
    Physiologically the vessel is only engaged when the sheath opens and the
    device expands.

    Returns a dict with the minimum step indices.
    """
    first_release = next((m["index"] for m in meta if m["kind"] == "release"),
                         len(meta))
    releases = [m["index"] for m in meta if m["kind"] == "release"]
    apposition_step = releases[1] if len(releases) > 1 else first_release
    # REDUCED case: the outer sheath must press on the wall already in PreExpand (it starts inside the narrow true lumen and dilates it);
    # with the contact only from Release the device met the vessel overclosure all at once (case C, 23 Nov 2026). Standard case: unchanged.
    first_preexp = next((m["index"] for m in meta if m["kind"] == "preexpand"), None)
    cath_step = first_preexp if first_preexp is not None else first_release
    return dict(cath_step=cath_step, cath_device_step=1,
                device_step=first_release, flap_step=apposition_step,
                # [v4] in the LAST step the catheter is open beyond the vessel
                # diameter and must no longer interact with anything: only
                # device <-> vessel and flap <-> wall remain.
                final_step=len(meta))
