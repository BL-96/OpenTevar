# AGENTS.md — working rules for AI coding agents

OpenTevar is meant to be operated by AI coding agents under the supervision
of an analyst: the agent prepares, builds and checks; the analyst owns the
physical choices and accepts each result. This file is the contract for any
agent (Claude Code, Codex, Copilot, ...) that changes this repository. Read
the [README](README.md) and the [developer guide](docs/DEVELOPER.md) first.

Expected role: computational mechanics engineer, Python developer and FEA
specialist. Motivate every proposal and say whether it is about physical
correctness, numerical correctness or efficiency.

## Where things live

This repository holds **only code** and the shipped examples. A patient case
is a folder anywhere on disk, with its `output/` and `run/` inside: never
write outputs into the repository, never add patient data to it.

| what | where |
|---|---|
| geometry → preprocess → deploy sequence | `pipeline/case_pipeline.py` |
| geometry front end (VMTK centerlines, sections) | `pipeline/geom_frontend.py`, `pipeline/vmtk_runner.py`, `pipeline/sections.py` |
| deploy (catheter, crimping, steps, assembly) | `deployment_core.build_deployment`, `DEFAULT_CFG` |
| materials, section controls, contact properties | `pipeline/deck_physics.py` |
| steps and contact scheduling | `pipeline/deck_steps.py` |
| deck composition and contacts | `pipeline/module_04_write_assembly.py` |
| device library entries | `pipeline/device_library.py`; example: `examples/devices/endograft_template` |

`tevar_case.py` (phase-by-phase CLI), `master_pipeline.py` (deploy CLI on
explicit files) and `tevar_gui.py` are shells over those modules: never
duplicate geometry, crimping or assembly logic in them.

A path that belongs to the **code** is resolved against the code folder; a
path that belongs to the **case** comes from the GUI or the CLI and has no
default naming a specific case. Machine paths go in `.env` (not versioned;
template `.env.example`), never in the code.

## Invariants — do not break them without the analyst's explicit agreement

- No Fortran user subroutine: the delivery is nodal boundary conditions
  written by Python.
- No CAE template: every line of the deck comes from versioned code. Physics
  is changed in `pipeline/deck_physics.py` only.
- Mesh generation, contact handling, deck export and the pipeline data
  structures are validated on clinical cases. A refactor of these modules
  leaves the deck **byte-for-byte identical**: compare the SHA-256 printed by
  `examples/CASE0/run_case0.py` before and after the change, on the same
  machine.
- The deploy centerline **must** carry `MaximumInscribedSphereRadius`:
  without radii, fail with an explicit message; never guess.
- Never delete `.odb` files or other results without the analyst's
  confirmation.
- Contact scheme (developer guide §6): the inner sheath never touches the
  vessel; wire self-contact and sheath ↔ wire from the first step; the graft
  is in no contact until the first release; device (wire + graft) ↔ wall and
  flap from the first release; flap ↔ false-lumen wall from the second; for
  an aneurysm no pair names the flap.
- The library entry format (`device.json`, `SCHEMA_VERSION`) and the public
  functions of `catheter_py`, `crimp_bc`, `deck_steps` and `module_04` are
  used by the companion device generator: changing them is a breaking
  change.

## Code

Modern Python, PEP 8, type hints, complete docstrings, small modules,
explicit error handling (`build_deployment` does not raise: it returns
`status`/`error`). Comments explain **why**, not what: the long comments in
the existing code tell the run or the bug a line solved — keep that
convention. Everything is in English: code, comments, messages, deck
comments, documentation. Exceptions on purpose: Abaqus entity names that are
a contract with other tools (e.g. `CONTACTCATETER1`) and file names produced
by segmentation software (e.g. `stent_registrato.stl`).

For every non-trivial change, state: files touched, functions added or
removed, motivation, dependencies introduced, incompatibilities, and the
effect on the CASE0 deck (identical / changed and why).

## Checks before a change is finished

```bash
python -m pyflakes $(git ls-files '*.py')
python -m pytest                                       # fast
python -m pytest -m slow                               # synthetic case, CASE0, tutorial
python examples/CASE0/run_case0.py <work_dir>          # must print "matches expected.json"
python examples/CASE0/run_case0_template.py <work_dir> # tutorial from the STLs: check_deck OK
python tools/make_manual.py --check                    # docs/MANUAL.md in sync
```

`run_case0.py` passes or fails on a structural fingerprint of the deck
(`tools/deck_fingerprint.py`), because the bytes differ across platforms. A
change meant to alter the deck (a new default, contact or material) updates
`examples/CASE0/expected.json` in the same commit and says why; never update
it just to make a check pass. Never skip, disable or loosen a test to get
green.

## Git

Commit messages `feat(module): ...`, `fix(module): ...`,
`refactor(module): ...`, `docs: ...`, `test: ...`, in English, one logical
change per commit, with the description above in the body. Only sources:
meshes, decks, results, `run/` and `output/` folders and `.env` stay out
(`.gitignore`). Do not renormalise line endings: `.gitattributes` keeps
`.inp` and `.vtp` byte-exact. Add a line under `## Unreleased` in
`CHANGELOG.md` for every change. If you add public functions,
`python tools/make_manual.py` regenerates the inventory.
