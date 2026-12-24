"""
Pipeline tests. Two levels:

- fast (seconds): deck physics, bend-aware crimping, static check;
- ``-m slow`` (about a minute): the synthetic case from preprocess to deck,
  in all the configuration variants that matter.

    python -m pytest tests                 # fast ones only
    python -m pytest tests -m slow         # the full case too
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import catheter_py, crimp_bc, deck_physics  # noqa: E402
from tools.check_deck import check_deck  # noqa: E402


# ── contact schedule of the reduced case ────────────────────────────────────

def test_contact_schedule_outer_sheath_presses_from_preexpand():
    """REDUCED case: the outer sheath engages the wall in PreExpand, the device only at Release; STANDARD case unchanged."""
    from pipeline import deck_steps
    std = [dict(index=1, kind="crimp"), dict(index=2, kind="bend"), dict(index=3, kind="release")]
    red = std[:2] + [dict(index=3, kind="preexpand"), dict(index=4, kind="release")]
    s = deck_steps.contact_schedule_from_meta(std)
    assert s["cath_step"] == 3 and s["device_step"] == 3
    r = deck_steps.contact_schedule_from_meta(red)
    assert r["cath_step"] == 3 and r["device_step"] == 4


# ── deck physics ─────────────────────────────────────────────────────────────

def test_materials_only_referenced_ones():
    mats = deck_physics.materials({}, {"ARTERY_MAT", "FLAP_MAT", "MAT_GORE"})
    names = [re.search(r"name=(\S+)", m).group(1) for m in mats]
    # historical deck order: wall, wire, then the flap last
    assert names == ["ARTERY_MAT", "MAT_GORE", "FLAP_MAT"]


def test_flap_material_from_cfg():
    m = deck_physics.flap_material({"flap_E": 1.5})
    assert "*Elastic\n 1.5, 0.49" in m


def test_wall_material_from_cfg():
    needed = {"ARTERY_MAT"}
    default = deck_physics.materials({}, needed)[0]
    assert "*Elastic, type=iso\n0.5,0.3" in default
    assert deck_physics.materials({"wall_E": 0.5}, needed)[0] == default      # same constants, same bytes
    changed = deck_physics.materials({"wall_E": 2.0}, needed)[0]
    assert "*Elastic, type=iso\n2.0,0.3" in changed
    assert changed.replace("2.0,0.3", "0.5,0.3") == default                   # nothing else moves


def test_unknown_material_becomes_stub(capsys):
    mats = deck_physics.materials({}, {"XYZ"})
    assert mats and "name=XYZ" in mats[0]
    assert "stub" in capsys.readouterr().out


def test_optional_interaction_properties():
    lines = "\n".join(deck_physics.physics_lines(
        {"sheath_device_friction": "rough"}, set()))
    assert "name=SHEATH" in lines and "name=SELFC" in lines
    lines = "\n".join(deck_physics.physics_lines(
        {"self_contact": False}, set()))
    assert "SHEATH" not in lines and "SELFC" not in lines


# ── crimping ─────────────────────────────────────────────────────────────────

def test_bend_regression_on_straight_centerline():
    """On a straight centerline the bend-aware targets = the radial ones."""
    system = catheter_py.build_catheter_system(r_inner=10.0, length=80.0)
    ok, err = crimp_bc.verify_bend_regression(
        system["sheaths"][0], np.eye(3), np.zeros(3))
    assert ok, f"deviation {err:.2e} mm"


def _arc_case(Rc=60.0, ang=np.pi / 2, L_cath=160.0):
    """Quarter-circle centerline (radius Rc) with the landing zone on its two
    ends: the chord is much shorter than the arc, as on an aortic arch."""
    t = np.linspace(0.0, ang, 2000)
    cl = np.column_stack([Rc * np.sin(t), np.zeros_like(t), Rc * (1 - np.cos(t))])
    p0, p1 = cl[0], cl[-1]
    axis = (p1 - p0) / np.linalg.norm(p1 - p0)
    from pipeline.lz_geometry import rotation_z_to_axis
    R, mid = rotation_z_to_axis(axis), 0.5 * (p0 + p1)
    sh = catheter_py.build_catheter_system(r_inner=10.0, length=L_cath)["sheaths"][0]
    return cl, R, mid, sh, p0


def test_bend_anchor_keeps_proximal_point():
    """With the anchor the sheath section lying on P0 does not move in the Bend
    and the other sections keep their straight distance from it as arc length
    (the legacy mapping, centred on the chord midpoint, slides P0)."""
    cl, R, mid, sh, p0 = _arc_case()
    z = np.asarray(sh["coords1"], float)[:, 2]
    z_a = float(R[:, 2] @ (p0 - mid))
    seg = np.linalg.norm(np.diff(cl, axis=0), axis=1)
    d_all = np.r_[0.0, np.cumsum(seg)]
    for anchor, must_stay in ((p0, True), (None, False)):
        Pst, Cs, _ = crimp_bc.chord_arc_geometry(sh, R, mid, cl, anchor=anchor)
        # centre of the arc target at the exact height of P0, by interpolation
        order = np.argsort(z)
        c = np.column_stack([np.interp(z_a, z[order], Cs[order, k]) for k in range(3)])[0]
        shift = float(np.linalg.norm(c - p0))
        if must_stay:
            assert shift < 0.05, f"P0 moved {shift:.3f} mm"
            # arc-length spacing = straight spacing (proximal end runs past
            # the start of the centerline: straight extension)
            for zz in (z_a + 30.0, z_a + 60.0):
                cz = np.column_stack([np.interp(zz, z[order], Cs[order, k])
                                      for k in range(3)])[0]
                s = crimp_bc._project_point_to_polyline(cl, d_all, cz)
                assert abs(s - (zz - z_a)) < 0.2
        else:
            assert shift > 5.0


def test_bend_anchor_no_effect_on_straight_centerline():
    """On a straight centerline the anchored Bend is a pure crimp (no shift)."""
    sh = catheter_py.build_catheter_system(r_inner=10.0, length=80.0)["sheaths"][0]
    cl = np.column_stack([np.zeros(500), np.zeros(500), np.linspace(-200, 200, 500)])
    Pst, Cs, e = crimp_bc.chord_arc_geometry(sh, np.eye(3), np.zeros(3), cl,
                                             anchor=np.array([0.0, 0.0, -25.0]))
    centre_straight = Pst - float(sh["radius"]) * e
    assert np.abs(Cs - centre_straight).max() < 1e-6


# ── static check ─────────────────────────────────────────────────────────────

MINI_DECK = """\
*Part, name=P
*Nset, nset=FIX
1,
*Surface, type=ELEMENT, name=S
E, S1
*Solid Section, elset=E, material=M
*End Part
*Assembly, name=Assembly
*Instance, name=P-1, part=P
*End Instance
*End Assembly
*Material, name=M
*Surface Interaction, name=ART
*Step, name=A
*Boundary, type=ACCELERATION, op=NEW
P-1.FIX, 1,1,0
*Contact, op=NEW
*Contact Inclusions
P-1.S , P-1.S
*Contact Property Assignment
P-1.S , P-1.S , ART
*End Step
"""


def test_check_deck_ok(tmp_path):
    f = tmp_path / "ok.inp"
    f.write_text(MINI_DECK)
    assert check_deck(f) == []


@pytest.mark.parametrize("old,new,what", [
    ("material=M", "material=Q", "material"),
    ("P-1.FIX, 1", "P-1.NOPE, 1", "NOPE"),
    ("P-1.S , P-1.S , ART", "P-1.S , P-1.S , PEN", "surface interaction"),
    ("P-1.S , P-1.S\n", "X-1.S , P-1.S\n", "instance"),
])
def test_check_deck_catches(tmp_path, old, new, what):
    f = tmp_path / "bad.inp"
    f.write_text(MINI_DECK.replace(old, new, 1))
    probs = check_deck(f)
    assert any(what in p for p in probs), probs


# ── full synthetic case ──────────────────────────────────────────────────────

VARIANTS = {
    "default": {},
    "pairs_rough_straight": dict(vessel_contact_mode="pairs",
                                 sheath_device_friction="rough_until_release",
                                 straight_delivery=True,
                                 delivery_profile_fr=26.0),
    "reduced": dict(reduced_threshold_mm=12.0),
}


@pytest.fixture(scope="module")
def synthetic_case(tmp_path_factory):
    """Synthetic case with preprocess done, launched from the real CLI."""
    import tevar_case
    from tests import synthetic_case as sc
    d = tmp_path_factory.mktemp("synthetic")
    files = sc.make_case(d)
    assert tevar_case.main(["check", str(d)]) == 1   # no STL: incomplete
    assert tevar_case.main(["preprocess", str(d)]) == 0
    return d, files


def _assert_deck_ok(deck: Path, n_steps: int):
    assert check_deck(deck) == []
    text = deck.read_text()
    assert not re.search(r"^\*Boundary[^\n]*USER", text, re.M)
    assert text.count("*Step,") == n_steps
    return text


@pytest.mark.slow
def test_cli_deploy(synthetic_case):
    import tevar_case
    d, files = synthetic_case
    rc = tevar_case.main(["deploy", str(d), "--device-library",
                          files["device_library"], "--landing-zone",
                          "60mm,130mm"])
    assert rc == 0
    # Crimp, Bend, one Release: the defaults since patient case A v_new_real_b (2026-11-04)
    text = _assert_deck_ok(d / "run" / "assembly_final.inp", 3)
    assert re.findall(r"^\*Step, nlgeom=YES, name=(\S+)", text, re.M) == [
        "Crimp", "Bend", "Release"]


@pytest.mark.slow
@pytest.mark.parametrize("variant", VARIANTS)
def test_synthetic_deck(synthetic_case, variant):
    from pipeline import case_pipeline as cp
    from pipeline import device_library as dl
    from tests.synthetic_case import DEPLOY_CFG

    d, files = synthetic_case
    cfg = dict(DEPLOY_CFG, run_dir=str(d / f"run_{variant}"),
               cath_inp=str(d / f"run_{variant}" / "catheter.inp"),
               **VARIANTS[variant])
    res = cp.run_deploy(d, files,
                        d / "output" / "dissected_aorta_classified.inp",
                        dl.load_entry(files["device_library"]),
                        deploy_cfg=cfg, log=lambda *_: None)
    _assert_deck_ok(Path(res["outputs"]["assembly_inp"]), len(res["steps"]))
    if variant == "reduced":
        # straight delivery (default): the Bend comes before the pre-expansion
        assert [m["name"] for m in res["steps"]][:3] == ["Crimp", "Bend", "PreExpand"]


@pytest.mark.slow
def test_synthetic_aneurysm(tmp_path):
    """Aneurysm: wall-only mesh and no contact with the flap."""
    from tests import synthetic_case as sc
    out = sc.run_case(tmp_path, pathology="aneurysm", log=lambda *_: None)
    assert out["preprocess"]["vessel_inp"].endswith("aorta_hex.inp")
    text = _assert_deck_ok(Path(out["deploy"]["outputs"]["assembly_inp"]),
                           len(out["deploy"]["steps"]))
    assert "SURF-FL-" not in text
    assert "*Part, name=AORTA-1" in text


@pytest.mark.parametrize("scheme, graft_before_release", [("release", False),
                                                          ("full", True)])
def test_graft_contact_scheme(tmp_path, scheme, graft_before_release):
    """"release" (default, case B 2025 deck): the graft enters only the vessel
    contacts at the first Release; "full": it is in contact from step 1."""
    from pipeline import module_04_write_assembly as m4
    steps = ("*Step, name=Crimp\n*Dynamic, Explicit\n, 0.01\n*End Step\n"
             "*Step, name=Release\n*Dynamic, Explicit\n, 0.01\n*End Step\n")
    out = tmp_path / "deck.inp"
    m4.build_assembly_vessel(
        "*Part, name=AORTA-1\n*End Part\n", "*Part, name=CATH\n*End Part\n",
        "*Part, name=STENT\n*End Part\n", str(out),
        dict(graft_surface_name="SURF-GRAFT", graft_contact_scheme=scheme,
             flap_tl_surf=None, flap_fl_surf=None,
             contact_schedule=dict(cath_step=1, device_step=2, flap_step=2,
                                   cath_device_step=1)),
        steps)
    crimp, release = out.read_text().split("*Step, name=Release")
    crimp = crimp.split("*Step, name=Crimp")[1]
    assert ("STENT-1.SURF-GRAFT" in crimp) is graft_before_release
    assert "STENT-1.SURF-STENT ," in crimp                 # wire self-contact
    assert "STENT-1.SURF-GRAFT , AORTA-1-1.Surf-1-TL" in release


# ── CASE0 (idealised dissection, examples/CASE0) ─────────────────────────────

@pytest.mark.slow
def test_case0_to_deck(tmp_path):
    """CASE0 from the shipped geometry to a deck equivalent to expected.json.

    Structural comparison (tools/deck_fingerprint.py): it passes on any
    platform; the byte-for-byte SHA-256 is only informative off Windows.
    """
    import json
    sys.path.insert(0, str(CODE_DIR / "examples" / "CASE0"))
    import run_case0
    report = run_case0.run(tmp_path)
    expected = json.loads(run_case0.EXPECTED.read_text(encoding="utf-8"))
    assert run_case0.compare(report, expected) == []


@pytest.mark.slow
def test_synthetic_example_devices(tmp_path):
    """The synthetic case builds a valid deck with every example device (template, GORE-, Relay Pro- and Najuta-like)."""
    sys.path.insert(0, str(CODE_DIR / "examples" / "synthetic_devices"))
    import build_synthetic_devices as bsd
    # The device meshes come from Endograft_Precrimp and may be missing from a
    # checkout: that is missing data, not a pipeline failure, so it is reported
    # as a skip that names the files (README of examples/).
    try:
        bsd.load_devices()
    except SystemExit as exc:
        pytest.skip(str(exc))
    decks = bsd.build(tmp_path, log=lambda *a, **k: None)
    assert len(decks) >= 2
    for name, deck in decks.items():
        assert check_deck(deck) == [], name


# ── campaign ─────────────────────────────────────────────────────────────────

def _write_manifest(path, runs):
    import json
    path.write_text(json.dumps(dict(name="t", runs=runs)), encoding="utf-8")
    return path


def test_campaign_manifest_problems(tmp_path):
    """All the problems at once; placeholders only for the runs being built."""
    from tools import campaign
    m = _write_manifest(tmp_path / "m.json", [
        dict(id="a b", builder="case", case_dir="x", device_library="y"),
        dict(id="c0", builder="synthetic", device="D", validate=True),
        dict(id="p", builder="case", case_dir="EDIT_ME/x", device_library="y"),
        dict(id="p", builder="nope")])
    with pytest.raises(ValueError) as exc:
        campaign.load_manifest(m)
    msg = str(exc.value)
    for frag in ("'id' must be", "post-op CT", "placeholder", "duplicate id",
                 "'builder' must be"):
        assert frag in msg, frag
    ok = _write_manifest(tmp_path / "ok.json", [
        dict(id="c0", builder="synthetic", device="D"),
        dict(id="p", builder="case", case_dir="EDIT_ME/x", device_library="y")])
    assert campaign.load_manifest(ok, only=["c0"])["runs"]


def test_campaign_status_reads_job_and_validation(tmp_path):
    """The table comes from the files Abaqus and TEVAR_validation leave behind."""
    import json
    from tools import campaign
    case = tmp_path / "case"
    deck = tmp_path / "camp" / "r1" / "r1.inp"
    deck.parent.mkdir(parents=True)
    deck.write_text("*Heading\n", encoding="utf-8")
    deck.with_suffix(".sta").write_text(
        " STEP   1  ORIGIN   0.0000E+00\n"
        "      100  1.00E-02  1.00E-02  00:01:00 1.0E-07 STENT-1.1 1.0E+00 2.0E+00 0.1\n"
        " THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n", encoding="utf-8")
    out = case / "validation" / "r1"
    (out / "validation").mkdir(parents=True)
    (out / "status.json").write_text(json.dumps(
        dict(out=str(out), stages={"extract": {"status": "ok"},
                                   "compare": {"status": "ok"}})), encoding="utf-8")
    (out / "validation" / "validation_summary.json").write_text(json.dumps(
        dict(summary={"er_pct": {"mean": -3.25, "sd": 1.0}})), encoding="utf-8")
    state = dict(name="t", code=dict(commit="abc"), runs=dict(
        r1=dict(status="built", deck=str(deck), case_dir=str(case), validate=True,
                graft_contact_scheme="release"),
        r2=dict(status="build failed", error="line 1\nline 2 | x",
                deck=str(tmp_path / "camp" / "r2" / "r2.inp"))))
    (tmp_path / "camp" / "campaign.json").write_text(json.dumps(state), encoding="utf-8")
    text, data = campaign.status(tmp_path / "camp")
    assert data["r1"]["job"]["state"] == "completed"
    assert data["r1"]["validation"]["state"] == "ok"
    assert "-3.25" in text
    row2 = next(l for l in text.splitlines() if l.startswith("| r2 "))
    assert "line 1 line 2 / x" in row2              # one line, no stray pipe


@pytest.mark.slow
def test_campaign_build_synthetic(tmp_path):
    """build: a deck per run named after its id, check_deck clean, launchers."""
    import json
    sys.path.insert(0, str(CODE_DIR / "tests"))
    import synthetic_case as sc
    from pipeline import case_pipeline as cp
    from tools import campaign
    case = tmp_path / "case"
    files = sc.make_case(case)
    cp.run_preprocess(files, case / "output", log=lambda *_: None)
    lz = {"mm": list(sc.DEPLOY_CFG["landing_zone"]["mm"])}
    m = _write_manifest(tmp_path / "m.json", [
        dict(id="syn_a", builder="case", case_dir=str(case),
             device_library=str(files["device_library"]),
             deploy_cfg=dict(landing_zone=lz)),
        dict(id="syn_b", builder="case", case_dir=str(case),
             device_library=str(files["device_library"]),
             deploy_cfg=dict(landing_zone=lz, release_phases=2)),
        dict(id="missing", builder="case", case_dir=str(tmp_path / "none"),
             device_library=str(files["device_library"]))])
    state = campaign.build(m, tmp_path / "camp", log=lambda *_: None)
    runs = state["runs"]
    assert runs["syn_a"]["status"] == runs["syn_b"]["status"] == "built"
    assert runs["missing"]["status"] == "build failed"
    for rid in ("syn_a", "syn_b"):
        deck = Path(runs[rid]["deck"])
        assert deck.name == f"{rid}.inp" and check_deck(deck) == []
    sh = (tmp_path / "camp" / "run_campaign.sh").read_text()
    assert runs["syn_a"]["deck"] in sh and "skipped missing" in sh
    saved = json.loads((tmp_path / "camp" / "campaign.json").read_text())
    assert saved["code"]["commit"]
    text, _ = campaign.status(tmp_path / "camp")
    assert "| syn_a | built |" in text and "not run" in text


def test_flap_wall_pair(tmp_path):
    """Flap <-> wall: flap root out of the slave surface, master = wall facing
    the false lumen, pure master-slave (weight 0.0) as *Contact Pair."""
    from pipeline import module_04_write_assembly as m4
    # row of three hexes along x: 1 = wall, 2-3 = flap; seam = plane x = 1
    nodes = "\n".join(f"{i * 4 + k + 1}, {float(i)}, {float(k in (1, 2))}, {float(k >= 2)}"
                      for i in range(4) for k in range(4))
    hexes = "\n".join(f"{e + 1}, " + ", ".join(str(e * 4 + k) for k in (1, 2, 3, 4, 5, 6, 7, 8))
                      for e in range(3))
    vessel = ("*Part, name=AORTA-1\n*Node\n" + nodes + "\n*Element, type=C3D8R\n" + hexes +
              "\n*Elset, elset=EARTERY\n1,\n*Elset, elset=EFALSE_LUMEN\n1,\n"
              "*Elset, elset=_EFLAP_OUTER\n2, 3\n*Elset, elset=_EFLAP_INNER\n2, 3\n"
              "*Surface, type=ELEMENT, name=SURF-FL-OUTER\n_EFLAP_OUTER, S6\n"
              "*Surface, type=ELEMENT, name=SURF-FL-INNER\n_EFLAP_INNER, S4\n"
              "*Surface, type=ELEMENT, name=Surf-1-TL\nEARTERY, S6\n"
              "*Surface, type=ELEMENT, name=SURF_FALSE_LUMEN_ARTERY\nEFALSE_LUMEN, S6\n*End Part\n")
    part, name = m4.flap_free_surface(vessel, "SURF-FL-OUTER", root_mm=0.5)
    assert name == "SURF-FL-OUTER-FREE"
    assert re.search(r"elset=_SURF_FL_OUTER_FREE, internal\n3\n", part)   # el. 2 touches the seam
    steps = ("*Step, name=Crimp\n*Dynamic, Explicit\n, 0.01\n*End Step\n"
             "*Step, name=Release\n*Dynamic, Explicit\n, 0.01\n*End Step\n")
    out = tmp_path / "deck.inp"
    m4.build_assembly_vessel(
        vessel, "*Part, name=CATH\n*End Part\n", "*Part, name=STENT\n*End Part\n", str(out),
        dict(vessel_contact_mode="pairs",
             contact_schedule=dict(cath_step=2, device_step=2, flap_step=2, cath_device_step=1)),
        steps)
    text = out.read_text()
    assert re.search(r"\*Contact Pair[^\n]*weight=0\.0\nAORTA-1-1\.SURF-FL-OUTER-FREE, "
                     r"AORTA-1-1\.SURF_FALSE_LUMEN_ARTERY\n", text)
    assert "SURF-FL-OUTER, AORTA-1-1.Surf-1-TL" not in text


def test_flap_faces_follow_the_true_lumen():
    """SURF-FL-INNER must be the flap face nearer the TL centerline (case C)."""
    from pipeline import classify_lumen as cl
    cube = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    nodes = {i + 1: np.array(p, float) for i, p in enumerate(cube)}
    elements = {1: list(range(1, 9))}          # S4 = x=1 face, S6 = x=0 face
    part = ("*Elset, elset=_EFLAP_INNER, internal\n1\n"
            "*Elset, elset=_EFLAP_OUTER, internal\n1\n"
            "*Surface, type=ELEMENT, name=SURF-FL-INNER\n_EFLAP_INNER, S4\n"
            "*Surface, type=ELEMENT, name=SURF-FL-OUTER\n_EFLAP_OUTER, S6\n")
    tl_right = np.array([[5., .5, z] for z in (0., .5, 1.)])
    assert cl.flap_faces_swapped(part, nodes, elements, tl_right) is False
    assert cl.flap_faces_swapped(part, nodes, elements, -tl_right) is True
    sw = cl.swap_flap_surfaces(part)
    assert "name=SURF-FL-INNER\n_EFLAP_OUTER, S6\n" in sw
    assert "name=SURF-FL-OUTER\n_EFLAP_INNER, S4\n" in sw
    assert cl.flap_faces_swapped(sw, nodes, elements, -tl_right) is False   # once only


def test_manifold_surface():
    """Main surface of a *Contact Pair: only the largest edge-connected piece,
    a face touching it at one corner (bow-tie) is left out."""
    from pipeline import module_04_write_assembly as m4
    part = ("*Part, name=P\n*Element, type=C3D8R\n"
            "1, 1, 2, 3, 4, 5, 6, 7, 8\n"              # S6 face 4-8-5-1
            "2, 4, 21, 22, 23, 8, 24, 25, 26\n"        # shares the edge 4-8
            "3, 5, 31, 32, 33, 34, 35, 36, 37\n"       # touches only node 5
            "*Elset, elset=E\n1, 2, 3\n*Surface, type=ELEMENT, name=S\nE, S6\n*End Part\n")
    out, name = m4.manifold_surface(part, "S")
    assert name == "S-MF"
    assert re.search(r"elset=_S_MF, internal\n1, 2\n", out)
    assert m4.manifold_surface(out.replace("1, 2, 3\n", "1, 2\n"), "S")[1] == "S"


# ── endograft template (examples/devices/endograft_template) ────────────────
def test_endograft_template_in_sync(tmp_path):
    """The shipped template is what its generator writes (structurally)."""
    sys.path.insert(0, str(CODE_DIR / "examples" / "devices" / "endograft_template"))
    import build_endograft_template as bet
    from tools.deck_fingerprint import compare, fingerprint
    shipped = Path(bet.HERE)
    bet.build(tmp_path)
    assert compare(fingerprint(tmp_path / "device_expanded.inp"),
                   fingerprint(shipped / "device_expanded.inp")) == []
    assert (json.loads((tmp_path / "device.json").read_text(encoding="utf-8"))
            == json.loads((shipped / "device.json").read_text(encoding="utf-8")))
    n_new = len(json.loads((tmp_path / "sutures.json").read_text(encoding="utf-8")))
    n_old = len(json.loads((shipped / "sutures.json").read_text(encoding="utf-8")))
    assert n_new == n_old


def _template_deck_ok(rep):
    assert rep["check_deck"] == []
    assert rep["steps"] == ["Crimp", "Bend", "Release"]
    assert rep["elements"].get("M3D4R") == 5760
    deck = Path(rep["deck"]).read_text(encoding="utf-8")
    assert deck.count("*Equation") == 3 * 432
    for k in range(1, 5):                 # one vessel pair per ring
        assert f"STENT-1.SURF-STENT-CP{k}, AORTA-1-1.Surf-1-TL" in deck
    assert "SURF-GRAFT-2S, AORTA-1-1.Surf-1-TL" in deck


@pytest.mark.slow
def test_case0_tutorial_from_stl(tmp_path):
    """The README tutorial: CASE0 from the STLs (VMTK) to the template deck."""
    pytest.importorskip("vmtk", reason="the geometry phase needs `pip install vmtk`")
    sys.path.insert(0, str(CODE_DIR / "examples" / "CASE0"))
    import run_case0_template
    _template_deck_ok(run_case0_template.run(tmp_path, from_stl=True))


@pytest.mark.slow
def test_case0_endograft_template(tmp_path):
    """CASE0 + the template from the shipped geometry (no VMTK)."""
    sys.path.insert(0, str(CODE_DIR / "examples" / "CASE0"))
    import run_case0_template
    rep = run_case0_template.run(tmp_path, from_stl=False)
    assert rep["check_deck"] == []
    assert rep["steps"] == ["Crimp", "Bend", "Release"]
    assert rep["elements"].get("M3D4R") == 5760
    deck = Path(rep["deck"]).read_text(encoding="utf-8")
    assert deck.count("*Equation") == 3 * 432
    for k in range(1, 5):                 # one vessel pair per ring
        assert f"STENT-1.SURF-STENT-CP{k}, AORTA-1-1.Surf-1-TL" in deck
    assert "SURF-GRAFT-2S, AORTA-1-1.Surf-1-TL" in deck

def test_lumen_dilator_starts_inside_and_opens():
    """Dilator rings start inside the lumen and open only under the device."""
    from pipeline import lumen_dilator
    lumen_dilator.demo()
