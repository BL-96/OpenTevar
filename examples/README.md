# Examples

The reference case CASE0 (its own [README](CASE0/README.md)), three example devices on CASE0, the synthetic-case demo and the campaign manifests. None ships patient data.

## Endograft template on CASE0

`devices/endograft_template` is a generic ring-stent endograft (four
sinusoidal nitinol rings, fabric membrane, 432 sutures), sized on CASE0 with
20% oversizing on the true lumen at the proximal landing point. It is the one
complete device that ships with the code (the commercial ones come from the
companion device library): see its [README](devices/endograft_template/README.md).

```bash
python examples/CASE0/run_case0_template.py /tmp/CASE0_template   # deck ready for Abaqus/Explicit
```

## Three example devices on CASE0

Three ready-to-run endografts, built with the shape laws of the companion
device library at the catalogue size closest to the CASE0 true lumen at the
proximal landing point (26.1 mm at 60 mm along the true-lumen centerline).
They reproduce the **family** of each device (how the nitinol frame is laid
out), not the manufacturer's geometry: peak counts, heights and wire
diameters are library values, and all three use the same superelastic
nitinol and fabric membrane of `pipeline/deck_physics.py`. They are
synthetic models: manufacturer and product names are trademarks of their
owners and appear only to say which catalogue device each model is sized
after, with no affiliation or endorsement.

| folder | like | frame | D × L (mm) | oversizing | CASE0 deck |
|---|---|---|---|---|---|
| `devices/GORE_like_3131100` | GORE C-TAG 31-31-100 | one sinusoidal helix (8 turns, 10 waves), closed into a flat ring at both ends; wire 0.5 mm | 31 × 100 | 19 % | 238 723 nodes |
| `devices/RELAYPRO_like_3030104` | Terumo Relay Pro 30 × 104, non-bare | 5 independent sinusoidal rings, 6 peaks; wire 0.4 mm | 30 × 104 | 15 % | 235 517 nodes |
| `devices/NAJUTA_like_3131100` | Kawasumi Najuta, free size | 4 independent Z-rings, 7 peaks, 25 mm pitch; no fenestrations or struts; nitinol instead of steel | 31 × 100 | 19 % | 242 070 nodes |

Each one: wire C3D8R, conformal M3D4R/M3D3 membrane 0.1 mm sharing its nodes
with the wire (no sutures to write), Part `STENT` with the proximal end at
max Z, crimped to 5.0 mm radius in the Crimp step. Landing zone 60 mm to
60 mm + device length, in `device.json`: the device starts in the distal
arch and re-expands the dissected true lumen (~12 mm).

```bash
python examples/CASE0/run_case0_template.py ../C0_gore    --shipped-geometry --device GORE_like_3131100
python examples/CASE0/run_case0_template.py ../C0_relay   --shipped-geometry --device RELAYPRO_like_3030104
python examples/CASE0/run_case0_template.py ../C0_najuta  --shipped-geometry --device NAJUTA_like_3131100
cd ../C0_gore/run
abaqus job=case0_gore input=assembly_final.inp datacheck double=both interactive
abaqus job=case0_gore input=assembly_final.inp double=both cpus=4 interactive
```

Without `--shipped-geometry` the geometry phase runs from the STLs (needs
VMTK). Every deck stays below the ~250 000 nodes of an Abaqus academic
teaching licence. Status (2026-12-18): the three decks pass
`tools/check_deck.py` and the Abaqus/Explicit datacheck (Abaqus 2024,
Windows, double precision): 0 errors; warnings only of three kinds, as for
the template deck: redundant penalty contact conditions (wire and membrane
share nodes, and each simply connected piece has its own pair), `SDV` output
with no components on some element types, and 1356-1650 distorted elements
by the isoparametric-angle check. **Not yet run to completion.**

The ring devices declare their simply connected pieces for the
`*Contact Pair`s (Abaqus rejects a surface made of separate rings or bands):
`SURF-STENT-CPn`, one per ring, and `ELSET_GRAFT_CPn`, the membrane bands
between the rings cut in two halves by angle; the helix device declares
its `ELSET_GRAFT_CPn` the same way.

## Synthetic case, every example device

The dissected tube of the tests (curved tube + flap, `tests/synthetic_case.py`),
no follow-up CT. It shows that the same case runs with different devices, so
the deck differences are only the device: one deck per folder of `devices/`.

```bash
python examples/synthetic_devices/build_synthetic_devices.py /tmp/SYN   # geometry + mesh + one deck per device
abaqus job=synthetic_gore input=/tmp/SYN/run_GORE_like_3131100/assembly_final.inp cpus=8 double=both interactive
```

The device meshes (`devices/<ID>/device_expanded.inp`) are versioned here as
an exception to the `*.inp` rule of `.gitignore`. Entries are
**expanded-only** (`device.json` points `crimped` to the expanded file): use
the default `--device-mode expanded`. The decks pass `tools/check_deck.py`
(`pytest -m slow -k synthetic_example_devices`).

## Video

```bash
abaqus python paraview/odb_to_paraview.py job.odb --out paraview_export
pvbatch paraview/make_video.py --export paraview_export --out deployment.mp4 --resolution 1920x1080 --fps 30
python paraview/make_social.py deployment.mp4 linkedin.mp4 --title "Virtual TEVAR" --subtitle "..."
```

### Local trial (Abaqus Teaching licence, < 250k nodes)

```bash
python examples/synthetic_devices/build_synthetic_devices.py /tmp/SYNc --coarse  # ~100-130k nodes per deck
```
`--coarse` uses a sparser wall/flap mesh (n_wall 2, 48 circumferential points,
80 sections). Datacheck passes for both devices; results are indicative only.

## Campaigns

`campaigns/*.json` are manifests for `tools/campaign.py`: the list of runs of
one campaign, built from one commit and compared in one table.

```bash
python tools/campaign.py build examples/campaigns/2026-11_graft_release.json <campaign dir>
<campaign dir>/run_campaign.bat
python tools/campaign.py status <campaign dir> --write
```

`2026-11_graft_release.json` is the first campaign with
`graft_contact_scheme="release"` as the default: the synthetic case with the example
devices and one patient run. The patient run carries `EDIT_ME` paths: replace
them with the folders of your machine. Until then `--only synthetic_...` builds
the synthetic runs alone.

| builder | what it needs | deck |
|---|---|---|
| `case` | `case_dir` with `output/geom` and the preprocessed vessel, `device_library` | `run_deploy` with the folder conventions |
| `synthetic` | `device` = a folder of `devices/`; `coarse` optional | synthetic case meshed once per campaign, shared by its devices |
| `recipe` | `recipe` (file with `recipe_cfg`), `case_dir`, `device_inp` | `build_deployment` with the recipe's cfg |

Every run takes `deploy_cfg` (on top of `defaults.deploy_cfg`) and
`validate: true` to chain `TEVAR_validation` after the job (`TEVAR_VALIDATION`
in `.env`). The job name is the run id: the validation files its results
under `<case>/validation/<id>/`.
