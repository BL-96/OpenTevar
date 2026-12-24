# -*- coding: utf-8 -*-
"""
make_video.py  --  automated ParaView movie of the TEVAR deployment.

Runs with ParaView's own Python (`pvbatch`, off-screen, no GUI).  It reads the
export produced by `odb_to_paraview.py`, builds the scene and renders the movie
FRAME BY FRAME (so it can insert "stops"), then assembles the frames into a
video with ffmpeg.

What it produces by default
---------------------------
* aortic wall coloured by RF_mag  (nodal reaction / contact force -> where the
  stent pushes on the wall), semi-transparent;
* stent coloured by S_Mises (von Mises), solid;
* catheter thin/solid;
* the deployment plays through time, and at the END of Step-4 and Step-6 it
  STOPS for a few seconds on a LONGITUDINAL CLIP that cuts the aorta in half
  along its axis, so you can see how the stent sits against the inner wall
  (apposition).  The camera slowly rotates during each stop.

Run
---
    "C:\\Program Files\\ParaView 5.12.0\\bin\\pvbatch.exe" make_video.py --export paraview_export --out deployment.mp4

    pvbatch make_video.py --export paraview_export --out deploy.mp4 \
        --aorta-field RF_mag --stent-field S_Mises \
        --stop-steps Step-4,Step-6 --pause-seconds 2.5 \
        --resolution 1920x1080 --fps 30

If `pvbatch` is not on PATH, use the full path, e.g. on Windows:
    "C:\\Program Files\\ParaView 5.12.0\\bin\\pvbatch.exe" make_video.py --export ...

Notes
-----
* Geometry in the .vtu is already deformed (reference + U): NO Warp By Vector.
* Colour scales are rescaled over ALL timesteps (the legend does not jump).
* Frames are written to <export>/frames/ and stitched with ffmpeg.  If ffmpeg
  is missing, the PNG frames are kept and the ffmpeg command is printed.
"""

import os
import sys
import json
import glob
import argparse
import shutil
import subprocess
import numpy as np

from paraview.simple import (
    OpenDataFile, Show, Hide, Render, GetActiveViewOrCreate, GetAnimationScene,
    GetColorTransferFunction, GetOpacityTransferFunction, ColorBy, Threshold,
    Clip, SaveScreenshot, ResetCamera, GetScalarBar,
)


# part role detection by instance-name substring
ROLE_KEYS = {"wall": ["AORTA", "VESSEL", "ARTERY"],
             "stent": ["STENT"],
             "cath": ["CATH", "CATHETER", "SHEATH"]}

STYLE = {
    "wall":  {"color": (0.78, 0.30, 0.30), "opacity": 0.30, "preset": "Inferno (matplotlib)"},
    "stent": {"color": (0.80, 0.80, 0.85), "opacity": 1.00, "preset": "Cool to Warm"},
    "cath":  {"color": (0.20, 0.55, 0.85), "opacity": 0.55, "preset": "Viridis (matplotlib)"},
}


def _role_of(name):
    up = name.upper()
    for role, keys in ROLE_KEYS.items():
        if any(k in up for k in keys):
            return role
    return "other"


def _parse_args(argv):
    p = argparse.ArgumentParser(description="Automated ParaView TEVAR movie.")
    p.add_argument("--export", required=True,
                   help="folder produced by odb_to_paraview.py")
    p.add_argument("--out", default="deployment.mp4",
                   help="output video (.mp4/.avi) (default deployment.mp4)")
    p.add_argument("--aorta-field", default="RF_mag",
                   help="field colouring the wall (default RF_mag = contact "
                        "force); falls back to an available field")
    p.add_argument("--stent-field", default="S_Mises",
                   help="field colouring the stent (default S_Mises)")
    p.add_argument("--stop-steps", default="Step-4,Step-6",
                   help="comma list of steps after which to insert a clipped "
                        "stop (default Step-4,Step-6); empty = no stops")
    p.add_argument("--pause-seconds", type=float, default=2.5,
                   help="duration of each clipped stop (default 2.5 s)")
    p.add_argument("--reveal-spin", type=float, default=45.0,
                   help="camera azimuth swept during a stop, deg (default 45)")
    p.add_argument("--clip-invert", type=int, default=1,
                   help="0/1 which half to keep at the clip; default 1 keeps the "
                        "FAR half so the cut interior (stent against the flap) "
                        "faces the camera. Set 0 if you see the outer surface.")
    p.add_argument("--resolution", default="1920x1080", help="WIDTHxHEIGHT")
    p.add_argument("--fps", type=int, default=30, help="frame rate")
    p.add_argument("--duration", type=float, default=20.0,
                   help="target seconds for the deployment timeline; the video "
                        "is slowed by repeating each frame (default 20)")
    p.add_argument("--cath-drop", default="ECATHETER:Step-2,ECATHETER1:Step-5",
                   help="hide catheter element sets after a step: NAME:STEP,... "
                        "(needs the ESET tag from odb_to_paraview --tag-elsets); "
                        "empty = keep the whole catheter")
    p.add_argument("--background", default="white",
                   help="white|black or 'r,g,b' in 0-1")
    p.add_argument("--view", default="auto",
                   help="camera framing: auto (PCA: vessel long axis vertical, "
                        "curvature plane facing the camera, like the slides) | "
                        "+x|-x|+y|-y|+z|-z | iso  (default auto)")
    p.add_argument("--flip-view", action="store_true",
                   help="look at the vessel from the opposite side (auto view)")
    p.add_argument("--flip-up", action="store_true",
                   help="flip which end of the vessel points up (auto view)")
    p.add_argument("--azimuth", type=float, default=0.0,
                   help="extra camera azimuth applied after framing (deg)")
    p.add_argument("--elevation", type=float, default=0.0,
                   help="extra camera elevation applied after framing (deg)")
    p.add_argument("--no-status-clean", action="store_true",
                   help="do NOT hide deleted elements via STATUS threshold")
    p.add_argument("--keep-frames", action="store_true",
                   help="keep the PNG frames after building the video")
    return p.parse_args(argv)


def _bg(spec):
    s = spec.strip().lower()
    if s == "white":
        return [1.0, 1.0, 1.0]
    if s == "black":
        return [0.0, 0.0, 0.0]
    return [float(x) for x in s.split(",")][:3]


def _load_meta(export_dir):
    mp = os.path.join(export_dir, "meta.json")
    if os.path.isfile(mp):
        with open(mp) as f:
            return json.load(f)
    return {}


def _find_part_pvds(export_dir, meta):
    """Return {instance_name: pvd_path}."""
    out = {}
    pvds = meta.get("instance_pvds")
    if pvds:
        for nm, base in pvds.items():
            pth = os.path.join(export_dir, base)
            if os.path.isfile(pth):
                out[nm] = pth
    if not out:
        for pth in sorted(glob.glob(os.path.join(export_dir, "*.pvd"))):
            base = os.path.splitext(os.path.basename(pth))[0]
            if base.lower() != "deployment":
                out[base] = pth
    return out


def _times_and_stops(meta, stop_steps):
    frames = meta.get("frames", [])
    times = sorted(set(round(f["time"], 12) for f in frames))
    stops = {}
    for st in stop_steps:
        ts = [f["time"] for f in frames if f.get("step") == st]
        if ts:
            stops[round(max(ts), 12)] = st
    return times, stops


def _pick_field(requested, available, fallbacks):
    if requested in available:
        return requested
    for f in fallbacks:
        if f in available:
            return f
    return None


def _color_solid(disp, rgb, opacity):
    ColorBy(disp, None)
    disp.AmbientColor = list(rgb)
    disp.DiffuseColor = list(rgb)
    disp.Opacity = opacity


def _color_field(disp, field, opacity, preset, view, title=None, location=None,
                 text_color=(0, 0, 0)):
    ColorBy(disp, ("POINTS", field))
    disp.Opacity = opacity
    lut = GetColorTransferFunction(field)
    try:
        lut.ApplyPreset(preset, True)
    except Exception:
        pass
    disp.SetScalarBarVisibility(view, True)
    # two DISTINCT legends: own title + window corner so they do not overlap
    try:
        sb = GetScalarBar(lut, view)
        if title:
            sb.Title = title
        sb.ComponentTitle = ""
        if location:
            sb.WindowLocation = location
        sb.TitleFontSize = 16
        sb.LabelFontSize = 12
        sb.ScalarBarLength = 0.33
        # legend text must contrast the background (was white-on-white)
        tc = list(text_color)
        sb.TitleColor = tc
        sb.LabelColor = tc
        try:
            sb.ComponentTitleColor = tc
        except Exception:
            pass
    except Exception:
        pass
    return lut


def _scan_range(source, field, times, scene):
    lo = hi = None
    for t in times:
        scene.AnimationTime = t
        source.UpdatePipeline(t)
        arr = source.GetPointDataInformation().GetArray(field)
        if arr is None:
            continue
        r = arr.GetRange(-1)
        lo = r[0] if lo is None else min(lo, r[0])
        hi = r[1] if hi is None else max(hi, r[1])
    return lo, hi


def _clip_plane_from_bounds(source, t):
    """Plane that cuts the vessel along its CURVATURE plane so the interior
    (stent against the inner wall) is revealed.  Uses PCA: the cut-plane normal
    is the direction of SMALLEST spread (perpendicular to the curve plane), the
    same direction the auto camera looks along -> the cut faces the camera.
    Falls back to the bounding-box smallest extent if points can't be fetched."""
    pts = _fetch_points(source, t)
    if pts is not None and len(pts) >= 8:
        c, _long, normal = _pca_dirs(pts)
        return [float(c[0]), float(c[1]), float(c[2])], \
               [float(normal[0]), float(normal[1]), float(normal[2])]
    source.UpdatePipeline(t)
    b = source.GetDataInformation().GetBounds()  # xmin,xmax,ymin,ymax,zmin,zmax
    center = [(b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, (b[4] + b[5]) / 2.0]
    ext = [b[1] - b[0], b[3] - b[2], b[5] - b[4]]
    nax = ext.index(min(ext))
    normal = [0.0, 0.0, 0.0]
    normal[nax] = 1.0
    return center, normal


def _save_cam(view):
    c = view.GetActiveCamera()
    return (list(c.GetPosition()), list(c.GetFocalPoint()),
            list(c.GetViewUp()), c.GetParallelScale())


def _restore_cam(view, st):
    c = view.GetActiveCamera()
    c.SetPosition(*st[0]); c.SetFocalPoint(*st[1])
    c.SetViewUp(*st[2]); c.SetParallelScale(st[3])


def _fetch_points(source, t):
    """Fetch the actual point coordinates of `source` at time t as an (N,3)
    numpy array (handles unstructured grid or multiblock), or None."""
    try:
        from paraview import servermanager as sm
        try:
            from vtk.util.numpy_support import vtk_to_numpy
        except Exception:
            from vtkmodules.util.numpy_support import vtk_to_numpy
    except Exception:
        return None
    try:
        source.UpdatePipeline(t)
        data = sm.Fetch(source)
    except Exception:
        return None
    blocks = []

    def _grab(d):
        if d is None:
            return
        try:
            if d.IsA("vtkCompositeDataSet"):
                it = d.NewIterator(); it.InitTraversal()
                while not it.IsDoneWithTraversal():
                    _grab(it.GetCurrentDataObject()); it.GoToNextItem()
                return
        except Exception:
            pass
        try:
            if d.GetPoints() is not None and d.GetNumberOfPoints() > 0:
                blocks.append(vtk_to_numpy(d.GetPoints().GetData()))
        except Exception:
            pass

    _grab(data)
    if not blocks:
        return None
    return np.vstack(blocks)


def _pca_dirs(pts):
    """Return (center, long_axis, plane_normal) from the point cloud PCA.
    long_axis = direction of largest spread (vessel length);
    plane_normal = direction of smallest spread (out of the curvature plane)."""
    c = pts.mean(axis=0)
    X = pts - c
    if len(X) > 20000:
        idx = np.random.RandomState(0).choice(len(X), 20000, replace=False)
        X = X[idx]
    _, V = np.linalg.eigh(X.T @ X)          # eigenvectors ascending by eigenvalue
    return c, V[:, 2], V[:, 0]


def _frame_camera(view, args, src, t):
    """Position the camera. 'auto' uses the aorta PCA so the vessel long axis is
    vertical and its curvature plane faces the camera (like the slides)."""
    cam = view.GetActiveCamera()
    mode = (args.view or "auto").lower()
    pts = _fetch_points(src, t) if (mode == "auto" and src is not None) else None

    if mode == "auto" and pts is not None and len(pts) >= 8:
        c, up, normal = _pca_dirs(pts)
        if up[2] < 0:                       # vessel "up" toward +Z (landing dir)
            up = -up
        if args.flip_up:
            up = -up
        if args.flip_view:
            normal = -normal
        up = up - normal * float(np.dot(up, normal))
        n = np.linalg.norm(up)
        up = up / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
        c = np.asarray(c, float)
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + normal * 1000.0))
        cam.SetViewUp(*up)
    else:
        presets = {"+x": ((1, 0, 0), (0, 0, 1)), "-x": ((-1, 0, 0), (0, 0, 1)),
                   "+y": ((0, 1, 0), (0, 0, 1)), "-y": ((0, -1, 0), (0, 0, 1)),
                   "+z": ((0, 0, 1), (0, 1, 0)), "-z": ((0, 0, -1), (0, 1, 0)),
                   "iso": ((1, 1, 1), (0, 0, 1))}
        d, vup = presets.get(mode, presets["iso"])
        ResetCamera(view)
        fp = np.asarray(cam.GetFocalPoint(), float)
        d = np.asarray(d, float); d = d / np.linalg.norm(d)
        cam.SetPosition(*(fp + d * 1000.0))
        cam.SetViewUp(*vup)

    try:
        cam.Azimuth(args.azimuth)
        cam.Elevation(args.elevation)
        cam.OrthogonalizeViewUp()
    except Exception:
        pass
    ResetCamera(view)                       # refit distance, keep direction/up
    Render(view)


def main(argv):
    args = _parse_args(argv)
    export_dir = args.export
    if not os.path.isdir(export_dir):
        raise SystemExit("export folder not found: %s" % export_dir)
    meta = _load_meta(export_dir)
    part_pvds = _find_part_pvds(export_dir, meta)
    if not part_pvds:
        raise SystemExit("no per-part .pvd in %s -- run odb_to_paraview.py "
                         "first." % export_dir)

    try:
        w, h = [int(x) for x in args.resolution.lower().split("x")]
    except Exception:
        raise SystemExit("bad --resolution, expected WIDTHxHEIGHT")

    avail = set(meta.get("point_fields", []))
    stop_steps = [s.strip() for s in args.stop_steps.split(",") if s.strip()]
    times, stops = _times_and_stops(meta, stop_steps)
    if not times:
        raise SystemExit("meta.json has no frames; nothing to render.")

    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [w, h]
    view.OrientationAxesVisibility = 0
    view.Background = _bg(args.background)
    try:
        view.UseColorPaletteForBackground = 0
    except Exception:
        pass
    scene = GetAnimationScene()

    # ---- load parts; remember roles, sources, displays, clips ----
    full_disp = {}        # name -> display (full part)
    sources = {}          # name -> source feeding the display (post-threshold)
    roles = {}            # name -> role
    wall_name = stent_name = cath_name = None
    _bgc = _bg(args.background)
    text_color = [0, 0, 0] if (sum(_bgc) / 3.0) > 0.5 else [1, 1, 1]

    aorta_field = _pick_field(args.aorta_field, avail,
                              ["RF_mag", "CPRESS", "CNORMF_mag", "CF_mag", "U_mag"])
    stent_field = _pick_field(args.stent_field, avail,
                              ["S_Mises", "S_MaxPrinc", "U_mag"])

    for name, pvd in sorted(part_pvds.items()):
        role = _role_of(name)
        roles[name] = role
        src = OpenDataFile(pvd)
        if src is None:
            sys.stderr.write("  [warn] cannot open %s\n" % pvd); continue
        show_src = src
        if not args.no_status_clean and "STATUS" in set(meta.get("cell_fields", [])):
            try:
                th = Threshold(Input=src)
                _set_threshold(th, "STATUS", 0.5, 1e30)
                show_src = th
            except Exception:
                show_src = src
        sources[name] = show_src
        disp = Show(show_src, view)
        disp.Representation = "Surface"
        full_disp[name] = disp

        st = STYLE.get(role, {"color": (0.7, 0.7, 0.7), "opacity": 1.0,
                              "preset": "Viridis (matplotlib)"})
        if role == "wall" and aorta_field:
            wall_name = name
            _color_field(disp, aorta_field, st["opacity"], st["preset"], view,
                         title=("Wall reaction force (%s)" % aorta_field),
                         location="Lower Right", text_color=text_color)
        elif role == "stent" and stent_field:
            stent_name = name
            _color_field(disp, stent_field, st["opacity"], st["preset"], view,
                         title=("Stent von Mises (%s)" % stent_field),
                         location="Upper Right", text_color=text_color)
        else:
            if role == "cath":
                cath_name = name
            _color_solid(disp, st["color"], st["opacity"])
        print("  + %-12s role=%-5s%s" % (name, role,
              ("  colored by %s" % (aorta_field if role == "wall" else stent_field))
              if role in ("wall", "stent") else ""))

    # ---- rescale colour maps over the whole animation ----
    if wall_name and aorta_field:
        lo, hi = _scan_range(sources[wall_name], aorta_field, times, scene)
        if lo is not None and hi > lo:
            GetColorTransferFunction(aorta_field).RescaleTransferFunction(lo, hi)
            try:
                GetOpacityTransferFunction(aorta_field).RescaleTransferFunction(lo, hi)
            except Exception:
                pass
            print("  wall  %s range [%g, %g]" % (aorta_field, lo, hi))
    if stent_name and stent_field:
        lo, hi = _scan_range(sources[stent_name], stent_field, times, scene)
        if lo is not None and hi > lo:
            GetColorTransferFunction(stent_field).RescaleTransferFunction(lo, hi)
            print("  stent %s range [%g, %g]" % (stent_field, lo, hi))

    # ---- catheter element-set drop schedule (ESET tag from the extractor) ----
    cath_thr = None
    cath_visible_by_t = {}      # time -> (lo,hi) ESET range to show, or None=hide
    elset_tags = meta.get("elset_tags", {})        # elset name -> int value
    if (cath_name and args.cath_drop.strip()
            and "ESET" in set(meta.get("cell_fields", [])) and elset_tags):
        steps_order = list(meta.get("steps", []))

        def _sidx(s):
            return steps_order.index(s) if s in steps_order else 10 ** 6

        val_last = {}           # ESET value -> last step index it stays visible
        for tok in args.cath_drop.split(","):
            tok = tok.strip()
            if ":" in tok:
                nm_, st_ = tok.split(":", 1)
                if nm_.strip() in elset_tags:
                    val_last[int(elset_tags[nm_.strip()])] = _sidx(st_.strip())
        t2s = {}
        for f in meta.get("frames", []):
            t2s[round(f["time"], 12)] = _sidx(f.get("step"))
        for t in times:
            vis = [v for v, last in val_last.items() if t2s.get(round(t, 12), 0) <= last]
            cath_visible_by_t[t] = (min(vis) - 0.5, max(vis) + 0.5) if vis else None
        try:
            cath_thr = Threshold(Input=sources[cath_name])
            _set_threshold(cath_thr, "ESET", -0.5, 1e9)
            if cath_name in full_disp:
                Hide(sources[cath_name], view)
            cd = Show(cath_thr, view)
            cd.Representation = "Surface"
            _color_solid(cd, STYLE["cath"]["color"], STYLE["cath"]["opacity"])
            print("  catheter ESET drop schedule (value->last step idx): %s" % val_last)
        except Exception as _e:
            sys.stderr.write("  [warn] catheter ESET threshold failed: %s\n" % _e)
            cath_thr = None

    # ---- build clips for the reveal stops (aorta + stent) ----
    clip_disp = {}
    if stops and wall_name:
        t_last = max(stops.keys())
        origin, normal = _clip_plane_from_bounds(sources[wall_name], t_last)
        for nm in (wall_name, stent_name):
            if nm is None:
                continue
            try:
                cl = Clip(Input=sources[nm])
                cl.ClipType = "Plane"
                cl.ClipType.Origin = origin
                cl.ClipType.Normal = normal
                try:
                    # keep the half AWAY from the camera so the cut interior
                    # faces the viewer; --flip-view swaps the camera side too
                    cl.Invert = int(args.clip_invert) ^ (1 if args.flip_view else 0)
                except Exception:
                    pass
                d = Show(cl, view)
                d.Representation = "Surface"
                if nm == wall_name and aorta_field:
                    # translucent wall + flap (same instance) so the stent
                    # apposing inside stays visible, keeping the RF colour code
                    ColorBy(d, ("POINTS", aorta_field)); d.Opacity = 0.5
                    d.SetScalarBarVisibility(view, True)
                elif nm == stent_name and stent_field:
                    ColorBy(d, ("POINTS", stent_field)); d.Opacity = 1.0
                    d.SetScalarBarVisibility(view, True)
                else:
                    rgb = STYLE.get(roles[nm], {}).get("color", (0.7, 0.7, 0.7))
                    _color_solid(d, rgb, 1.0)
                Hide(cl, view)
                clip_disp[nm] = (cl, d)
            except Exception as e:
                sys.stderr.write("  [warn] clip on %s failed: %s\n" % (nm, e))
        if not clip_disp:
            stops = {}

    # ---- camera ----  (auto = anatomical framing from the aorta PCA)
    scene.AnimationTime = times[-1]         # frame on the deployed geometry
    Render(view)
    _frame_camera(view, args, sources.get(wall_name), times[-1])
    scene.AnimationTime = times[0]
    Render(view)

    # ---- render frames ----
    frames_dir = os.path.join(export_dir, "frames")
    if not os.path.isdir(frames_dir):
        os.makedirs(frames_dir)
    for old in glob.glob(os.path.join(frames_dir, "f_*.png")):
        try:
            os.remove(old)
        except Exception:
            pass

    pause_frames = max(1, int(round(args.pause_seconds * args.fps)))
    # slow the deployment down to ~--duration seconds by repeating each frame
    hold = max(1, int(round(args.duration * args.fps / max(1, len(times)))))
    fidx = [0]

    def _save():
        p = os.path.join(frames_dir, "f_%05d.png" % fidx[0])
        SaveScreenshot(p, view, ImageResolution=[w, h])
        fidx[0] += 1
        return p

    def _save_hold(n):
        p = _save()
        for _ in range(max(0, n - 1)):
            dst = os.path.join(frames_dir, "f_%05d.png" % fidx[0])
            try:
                shutil.copyfile(p, dst)
            except Exception:
                SaveScreenshot(dst, view, ImageResolution=[w, h])
            fidx[0] += 1

    print("Rendering %d timesteps x%d hold (+ %d stop(s) x %.1fs) -> ~%.0fs..."
          % (len(times), hold, len(stops), args.pause_seconds,
             (len(times) * hold + len(stops) * pause_frames) / float(args.fps)))
    for t in times:
        # normal frame: full parts visible, clips hidden
        scene.AnimationTime = t
        if cath_thr is not None:
            rng = cath_visible_by_t.get(t)
            if rng is None:
                Hide(cath_thr, view)
            else:
                Show(cath_thr, view)
                _set_threshold(cath_thr, "ESET", rng[0], rng[1])
        Render(view)
        _save_hold(hold)

        if t in stops:
            print("  stop at %s (t=%g): longitudinal clip" % (stops[t], t))
            cam_state = _save_cam(view)
            # switch to clipped reveal
            for nm in (wall_name, stent_name):
                if nm in full_disp:
                    Hide(sources[nm], view)
                if nm in clip_disp:
                    Show(clip_disp[nm][0], view)
            # hide the catheter during the stop so it does not occlude the cut
            if cath_thr is not None:
                Hide(cath_thr, view)
            if cath_name in full_disp:
                Hide(sources[cath_name], view)
            dspin = args.reveal_spin / float(pause_frames)
            for _k in range(pause_frames):
                try:
                    view.GetActiveCamera().Azimuth(dspin)
                except Exception:
                    pass
                Render(view)
                _save()
            # restore full scene
            for nm in (wall_name, stent_name):
                if nm in clip_disp:
                    Hide(clip_disp[nm][0], view)
                if nm in full_disp:
                    Show(sources[nm], view)
            # restore the catheter to its state for this timestep
            if cath_thr is not None:
                rng = cath_visible_by_t.get(t)
                if rng is not None:
                    Show(cath_thr, view)
                    _set_threshold(cath_thr, "ESET", rng[0], rng[1])
            elif cath_name in full_disp:
                Show(sources[cath_name], view)
            _restore_cam(view, cam_state)
            Render(view)

    n_frames = fidx[0]
    print("Wrote %d PNG frames in %s" % (n_frames, frames_dir))

    # ---- assemble with ffmpeg ----
    out = args.out
    if not os.path.isabs(out):
        out = os.path.join(export_dir, out)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:                          # also look next to the ParaView python
        _bindir = os.path.dirname(os.path.abspath(sys.executable))
        for _c in (os.path.join(_bindir, "ffmpeg.exe"),
                   os.path.join(_bindir, "ffmpeg")):
            if os.path.isfile(_c):
                ffmpeg = _c; break
    pattern = os.path.join(frames_dir, "f_%05d.png")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-framerate", str(args.fps), "-i", pattern,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out]
        print("ffmpeg: %s" % " ".join(cmd))
        try:
            subprocess.check_call(cmd)
            print("Done: %s" % out)
            if not args.keep_frames:
                for f in glob.glob(os.path.join(frames_dir, "f_*.png")):
                    try:
                        os.remove(f)
                    except Exception:
                        pass
        except Exception as e:
            sys.stderr.write("  [warn] ffmpeg failed: %s\n" % e)
            print("PNG frames kept in %s" % frames_dir)
    else:
        # no ffmpeg: keep PNGs and drop a ready-to-run .bat next to them
        bat = os.path.join(export_dir, "build_video.bat")
        try:
            with open(bat, "w") as fb:
                fb.write('@echo off\r\nffmpeg -y -framerate %d -i "%s" '
                         '-c:v libx264 -pix_fmt yuv420p -crf 18 "%s"\r\npause\r\n'
                         % (args.fps, pattern, out))
        except Exception:
            pass
        print("ffmpeg NOT found -> the video was NOT assembled.")
        print("  %d PNG frames are in: %s" % (fidx[0], frames_dir))
        print("  Install ffmpeg (e.g. `winget install Gyan.FFmpeg`), then either")
        print("  double-click %s" % bat)
        print("  or run: ffmpeg -framerate %d -i %s "
              "-c:v libx264 -pix_fmt yuv420p -crf 18 %s"
              % (args.fps, pattern, out))


def _set_threshold(th, field, lower, upper):
    """Threshold API differs across ParaView versions; set it defensively."""
    try:
        th.Scalars = ["CELLS", field]
    except Exception:
        pass
    if hasattr(th, "LowerThreshold"):
        th.LowerThreshold = lower
        th.UpperThreshold = upper
    elif hasattr(th, "ThresholdRange"):
        th.ThresholdRange = [lower, upper]


if __name__ == "__main__":
    main(sys.argv[1:])
