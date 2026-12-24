"""
Post-processing of the VMTK sections: Fourier smoothing + uniform resampling.
Runs from PypePad or from python in the VMTK env:
    pypepad
    > exec(open('sections_postprocess.py').read())
or:
    python sections_postprocess.py
"""

import numpy as np
import vtk

CFG = dict(
    input_sections        = "ALL_section_raw.vtp",
    output_sections       = "ALL_sections_smooth.vtp",
    target_n_sections     = 200,
    n_points_per_section  = 84,
    fourier_modes         = 1,
    min_section_points    = 12,
)


def read_polydata_vtp(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()

def write_polydata_vtp(poly, path):
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(poly)
    w.SetDataModeToBinary()
    w.Write()

def section_polydata_to_arrays(poly, min_pts=12):
    out = []
    for ci in range(poly.GetNumberOfCells()):
        cell = poly.GetCell(ci)
        n = cell.GetNumberOfPoints()
        if n < min_pts:
            continue
        pts = np.array([poly.GetPoint(cell.GetPointId(j)) for j in range(n)])
        if np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        per = np.linalg.norm(np.diff(np.vstack([pts, pts[0:1]]), axis=0), axis=1).sum()
        if per < 1e-3:
            continue
        out.append(pts)
    return out

def resample_closed_uniform(pts, n_target):
    closed = np.vstack([pts, pts[0:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    s_new = np.linspace(0.0, L, n_target, endpoint=False)
    new = np.empty((n_target, 3))
    for k, sk in enumerate(s_new):
        j = min(max(np.searchsorted(s, sk, side='right') - 1, 0), len(seg) - 1)
        t = (sk - s[j]) / max(seg[j], 1e-12)
        new[k] = (1 - t) * closed[j] + t * closed[j + 1]
    return new

def fourier_smooth_closed(pts, n_modes):
    F = np.fft.rfft(pts, axis=0)
    if n_modes + 1 < F.shape[0]:
        F[n_modes + 1:] = 0
    return np.fft.irfft(F, n=len(pts), axis=0)

def build_sections_polydata(arrays):
    points = vtk.vtkPoints()
    cells  = vtk.vtkCellArray()
    sid_arr = vtk.vtkIntArray(); sid_arr.SetName("SectionId")
    offset = 0
    for sid, pts in enumerate(arrays):
        n = len(pts)
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(n + 1)
        for i, p in enumerate(pts):
            points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
            line.GetPointIds().SetId(i, offset + i)
            sid_arr.InsertNextValue(sid)
        line.GetPointIds().SetId(n, offset)
        cells.InsertNextCell(line)
        offset += n
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(cells)
    poly.GetPointData().AddArray(sid_arr)
    return poly


def main():
    print(f"[1] Reading raw sections: {CFG['input_sections']}")
    poly = read_polydata_vtp(CFG['input_sections'])
    raw = section_polydata_to_arrays(poly, CFG['min_section_points'])
    print(f"     {len(raw)} valid sections")

    if CFG['target_n_sections'] and len(raw) > CFG['target_n_sections']:
        idx = np.linspace(0, len(raw) - 1, CFG['target_n_sections']).astype(int)
        raw = [raw[i] for i in idx]
        print(f"     subsampled to {len(raw)} sections")

    print(f"[2] Fourier ({CFG['fourier_modes']} modes) + resample to {CFG['n_points_per_section']} points")
    cleaned = []
    for pts in raw:
        dense  = resample_closed_uniform(pts, max(4 * CFG['n_points_per_section'], 256))
        smooth = fourier_smooth_closed(dense, CFG['fourier_modes'])
        final  = resample_closed_uniform(smooth, CFG['n_points_per_section'])
        cleaned.append(final)

    print(f"[3] Saving: {CFG['output_sections']}")
    write_polydata_vtp(build_sections_polydata(cleaned), CFG['output_sections'])
    print(f"\n✔ Done. {len(cleaned)} sections × {CFG['n_points_per_section']} pt.")


if __name__ == "__main__":
    main()