#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
user_flap_sections_ideal.py
===========================
Generates a set of IDEALIZED flap sections (synthetic but optimized for
FEM convergence) starting from the vessel geometry and the flap_centerline.

Idea (chosen by the user: "re-derive from the vessel"):
  - membrane direction = ParallelTransportNormals of the flap_centerline
    (smooth, twist-free frame; matches ~97% the real direction of the
    flap tip);
  - the two tips TIP_L/TIP_R are obtained by intersecting that direction with the
    INNER WALL of the vessel (output/aorta_hex.inp, INNER_SURF surface) ->
    the tips are by construction ATTACHED to the vessel;
  - tip trajectories smoothed and constrained to the wall (smooth + reprojection)
    to zero out the twist jumps that prevented convergence;
  - each section is a clean thin LENS (two TL/FL arcs) with thickness
    controlled and constant in the body, closing at the tips.

Output: flap_sections_ideal.vtp in the same format as flap_sections_smooth.vtp
(closed polylines + PointData 'SectionId'), ready for the flap mesher.

Why ideal sections are the DEFAULT (measured on patient case A, same dense loft of the
mesher, R=4): on the real sections 75% of the flap hexes were degenerate
(J<=0) and 92% failed the Abaqus volume check; on the ideal ones 8 hexes, only
on the tip columns (0.45%), which the fail-soft of the flap mesher already
excludes from contact. Tip-to-wall distance <= 0.49 mm, consecutive twist
med/max 2/19 deg (69 deg on the real sections).

Called by case_pipeline.run_preprocess and by the Preprocess tab; standalone:
    python pipeline/user_flap_sections_ideal.py <flap_CL.vtp> <aorta_hex.inp> <out.vtp>

Only numpy (no vtk/scipy): runs identically in the pipeline and in the sandbox.
"""
import re, base64, zlib
import numpy as np
import xml.etree.ElementTree as ET

# The three paths belong to the CASE: case_pipeline.run_preprocess (or the
# Preprocess tab of the GUI) passes them. No default pointing inside the code
# folder.
CFG = dict(
    input_centerline = None,   # <case>/output/geom/flap_CL.vtp
    input_aorta_inp  = None,   # <case>/output/aorta_hex.inp
    output_sections  = None,   # <case>/output/flap_sections_ideal.vtp
    aorta_inner_surface_candidates = ["INNER_SURF","INNERSURFACE","INNER","SURF_INNER","SURF-INNER"],
    aorta_inner_elset_candidates   = ["_INNER_S6","_INNER_S1","EFLAP_INNER","_EFLAP_INNER"],
    aorta_inner_face_id = 6,

    n_sections          = 200,    # number of sections along the centerline
    n_points_section    = 84,     # points per section (even; half per arc)
    flap_thickness_mm   = 2.0,    # thickness (maximum, in the body) of the lens
    thickness_flat_exp  = 6.0,    # >1 = flat profile with rounded ends
    min_chord_mm        = 4.0,    # minimum tip-tip chord (avoids lens pinch)
    aniso_min           = 3.0,    # minimum width/thickness ratio (adaptive thickness)

    # tip extraction from the wall
    slab_half_mm        = 2.0,    # half-thickness of the axial slab of wall nodes
    band_half_mm        = 3.5,    # half-band around the membrane line
    n_avg_tip           = 4,      # average of the most extreme wall nodes -> tip
    # lisciatura
    cl_smooth_win       = 4, cl_smooth_iters = 2,
    r_smooth_win        = 6, r_smooth_iters  = 4,
    wallsmooth_iters    = 5,      # smooth+reprojection iterations constrained to the wall
    tip_smooth_win      = 3,
)

# ───────────────────────── I/O .vtp (pure-python) ─────────────────────────
_VTK_NP = {"Int8":np.int8,"UInt8":np.uint8,"Int16":np.int16,"UInt16":np.uint16,
           "Int32":np.int32,"UInt32":np.uint32,"Int64":np.int64,"UInt64":np.uint64,
           "Float32":np.float32,"Float64":np.float64}

def _dec_inline(text, dtype, htype_s, comp):
    text="".join(text.split()); htype=np.uint64 if htype_s=="UInt64" else np.uint32
    hs=np.dtype(htype).itemsize
    if not comp:
        raw=base64.b64decode(text); nb=int(np.frombuffer(raw[:hs],htype)[0])
        return np.frombuffer(raw[hs:hs+nb],dtype)
    pre=base64.b64decode(text[:24]); nbl=int(np.frombuffer(pre[:hs],htype)[0])
    hb=(3+nbl)*hs; hb64=((hb+2)//3)*4; header=base64.b64decode(text[:hb64])
    cs=np.frombuffer(header[3*hs:3*hs+nbl*hs],htype); payload=base64.b64decode(text[hb64:])
    out=bytearray(); o=0
    for c in cs:
        c=int(c); out+=zlib.decompress(payload[o:o+c]); o+=c
    return np.frombuffer(bytes(out),dtype)

def read_vtp(path):
    """Pure-python; with fallback to vtk if available."""
    try:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
        r=vtk.vtkXMLPolyDataReader(); r.SetFileName(path); r.Update(); poly=r.GetOutput()
        pts=vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
        pdata={}
        pd=poly.GetPointData()
        for i in range(pd.GetNumberOfArrays()):
            pdata[pd.GetArrayName(i)]=vtk_to_numpy(pd.GetArray(i))
        return dict(points=pts, point_data=pdata)
    except Exception:
        pass
    content=open(path,"rb").read()
    root=ET.fromstring(content); htype=root.get("header_type","UInt32"); comp=root.get("compressor")
    piece=root.find(".//Piece")
    def load(da):
        dt=_VTK_NP[da.get("type")]; fmt=da.get("format","ascii"); nc=int(da.get("NumberOfComponents","1"))
        if fmt=="binary": arr=_dec_inline(da.text,dt,htype,comp)
        else: arr=np.fromstring((da.text or "").strip(),sep=" ",dtype=np.float64).astype(dt)
        return arr.reshape(-1,nc) if nc>1 else arr
    pts=load(piece.find("Points/DataArray")).reshape(-1,3).astype(float)
    pdata={}; pdn=piece.find("PointData")
    if pdn is not None:
        for da in pdn.findall("DataArray"): pdata[da.get("Name")]=load(da)
    return dict(points=pts, point_data=pdata)

def write_vtp_ascii(path, sections, sid_name="SectionId"):
    allp=[]; sid=[]; conn=[]; offs=[]; p0=0
    for s,sec in enumerate(sections):
        n=len(sec)
        for p in sec: allp.append(p); sid.append(s)
        conn+=list(range(p0,p0+n))+[p0]; offs.append(len(conn)); p0+=n
    allp=np.asarray(allp,float)
    with open(path,"w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">\n  <PolyData>\n')
        f.write('    <Piece NumberOfPoints="%d" NumberOfVerts="0" NumberOfLines="%d" NumberOfStrips="0" NumberOfPolys="0">\n'%(len(allp),len(sections)))
        f.write('      <PointData>\n        <DataArray type="Int32" Name="%s" format="ascii">\n          '%sid_name)
        f.write(" ".join(str(int(x)) for x in sid)+"\n        </DataArray>\n      </PointData>\n      <CellData></CellData>\n")
        f.write('      <Points>\n        <DataArray type="Float64" NumberOfComponents="3" format="ascii">\n          ')
        f.write(" ".join("%.8g"%v for v in allp.ravel())+"\n        </DataArray>\n      </Points>\n")
        f.write('      <Lines>\n        <DataArray type="Int64" Name="connectivity" format="ascii">\n          ')
        f.write(" ".join(str(int(x)) for x in conn)+"\n        </DataArray>\n")
        f.write('        <DataArray type="Int64" Name="offsets" format="ascii">\n          ')
        f.write(" ".join(str(int(x)) for x in offs)+"\n        </DataArray>\n      </Lines>\n    </Piece>\n  </PolyData>\n</VTKFile>\n")

# ───────────────────────── aorta wall parser ───────────────────────────
C3D8_FACE_NODES={1:[0,1,2,3],2:[4,5,6,7],3:[0,1,5,4],4:[1,2,6,5],5:[2,3,7,6],6:[3,0,4,7]}
def parse_inner_wall(path, surf_names, elset_names, default_face=6):
    nodes={}; elements={}; elsets={}; surfaces={}
    mode=None; cur=None; gen=False; inline=None; buf=[]
    def flush(buf,gen):
        ids=[]
        for ln in buf:
            p=[x.strip() for x in ln.split(',')]
            if gen and len(p)==3:
                try: a,b,s=int(p[0]),int(p[1]),int(p[2]); ids+=list(range(a,b+1,s))
                except: pass
            else:
                for t in p:
                    if t:
                        try: ids.append(int(t))
                        except: pass
        return ids
    for raw in open(path, encoding='latin-1'):
        line=raw.strip()
        if not line or line.startswith('**'): continue
        if line.startswith('*'):
            if mode=='elset' and cur is not None: elsets.setdefault(cur,[]).extend(flush(buf,gen)); buf=[]
            parts=[p.strip() for p in line.lstrip('*').split(',')]; kw=parts[0].split()[0].lower(); opts={}
            for p in parts[1:]:
                if '=' in p: k,v=p.split('=',1); opts[k.strip().lower()]=v.strip()
                else: opts[p.strip().lower()]=None
            if kw=='node': mode='node'
            elif kw=='element':
                t=opts.get('type','').upper()
                if t.startswith('C3D8'): mode='elem'; inline=opts.get('elset')
                else: mode=None
            elif kw=='elset': mode='elset'; cur=opts.get('elset'); gen=('generate' in opts); buf=[]
            elif kw=='surface': mode='surface'; cur=opts.get('name'); surfaces[cur]=[]
            else: mode=None
            continue
        p=[x.strip() for x in line.split(',')]
        if mode=='node' and len(p)>=4:
            try: nodes[int(p[0])]=np.array([float(p[1]),float(p[2]),float(p[3])])
            except: pass
        elif mode=='elem' and len(p)>=9:
            try:
                eid=int(p[0]); elements[eid]=[int(x) for x in p[1:9]]
                if inline: elsets.setdefault(inline,[]).append(eid)
            except: pass
        elif mode=='elset': buf.append(line)
        elif mode=='surface' and len(p)>=2: surfaces[cur].append((p[0],p[1]))
    if mode=='elset' and cur is not None: elsets.setdefault(cur,[]).extend(flush(buf,gen))
    target=None; face=default_face; su={k.upper():k for k in surfaces if k}
    for c in surf_names:
        if c.upper() in su:
            refs=surfaces[su[c.upper()]]
            if refs:
                target,fl=refs[0]; m=re.match(r'S(\d+)',fl,re.I)
                if m: face=int(m.group(1))
                break
    if target is None:
        eu={k.upper():k for k in elsets if k}
        for c in elset_names:
            if c.upper() in eu:
                target=eu[c.upper()]; m=re.search(r'_S(\d+)',target,re.I)
                if m: face=int(m.group(1))
                break
    fl=C3D8_FACE_NODES[face]; nid=set()
    for eid in elsets.get(target,[]):
        if eid in elements:
            for li in fl: nid.add(elements[eid][li])
    return np.array([nodes[i] for i in nid])

# ───────────────────────── geometry ──────────────────────────
def smooth_poly(P,win,iters):
    P=np.array(P,float)
    for _ in range(iters):
        Q=P.copy()
        for k in range(1,len(P)-1):
            lo=max(0,k-win); hi=min(len(P),k+win+1); Q[k]=P[lo:hi].mean(0)
        P=Q
    return P

def smooth1d(x,win,iters):
    x=np.array(x,float)
    for _ in range(iters):
        q=x.copy()
        for k in range(len(x)):
            lo=max(0,k-win); hi=min(len(x),k+win+1); q[k]=np.nanmean(x[lo:hi])
        x=q
    return x

def build_ideal_sections(cfg=CFG):
    cl=read_vtp(cfg["input_centerline"]); clp=cl["points"]; pdata=cl["point_data"]
    if "ParallelTransportNormals" not in pdata:
        raise RuntimeError("flap_centerline.vtp does not contain ParallelTransportNormals")
    ptn=np.asarray(pdata["ParallelTransportNormals"],float)
    # dedup coincident points
    keep=np.r_[True, np.any(np.diff(clp,axis=0)!=0,axis=1)]; clp=clp[keep]; ptn=ptn[keep]
    inner=parse_inner_wall(cfg["input_aorta_inp"], cfg["aorta_inner_surface_candidates"],
                           cfg["aorta_inner_elset_candidates"], cfg["aorta_inner_face_id"])
    seg=np.linalg.norm(np.diff(clp,axis=0),axis=1); s_cl=np.r_[0,np.cumsum(seg)]; L=s_cl[-1]
    clp_s=smooth_poly(clp,cfg["cl_smooth_win"],cfg["cl_smooth_iters"])
    N=cfg["n_sections"]; s_new=np.linspace(0,L,N); idx=np.searchsorted(s_cl,s_new).clip(1,len(clp)-1)

    def tangent(i,P):
        a=max(i-3,0); b=min(i+3,len(P)-1); t=P[b]-P[a]; return t/np.linalg.norm(t)
    P0=clp_s[idx]
    T=np.array([tangent(i,clp_s) for i in idx])
    U=np.array([ptn[i] for i in idx],float)
    U=U-(np.einsum('ij,ij->i',U,T))[:,None]*T; U/=np.linalg.norm(U,axis=1,keepdims=True)
    W=np.cross(T,U)

    def halfchord(P,u,w,T_,sign):
        d=inner-P; m=np.abs(d@T_)<cfg["slab_half_mm"]; Wn=inner[m]; dd=d[m]
        m2=np.abs(dd@w)<cfg["band_half_mm"]
        if m2.sum()<2: return np.nan
        Wn=Wn[m2]; pu=(Wn-P)@u*sign; o=np.argsort(pu)[::-1]; k=min(cfg["n_avg_tip"],len(o))
        return float(((Wn[o[:k]].mean(0)-P)@u)*sign)
    rR=np.array([halfchord(P0[j],U[j],W[j],T[j],+1) for j in range(N)])
    rL=np.array([halfchord(P0[j],U[j],W[j],T[j],-1) for j in range(N)])
    def fill(x):
        x=x.copy(); ok=~np.isnan(x)
        if ok.sum()>=2: x[~ok]=np.interp(np.where(~ok)[0],np.where(ok)[0],x[ok])
        return x
    rR=smooth1d(fill(rR),cfg["r_smooth_win"],cfg["r_smooth_iters"])
    rL=smooth1d(fill(rL),cfg["r_smooth_win"],cfg["r_smooth_iters"])
    TR=P0+rR[:,None]*U; TL=P0-rL[:,None]*U

    def reproject(Q):
        return np.array([inner[np.argmin(((inner-q)**2).sum(1))] for q in Q])
    for _ in range(cfg["wallsmooth_iters"]):
        TR=reproject(TR); TL=reproject(TL)
        TR=smooth_poly(TR,cfg["tip_smooth_win"],1); TL=smooth_poly(TL,cfg["tip_smooth_win"],1)
    TR=reproject(TR); TL=reproject(TL)
    # minimum chord: FINAL step (no reprojection afterward, so it does not recollapse).
    # The deviation from the wall stays sub-mm and only on the very few short sections.
    ch=np.linalg.norm(TR-TL,axis=1); cmin=cfg["min_chord_mm"]; need=ch<cmin
    if need.any():
        # both tips reprojected onto the SAME wall node -> zero chord: the
        # normalisation gave NaN and the whole section went NaN (patient case A,
        # 2026-09-18, 88/200 sections). Fall back to the membrane direction.
        mid=0.5*(TR+TL); ax=(TR-TL); nax=np.linalg.norm(ax,axis=1,keepdims=True)
        ax=np.where(nax>1e-9, ax/np.maximum(nax,1e-12), U)
        TR[need]=mid[need]+0.5*cmin*ax[need]; TL[need]=mid[need]-0.5*cmin*ax[need]

    # ── per-section lens construction ──
    npts=cfg["n_points_section"]; half=npts//2
    h_max=cfg["flap_thickness_mm"]; pexp=cfg["thickness_flat_exp"]
    aniso_min=cfg.get("aniso_min",3.0)
    tau=np.linspace(0.0,1.0,half)
    base_prof=np.sqrt(np.clip(1.0-np.abs(2*tau-1.0)**pexp,0.0,1.0))  # flat at the center, ->0 at the tips
    sections=[]
    for j in range(N):
        tl=TL[j]; tr=TR[j]; a=tr-tl; Lc=np.linalg.norm(a)
        h_j=min(h_max, Lc/aniso_min)   # adaptive thickness: keeps aniso>=aniso_min
        hprofile=h_j*base_prof
        a_hat=a/Lc
        # thickness axis: in-plane, orthogonal to the chord
        t_loc=T[j] - (T[j]@a_hat)*a_hat
        if np.linalg.norm(t_loc)<1e-6: t_loc=T[j]
        nth=np.cross(t_loc/np.linalg.norm(t_loc), a_hat); nth/=np.linalg.norm(nth)
        mid=tl[None,:]+tau[:,None]*a[None,:]                  # midline (straight chord)
        side_A=mid+0.5*hprofile[:,None]*nth[None,:]           # TL arc  (tau 0->1)
        side_B=mid-0.5*hprofile[:,None]*nth[None,:]           # FL arc  (tau 1->0)
        loop=np.vstack([side_A, side_B[::-1]])                # closed, tip only once
        sections.append(loop)
    return sections, dict(TL=TL,TR=TR,inner=inner,clp=clp,L=L,P0=P0,T=T,U=U)

def main(argv=None):
    import argparse
    ap=argparse.ArgumentParser(description="Ideal flap sections")
    ap.add_argument("flap_centerline"); ap.add_argument("aorta_hex_inp")
    ap.add_argument("output_vtp")
    ap.add_argument("--thickness", type=float, default=CFG["flap_thickness_mm"])
    a=ap.parse_args(argv)
    cfg=dict(CFG, input_centerline=a.flap_centerline,
             input_aorta_inp=a.aorta_hex_inp, output_sections=a.output_vtp,
             flap_thickness_mm=a.thickness)
    print("[1] centerline:", cfg["input_centerline"])
    print("[2] vessel wall:", cfg["input_aorta_inp"])
    secs, info = build_ideal_sections(cfg)
    write_vtp_ascii(cfg["output_sections"], secs)
    print("[3] wrote %d sections x %d points -> %s"%(len(secs),len(secs[0]),cfg["output_sections"]))
    return secs, info

if __name__=="__main__":
    main()
