"""
╔══════════════════════════════════════════════════════════════╗
║   PointCloud Studio  v7.0  —  Plotly WebGL optimisé          ║
║   uirevision · scène fluide · modes couleur dynamiques        ║
╚══════════════════════════════════════════════════════════════╝
  python server.py  →  http://localhost:7860
"""

import struct, os, time
import numpy as np
import gradio as gr
import plotly.graph_objects as go
from pathlib import Path
from typing import Dict, Any, List

try:
    import laspy
    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False


# ╔══════════════════════════════════════════════════════════════╗
# ║                        PARSEURS                               ║
# ╚══════════════════════════════════════════════════════════════╝

def parse_las(filepath: str, max_pts: int = 2_000_000) -> Dict[str, Any]:
    if not HAS_LASPY:
        return _parse_las_fallback(filepath, max_pts)
    try:
        las   = laspy.read(filepath)
        total = len(las.x)
        idx   = np.random.choice(total, min(total, max_pts), replace=False)
        idx.sort()
        x = np.array(las.x)[idx]; y = np.array(las.y)[idx]; z = np.array(las.z)[idx]
        colors = intensity = classification = return_num = None
        try:
            r = np.array(las.red)[idx].astype(np.float32)   / 65535.0
            g = np.array(las.green)[idx].astype(np.float32) / 65535.0
            b = np.array(las.blue)[idx].astype(np.float32)  / 65535.0
            if r.max() > 0 or g.max() > 0 or b.max() > 0:
                colors = np.column_stack([r, g, b])
        except: pass
        try:
            iv = np.array(las.intensity)[idx].astype(np.float32)
            intensity = iv / iv.max() if iv.max() > 0 else None
        except: pass
        try:
            cl = np.array(las.classification)[idx].astype(np.int32)
            if cl.max() > 0: classification = cl
        except: pass
        try:
            rn = np.array(las.return_number)[idx].astype(np.int32)
            if rn.max() > 0: return_num = rn
        except: pass
        pts = np.column_stack([x, y, z])
        meta = {}
        try:
            meta = {"version": f"{las.header.version_major}.{las.header.version_minor}",
                    "point_format": int(las.header.point_format.id),
                    "scale": list(las.header.scales), "offset": list(las.header.offsets)}
        except: pass
        return _pack(filepath, "LAS", total, pts, colors, intensity, classification, return_num, meta=meta)
    except Exception as e:
        raise ValueError(f"Erreur LAS : {e}")


def _parse_las_fallback(filepath: str, max_pts: int) -> Dict[str, Any]:
    with open(filepath, "rb") as f: raw = f.read()
    if raw[:4] != b"LASF": raise ValueError("Signature LASF introuvable")
    offset  = struct.unpack_from("<I", raw, 96)[0]
    n_total = struct.unpack_from("<I", raw, 107)[0]
    rec_len = struct.unpack_from("<H", raw, 105)[0]
    sx=struct.unpack_from("<d",raw,131)[0]; sy=struct.unpack_from("<d",raw,139)[0]; sz=struct.unpack_from("<d",raw,147)[0]
    ox=struct.unpack_from("<d",raw,155)[0]; oy=struct.unpack_from("<d",raw,163)[0]; oz=struct.unpack_from("<d",raw,171)[0]
    n=min(n_total,max_pts); blob=raw[offset:offset+n*rec_len]
    xs,ys,zs,ints=[],[],[],[]
    for i in range(n):
        b=i*rec_len
        xs.append(struct.unpack_from("<i",blob,b)[0]*sx+ox)
        ys.append(struct.unpack_from("<i",blob,b+4)[0]*sy+oy)
        zs.append(struct.unpack_from("<i",blob,b+8)[0]*sz+oz)
        ints.append(struct.unpack_from("<H",blob,b+12)[0])
    iv=np.array(ints,dtype=np.float32)
    pts=np.column_stack([np.array(xs),np.array(ys),np.array(zs)])
    return _pack(filepath,"LAS (fallback)",n_total,pts,None,iv/iv.max() if iv.max()>0 else None,None,None)


def parse_pcd(filepath: str, max_pts: int = 2_000_000) -> Dict[str, Any]:
    with open(filepath,"rb") as f: raw=f.read()
    header,fields,size,ftype,data_start={},{},{},{},0
    fields,size,ftype=[],[],[]
    lines=raw.split(b"\n")
    for i,line in enumerate(lines):
        s=line.decode("utf-8",errors="ignore").strip()
        if not s or s.startswith("#"): continue
        parts=s.split(); k=parts[0].upper()
        if k=="FIELDS": fields=parts[1:]
        elif k=="SIZE": size=[int(v) for v in parts[1:]]
        elif k=="TYPE": ftype=parts[1:]
        elif k=="POINTS": header["points"]=int(parts[1])
        elif k=="DATA":
            header["data"]=parts[1].lower()
            data_start=sum(len(l)+1 for l in lines[:i+1]); break
    total=header.get("points",0); fmt=header.get("data","ascii")
    xi=fields.index("x") if "x" in fields else 0
    yi=fields.index("y") if "y" in fields else 1
    zi=fields.index("z") if "z" in fields else 2
    has_rgb="rgb" in fields or "rgba" in fields
    has_i="intensity" in fields or "i" in fields
    if fmt=="ascii":
        text=raw[data_start:].decode("utf-8",errors="ignore"); rows=[]
        for ln in text.strip().split("\n"):
            p=ln.strip().split()
            if p and len(p)>=3: rows.append([float(v) for v in p])
            if len(rows)>=max_pts: break
        arr=np.array(rows,dtype=np.float32)
        if arr.ndim<2 or arr.shape[0]==0: raise ValueError("PCD vide")
        x,y,z=arr[:,xi],arr[:,yi],arr[:,zi]; colors=intensity=None
        if has_rgb:
            ri=fields.index("rgb") if "rgb" in fields else fields.index("rgba")
            packed=arr[:,ri].astype(np.int32)
            c=np.column_stack([((packed>>16)&0xFF)/255.0,((packed>>8)&0xFF)/255.0,(packed&0xFF)/255.0]).astype(np.float32)
            if c.max()>0: colors=c
        if has_i:
            ii=fields.index("intensity") if "intensity" in fields else fields.index("i")
            iv=arr[:,ii]; intensity=iv/iv.max() if iv.max()>0 else None
    elif fmt=="binary":
        blob=raw[data_start:]; fmt_str="<"; total_sz=0
        for ft,fs in zip(ftype,size):
            ft=ft.decode() if isinstance(ft,bytes) else ft; fs=int(fs)
            fmt_str+=("f" if ft=="F" else "I") if fs==4 else ("d" if fs==8 else "B"); total_sz+=fs
        n=min(total,max_pts); rows=[]
        for i in range(n):
            s2,e2=i*total_sz,(i+1)*total_sz
            if e2>len(blob): break
            rows.append(list(struct.unpack_from(fmt_str,blob,s2)))
        arr=np.array(rows,dtype=np.float32); x,y,z=arr[:,xi],arr[:,yi],arr[:,zi]
        colors=intensity=None
        if has_i:
            ii=fields.index("intensity") if "intensity" in fields else fields.index("i")
            iv=arr[:,ii]; intensity=iv/iv.max() if iv.max()>0 else None
    else:
        raise ValueError(f"Format PCD non supporté: {fmt}")
    pts=np.column_stack([x,y,z]); valid=np.isfinite(pts).all(axis=1); pts=pts[valid]
    if colors is not None: colors=colors[valid]
    if intensity is not None: intensity=intensity[valid]
    meta={"fields":[f.decode() if isinstance(f,bytes) else f for f in fields],"data_format":fmt}
    return _pack(filepath,f"PCD ({fmt})",total,pts,colors,intensity,None,None,meta=meta)


def parse_txt(filepath: str) -> Dict[str, Any]:
    pts,labels=[],[]
    with open(filepath,"r",encoding="utf-8",errors="ignore") as f:
        for i,line in enumerate(f):
            line=line.strip()
            if not line or line.startswith(("#","//")): continue
            p=line.split()
            if len(p)>=3:
                try:
                    x,y,z=float(p[0]),float(p[1]),float(p[2])
                    pts.append([x,y,z]); labels.append(p[3] if len(p)>3 else f"CP_{i+1}")
                except ValueError:
                    try:
                        lbl=p[0]; x,y,z=float(p[1]),float(p[2]),float(p[3])
                        pts.append([x,y,z]); labels.append(lbl)
                    except: continue
    if not pts: raise ValueError("Aucun point valide")
    arr=np.array(pts)
    d=_pack(filepath,"Control Points",len(pts),arr,
            np.tile([1.0,0.2,0.2],(len(pts),1)),None,None,None)
    d["labels"]=labels; d["is_control_points"]=True
    return d


def _pack(filepath,fmt,total,pts,colors,intensity,classification,return_num,meta=None):
    x,y,z=pts[:,0],pts[:,1],pts[:,2]
    bbox={"min":[float(x.min()),float(y.min()),float(z.min())],
          "max":[float(x.max()),float(y.max()),float(z.max())],
          "center":[float(x.mean()),float(y.mean()),float(z.mean())]}
    d={"source":str(filepath),"format":fmt,"total_points":int(total),"loaded_points":len(pts),
       "points":pts,"bbox":bbox,
       "has_colors":colors is not None,"has_intensity":intensity is not None,
       "has_classification":classification is not None,"has_return":return_num is not None,
       "metadata":meta or {},"is_control_points":False}
    if colors is not None: d["colors"]=colors
    if intensity is not None: d["intensity"]=intensity
    if classification is not None: d["classification"]=classification
    if return_num is not None: d["return_number"]=return_num
    return d


def load_file(filepath: str, max_pts: int = 2_000_000) -> Dict[str, Any]:
    ext=Path(filepath).suffix.lower(); t0=time.time()
    if ext in (".las",".laz"): d=parse_las(filepath,max_pts)
    elif ext==".pcd": d=parse_pcd(filepath,max_pts)
    elif ext in (".txt",".xyz",".csv",".asc"): d=parse_txt(filepath)
    else: raise ValueError(f"Format non supporté: {ext}")
    d["load_time_ms"]=round((time.time()-t0)*1000,1)
    d["statistics"]=_stats(d["points"])
    return d


def _stats(pts):
    a=np.asarray(pts)
    if len(a)==0: return {}
    x,y,z=a[:,0],a[:,1],a[:,2]
    vol=float((x.max()-x.min())*(y.max()-y.min())*(z.max()-z.min()))
    return {"count":len(a),
            "centroid":[float(x.mean()),float(y.mean()),float(z.mean())],
            "std":[float(x.std()),float(y.std()),float(z.std())],
            "density_pts_per_m3":float(len(a)/vol) if vol>0 else 0,
            "z_percentiles":{"p5":float(np.percentile(z,5)),"p25":float(np.percentile(z,25)),
                             "median":float(np.median(z)),"p75":float(np.percentile(z,75)),
                             "p95":float(np.percentile(z,95))}}


# ╔══════════════════════════════════════════════════════════════╗
# ║          COULEURS — calculées une seule fois côté Python      ║
# ╚══════════════════════════════════════════════════════════════╝

CLS_MAP = {
    0:(128,128,128),1:(204,128,51),2:(128,82,31),3:(51,184,51),4:(26,148,26),
    5:(0,115,0),6:(255,51,51),7:(217,217,0),8:(128,128,255),9:(0,128,255),11:(255,128,0)
}

PALETTES = {
    "Élévation Z":  "viridis",
    "Plasma":       "plasma",
    "Inferno":      "inferno",
    "Magma":        "magma",
    "Turbo":        "turbo",
    "Jet":          "jet",
    "Arc-en-ciel":  "rainbow",
    "Gris":         "gray",
}

def available_modes(data: Dict[str, Any]) -> List[str]:
    modes = []
    if data.get("has_colors"):         modes.append("🎨 RGB")
    if data.get("has_intensity"):      modes.append("⚡ Intensité")
    if data.get("has_classification"): modes.append("🏷 Classification")
    if data.get("has_return"):         modes.append("↩ Retour")
    modes += list(PALETTES.keys())
    return modes

def default_mode(data: Dict[str, Any]) -> str:
    if data.get("has_colors"):    return "🎨 RGB"
    if data.get("has_intensity"): return "⚡ Intensité"
    return "Élévation Z"

def compute_colors(data: Dict[str, Any], mode: str, ds: int = 1) -> list:
    """Retourne une liste de strings hex '#rrggbb' ou un array pour colorscale."""
    pts = np.asarray(data["points"])
    if ds > 1: pts = pts[::ds]
    n = len(pts)

    if mode == "🎨 RGB" and data.get("has_colors"):
        c = np.asarray(data["colors"])
        if ds > 1: c = c[::ds]
        r = (c[:,0]*255).clip(0,255).astype(int)
        g = (c[:,1]*255).clip(0,255).astype(int)
        b = (c[:,2]*255).clip(0,255).astype(int)
        return [f"#{ri:02x}{gi:02x}{bi:02x}" for ri,gi,bi in zip(r,g,b)]

    if mode == "⚡ Intensité" and data.get("has_intensity"):
        iv = np.asarray(data["intensity"])
        if ds > 1: iv = iv[::ds]
        return ("intensity", iv)

    if mode == "🏷 Classification" and data.get("has_classification"):
        cl = np.asarray(data["classification"])
        if ds > 1: cl = cl[::ds]
        c = [CLS_MAP.get(int(v),(128,128,128)) for v in cl]
        return [f"#{r:02x}{g:02x}{b:02x}" for r,g,b in c]

    if mode == "↩ Retour" and data.get("has_return"):
        rn = np.asarray(data["return_number"])
        if ds > 1: rn = rn[::ds]
        return ("return", rn)

    # Palette Z
    csc = PALETTES.get(mode, "viridis")
    z = pts[:,2]
    return ("z_palette", z, csc)


# ╔══════════════════════════════════════════════════════════════╗
# ║     VISUALISATION 3D — Plotly Scatter3d optimisé             ║
# ║  • uirevision fixe → caméra préservée entre updates          ║
# ║  • grille + axes XYZ style Blender via traces Lines          ║
# ║  • downsample intelligent pour fluidité                       ║
# ╔══════════════════════════════════════════════════════════════╗

BG = "#07070f"

def _colorbar(label: str) -> dict:
    return dict(title=label, thickness=10, len=0.45,
                tickfont=dict(color="#555", size=10),
                bordercolor="#1a1a30", borderwidth=1)

def _grid_traces(pts: np.ndarray) -> List:
    x,y,z = pts[:,0],pts[:,1],pts[:,2]
    xmn,xmx = float(x.min()),float(x.max())
    ymn,ymx = float(y.min()),float(y.max())
    zfl = float(z.min()) - (float(z.max())-float(z.min()))*0.04
    mx = max(xmx-xmn, ymx-ymn)
    mg = mx*0.06
    xmn-=mg; xmx+=mg; ymn-=mg; ymx+=mg

    gx,gy,gz=[],[],[]
    for v in np.linspace(ymn,ymx,15):
        gx+=[xmn,xmx,None]; gy+=[v,v,None]; gz+=[zfl,zfl,None]
    for v in np.linspace(xmn,xmx,15):
        gx+=[v,v,None]; gy+=[ymn,ymx,None]; gz+=[zfl,zfl,None]

    grid=go.Scatter3d(x=gx,y=gy,z=gz,mode="lines",
        line=dict(color="rgba(40,40,80,0.5)",width=1),
        hoverinfo="skip",showlegend=False,name="grille")

    # Axes XYZ colorés style Blender
    cx,cy = float(x.mean()),float(y.mean())
    ar = mx*0.12
    def axline(p1,p2,col,nm):
        return go.Scatter3d(x=[p1[0],p2[0]],y=[p1[1],p2[1]],z=[p1[2],p2[2]],
            mode="lines+text",line=dict(color=col,width=5),
            text=["",nm],textfont=dict(color=col,size=12),textposition="top center",
            hoverinfo="skip",showlegend=False)

    ax_x=axline([cx,cy,zfl],[cx+ar,cy,zfl],"#e05050","X")
    ax_y=axline([cx,cy,zfl],[cx,cy+ar,zfl],"#50c878","Y")
    ax_z=axline([cx,cy,zfl],[cx,cy,zfl+ar],"#5080e0","Z")

    return [grid, ax_x, ax_y, ax_z]


def make_3d(data: Dict[str, Any], mode: str, pt_size: float,
            opacity: float, show_grid: bool, show_axes: bool,
            show_bbox: bool, ds: int) -> go.Figure:

    pts = np.asarray(data["points"])
    ds = max(1, int(ds))
    sub = pts[::ds]
    x,y,z = sub[:,0], sub[:,1], sub[:,2]
    n = len(sub)

    # ── Marker ────────────────────────────────────────────────
    mk = dict(size=pt_size, opacity=opacity, sizemode="diameter")
    col_result = compute_colors(data, mode, ds)

    if isinstance(col_result, list):
        # Couleurs hex directes
        mk["color"] = col_result
    elif col_result[0] == "intensity":
        mk.update(color=col_result[1], colorscale="plasma",
                  showscale=True, colorbar=_colorbar("Intensité"),
                  cmin=0, cmax=1)
    elif col_result[0] == "return":
        rv = col_result[1].astype(float)
        mk.update(color=rv, colorscale="viridis",
                  showscale=True, colorbar=_colorbar("Retour"))
    else:  # z_palette
        _, zv, csc = col_result
        mk.update(color=zv, colorscale=csc,
                  showscale=True, colorbar=_colorbar("Z"))

    # ── Traces ─────────────────────────────────────────────────
    traces: list = []
    all_pts = np.asarray(data["points"])

    if show_grid:
        traces += _grid_traces(all_pts)

    cloud = go.Scatter3d(
        x=x, y=y, z=z, mode="markers", marker=mk,
        name=f"{n:,} pts",
        hovertemplate="X:%{x:.2f}  Y:%{y:.2f}  Z:%{z:.2f}<extra></extra>",
    )
    traces.append(cloud)

    # GCP
    if data.get("is_control_points") and data.get("labels"):
        cloud.update(
            marker=dict(size=9,color="#ff2244",symbol="diamond",
                        line=dict(color="white",width=1)),
            text=data["labels"],
            hovertemplate="<b>%{text}</b><br>X:%{x:.3f} Y:%{y:.3f} Z:%{z:.3f}<extra></extra>",
        )

    # Bounding box
    if show_bbox:
        mn,mx2=data["bbox"]["min"],data["bbox"]["max"]
        e=[mn,mx2]
        segs=[]
        for i in range(2):
            for j in range(2):
                segs+=[[e[i][0],e[j][1],e[0][2]],[e[i][0],e[j][1],e[1][2]],None]
                segs+=[[e[i][0],e[0][1],e[j][2]],[e[i][0],e[1][1],e[j][2]],None]
                segs+=[[e[0][0],e[i][1],e[j][2]],[e[1][0],e[i][1],e[j][2]],None]
        bx=[s[0] if s else None for s in segs]
        by=[s[1] if s else None for s in segs]
        bz=[s[2] if s else None for s in segs]
        traces.append(go.Scatter3d(x=bx,y=by,z=bz,mode="lines",
            line=dict(color="#00ffd4",width=1,dash="dot"),
            hoverinfo="skip",showlegend=False,name="emprise"))

    # ── Layout ─────────────────────────────────────────────────
    ax_cfg = dict(
        showgrid=show_axes, showticklabels=show_axes, showline=show_axes,
        zeroline=False, backgroundcolor=BG,
        gridcolor="rgba(40,40,70,0.4)", color="#2a2a45",
    )
    fig = go.Figure(traces)
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis=dict(**ax_cfg, title="X"),
            yaxis=dict(**ax_cfg, title="Y"),
            zaxis=dict(**ax_cfg, title="Z"),
            bgcolor=BG,
            aspectmode="data",
            camera=dict(eye=dict(x=1.4,y=1.4,z=0.7), up=dict(x=0,y=0,z=1)),
        ),
        legend=dict(font=dict(color="#555",size=10),
                    bgcolor="rgba(0,0,0,0.4)",bordercolor="#1c1c38",borderwidth=1),
        font=dict(family="'IBM Plex Mono',monospace",color="#777"),
        title=dict(
            text=f"<b style='color:#bbb'>{Path(data['source']).name}</b>"
                 f"<span style='color:#333'>  ·  {n:,} pts  ·  {data.get('format','?')}</span>",
            font=dict(size=12,color="#bbb"), x=0.01),
        # ← CLÉ : uirevision constant = caméra JAMAIS réinitialisée
        uirevision="cloud_camera_lock",
    )
    return fig


# ╔══════════════════════════════════════════════════════════════╗
# ║                    ANALYTIQUES 2D                             ║
# ╚══════════════════════════════════════════════════════════════╝

def _ly2d(title):
    return dict(paper_bgcolor="#07070f",plot_bgcolor="#07070f",
                margin=dict(l=45,r=20,t=38,b=42),
                title=dict(text=title,font=dict(size=12,color="#aaa")),
                font=dict(family="'IBM Plex Mono',monospace",color="#666",size=11))

def make_histogram(data, attr) -> go.Figure:
    pts=np.asarray(data["points"])
    cfg={"Z (Élévation)":(pts[:,2],"Z","#00d4ff"),
         "X":(pts[:,0],"X","#ff5555"),
         "Y":(pts[:,1],"Y","#55ff88"),
         "Intensité":(np.asarray(data["intensity"]) if data.get("has_intensity") else pts[:,2],"I","#ffcc00"),
         "Classification":(np.asarray(data["classification"]) if data.get("has_classification") else pts[:,2],"CLS","#cc66ff")}
    vals,label,color=cfg.get(attr,(pts[:,2],"Z","#00d4ff"))
    fig=go.Figure(go.Histogram(x=vals,nbinsx=120,
        marker=dict(color=color,opacity=.85,line=dict(color="#040408",width=.3))))
    ly=_ly2d(f"Distribution — {label}")
    ly.update(xaxis=dict(title=label,color="#444",gridcolor="#0f0f20"),
              yaxis=dict(title="N",color="#444",gridcolor="#0f0f20"),bargap=.03)
    fig.update_layout(**ly)
    return fig

def make_projection(data, proj) -> go.Figure:
    pts=np.asarray(data["points"]); n=min(len(pts),400_000)
    idx=np.random.choice(len(pts),n,replace=False); s=pts[idx]
    cfg={"XY — Vue du dessus":(s[:,0],s[:,1],"X","Y"),
         "XZ — Vue de face":(s[:,0],s[:,2],"X","Z"),
         "YZ — Vue de côté":(s[:,1],s[:,2],"Y","Z")}
    a,b,an,bn=cfg.get(proj,(s[:,0],s[:,1],"X","Y"))
    fig=go.Figure(go.Scattergl(x=a,y=b,mode="markers",
        marker=dict(size=1.2,color=s[:,2],colorscale="viridis",opacity=.6,
                    showscale=True,colorbar=dict(title="Z",thickness=8,len=.5,tickfont=dict(color="#444"))),
        hovertemplate=f"{an}:%{{x:.2f}} {bn}:%{{y:.2f}}<extra></extra>"))
    ly=_ly2d(f"Projection — {proj}")
    ly.update(xaxis=dict(title=an,color="#444",gridcolor="#0f0f20",scaleanchor="y"),
              yaxis=dict(title=bn,color="#444",gridcolor="#0f0f20"))
    fig.update_layout(**ly)
    return fig

def make_compare_fig(d1,d2,p1,p2) -> go.Figure:
    def sub(d,n): pts=np.asarray(d["points"]); idx=np.random.choice(len(pts),min(len(pts),n),replace=False); return pts[idx]
    s1=sub(d1,200_000); s2=sub(d2,200_000)
    fig=go.Figure([
        go.Scattergl(x=s1[:,0],y=s1[:,1],mode="markers",
            marker=dict(size=1.0,color="#00d4ff",opacity=.45),name=Path(p1).name),
        go.Scattergl(x=s2[:,0],y=s2[:,1],mode="markers",
            marker=dict(size=1.0,color="#ff4466",opacity=.45),name=Path(p2).name)
    ])
    ly=_ly2d("Comparaison — Vue XY")
    ly.update(xaxis=dict(title="X",color="#444",gridcolor="#0f0f20",scaleanchor="y"),
              yaxis=dict(title="Y",color="#444",gridcolor="#0f0f20"),
              legend=dict(font=dict(color="#777"),bgcolor="rgba(0,0,0,.5)",bordercolor="#1c1c38",borderwidth=1))
    fig.update_layout(**ly)
    return fig

def make_gcp_fig(d) -> go.Figure:
    pts=np.asarray(d["points"]); labels=d.get("labels",[])
    ax=dict(showgrid=True,zeroline=False,backgroundcolor="#07070f",
            gridcolor="rgba(40,40,70,0.4)",color="#2a2a45")
    fig=go.Figure(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode="markers+text",
        marker=dict(size=8,color="#ff2244",symbol="diamond",line=dict(color="white",width=1)),
        text=labels,textfont=dict(color="#fff",size=10),
        hovertemplate="<b>%{text}</b><br>X:%{x:.3f} Y:%{y:.3f} Z:%{z:.3f}<extra></extra>"))
    fig.update_layout(paper_bgcolor="#07070f",margin=dict(l=0,r=0,t=28,b=0),
        scene=dict(xaxis=dict(**ax,title="X"),yaxis=dict(**ax,title="Y"),
                   zaxis=dict(**ax,title="Z"),bgcolor="#07070f",aspectmode="data"),
        uirevision="gcp_lock",
        font=dict(family="'IBM Plex Mono',monospace",color="#777"),
        title=dict(text=f"GCP — {len(pts)} pts",font=dict(size=12,color="#bbb"),x=.01))
    return fig


# ╔══════════════════════════════════════════════════════════════╗
# ║                    STATISTIQUES                               ║
# ╚══════════════════════════════════════════════════════════════╝

def fmt_stats(data) -> str:
    if not data: return "_Aucune donnée_"
    st=data.get("statistics",{}); bb=data.get("bbox",{}); me=data.get("metadata",{})
    z=st.get("z_percentiles",{}); std=st.get("std",[0,0,0])
    mn=bb.get("min",[0,0,0]); mx=bb.get("max",[0,0,0]); ct=bb.get("center",[0,0,0])
    rows=[
        "### 📁 Fichier","| | |","|--|--|",
        f"| Nom | `{Path(data.get('source','?')).name}` |",
        f"| Format | `{data.get('format','?')}` |",
        f"| Total | **{data.get('total_points',0):,}** |",
        f"| Chargés | **{data.get('loaded_points',0):,}** |",
        f"| Temps | `{data.get('load_time_ms',0):.0f} ms` |","",
        "### 🎨 Attributs","| | |","|--|--|",
        f"| RGB | {'✅' if data.get('has_colors') else '—'} |",
        f"| Intensité | {'✅' if data.get('has_intensity') else '—'} |",
        f"| Classification | {'✅' if data.get('has_classification') else '—'} |",
        f"| Retour | {'✅' if data.get('has_return') else '—'} |","",
        "### 📐 Emprise","| | Min | Max | Δ |","|--|--|--|--|",
        f"| X | {mn[0]:.2f} | {mx[0]:.2f} | {mx[0]-mn[0]:.2f} |",
        f"| Y | {mn[1]:.2f} | {mx[1]:.2f} | {mx[1]-mn[1]:.2f} |",
        f"| Z | {mn[2]:.2f} | {mx[2]:.2f} | {mx[2]-mn[2]:.2f} |",
    ]
    if z:
        rows.append(f"\n**Z** P5:`{z.get('p5',0):.2f}` Méd:`{z.get('median',0):.2f}` P95:`{z.get('p95',0):.2f}`")
    rows.append(f"\n**Densité** `{st.get('density_pts_per_m3',0):.2f} pts/m³`")
    return "\n".join(rows)

def fmt_compare(r) -> str:
    if not r: return "_—_"
    c1,c2=r["cloud1"],r["cloud2"]; t,d=r["centroid_translation"],r["centroid_distance"]
    return "\n".join(["### ⚖️ Résultats","| | 1 | 2 |","|--|--|--|",
        f"| Fichier | `{Path(c1['path']).name}` | `{Path(c2['path']).name}` |",
        f"| Points | {c1['count']:,} | {c2['count']:,} |",
        f"| Cx | {c1['centroid'][0]:.3f} | {c2['centroid'][0]:.3f} |",
        f"| Cy | {c1['centroid'][1]:.3f} | {c2['centroid'][1]:.3f} |",
        f"| Cz | {c1['centroid'][2]:.3f} | {c2['centroid'][2]:.3f} |",
        "","```",f"ΔX={t[0]:+.4f} ΔY={t[1]:+.4f} ΔZ={t[2]:+.4f}",f"‖ΔC‖={d:.4f}","```"])


# ╔══════════════════════════════════════════════════════════════╗
# ║                  CACHE & HANDLERS                             ║
# ╚══════════════════════════════════════════════════════════════╝

_cache: Dict[str, Any] = {}

def do_load(path, max_pts, mode, pt_size, opacity, show_grid, show_axes, show_bbox, ds):
    if not path or not path.strip():
        return None, None, "⚠️ Entrez un chemin.", gr.update(choices=list(PALETTES.keys()))
    p = path.strip()
    if not os.path.exists(p):
        return None, None, f"❌ Introuvable : `{p}`", gr.update(choices=list(PALETTES.keys()))
    try:
        data = load_file(p, int(max_pts))
    except Exception as e:
        return None, None, f"❌ {e}", gr.update(choices=list(PALETTES.keys()))

    _cache["current"] = data
    modes = available_modes(data)
    if mode not in modes:
        mode = default_mode(data)

    fig = make_3d(data, mode, pt_size, opacity, show_grid, show_axes, show_bbox, int(ds))
    return fig, data, fmt_stats(data), gr.update(choices=modes, value=mode)

def do_upload(f):
    return f if f else ""

def do_refresh(mode, pt_size, opacity, show_grid, show_axes, show_bbox, ds):
    d = _cache.get("current")
    if not d: return None
    return make_3d(d, mode, pt_size, opacity, show_grid, show_axes, show_bbox, int(ds))

def do_hist(attr):
    d = _cache.get("current")
    return make_histogram(d, attr) if d else None

def do_proj(proj):
    d = _cache.get("current")
    return make_projection(d, proj) if d else None

def do_compare(p1, p2, mp):
    if not p1 or not p2: return None, None, "⚠️ Entrez les deux chemins."
    try:
        d1 = load_file(p1.strip(), int(mp))
        d2 = load_file(p2.strip(), int(mp))
    except Exception as e:
        return None, None, f"❌ {e}"
    c1=np.asarray(d1["points"]).mean(axis=0); c2=np.asarray(d2["points"]).mean(axis=0)
    t=(c2-c1).tolist()
    result={"cloud1":{"path":p1,"count":len(d1["points"]),"centroid":c1.tolist()},
            "cloud2":{"path":p2,"count":len(d2["points"]),"centroid":c2.tolist()},
            "centroid_translation":t,"centroid_distance":float(np.linalg.norm(c2-c1))}
    return make_compare_fig(d1,d2,p1,p2), result, fmt_compare(result)

def do_load_cp(path):
    if not path or not path.strip(): return None, "⚠️ Entrez un chemin."
    p = path.strip()
    if not os.path.exists(p): return None, f"❌ Introuvable : {p}"
    try:
        d = parse_txt(p); _cache["cp"] = d
        return make_gcp_fig(d), fmt_stats(d)
    except Exception as e:
        return None, f"❌ {e}"


# ╔══════════════════════════════════════════════════════════════╗
# ║                          CSS                                  ║
# ╚══════════════════════════════════════════════════════════════╝

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&family=Syncopate:wght@400;700&display=swap');
*,*::before,*::after{box-sizing:border-box}
:root{--void:#060610;--deep:#0a0a1c;--panel:#0d0d1f;--card:#111128;
  --b1:#1a1a34;--b2:#222240;--cyan:#00e5ff;--gold:#ffd060;
  --green:#00ff88;--text:#c0c0dc;--dim:#50506a;
  --mono:'IBM Plex Mono',monospace;--disp:'Syncopate',monospace}
body,.gradio-container,.main{background:var(--void)!important;font-family:var(--mono)!important;color:var(--text)!important}
footer{display:none!important}
.pcs-hdr{position:relative;background:var(--deep);border-bottom:1px solid var(--b1);
  padding:14px 24px;display:flex;align-items:center;gap:16px;overflow:hidden}
.pcs-hdr::after{content:'';position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(90deg,rgba(0,229,255,.04)0%,transparent 55%),
  repeating-linear-gradient(90deg,transparent,transparent 58px,rgba(0,229,255,.015)58px,rgba(0,229,255,.015)59px)}
.pcs-logo{font-family:var(--disp);font-size:16px;font-weight:700;letter-spacing:4px;
  text-transform:uppercase;color:var(--cyan);
  text-shadow:0 0 20px rgba(0,229,255,.45),0 0 50px rgba(0,229,255,.15)}
.pcs-sub{font-size:9px;letter-spacing:2.5px;text-transform:uppercase;color:var(--dim);margin-top:3px}
.pcs-sep{width:1px;height:30px;background:linear-gradient(to bottom,transparent,var(--b2),transparent)}
.pcs-tag{font-size:9px;letter-spacing:2px;text-transform:uppercase;color:var(--dim)}
.pcs-tag span{color:var(--gold)}
.pcs-bdg{margin-left:auto;font-size:10px;padding:3px 10px;border-radius:2px;
  border:1px solid var(--b2);background:var(--card);color:var(--dim);letter-spacing:1px}
.tabs>.tab-nav{background:var(--panel)!important;border-bottom:1px solid var(--b1)!important;padding:0!important}
.tabs>.tab-nav>button{font-family:var(--mono)!important;font-size:10px!important;
  letter-spacing:2px!important;text-transform:uppercase!important;color:var(--dim)!important;
  background:transparent!important;border:none!important;
  border-bottom:2px solid transparent!important;padding:10px 20px!important;transition:all .15s!important}
.tabs>.tab-nav>button.selected{color:var(--cyan)!important;border-bottom-color:var(--cyan)!important;
  text-shadow:0 0 10px rgba(0,229,255,.28)!important}
.tabs>.tab-nav>button:hover:not(.selected){color:var(--text)!important}
.seg{font-family:var(--disp);font-size:8px;letter-spacing:3px;text-transform:uppercase;
  color:var(--gold);opacity:.65;margin:11px 0 4px;padding-bottom:3px;
  border-bottom:1px solid var(--b1);display:block}
input[type="text"],input[type="number"],textarea{background:var(--card)!important;
  border:1px solid var(--b1)!important;color:var(--text)!important;
  font-family:var(--mono)!important;font-size:12px!important;border-radius:3px!important}
input[type="text"]:focus,textarea:focus{border-color:var(--cyan)!important;
  box-shadow:0 0 0 2px rgba(0,229,255,.07)!important;outline:none!important}
input[type="range"]{accent-color:var(--cyan)!important}
input[type="checkbox"]{accent-color:var(--cyan)!important}
button.primary{background:linear-gradient(135deg,#00b4d8,#006fa0)!important;
  border:1px solid rgba(0,229,255,.28)!important;color:#fff!important;
  font-family:var(--mono)!important;font-size:11px!important;letter-spacing:2px!important;
  text-transform:uppercase!important;border-radius:3px!important;
  box-shadow:0 0 12px rgba(0,180,216,.18)!important;transition:all .15s!important}
button.primary:hover{box-shadow:0 0 22px rgba(0,229,255,.38)!important;transform:translateY(-1px)!important}
button.secondary{background:var(--card)!important;border:1px solid var(--b2)!important;
  color:var(--dim)!important;font-family:var(--mono)!important;font-size:10px!important;
  letter-spacing:1px!important;text-transform:uppercase!important;border-radius:3px!important;transition:all .15s!important}
button.secondary:hover{border-color:var(--cyan)!important;color:var(--text)!important}
label span,.label-wrap span{font-family:var(--mono)!important;font-size:10px!important;
  text-transform:uppercase!important;letter-spacing:1px!important;color:var(--dim)!important}
.gr-markdown,.prose{font-family:var(--mono)!important;font-size:12px!important;color:var(--text)!important}
.gr-markdown h3,.prose h3{font-family:var(--disp)!important;font-size:10px!important;
  letter-spacing:3px!important;text-transform:uppercase!important;color:var(--cyan)!important;
  margin-top:14px!important;padding-bottom:4px!important;border-bottom:1px solid var(--b1)!important}
.gr-markdown table,.prose table{width:100%!important;border-collapse:collapse!important;font-size:11px!important}
.gr-markdown td,.gr-markdown th,.prose td,.prose th{border:1px solid var(--b1)!important;padding:5px 9px!important}
.gr-markdown th,.prose th{background:var(--card)!important;color:var(--gold)!important;
  font-size:9px!important;letter-spacing:2px!important;text-transform:uppercase!important}
.gr-markdown tr:nth-child(even),.prose tr:nth-child(even){background:rgba(255,255,255,.011)!important}
.gr-markdown code,.prose code{background:var(--card)!important;color:var(--green)!important;
  border:1px solid var(--b1)!important;padding:1px 5px!important;border-radius:2px!important;font-size:11px!important}
.gr-markdown pre,.prose pre{background:var(--card)!important;border-left:3px solid var(--gold)!important;
  padding:10px!important;color:var(--green)!important;border-radius:3px!important}
.gr-markdown strong,.prose strong{color:#fff!important}
/* Plotly: fond transparent sur le viewer */
.js-plotly-plot .plotly,.js-plotly-plot .plotly .main-svg{background:transparent!important}
body::after{content:'';position:fixed;inset:0;pointer-events:none;z-index:9998;
  background:repeating-linear-gradient(to bottom,transparent,transparent 2px,rgba(0,0,0,.045)2px,rgba(0,0,0,.045)4px)}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--void)}
::-webkit-scrollbar-thumb{background:var(--b2);border-radius:2px}
"""

THEME = gr.themes.Base(primary_hue="cyan", secondary_hue="slate", neutral_hue="slate",
                        font=gr.themes.GoogleFont("IBM Plex Mono"))
LASPY_TAG = "✅ laspy" if HAS_LASPY else "⚠️ fallback"


# ╔══════════════════════════════════════════════════════════════╗
# ║                       INTERFACE GRADIO                        ║
# ╚══════════════════════════════════════════════════════════════╝

with gr.Blocks(title="PointCloud Studio", theme=THEME, css=CSS) as demo:

    gr.HTML(f"""<div class="pcs-hdr">
      <div><div class="pcs-logo">⬡ PointCloud Studio</div>
           <div class="pcs-sub">Plotly WebGL · uirevision · Blender grid · v7.0</div></div>
      <div class="pcs-sep"></div>
      <div><div class="pcs-tag">RENDU <span>PLOTLY WEBGL</span></div>
           <div class="pcs-tag" style="margin-top:3px">PARSER <span>{LASPY_TAG}</span></div></div>
      <div class="pcs-bdg">standalone · no API</div>
    </div>""")

    cloud_state   = gr.State(None)
    compare_state = gr.State(None)

    with gr.Tabs():

        # ══ TAB 1 — VISUALISEUR ══════════════════════════════════
        with gr.Tab("▣  Visualiseur 3D"):
            with gr.Row(equal_height=False):

                # ── Panneau gauche ────────────────────────────────
                with gr.Column(scale=1, min_width=270):
                    gr.HTML('<span class="seg">▸ Source</span>')
                    fp_box    = gr.Textbox(label="Chemin fichier",
                                           placeholder="/data/scan.las  |  .pcd  |  .txt", lines=1)
                    fp_upload = gr.File(label="ou déposer ici",
                                        file_types=[".las",".laz",".pcd",".txt",".xyz",".csv"],
                                        type="filepath")
                    max_pts   = gr.Slider(label="Max points",
                                          minimum=10_000, maximum=5_000_000,
                                          value=500_000, step=10_000)
                    load_btn  = gr.Button("⬡  Charger le nuage", variant="primary", size="lg")

                    gr.HTML('<span class="seg">▸ Couleur</span>')
                    color_dd  = gr.Dropdown(label="Mode",
                                             choices=list(PALETTES.keys()),
                                             value="Élévation Z")

                    gr.HTML('<span class="seg">▸ Rendu</span>')
                    pt_size   = gr.Slider(label="Taille pts",  minimum=0.5, maximum=10.0, value=2.0,  step=0.5)
                    opacity   = gr.Slider(label="Opacité",     minimum=0.1, maximum=1.0,  value=1.0,  step=0.05)
                    ds_sl     = gr.Slider(label="Sous-échant", minimum=1,   maximum=20,   value=1,    step=1)

                    gr.HTML('<span class="seg">▸ Scène</span>')
                    with gr.Row():
                        cb_grid = gr.Checkbox(label="Grille", value=True)
                        cb_axes = gr.Checkbox(label="Axes XYZ", value=True)
                    with gr.Row():
                        cb_bbox = gr.Checkbox(label="Emprise", value=False)

                    apply_btn = gr.Button("↻  Appliquer", variant="secondary", size="sm")

                    with gr.Accordion("📊 Statistiques", open=False):
                        stats_md = gr.Markdown("_Chargez un nuage._")

                # ── Vue 3D ────────────────────────────────────────
                with gr.Column(scale=3):
                    view3d = gr.Plot(label="", elem_id="pcs-view3d")

        # ══ TAB 2 — ANALYTIQUES ══════════════════════════════════
        with gr.Tab("📈  Analytiques"):
            gr.Markdown("_Chargez d'abord un nuage dans **Visualiseur 3D**._")
            with gr.Row():
                with gr.Column():
                    gr.HTML('<span class="seg">▸ Histogramme</span>')
                    hist_dd  = gr.Dropdown(label="Attribut",
                        choices=["Z (Élévation)","X","Y","Intensité","Classification"],
                        value="Z (Élévation)")
                    hist_btn = gr.Button("Générer", variant="primary", size="sm")
                    hist_plt = gr.Plot(label="")
                with gr.Column():
                    gr.HTML('<span class="seg">▸ Projection 2D</span>')
                    proj_dd  = gr.Dropdown(label="Plan",
                        choices=["XY — Vue du dessus","XZ — Vue de face","YZ — Vue de côté"],
                        value="XY — Vue du dessus")
                    proj_btn = gr.Button("Générer", variant="primary", size="sm")
                    proj_plt = gr.Plot(label="")

        # ══ TAB 3 — COMPARAISON ══════════════════════════════════
        with gr.Tab("⚖  Comparaison"):
            gr.Markdown("### Comparer deux nuages\n_Vue XY superposée · Translation centroïde_")
            with gr.Row():
                with gr.Column(scale=1, min_width=270):
                    cp1_box = gr.Textbox(label="Nuage 1", placeholder="/chemin/avant.las")
                    cp2_box = gr.Textbox(label="Nuage 2", placeholder="/chemin/apres.las")
                    cmp_pts = gr.Slider(label="Max pts chacun",
                                        minimum=10_000, maximum=1_000_000, value=200_000, step=10_000)
                    cmp_btn = gr.Button("⚖  Comparer", variant="primary", size="lg")
                    cmp_md  = gr.Markdown("_—_")
                with gr.Column(scale=3):
                    cmp_plt = gr.Plot(label="")

        # ══ TAB 4 — GCP ══════════════════════════════════════════
        with gr.Tab("📍  GCP"):
            gr.Markdown("### Ground Control Points\n_Format : `X Y Z [label]` ou `label X Y Z`_")
            with gr.Row():
                with gr.Column(scale=1, min_width=270):
                    gcp_box = gr.Textbox(label="Fichier GCP", placeholder="/chemin/gcp.txt")
                    gcp_btn = gr.Button("📍  Charger", variant="primary")
                    gcp_md  = gr.Markdown("_—_")
                with gr.Column(scale=3):
                    gcp_plt = gr.Plot(label="")

        # ══ TAB 5 — À PROPOS ═════════════════════════════════════
        with gr.Tab("ℹ  À propos"):
            gr.Markdown(f"""
## ⬡ PointCloud Studio — v7.0

Rendu **Plotly WebGL** avec `uirevision="cloud_camera_lock"` — la caméra **ne se réinitialise jamais** lors d'un changement de paramètre.

```bash
python server.py   # → http://localhost:7860
pip install gradio plotly numpy laspy
```

### Pourquoi v7 est fluide
| Problème v5/v6 | Solution v7 |
|---|---|
| Three.js CDN bloqué | Plotly embarqué avec Gradio |
| iframe isolation | `gr.Plot` natif Gradio |
| Caméra reset à chaque update | `uirevision` constant |
| Couleurs recalculées JS | Pré-calculées Python → JSON |
| 16M pts → lag | Downsample slider + sous-ech. |

### Modes couleur
Disponibles uniquement si l'attribut existe dans le fichier :  
🎨 RGB · ⚡ Intensité · 🏷 Classification · ↩ Retour  
Z : Viridis · Plasma · Inferno · Magma · Turbo · Jet · Arc-en-ciel · Gris

### Scène
- Grille sol style Blender (15×15 lignes)
- Axes XYZ colorés (rouge/vert/bleu)
- Bounding box optionnelle (pointillés cyan)

---
*Gradio {gr.__version__} · {LASPY_TAG}*
            """)

    # ── Événements ──────────────────────────────────────────────
    fp_upload.change(fn=do_upload, inputs=[fp_upload], outputs=[fp_box])

    load_btn.click(
        fn=do_load,
        inputs=[fp_box, max_pts, color_dd, pt_size, opacity,
                cb_grid, cb_axes, cb_bbox, ds_sl],
        outputs=[view3d, cloud_state, stats_md, color_dd],
    )
    apply_btn.click(
        fn=do_refresh,
        inputs=[color_dd, pt_size, opacity, cb_grid, cb_axes, cb_bbox, ds_sl],
        outputs=[view3d],
    )

    hist_btn.click(fn=do_hist, inputs=[hist_dd], outputs=[hist_plt])
    proj_btn.click(fn=do_proj, inputs=[proj_dd], outputs=[proj_plt])
    cmp_btn.click(fn=do_compare, inputs=[cp1_box, cp2_box, cmp_pts],
                  outputs=[cmp_plt, compare_state, cmp_md])
    gcp_btn.click(fn=do_load_cp, inputs=[gcp_box], outputs=[gcp_plt, gcp_md])


if __name__ == "__main__":
    print("\n" + "═"*52)
    print("  ⬡  PointCloud Studio  v7.0")
    print("═"*52)
    print(f"  Rendu   : Plotly WebGL + uirevision")
    print(f"  laspy   : {LASPY_TAG}")
    print(f"  Gradio  : {gr.__version__}")
    print(f"  URL     : http://localhost:7860")
    print("═"*52 + "\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)