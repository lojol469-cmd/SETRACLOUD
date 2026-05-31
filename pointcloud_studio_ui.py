"""
PointCloud Studio - FastAPI Backend
High-performance point cloud server with LAS, PCD, and TXT support
"""

import os
import json
import time
import struct
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

# Optional heavy imports
try:
    import laspy
    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False
    print("Warning: laspy not installed. LAS files will use fallback parser.")

app = FastAPI(
    title="PointCloud Studio API",
    description="High-performance 3D Point Cloud Visualization Server",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── POINT CLOUD PARSERS ───────────────────────────────────────────────────

def parse_las_file(filepath: str, max_points: int = 5_000_000) -> Dict[str, Any]:
    """Parse LAS/LAZ files with full attribute support"""
    if not HAS_LASPY:
        return parse_las_fallback(filepath, max_points)
    
    try:
        las = laspy.read(filepath)
        total = len(las.x)
        
        # Subsample if needed
        if total > max_points:
            idx = np.random.choice(total, max_points, replace=False)
            idx.sort()
        else:
            idx = np.arange(total)
        
        x = np.array(las.x)[idx]
        y = np.array(las.y)[idx]
        z = np.array(las.z)[idx]
        
        # Extract colors if available
        colors = None
        try:
            r = np.array(las.red)[idx].astype(np.float32) / 65535.0
            g = np.array(las.green)[idx].astype(np.float32) / 65535.0
            b = np.array(las.blue)[idx].astype(np.float32) / 65535.0
            colors = np.column_stack([r, g, b])
        except AttributeError:
            pass
        
        # Intensity
        intensity = None
        try:
            intensity = np.array(las.intensity)[idx].astype(np.float32)
            if intensity.max() > 0:
                intensity = intensity / intensity.max()
        except AttributeError:
            pass
        
        # Classification
        classification = None
        try:
            classification = np.array(las.classification)[idx].astype(np.int32)
        except AttributeError:
            pass
        
        # Return number
        return_num = None
        try:
            return_num = np.array(las.return_number)[idx].astype(np.int32)
        except AttributeError:
            pass

        points = np.column_stack([x, y, z])
        
        # Bounding box
        bbox = {
            "min": [float(x.min()), float(y.min()), float(z.min())],
            "max": [float(x.max()), float(y.max()), float(z.max())],
            "center": [float(x.mean()), float(y.mean()), float(z.mean())]
        }
        
        result = {
            "source": str(filepath),
            "format": "LAS",
            "total_points": int(total),
            "loaded_points": len(idx),
            "points": points.tolist(),
            "bbox": bbox,
            "has_colors": colors is not None,
            "has_intensity": intensity is not None,
            "has_classification": classification is not None,
            "has_return": return_num is not None,
        }
        
        if colors is not None:
            result["colors"] = colors.tolist()
        if intensity is not None:
            result["intensity"] = intensity.tolist()
        if classification is not None:
            result["classification"] = classification.tolist()
        if return_num is not None:
            result["return_number"] = return_num.tolist()
        
        # LAS header metadata
        try:
            result["metadata"] = {
                "version": f"{las.header.version_major}.{las.header.version_minor}",
                "point_format": int(las.header.point_format.id),
                "scale": list(las.header.scales),
                "offset": list(las.header.offsets),
                "creation_date": str(las.header.creation_date) if las.header.creation_date else "N/A",
            }
        except Exception:
            result["metadata"] = {}
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LAS parse error: {str(e)}")


def parse_las_fallback(filepath: str, max_points: int = 1_000_000) -> Dict[str, Any]:
    """Fallback LAS parser without laspy"""
    try:
        with open(filepath, 'rb') as f:
            # Read file signature
            sig = f.read(4)
            if sig != b'LASF':
                raise ValueError("Not a valid LAS file")
            
            f.seek(0)
            data = f.read()
        
        # Parse LAS 1.x header
        offset_to_data = struct.unpack_from('<I', data, 96)[0]
        num_point_records = struct.unpack_from('<I', data, 107)[0]
        point_data_record_length = struct.unpack_from('<H', data, 105)[0]
        x_scale = struct.unpack_from('<d', data, 131)[0]
        y_scale = struct.unpack_from('<d', data, 139)[0]
        z_scale = struct.unpack_from('<d', data, 147)[0]
        x_off = struct.unpack_from('<d', data, 155)[0]
        y_off = struct.unpack_from('<d', data, 163)[0]
        z_off = struct.unpack_from('<d', data, 171)[0]
        
        # Read points
        total = min(num_point_records, max_points)
        points_data = data[offset_to_data:offset_to_data + total * point_data_record_length]
        
        xs, ys, zs = [], [], []
        intensities = []
        
        for i in range(total):
            base = i * point_data_record_length
            xi = struct.unpack_from('<i', points_data, base)[0]
            yi = struct.unpack_from('<i', points_data, base + 4)[0]
            zi = struct.unpack_from('<i', points_data, base + 8)[0]
            intensity = struct.unpack_from('<H', points_data, base + 12)[0]
            
            xs.append(xi * x_scale + x_off)
            ys.append(yi * y_scale + y_off)
            zs.append(zi * z_scale + z_off)
            intensities.append(intensity)
        
        x = np.array(xs, dtype=np.float64)
        y = np.array(ys, dtype=np.float64)
        z = np.array(zs, dtype=np.float64)
        intensity = np.array(intensities, dtype=np.float32)
        
        if intensity.max() > 0:
            intensity = intensity / intensity.max()
        
        points = np.column_stack([x, y, z])
        bbox = {
            "min": [float(x.min()), float(y.min()), float(z.min())],
            "max": [float(x.max()), float(y.max()), float(z.max())],
            "center": [float(x.mean()), float(y.mean()), float(z.mean())]
        }
        
        return {
            "source": str(filepath),
            "format": "LAS (fallback)",
            "total_points": num_point_records,
            "loaded_points": total,
            "points": points.tolist(),
            "bbox": bbox,
            "has_colors": False,
            "has_intensity": True,
            "has_classification": False,
            "has_return": False,
            "intensity": intensity.tolist(),
            "metadata": {}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LAS fallback parse error: {str(e)}")


def parse_pcd_file(filepath: str, max_points: int = 5_000_000) -> Dict[str, Any]:
    """Parse PCD (Point Cloud Data) files - ASCII and binary"""
    try:
        with open(filepath, 'rb') as f:
            raw = f.read()
        
        # Parse header
        header = {}
        fields = []
        size = []
        field_type = []
        count = []
        data_start = 0
        
        lines = raw.split(b'\n')
        for i, line in enumerate(lines):
            line_str = line.decode('utf-8', errors='ignore').strip()
            if line_str.startswith('#'):
                continue
            parts = line_str.split()
            if not parts:
                continue
            key = parts[0].upper()
            vals = parts[1:]
            
            if key == 'FIELDS':
                fields = vals
            elif key == 'SIZE':
                size = [int(v) for v in vals]
            elif key == 'TYPE':
                field_type = vals
            elif key == 'COUNT':
                count = [int(v) for v in vals]
            elif key == 'WIDTH':
                header['width'] = int(vals[0])
            elif key == 'HEIGHT':
                header['height'] = int(vals[0])
            elif key == 'POINTS':
                header['points'] = int(vals[0])
            elif key == 'DATA':
                header['data'] = vals[0].lower()
                data_start = sum(len(l) + 1 for l in lines[:i+1])
                break
        
        total = header.get('points', 0)
        data_format = header.get('data', 'ascii')
        
        x_idx = fields.index('x') if 'x' in fields else 0
        y_idx = fields.index('y') if 'y' in fields else 1
        z_idx = fields.index('z') if 'z' in fields else 2
        
        has_rgb = 'rgb' in fields or 'rgba' in fields
        has_intensity = 'intensity' in fields or 'i' in fields
        has_normal = 'normal_x' in fields
        
        if data_format == 'ascii':
            data_bytes = raw[data_start:]
            text = data_bytes.decode('utf-8', errors='ignore')
            rows = []
            for line in text.strip().split('\n'):
                parts = line.strip().split()
                if parts and len(parts) >= 3:
                    rows.append([float(v) for v in parts])
                if len(rows) >= max_points:
                    break
            
            arr = np.array(rows, dtype=np.float32)
            if arr.ndim < 2 or arr.shape[0] == 0:
                raise ValueError("Empty PCD file")
            
            x = arr[:, x_idx]
            y = arr[:, y_idx]
            z = arr[:, z_idx]
            
            colors = None
            intensity = None
            normals = None
            
            if has_rgb:
                rgb_idx = fields.index('rgb') if 'rgb' in fields else fields.index('rgba')
                rgb_raw = arr[:, rgb_idx].astype(np.int32)
                r = ((rgb_raw >> 16) & 0xFF) / 255.0
                g = ((rgb_raw >> 8) & 0xFF) / 255.0
                b = (rgb_raw & 0xFF) / 255.0
                colors = np.column_stack([r, g, b]).astype(np.float32)
            
            if has_intensity:
                int_idx = fields.index('intensity') if 'intensity' in fields else fields.index('i')
                intensity = arr[:, int_idx]
                if intensity.max() > 0:
                    intensity = intensity / intensity.max()
            
            if has_normal:
                nx_idx = fields.index('normal_x')
                ny_idx = fields.index('normal_y')
                nz_idx = fields.index('normal_z')
                normals = arr[:, [nx_idx, ny_idx, nz_idx]]
        
        elif data_format in ('binary', 'binary_compressed'):
            # Binary PCD
            data_bytes = raw[data_start:]
            
            if data_format == 'binary_compressed':
                # Skip compressed for now, use simplified approach
                raise ValueError("Compressed PCD not fully supported in fallback mode")
            
            # Build struct format
            fmt_map = {'F': 'f', 'I': 'I', 'U': 'I'}
            fmt_str = '<'
            total_size = 0
            for f_type, f_size in zip(field_type, size):
                f_type = f_type.decode() if isinstance(f_type, bytes) else f_type
                f_size = int(f_size) if not isinstance(f_size, int) else f_size
                if f_size == 4:
                    fmt_str += 'f' if f_type == 'F' else 'I'
                elif f_size == 8:
                    fmt_str += 'd'
                else:
                    fmt_str += 'B'
                total_size += f_size
            
            n_to_read = min(total, max_points)
            rows = []
            for i in range(n_to_read):
                start = i * total_size
                end = start + total_size
                if end > len(data_bytes):
                    break
                vals = struct.unpack_from(fmt_str, data_bytes, start)
                rows.append(list(vals))
            
            arr = np.array(rows, dtype=np.float32)
            x = arr[:, x_idx]
            y = arr[:, y_idx]
            z = arr[:, z_idx]
            
            colors = None
            intensity = None
            normals = None
            
            if has_intensity:
                int_idx = fields.index('intensity') if 'intensity' in fields else fields.index('i')
                intensity = arr[:, int_idx]
                if intensity.max() > 0:
                    intensity = intensity / intensity.max()
        else:
            raise ValueError(f"Unknown PCD data format: {data_format}")
        
        points = np.column_stack([x, y, z])
        
        # Remove NaN/Inf
        valid = np.isfinite(points).all(axis=1)
        points = points[valid]
        if colors is not None:
            colors = colors[valid]
        if intensity is not None:
            intensity = intensity[valid]
        if normals is not None:
            normals = normals[valid]
        
        bbox = {
            "min": [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 2].min())],
            "max": [float(points[:, 0].max()), float(points[:, 1].max()), float(points[:, 2].max())],
            "center": [float(points[:, 0].mean()), float(points[:, 1].mean()), float(points[:, 2].mean())]
        }
        
        result = {
            "source": str(filepath),
            "format": f"PCD ({data_format})",
            "total_points": total,
            "loaded_points": len(points),
            "points": points.tolist(),
            "bbox": bbox,
            "has_colors": colors is not None,
            "has_intensity": intensity is not None,
            "has_classification": False,
            "has_return": False,
            "has_normals": normals is not None,
            "metadata": {
                "width": header.get('width', 0),
                "height": header.get('height', 0),
                "fields": [f.decode() if isinstance(f, bytes) else f for f in fields],
                "data_format": data_format
            }
        }
        
        if colors is not None:
            result["colors"] = colors.tolist()
        if intensity is not None:
            result["intensity"] = intensity.tolist()
        if normals is not None:
            result["normals"] = normals.tolist()
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PCD parse error: {str(e)}")


def parse_control_points(filepath: str) -> Dict[str, Any]:
    """Parse control points TXT file"""
    try:
        points = []
        labels = []
        colors = []
        
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('//'):
                continue
            
            parts = line.split()
            if len(parts) >= 3:
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    points.append([x, y, z])
                    
                    # Label
                    label = parts[3] if len(parts) > 3 else f"CP_{i+1}"
                    labels.append(label)
                    
                    # Color (red by default for control points)
                    colors.append([1.0, 0.2, 0.2])
                except ValueError:
                    # Try name x y z format
                    try:
                        label = parts[0]
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        points.append([x, y, z])
                        labels.append(label)
                        colors.append([1.0, 0.2, 0.2])
                    except (ValueError, IndexError):
                        continue
        
        if not points:
            raise ValueError("No valid control points found")
        
        pts = np.array(points)
        bbox = {
            "min": [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min())],
            "max": [float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max())],
            "center": [float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())]
        }
        
        return {
            "source": str(filepath),
            "format": "Control Points (TXT)",
            "total_points": len(points),
            "loaded_points": len(points),
            "points": points,
            "labels": labels,
            "colors": colors,
            "bbox": bbox,
            "has_colors": True,
            "has_intensity": False,
            "has_classification": False,
            "has_return": False,
            "is_control_points": True,
            "metadata": {
                "count": len(points),
                "labels": labels
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Control points parse error: {str(e)}")


# ─── STATISTICS ──────────────────────────────────────────────────────────────

def compute_statistics(points_list: list) -> Dict[str, Any]:
    pts = np.array(points_list)
    if len(pts) == 0:
        return {}
    
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    
    # Density estimation (approximate)
    bbox_vol = float((x.max() - x.min()) * (y.max() - y.min()) * (z.max() - z.min()))
    density = len(pts) / bbox_vol if bbox_vol > 0 else 0
    
    return {
        "count": len(pts),
        "centroid": [float(x.mean()), float(y.mean()), float(z.mean())],
        "std": [float(x.std()), float(y.std()), float(z.std())],
        "range": {
            "x": float(x.max() - x.min()),
            "y": float(y.max() - y.min()),
            "z": float(z.max() - z.min())
        },
        "density_pts_per_m3": float(density),
        "z_percentiles": {
            "p5": float(np.percentile(z, 5)),
            "p25": float(np.percentile(z, 25)),
            "median": float(np.median(z)),
            "p75": float(np.percentile(z, 75)),
            "p95": float(np.percentile(z, 95))
        }
    }


# ─── API ROUTES ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "PointCloud Studio API v2.0", "laspy_available": HAS_LASPY}


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time(), "laspy": HAS_LASPY}


@app.get("/load/las")
def load_las(
    path: str = Query(..., description="Full path to LAS file"),
    max_points: int = Query(2_000_000, description="Max points to load")
):
    """Load a LAS/LAZ point cloud file"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    start = time.time()
    result = parse_las_file(path, max_points)
    result["load_time_ms"] = round((time.time() - start) * 1000, 2)
    result["statistics"] = compute_statistics(result["points"])
    
    return JSONResponse(content=result)


@app.get("/load/pcd")
def load_pcd(
    path: str = Query(..., description="Full path to PCD file"),
    max_points: int = Query(2_000_000, description="Max points to load")
):
    """Load a PCD point cloud file"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    start = time.time()
    result = parse_pcd_file(path, max_points)
    result["load_time_ms"] = round((time.time() - start) * 1000, 2)
    result["statistics"] = compute_statistics(result["points"])
    
    return JSONResponse(content=result)


@app.get("/load/control_points")
def load_control_points(
    path: str = Query(..., description="Full path to control points TXT file")
):
    """Load control points from TXT file"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    start = time.time()
    result = parse_control_points(path)
    result["load_time_ms"] = round((time.time() - start) * 1000, 2)
    
    return JSONResponse(content=result)


@app.get("/load/auto")
def load_auto(
    path: str = Query(..., description="Auto-detect file type"),
    max_points: int = Query(2_000_000, description="Max points to load")
):
    """Auto-detect and load any supported point cloud format"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    ext = Path(path).suffix.lower()
    
    if ext in ('.las', '.laz'):
        return load_las(path=path, max_points=max_points)
    elif ext == '.pcd':
        return load_pcd(path=path, max_points=max_points)
    elif ext in ('.txt', '.xyz', '.csv', '.asc'):
        return load_control_points(path=path)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}")


@app.get("/stats")
def get_stats(path: str = Query(...)):
    """Get file statistics without full load"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    stat = os.stat(path)
    return {
        "path": path,
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size / 1024 / 1024, 2),
        "extension": Path(path).suffix.lower(),
        "exists": True
    }


@app.get("/compare")
def compare_clouds(
    path1: str = Query(...),
    path2: str = Query(...),
    max_points: int = Query(500_000)
):
    """Compare two point clouds - compute alignment statistics"""
    
    def load_points(path):
        ext = Path(path).suffix.lower()
        if ext in ('.las', '.laz'):
            d = parse_las_file(path, max_points)
        elif ext == '.pcd':
            d = parse_pcd_file(path, max_points)
        else:
            d = parse_control_points(path)
        return np.array(d["points"])
    
    p1 = load_points(path1)
    p2 = load_points(path2)
    
    c1 = p1.mean(axis=0)
    c2 = p2.mean(axis=0)
    
    translation = (c2 - c1).tolist()
    distance = float(np.linalg.norm(c2 - c1))
    
    return {
        "cloud1": {"path": path1, "count": len(p1), "centroid": c1.tolist()},
        "cloud2": {"path": path2, "count": len(p2), "centroid": c2.tolist()},
        "centroid_translation": translation,
        "centroid_distance": distance
    }


if __name__ == "__main__":
    print("="*60)
    print("  PointCloud Studio - FastAPI Server")
    print("="*60)
    print(f"  laspy available: {HAS_LASPY}")
    print(f"  Starting on http://localhost:8765")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")