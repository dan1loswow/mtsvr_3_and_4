"""Программный z-buffer растеризатор треугольной сетки с интерполяцией нормалей."""
import numpy as np
from PIL import Image
try:
    from .camera import camera_space
    from .lighting_models import shade
    from .normals_calculator import calculate_normals
except ImportError:  # запуск напрямую: python src/main.py
    from camera import camera_space
    from lighting_models import shade
    from normals_calculator import calculate_normals


def _normalize_rows(vectors):
    """Normalize interpolated row vectors; invalid/zero rows become zero."""
    vectors = np.asarray(vectors, dtype=float)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    valid = np.isfinite(lengths) & (lengths > 1e-15)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=valid)


def render(mesh, config, model=None, output_path=None):
    rc = config["rendering"]; width, height = int(rc.get("width", 1000)), int(rc.get("height", 800))
    if min(width, height) < 1 or width * height > 100_000_000: raise ValueError("Некорректное разрешение")
    camera = config["camera"]; eye = np.asarray(camera.get("position", [0, 0, 100]), float); target = np.asarray(camera.get("target", [0, 0, 0]), float)
    pts, basis = camera_space(mesh.vertices, eye, target, camera.get("up", [0, 1, 0]))
    _, vertex_normals = calculate_normals(mesh.vertices, mesh.faces)
    vertex_normals = _normalize_rows(vertex_normals)
    scale = float(rc.get("scale", min(width, height) * .8 / max(np.ptp(mesh.vertices[:, :2]), 1)))
    projection = camera.get("projection", "orthographic")
    if projection == "perspective":
        focal = float(camera.get("focal_length", max(width, height)))
        safe_z = np.maximum(pts[:, 2], 1e-6); sx = pts[:, 0] * focal / safe_z + width / 2; sy = -pts[:, 1] * focal / safe_z + height / 2
    elif projection == "orthographic": sx = pts[:, 0] * scale + width / 2; sy = -pts[:, 1] * scale + height / 2
    else: raise ValueError("projection должен быть orthographic или perspective")
    screen = np.column_stack((sx, sy)); zbuf = np.full((height, width), np.inf); image = np.empty((height, width, 3), np.uint8); image[:] = rc.get("background_color", [245, 245, 245])
    light = config["light"]; model = model or config.get("reflection_model", {}).get("type", "lambert"); mat = config.get("reflection_model", {}).get("materials", {}).get(model, {})
    color = np.asarray(rc.get("surface_color", [180, 190, 210]), float); view = eye - target
    for face in mesh.faces:
        xy = screen[face]; z = pts[face, 2]
        if projection == "perspective" and np.any(z <= 1e-6):
            continue
        xmin=max(0,int(np.floor(xy[:,0].min()))); xmax=min(width-1,int(np.ceil(xy[:,0].max())))
        ymin=max(0,int(np.floor(xy[:,1].min()))); ymax=min(height-1,int(np.ceil(xy[:,1].max())))
        if xmin>xmax or ymin>ymax: continue
        den=(xy[1,1]-xy[2,1])*(xy[0,0]-xy[2,0])+(xy[2,0]-xy[1,0])*(xy[0,1]-xy[2,1])
        if abs(den)<1e-12: continue
        yy,xx=np.mgrid[ymin:ymax+1,xmin:xmax+1]
        w0=((xy[1,1]-xy[2,1])*(xx-xy[2,0])+(xy[2,0]-xy[1,0])*(yy-xy[2,1]))/den
        w1=((xy[2,1]-xy[0,1])*(xx-xy[2,0])+(xy[0,0]-xy[2,0])*(yy-xy[2,1]))/den; w2=1-w0-w1
        inside=(w0>=-1e-8)&(w1>=-1e-8)&(w2>=-1e-8)
        zz=w0*z[0]+w1*z[1]+w2*z[2]; old=zbuf[ymin:ymax+1,xmin:xmax+1]; inside &= zz<old
        if not inside.any(): continue
        interp=w0[...,None]*vertex_normals[face[0]]+w1[...,None]*vertex_normals[face[1]]+w2[...,None]*vertex_normals[face[2]]
        interp=_normalize_rows(interp)
        shadeval=shade(interp, light.get("direction",[1,1,1]), view, model, mat, light.get("intensity",1), config.get("lighting",{}).get("ambient",.12))
        pix=np.clip(color[None,None,:]*shadeval[...,None],0,255).astype(np.uint8)
        region=image[ymin:ymax+1,xmin:xmax+1]; region[inside]=pix[inside]; old[inside]=zz[inside]
    result=Image.fromarray(image, "RGB")
    if output_path: result.save(output_path, format="BMP")
    return result
