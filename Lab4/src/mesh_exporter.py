"""ASCII экспорт треугольной сетки в OBJ, STL и PLY."""
from pathlib import Path
import numpy as np
try:
    from .normals_calculator import calculate_normals
except ImportError:  # запуск как набор модулей из src/main.py
    from normals_calculator import calculate_normals


def export_mesh(mesh, path, fmt):
    path, fmt = Path(path), fmt.lower()
    v, f = mesh.vertices, mesh.faces
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "obj":
        with path.open("w", encoding="ascii", newline="\n") as out:
            for x, y, z in v: out.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
            for a, b, c in f: out.write(f"f {a+1} {b+1} {c+1}\n")
    elif fmt == "ply":
        with path.open("w", encoding="ascii", newline="\n") as out:
            out.write(f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
            for p in v: out.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
            for face in f: out.write(f"3 {face[0]} {face[1]} {face[2]}\n")
    elif fmt == "stl":
        fn, _ = calculate_normals(v, f)
        with path.open("w", encoding="ascii", newline="\n") as out:
            out.write("solid depth_map\n")
            for normal, face in zip(fn, f):
                out.write(f" facet normal {normal[0]:.9g} {normal[1]:.9g} {normal[2]:.9g}\n  outer loop\n")
                for index in face:
                    p = v[index]; out.write(f"   vertex {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
                out.write("  endloop\n endfacet\n")
            out.write("endsolid depth_map\n")
    else:
        raise ValueError(f"Неподдерживаемый формат экспорта: {fmt}")
