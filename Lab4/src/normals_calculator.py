"""Расчёт нормалей граней и усреднённых нормалей вершин."""
import numpy as np


def calculate_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    raw = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(raw, axis=1)
    face_normals = np.divide(raw, lengths[:, None], out=np.zeros_like(raw), where=lengths[:, None] > 1e-15)
    vertex_normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], raw)
    lengths = np.linalg.norm(vertex_normals, axis=1)
    vertex_normals = np.divide(vertex_normals, lengths[:, None], out=np.zeros_like(vertex_normals), where=lengths[:, None] > 1e-15)
    return face_normals, vertex_normals
